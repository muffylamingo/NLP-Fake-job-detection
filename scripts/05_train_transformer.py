"""Fine-tune a transformer classifier (M3 / M4) on the fixed EMSCAD split.

Runs (from the repo root):
  M3a  python scripts/05_train_transformer.py --model distilbert-base-uncased --text-col text      --run-name m3_distilbert
  M4   python scripts/05_train_transformer.py --model distilbert-base-uncased --text-col text_meta --run-name m4_distilbert_meta
  M3b  python scripts/05_train_transformer.py --model roberta-base            --text-col text      --run-name m3_roberta

Quick pipeline check (tiny subsample, 1 epoch, writes to results/smoke/):
  python scripts/05_train_transformer.py --model distilbert-base-uncased --text-col text --run-name m3_distilbert --smoke

Low-VRAM laptop GPU (4-6 GB): add  --batch-size 4 --grad-accum 4 --grad-checkpointing
Outputs: results/preds_<run>.csv (val + test probabilities), models/<run>/ (model + tokenizer).

NOTE: written against the transformers 4.46+/5.x Trainer API but not yet run on a GPU.
If the first run fails, fix the API call here rather than changing the data contract.
"""
import argparse
import os
import sys
import time
from pathlib import Path

# transformers 5.x downloads "hub kernels" (remote compute kernels) by default
# whenever the `kernels` package is installed, and re-fetches them each time
# the model switches between train/eval. A network drop then crashes the run,
# and remote kernels make results depend on whatever is on the Hub that day.
# Disable them: plain PyTorch layers are reproducible and fast enough here.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

from src.metrics_utils import best_threshold, evaluate, save_preds


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model id, e.g. distilbert-base-uncased")
    ap.add_argument("--text-col", default="text", choices=["text", "text_meta"])
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--class-weight", default="sqrt", choices=["sqrt", "full", "none"],
                    help="fraud-class weight: sqrt(neg/pos) (default), neg/pos, or 1")
    ap.add_argument("--grad-checkpointing", action="store_true", help="saves GPU memory")
    ap.add_argument("--smoke", action="store_true", help="tiny subsample, 1 epoch, results/smoke/")
    ap.add_argument("--seed", type=int, default=42)
    # parameter-efficient fine-tuning (PEFT): train low-rank adapters instead of all weights
    ap.add_argument("--lora", action="store_true", help="LoRA adapters (peft); base weights frozen")
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=16)
    # 5-fold CV support: a CSV (job_id, split in train/val/test) overrides the main split
    ap.add_argument("--split-file", default=None, help="CSV with job_id,split (CV folds only)")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--no-save-model", action="store_true")
    return ap.parse_args()


def small_sample(frame, n_per_class, seed):
    """Stratified tiny subsample that always contains both classes (smoke mode)."""
    parts = [g.sample(min(len(g), n_per_class), random_state=seed)
             for _, g in frame.groupby("fraudulent")]
    return pd.concat(parts).sort_values("job_id")


def main():
    args = parse_args()
    os.chdir(ROOT)
    t0 = time.time()

    df = pd.read_csv("data/processed/processed.csv")
    if args.split_file:  # CV scenario only; the main experiments always use processed.csv:split
        fold = pd.read_csv(args.split_file).set_index("job_id")["split"]
        df = df.assign(split=df.job_id.map(fold)).dropna(subset=["split"])
    train, val, test = (df[df.split == s] for s in ["train", "val", "test"])
    if args.smoke:
        train = small_sample(train, 100, args.seed)
        val = small_sample(val, 40, args.seed)
        test = small_sample(test, 40, args.seed)
        args.epochs = 1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  train={len(train)}  val={len(val)}  test={len(test)}")
    if device == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    tok = AutoTokenizer.from_pretrained(args.model)

    def to_ds(frame):
        ds = Dataset.from_pandas(
            pd.DataFrame({"text": frame[args.text_col].values,
                          "labels": frame["fraudulent"].values.astype(int)}),
            preserve_index=False)
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=args.max_length),
                      batched=True, remove_columns=["text"])

    train_ds, val_ds, test_ds = to_ds(train), to_ds(val), to_ds(test)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2,
        id2label={0: "legit", 1: "fraud"}, label2id={"legit": 0, "fraud": 1},
        use_kernels=False)
    if args.lora:
        from peft import LoraConfig, TaskType, get_peft_model
        is_distil = model.config.model_type == "distilbert"
        cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS, r=args.lora_r, lora_alpha=args.lora_alpha,
            lora_dropout=0.1,
            target_modules=["q_lin", "v_lin"] if is_distil else ["query", "value"],
            modules_to_save=["pre_classifier", "classifier"] if is_distil else ["classifier"])
        model = get_peft_model(model, cfg)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"LoRA r={args.lora_r}: trainable params {trainable:,} of {total:,} "
              f"({100 * trainable / total:.2f}%)")

    n_pos = int((train.fraudulent == 1).sum())
    n_neg = int((train.fraudulent == 0).sum())
    w = {"sqrt": float(np.sqrt(n_neg / n_pos)), "full": n_neg / n_pos, "none": 1.0}[args.class_weight]
    class_weights = torch.tensor([1.0, w], dtype=torch.float)
    print(f"fraud-class weight = {w:.2f}")

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss = torch.nn.functional.cross_entropy(
                outputs.logits, labels, weight=class_weights.to(outputs.logits.device))
            return (loss, outputs) if return_outputs else loss

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        prob = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
        return evaluate(labels, prob)

    out_dir = Path("checkpoints") / (args.run_name + ("_smoke" if args.smoke else ""))
    training_args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=max(args.batch_size * 2, 8),
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=args.grad_checkpointing,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="pr_auc",
        greater_is_better=True,
        fp16=(device == "cuda"),
        seed=args.seed,
        logging_steps=50,
        report_to="none",
    )

    trainer = WeightedTrainer(
        model=model, args=training_args,
        train_dataset=train_ds, eval_dataset=val_ds,
        processing_class=tok, data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics)
    trainer.train()

    def predict_probs(ds):
        logits = trainer.predict(ds).predictions
        return torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()

    prob_val, prob_test = predict_probs(val_ds), predict_probs(test_ds)
    thr = best_threshold(val.fraudulent, prob_val)
    print(f"validation-selected threshold = {thr:.3f}")
    print("val :", {k: round(v, 3) for k, v in evaluate(val.fraudulent, prob_val, thr).items()})

    evalset = pd.concat([val, test])
    probs = np.concatenate([prob_val, prob_test])
    if args.smoke:
        path = save_preds(args.run_name, evalset, probs, prefix="preds", results_dir="results/smoke")
    else:
        path = save_preds(args.run_name, evalset, probs, results_dir=args.results_dir)
        if not args.no_save_model:
            final = trainer.model.merge_and_unload() if args.lora else trainer.model
            final.save_pretrained(f"models/{args.run_name}")  # LoRA merged: loads like a normal model
            tok.save_pretrained(f"models/{args.run_name}")
    print(f"saved {path}   ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
