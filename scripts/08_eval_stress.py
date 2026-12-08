"""Faz 7: evaluate the trained models on the modern synthetic stress-test set (H3).

Nothing is re-trained or re-tuned here. Every model keeps the decision threshold that was
chosen on the EMSCAD validation set (results/results_table.csv).

Why recall and false-alarm rate first (CLAUDE.md rule 13): the stress set is ~50% fraud while
EMSCAD test is ~4.5% fraud. Precision, F1 and PR-AUC depend on that prevalence and cannot be
compared across the two sets. Recall (share of scams caught) and false-alarm rate (share of
legit postings flagged) do not depend on prevalence; ROC-AUC neither.
M2 (metadata only) is expected to fall to chance: the stress set's metadata is independent of
the label by design (rule 14), so its drop is not a finding.

Outputs (results/):
  stress_<run>.csv                  job_id, split="stress", y_true, prob
  stress_results.csv / .md          per model: EMSCAD test vs stress (recall, false-alarm rate,
                                    ROC-AUC, F1 with the prevalence caveat), 95% bootstrap CIs
  stress_comparisons.csv / .md      paired bootstrap on the stress set (recall, ROC-AUC)
  stress_by_type.csv / .md          detection rate per scam type, false-alarm rate per legit category
  figures/stress_by_type.png        the same for M1, M3, M4

Run: python scripts/08_eval_stress.py
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")   # same reasons as 05_train_transformer.py
os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.metrics_utils import bootstrap_ci, evaluate, paired_bootstrap, save_preds
from src.preprocess import build_meta

RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
STRESS = ROOT / "data/stress_test/stress_test.csv"
N_BOOT = 1000
SEED = 42

# (run name, kind, text column)
MODELS = [
    ("m1_tfidf_lr", "sklearn", "text"),
    ("m2_meta", "meta", None),
    ("m3_distilbert", "hf", "text"),
    ("m4_distilbert_meta", "hf", "text_meta"),
    ("m3_roberta", "hf", "text"),
    ("m3_distilbert_lora", "hf", "text"),
]
COMPARISONS = [  # A - B on the stress set
    ("m3_distilbert", "m1_tfidf_lr"),        # H1 on modern scams
    ("m4_distilbert_meta", "m3_distilbert"),  # does metadata still help when it carries no signal?
    ("m3_roberta", "m3_distilbert"),
    ("m4_distilbert_meta", "m1_tfidf_lr"),
    ("m3_distilbert_lora", "m3_distilbert"),
]
FIGURE_MODELS = [("m1_tfidf_lr", "M1 TF-IDF + LR", "#257de0"),
                 ("m3_distilbert", "M3 DistilBERT", "#f47230"),
                 ("m4_distilbert_meta", "M4 DistilBERT + meta", "#00b894")]


def md(frame, floatfmt=".3f"):
    head = "| " + " | ".join(map(str, frame.columns)) + " |\n|" + "---|" * frame.shape[1]
    body = ["| " + " | ".join(format(v, floatfmt) if isinstance(v, float) else str(v)
                              for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([head] + body)


def ci_str(ci):
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def false_alarm_rate(y, prob, thr):
    y, prob = np.asarray(y), np.asarray(prob)
    neg = y == 0
    return float((prob[neg] >= thr).mean())


def false_alarm_ci(y, prob, thr, n=N_BOOT, seed=SEED):
    """Bootstrap CI of the false-alarm rate (share of legit postings flagged as fraud)."""
    rng = np.random.default_rng(seed)
    flagged = (np.asarray(prob)[np.asarray(y) == 0] >= thr).astype(float)
    stats = [flagged[rng.integers(0, len(flagged), len(flagged))].mean() for _ in range(n)]
    return np.percentile(stats, [2.5, 97.5])


@torch.no_grad()
def hf_probs(run, texts, batch_size=32):
    path = ROOT / "models" / run
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, use_kernels=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(list(texts[i:i + batch_size]), truncation=True, max_length=512,
                  padding=True, return_tensors="pt").to(device)
        with torch.autocast(device_type=device, enabled=device == "cuda"):
            logits = model(**enc).logits
        out.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def predict(run, kind, col, st):
    if kind == "sklearn":
        return joblib.load(ROOT / "models" / f"{run}.joblib").predict_proba(st[col])[:, 1]
    if kind == "meta":
        model, cols = joblib.load(ROOT / "models" / f"{run}.joblib")
        X = build_meta(st).reindex(columns=cols, fill_value=0)
        return model.predict_proba(X)[:, 1]
    return hf_probs(run, st[col].tolist())


def main():
    st = pd.read_csv(STRESS).sort_values("job_id").reset_index(drop=True)
    st["type"] = np.where(st.fraudulent == 1, st.scam_type,
                          st.batch.str.replace(r"^legit_|_\d\d$", "", regex=True))
    y = st.fraudulent.values
    table = pd.read_csv(RESULTS / "results_table.csv").set_index("model")
    print(f"stress set: {len(st)} postings, {y.sum()} fraud ({y.mean():.1%})")

    probs, thr, rows = {}, {}, []
    for run, kind, col in MODELS:
        probs[run] = predict(run, kind, col, st)
        save_preds(run, st, probs[run], prefix="stress")
        thr[run] = float(table.loc[run, "threshold"])

        test = pd.read_csv(RESULTS / f"preds_{run}.csv").query("split == 'test'")
        t = evaluate(test.y_true, test.prob, thr[run])
        s = evaluate(y, probs[run], thr[run])
        rows.append({
            "model": run, "threshold": thr[run],
            "test_recall": t["recall"], "stress_recall": s["recall"],
            "stress_recall_95ci": ci_str(bootstrap_ci(y, probs[run], thr[run], "recall", N_BOOT, SEED)),
            "recall_drop": t["recall"] - s["recall"],
            "test_false_alarm": false_alarm_rate(test.y_true, test.prob, thr[run]),
            "stress_false_alarm": false_alarm_rate(y, probs[run], thr[run]),
            "stress_false_alarm_95ci": ci_str(false_alarm_ci(y, probs[run], thr[run])),
            "test_roc_auc": t["roc_auc"], "stress_roc_auc": s["roc_auc"],
            "stress_roc_auc_95ci": ci_str(bootstrap_ci(y, probs[run], thr[run], "roc_auc", N_BOOT, SEED)),
            "test_f1*": t["f1"], "stress_f1*": s["f1"],
            "stress_f1_95ci*": ci_str(bootstrap_ci(y, probs[run], thr[run], "f1", N_BOOT, SEED)),
            "f1_drop*": t["f1"] - s["f1"],
        })
        print(f"{run:20s} recall test {t['recall']:.3f} -> stress {s['recall']:.3f} | "
              f"false alarms {rows[-1]['test_false_alarm']:.3f} -> {rows[-1]['stress_false_alarm']:.3f} | "
              f"ROC-AUC {t['roc_auc']:.3f} -> {s['roc_auc']:.3f}")

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "stress_results.csv", index=False)
    note = ("Thresholds were chosen on EMSCAD validation and applied unchanged. "
            "Stress set: {} postings, {:.0%} fraud; EMSCAD test: ~4.5% fraud.\n"
            "Columns marked * (F1) depend on class prevalence and are NOT comparable between "
            "the two sets; judge H3 by recall, false-alarm rate and ROC-AUC (CLAUDE.md rule 13). "
            "m2_meta is expected to fail by design: stress-set metadata is independent of the "
            "label (rule 14).\n\n").format(len(st), y.mean())
    (RESULTS / "stress_results.md").write_text(note + md(res) + "\n", encoding="utf-8")

    comp = []
    for a, b in COMPARISONS:
        for metric in ["recall", "roc_auc"]:
            diff, ci = paired_bootstrap(y, probs[a], thr[a], probs[b], thr[b], metric, N_BOOT, SEED)
            comp.append({"A": a, "B": b, "metric": metric, "diff": diff, "diff_95ci": ci_str(ci),
                         "significant": "yes" if ci[0] > 0 or ci[1] < 0 else "no"})
    comp = pd.DataFrame(comp)
    comp.to_csv(RESULTS / "stress_comparisons.csv", index=False)
    (RESULTS / "stress_comparisons.md").write_text(
        "Paired bootstrap on the stress set (A - B, same resampled postings).\n\n" + md(comp) + "\n",
        encoding="utf-8")

    by = []
    for t_name, g in st.groupby("type", sort=False):
        idx = g.index.values
        is_fraud = g.fraudulent.iloc[0] == 1
        row = {"group": "scam type" if is_fraud else "legit category", "type": t_name, "n": len(g),
               "measure": "detected" if is_fraud else "false alarm"}
        for run, _, _ in MODELS:
            row[run] = float((probs[run][idx] >= thr[run]).mean())
        by.append(row)
    by = pd.DataFrame(by)
    by.to_csv(RESULTS / "stress_by_type.csv", index=False)
    (RESULTS / "stress_by_type.md").write_text(
        "Share of postings flagged as fraud, per type. Scam types: higher is better (detection rate). "
        "Legit categories: lower is better (false-alarm rate).\n\n" + md(by) + "\n", encoding="utf-8")
    plot_by_type(by)
    print("\nwrote stress_results, stress_comparisons, stress_by_type (.csv/.md), figures/stress_by_type.png")


def plot_by_type(by):
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(9, 10.5), sharex=True,
                             gridspec_kw={"height_ratios": [7, 8]})
    titles = {"scam type": "Scams caught: detection rate (higher = better)",
              "legit category": "Legit postings flagged: false-alarm rate (lower = better)"}
    h = 0.26
    for ax, (grp, g) in zip(axes, by.groupby("group", sort=False)):
        g = g.iloc[::-1]
        ypos = np.arange(len(g))
        for k, (run, label, color) in enumerate(FIGURE_MODELS):
            vals = g[run].values
            bars = ax.barh(ypos + (1 - k) * h, vals, height=h - 0.04, color=color, label=label)
            for b, v in zip(bars, vals):
                ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.0%}",
                        va="center", fontsize=7.5, color="#444444")
        ax.set_yticks(ypos)
        ax.set_yticklabels(g["type"].str.replace("_", " "))
        ax.set_xlim(0, 1.12)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.set_title(titles[grp], fontsize=11, loc="left")
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=3, frameon=False)
    fig.suptitle("Modern stress-test set: models trained on EMSCAD (2012-2014),\n"
                 "thresholds chosen on EMSCAD validation", fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIG / "stress_by_type.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
