"""Phase 3: classical models on the fixed split.

Usage (repo root):  python scripts/04_train_classical.py

M1 (same TF-IDF for all three, text only):
  m1_tfidf_lr_noweight    no imbalance handling (reference point)
  m1_tfidf_lr             class_weight="balanced"
  m1_tfidf_lr_oversample  RandomOverSampler on the training set (inside the pipeline)
M2:
  m2_meta                 metadata only, HistGradientBoosting(class_weight="balanced")
Control experiment (NOT part of the main table):
  m1_tfidf_lr_randomsplit identical to m1_tfidf_lr but trained/evaluated on `split_random`

Everything is fitted on the training split only. Only VALIDATION results are printed here;
the test set is evaluated once, in scripts/06_results.py.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.metrics_utils import best_threshold, evaluate, save_preds
from src.preprocess import build_meta

SEED = 42
PROCESSED = ROOT / "data" / "processed" / "processed.csv"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"


def tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True)


def logreg(class_weight=None):
    return LogisticRegression(max_iter=2000, class_weight=class_weight, random_state=SEED)


def m1_variants():
    return {
        "m1_tfidf_lr_noweight": Pipeline([("tfidf", tfidf()), ("clf", logreg())]),
        "m1_tfidf_lr": Pipeline([("tfidf", tfidf()), ("clf", logreg("balanced"))]),
        "m1_tfidf_lr_oversample": ImbPipeline([("tfidf", tfidf()),
                                               ("ros", RandomOverSampler(random_state=SEED)),
                                               ("clf", logreg())]),
    }


def val_row(name, y_val, prob_val):
    thr = best_threshold(y_val, prob_val)
    at_thr = evaluate(y_val, prob_val, thr)
    at_half = evaluate(y_val, prob_val, 0.5)
    return {"model": name, "val_threshold": thr,
            "val_precision": at_thr["precision"], "val_recall": at_thr["recall"],
            "val_f1": at_thr["f1"], "val_pr_auc": at_thr["pr_auc"],
            "val_recall@0.5": at_half["recall"], "val_f1@0.5": at_half["f1"]}


def md(frame, floatfmt=".3f"):
    head = "| " + " | ".join(map(str, frame.columns)) + " |\n|" + "---|" * frame.shape[1]
    body = ["| " + " | ".join(format(v, floatfmt) if isinstance(v, float) else str(v)
                              for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([head] + body)


def fit_and_save_preds(name, model, train_X, train_y, eval_frame, eval_X, results_dir=RESULTS):
    t0 = time.time()
    model.fit(train_X, train_y)
    prob = model.predict_proba(eval_X)[:, 1]
    save_preds(name, eval_frame, prob, results_dir=str(results_dir))
    val = (eval_frame["split"] == "val").values
    print(f"  {name:<26} fitted in {time.time() - t0:5.1f}s")
    return model, val_row(name, eval_frame.loc[val, "fraudulent"].values, prob[val])


def main():
    df = pd.read_csv(PROCESSED)
    MODELS.mkdir(exist_ok=True)
    train = df[df.split == "train"]
    evalset = df[df.split.isin(["val", "test"])]
    rows = []

    print("M1 (text only, main split)")
    for name, model in m1_variants().items():
        model, row = fit_and_save_preds(name, model, train["text"], train["fraudulent"],
                                        evalset, evalset["text"])
        rows.append(row)
        if name == "m1_tfidf_lr":
            joblib.dump(model, MODELS / "m1_tfidf_lr.joblib")

    print("M2 (metadata only, main split)")
    meta = build_meta(df)
    meta_cols = list(meta.columns)
    m2 = HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED)
    m2, row = fit_and_save_preds("m2_meta", m2, meta.loc[train.index], train["fraudulent"],
                                 evalset, meta.loc[evalset.index])
    rows.append(row)
    joblib.dump((m2, meta_cols), MODELS / "m2_meta.joblib")

    # which metadata features does M2 rely on? (permutation importance on VALIDATION)
    val_idx = df.index[df.split == "val"]
    imp = permutation_importance(m2, meta.loc[val_idx], df.loc[val_idx, "fraudulent"],
                                 scoring="average_precision", n_repeats=10, random_state=SEED)
    importance = (pd.DataFrame({"feature": meta_cols, "pr_auc_drop_mean": imp.importances_mean,
                                "pr_auc_drop_std": imp.importances_std})
                  .sort_values("pr_auc_drop_mean", ascending=False).head(12))

    print("CONTROL: m1_tfidf_lr on the random split")
    ctrl = df.assign(split=df["split_random"])
    ctrl_train = ctrl[ctrl.split == "train"]
    ctrl_eval = ctrl[ctrl.split.isin(["val", "test"])]
    _, row = fit_and_save_preds("m1_tfidf_lr_randomsplit", m1_variants()["m1_tfidf_lr"],
                                ctrl_train["text"], ctrl_train["fraudulent"],
                                ctrl_eval, ctrl_eval["text"], results_dir=RESULTS / "control")
    row["model"] += " (control, random split)"
    rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "classical_val.csv", index=False)
    (RESULTS / "classical_val.md").write_text(
        "# Classical models: VALIDATION results\n\n"
        "Threshold = F1-maximising threshold on validation (`best_threshold`). "
        "`@0.5` columns use the default 0.5 threshold. Test results: see results_table.md.\n\n"
        + md(table) + "\n\n## M2 permutation importance (validation, PR-AUC drop)\n\n"
        + md(importance, ".4f") + "\n", encoding="utf-8")

    pd.set_option("display.width", 200)
    print("\nVALIDATION results\n", table.round(3).to_string(index=False))
    print("\nM2 permutation importance (val PR-AUC drop)\n", importance.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
