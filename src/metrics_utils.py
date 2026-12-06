"""Shared evaluation helpers. Every model is evaluated through these functions."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)


def evaluate(y_true, prob, threshold=0.5):
    """Fraud-class metrics at a given threshold (+ threshold-free PR-AUC / ROC-AUC)."""
    y_true = np.asarray(y_true)
    prob = np.asarray(prob)
    pred = (prob >= threshold).astype(int)
    return {
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, prob),
        "roc_auc": roc_auc_score(y_true, prob),
        "accuracy": accuracy_score(y_true, pred),  # only to show why it is misleading
    }


def best_threshold(y_val, prob_val):
    """Threshold that maximises F1 on the VALIDATION set. Never call this on test data."""
    p, r, t = precision_recall_curve(y_val, prob_val)
    f1 = 2 * p * r / (p + r + 1e-12)
    return float(t[np.argmax(f1[:-1])])


def bootstrap_ci(y_true, prob, threshold=0.5, metric="f1", n=1000, seed=42):
    """95% bootstrap confidence interval of a metric on a fixed set of predictions."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    prob = np.asarray(prob)
    scores = []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        if y_true[i].sum() == 0:
            continue
        scores.append(evaluate(y_true[i], prob[i], threshold)[metric])
    return np.percentile(scores, [2.5, 97.5])


def paired_bootstrap(y, prob_a, thr_a, prob_b, thr_b, metric="f1", n=1000, seed=42):
    """Difference A - B on the SAME resampled rows. Rows must be aligned (sort by job_id).
    If the 95% interval excludes 0, the difference is significant."""
    rng = np.random.default_rng(seed)
    y, prob_a, prob_b = map(np.asarray, (y, prob_a, prob_b))
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        diffs.append(evaluate(y[i], prob_a[i], thr_a)[metric]
                     - evaluate(y[i], prob_b[i], thr_b)[metric])
    diffs = np.array(diffs)
    return diffs.mean(), np.percentile(diffs, [2.5, 97.5])


def save_preds(name, frame, prob, prefix="preds", results_dir="results"):
    """Write results/<prefix>_<name>.csv with columns job_id, split, y_true, prob.
    EMSCAD runs: prefix='preds' (val + test rows). Stress test: prefix='stress'."""
    path = Path(results_dir) / f"{prefix}_{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "job_id": frame["job_id"].values,
        "split": frame["split"].values,
        "y_true": frame["fraudulent"].values,
        "prob": np.asarray(prob, dtype=float),
    }).to_csv(path, index=False)
    return path
