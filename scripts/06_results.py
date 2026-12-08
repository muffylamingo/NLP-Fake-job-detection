"""Phase 4: the single evaluation script. Re-run it whenever a new model is added.

Usage (repo root):
  python scripts/06_results.py                     # tables + figures
  python scripts/06_results.py --compare A B       # paired bootstrap A - B on the test set
                                                   # (also writes the default comparisons)

Rules: the threshold of every model is chosen on VALIDATION (best_threshold) and applied
unchanged to TEST. The test set is never used to choose anything.

Outputs (results/):
  results_table.csv/.md      main table, sorted by test PR-AUC (+ majority baseline)
  imbalance_table.md         M1 variants at the default 0.5 threshold vs the tuned threshold
  metric_conventions.md      fraud-class F1 vs macro/weighted F1 vs accuracy (literature comparison)
  control_split.md           random split vs group-aware split (leakage control experiment)
  comparisons.csv/.md        paired bootstrap comparisons
  figures/pr_curves.png, figures/confusion_<best>.png
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, f1_score, precision_recall_curve

from src.metrics_utils import best_threshold, bootstrap_ci, evaluate, paired_bootstrap

RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
PROCESSED = ROOT / "data" / "processed" / "processed.csv"
N_BOOT = 1000
DEFAULT_COMPARISONS = [
    ("m1_tfidf_lr", "m1_tfidf_lr_noweight"),
    ("m1_tfidf_lr_oversample", "m1_tfidf_lr"),
    ("m1_tfidf_lr", "m2_meta"),
    ("m3_distilbert", "m1_tfidf_lr"),
    ("m4_distilbert_meta", "m3_distilbert"),
    ("m3_roberta", "m3_distilbert"),
    ("m3_distilbert_lora", "m3_distilbert"),   # PEFT (LoRA) vs full fine-tuning
]


def md(frame, floatfmt=".3f"):
    head = "| " + " | ".join(map(str, frame.columns)) + " |\n|" + "---|" * frame.shape[1]
    body = ["| " + " | ".join(format(v, floatfmt) if isinstance(v, float) else str(v)
                              for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([head] + body)


def ci_str(lo, hi):
    return f"[{lo:.3f}, {hi:.3f}]"


def load_preds(path):
    p = pd.read_csv(path).sort_values("job_id")
    return p[p.split == "val"], p[p.split == "test"]


def score(name, val, test):
    thr = best_threshold(val.y_true, val.prob)
    m = evaluate(test.y_true, test.prob, thr)
    f1_lo, f1_hi = bootstrap_ci(test.y_true, test.prob, thr, "f1", n=N_BOOT)
    pr_lo, pr_hi = bootstrap_ci(test.y_true, test.prob, thr, "pr_auc", n=N_BOOT)
    return {"model": name, "threshold": thr, "precision": m["precision"], "recall": m["recall"],
            "f1": m["f1"], "f1_95ci": ci_str(f1_lo, f1_hi), "pr_auc": m["pr_auc"],
            "pr_auc_95ci": ci_str(pr_lo, pr_hi), "roc_auc": m["roc_auc"],
            "accuracy": m["accuracy"]}


def all_runs():
    runs = {}
    for path in sorted(RESULTS.glob("preds_*.csv")):
        runs[path.stem.removeprefix("preds_")] = load_preds(path)
    return runs


def main_table(runs):
    rows = [score(name, val, test) for name, (val, test) in runs.items()]
    any_test = next(iter(runs.values()))[1]
    maj = evaluate(any_test.y_true, np.zeros(len(any_test)), 0.5)
    maj.update(model="majority (always legit)", threshold=float("nan"), f1_95ci="-",
               pr_auc_95ci="-", roc_auc=0.5)
    table = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
    table = pd.concat([table, pd.DataFrame([maj])[table.columns]], ignore_index=True)
    table.to_csv(RESULTS / "results_table.csv", index=False)
    n_pos = int(any_test.y_true.sum())
    (RESULTS / "results_table.md").write_text(
        "# Main results (EMSCAD test set, group-aware split)\n\n"
        f"Test set: {len(any_test)} postings, {n_pos} fraudulent "
        f"(random-classifier PR-AUC = {n_pos / len(any_test):.3f}). Precision/recall/F1 are for the "
        "fraud class at the threshold chosen on validation. 95% CIs: bootstrap, "
        f"{N_BOOT} resamples. Accuracy is shown only to contrast with the majority baseline.\n\n"
        + md(table) + "\n", encoding="utf-8")
    return table


def imbalance_table(runs):
    names = [n for n in ["m1_tfidf_lr_noweight", "m1_tfidf_lr", "m1_tfidf_lr_oversample"] if n in runs]
    rows = []
    for n in names:
        val, test = runs[n]
        thr = best_threshold(val.y_true, val.prob)
        for label, t in [("default 0.5", 0.5), ("tuned on val", thr)]:
            m = evaluate(test.y_true, test.prob, t)
            rows.append({"model": n, "threshold": label, "value": t, "precision": m["precision"],
                         "recall": m["recall"], "f1": m["f1"]})
    table = pd.DataFrame(rows)
    (RESULTS / "imbalance_table.md").write_text(
        "# Class-imbalance strategies (M1, test set)\n\n"
        "Same TF-IDF + logistic regression; only the imbalance handling differs. "
        "PR-AUC is threshold-free and is in results_table.md.\n\n" + md(table) + "\n",
        encoding="utf-8")
    return table


def metric_conventions(runs, table):
    """Many papers report accuracy or class-averaged F1; show what our numbers look like then."""
    best = table.iloc[0]["model"]
    rows = []
    for name in [best, "majority (always legit)"]:
        if name.startswith("majority"):
            test = next(iter(runs.values()))[1]
            pred = np.zeros(len(test), dtype=int)
        else:
            val, test = runs[name]
            pred = (test.prob >= best_threshold(val.y_true, val.prob)).astype(int)
        rows.append({"model": name,
                     "fraud_class_f1 (ours)": f1_score(test.y_true, pred, zero_division=0),
                     "macro_f1": f1_score(test.y_true, pred, average="macro", zero_division=0),
                     "weighted_f1": f1_score(test.y_true, pred, average="weighted", zero_division=0),
                     "accuracy": float((pred == test.y_true).mean())})
    out = pd.DataFrame(rows)
    (RESULTS / "metric_conventions.md").write_text(
        "# Same predictions, different metric conventions\n\n"
        "This project reports F1 of the fraud class. Averaged F1 (macro / weighted) and accuracy "
        "are dominated by the ~95% legitimate class, which is why numbers in the literature are "
        "not directly comparable unless the convention is stated.\n\n" + md(out) + "\n",
        encoding="utf-8")
    return out


def control_table():
    """Leakage control: the same model on the random split vs on the group-aware split."""
    ctrl_path = RESULTS / "control" / "preds_m1_tfidf_lr_randomsplit.csv"
    main_path = RESULTS / "preds_m1_tfidf_lr.csv"
    if not (ctrl_path.exists() and main_path.exists()):
        return None
    rows = []
    for label, path in [("random split (control)", ctrl_path),
                        ("group-aware split (main)", main_path)]:
        val, test = load_preds(path)
        r = score("m1_tfidf_lr", val, test)
        r["split"] = label
        rows.append(r)
    table = pd.DataFrame(rows)[["split", "threshold", "precision", "recall", "f1", "f1_95ci",
                                "pr_auc", "pr_auc_95ci"]]

    # inside the random-split test set: postings with vs without a near-copy in train
    df = pd.read_csv(PROCESSED, usecols=["job_id", "group_id", "split_random"])
    train_groups = set(df.loc[df.split_random == "train", "group_id"])
    df["has_copy_in_train"] = df.group_id.isin(train_groups)
    val, test = load_preds(ctrl_path)
    thr = best_threshold(val.y_true, val.prob)
    test = test.merge(df[["job_id", "has_copy_in_train"]], on="job_id")
    sub_rows = []
    for flag, g in test.groupby("has_copy_in_train"):
        m = evaluate(g.y_true, g.prob, thr)
        sub_rows.append({"random-split test subset": "near-copy in train" if flag else "no near-copy in train",
                         "postings": len(g), "fraudulent": int(g.y_true.sum()),
                         "recall": m["recall"], "precision": m["precision"], "f1": m["f1"]})
    sub = pd.DataFrame(sub_rows)

    diff = rows[0]["f1"] - rows[1]["f1"]
    (RESULTS / "control_split.md").write_text(
        "# Control experiment: how much does a random split inflate the score?\n\n"
        "Identical model (m1_tfidf_lr) and settings; only the split differs. The two test sets "
        "are different postings, so the comparison is unpaired: read it together with the CIs.\n\n"
        + md(table) + f"\n\nF1 difference (random - group-aware): {diff:+.3f}\n\n"
        "## Inside the random-split test set\n\n"
        "Near-copy = same near-duplicate group (TF-IDF cosine > 0.8) as at least one training "
        "posting. Same model, same threshold.\n\n" + md(sub) + "\n", encoding="utf-8")
    return table, sub, diff


def compare(runs, a, b):
    va, ta = runs[a]
    vb, tb = runs[b]
    assert (ta.job_id.values == tb.job_id.values).all(), "test rows are not aligned"
    thr_a, thr_b = best_threshold(va.y_true, va.prob), best_threshold(vb.y_true, vb.prob)
    out = {"A": a, "B": b}
    for metric in ["f1", "pr_auc"]:
        mean, (lo, hi) = paired_bootstrap(ta.y_true.values, ta.prob.values, thr_a,
                                          tb.prob.values, thr_b, metric=metric, n=N_BOOT)
        out[f"{metric}_diff"] = mean
        out[f"{metric}_diff_95ci"] = ci_str(lo, hi)
        out[f"{metric}_significant"] = "yes" if lo > 0 or hi < 0 else "no"
    return out


def write_comparisons(rows):
    path = RESULTS / "comparisons.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=list(rows[0]))
    new = pd.DataFrame(rows)
    keep = ~old.set_index(["A", "B"]).index.isin(new.set_index(["A", "B"]).index)
    table = pd.concat([old[keep], new], ignore_index=True)
    table.to_csv(path, index=False)
    (RESULTS / "comparisons.md").write_text(
        "# Paired bootstrap comparisons (test set)\n\n"
        f"Difference A - B computed on the SAME {N_BOOT} resamples of the test set, each model at "
        "its own validation threshold. Significant = the 95% CI excludes 0.\n\n" + md(table) + "\n",
        encoding="utf-8")
    return table


def pr_curve_figure(runs, table):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name in table.model:
        if name not in runs:
            continue
        test = runs[name][1]
        p, r, _ = precision_recall_curve(test.y_true, test.prob)
        ax.plot(r, p, label=f"{name} (AP={evaluate(test.y_true, test.prob)['pr_auc']:.3f})")
    base = next(iter(runs.values()))[1].y_true.mean()
    ax.axhline(base, ls="--", color="grey", label=f"random baseline ({base:.3f})")
    ax.set_xlabel("Recall (fraud class)")
    ax.set_ylabel("Precision (fraud class)")
    ax.set_title("Precision-recall curves, EMSCAD test set")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "pr_curves.png", dpi=200)
    plt.close(fig)


def confusion_figure(runs, best):
    val, test = runs[best]
    thr = best_threshold(val.y_true, val.prob)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(test.y_true, (test.prob >= thr).astype(int),
                                            display_labels=["legitimate", "fraudulent"],
                                            cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"{best} (test, threshold={thr:.3f})", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / f"confusion_{best}.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), action="append", default=[])
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)

    runs = all_runs()
    table = main_table(runs)
    print("MAIN TABLE (test)\n", table.round(3).to_string(index=False))
    print("\nIMBALANCE (test)\n", imbalance_table(runs).round(3).to_string(index=False))
    print("\nMETRIC CONVENTIONS\n", metric_conventions(runs, table).round(3).to_string(index=False))
    ctrl = control_table()
    if ctrl:
        print("\nCONTROL\n", ctrl[0].round(3).to_string(index=False),
              f"\nF1 diff (random - group): {ctrl[2]:+.3f}\n", ctrl[1].round(3).to_string(index=False))

    pairs = [p for p in DEFAULT_COMPARISONS if p[0] in runs and p[1] in runs]
    pairs += [tuple(p) for p in args.compare if tuple(p) not in pairs]
    if pairs:
        comps = write_comparisons([compare(runs, a, b) for a, b in pairs])
        print("\nPAIRED COMPARISONS (test)\n", comps.to_string(index=False))

    pr_curve_figure(runs, table)
    confusion_figure(runs, table.iloc[0]["model"])
    print(f"\nfigures: pr_curves.png, confusion_{table.iloc[0]['model']}.png")


if __name__ == "__main__":
    main()
