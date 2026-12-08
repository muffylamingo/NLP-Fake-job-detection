"""5-fold cross-validation scenario (required by the course assignment).

Design (the main experiments are unchanged; this is an additional validation scenario):
  * Data: the main TRAIN + VAL postings (13,491). The main TEST set is never touched here.
  * Outer folds: StratifiedGroupKFold(5, shuffle, seed 42) on near-duplicate group_id, so a
    scam campaign never appears in both the training folds and the held-out fold.
  * Inner validation: inside the 4 training folds, one group-aware sixth (~17%) is held out to
    pick the checkpoint (transformers) and the decision threshold, exactly like the main run.
  * Metrics on each held-out fold at that threshold; mean +- std over the 5 folds.

Usage:
  python scripts/11_cv.py --make-folds      # writes data/processed/cv/fold_<k>.csv
  python scripts/11_cv.py --classical       # M1 (class weight, oversampling) and M2 per fold
  # transformers: python scripts/05_train_transformer.py ... --split-file data/processed/cv/fold_<k>.csv
  #               --run-name m3_distilbert_fold<k> --results-dir results/cv --no-save-model
  python scripts/11_cv.py --summarize       # results/cv_results.csv/.md, figures/cv_folds.png
"""
import argparse
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold

from src.metrics_utils import best_threshold, evaluate, save_preds
from src.preprocess import build_meta

SEED = 42
K = 5
FOLD_DIR = ROOT / "data/processed/cv"
CV_RESULTS = ROOT / "results/cv"
RESULTS = ROOT / "results"
LABELS = {"m1_tfidf_lr": "M1 TF-IDF+LR (class weight)",
          "m1_tfidf_lr_oversample": "M1 TF-IDF+LR (oversampling)",
          "m2_meta": "M2 metadata only",
          "m3_distilbert": "M3 DistilBERT (full fine-tuning)"}


def classical_builders():
    """Reuse the exact M1 pipelines of 04_train_classical.py (no duplicated settings)."""
    spec = importlib.util.spec_from_file_location("train_classical", ROOT / "scripts/04_train_classical.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.m1_variants


def make_folds():
    df = pd.read_csv(ROOT / "data/processed/processed.csv")
    pool = df[df.split.isin(["train", "val"])].reset_index(drop=True)
    outer = StratifiedGroupKFold(n_splits=K, shuffle=True, random_state=SEED)
    FOLD_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, (tr, te) in enumerate(outer.split(pool, pool.fraudulent, pool.group_id), start=1):
        rest = pool.iloc[tr]
        inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED)
        tr2, va = next(inner.split(rest, rest.fraudulent, rest.group_id))
        split = pd.Series("train", index=pool.index)
        split.iloc[te] = "test"
        split.iloc[rest.index[va]] = "val"
        out = pd.DataFrame({"job_id": pool.job_id, "split": split})
        out.to_csv(FOLD_DIR / f"fold_{k}.csv", index=False)
        for part in ["train", "val", "test"]:
            m = split == part
            rows.append({"fold": k, "part": part, "postings": int(m.sum()),
                         "fraud": int(pool.fraudulent[m].sum())})
        assert not set(pool.group_id[split == "test"]) & set(pool.group_id[split != "test"])
    tab = pd.DataFrame(rows).pivot_table(index="fold", columns="part", values=["postings", "fraud"])
    print(tab.to_string())


def classical():
    df = pd.read_csv(ROOT / "data/processed/processed.csv")
    meta = build_meta(df)
    builders = classical_builders()
    for k in range(1, K + 1):
        fold = pd.read_csv(FOLD_DIR / f"fold_{k}.csv").set_index("job_id")["split"]
        d = df.assign(split=df.job_id.map(fold)).dropna(subset=["split"])
        tr, ev = d[d.split == "train"], d[d.split.isin(["val", "test"])]
        for name in ["m1_tfidf_lr", "m1_tfidf_lr_oversample"]:
            model = builders()[name].fit(tr.text, tr.fraudulent)
            save_preds(f"{name}_fold{k}", ev, model.predict_proba(ev.text)[:, 1],
                       results_dir=str(CV_RESULTS))
        m2 = HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED)
        m2.fit(meta.loc[tr.index], tr.fraudulent)
        save_preds(f"m2_meta_fold{k}", ev, m2.predict_proba(meta.loc[ev.index])[:, 1],
                   results_dir=str(CV_RESULTS))
        print(f"fold {k}: classical models done")


def md(frame, floatfmt=".3f"):
    head = "| " + " | ".join(map(str, frame.columns)) + " |\n|" + "---|" * frame.shape[1]
    body = ["| " + " | ".join(format(v, floatfmt) if isinstance(v, float) else str(v)
                              for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([head] + body)


def summarize():
    rows = []
    for path in sorted(CV_RESULTS.glob("preds_*_fold*.csv")):
        m = re.match(r"preds_(.+)_fold(\d)$", path.stem)
        run, k = m.group(1), int(m.group(2))
        p = pd.read_csv(path)
        v, t = p[p.split == "val"], p[p.split == "test"]
        thr = best_threshold(v.y_true, v.prob)
        e = evaluate(t.y_true, t.prob, thr)
        rows.append({"model": run, "fold": k, "threshold": thr, "test_postings": len(t),
                     "test_frauds": int(t.y_true.sum()), **{x: e[x] for x in
                     ["precision", "recall", "f1", "pr_auc", "roc_auc"]}})
    per = pd.DataFrame(rows).sort_values(["model", "fold"])
    per.to_csv(RESULTS / "cv_folds.csv", index=False)
    metrics = ["precision", "recall", "f1", "pr_auc", "roc_auc"]
    agg = per.groupby("model").agg(folds=("fold", "count"),
                                   **{f"{x}_mean": (x, "mean") for x in metrics},
                                   **{f"{x}_std": (x, "std") for x in metrics}).reset_index()
    agg = agg.sort_values("pr_auc_mean", ascending=False)
    agg.to_csv(RESULTS / "cv_results.csv", index=False)
    show = pd.DataFrame({"model": agg.model, "folds": agg.folds.astype(int).astype(str),
                         **{x: [f"{m:.3f} ± {s:.3f}" for m, s in zip(agg[f"{x}_mean"], agg[f"{x}_std"])]
                            for x in metrics}})
    text = ("# 5-fold cross-validation (group-aware, main TRAIN+VAL pool; main TEST untouched)\n\n"
            "Each fold: threshold chosen on an inner group-aware validation part of the training "
            "folds, metrics on the held-out fold. Mean ± standard deviation over folds.\n\n"
            + md(show) + "\n\n## Per fold\n\n" + md(per) + "\n")
    wide = per.pivot(index="fold", columns="model", values=["f1", "pr_auc"])
    a, b = "m3_distilbert", "m1_tfidf_lr_oversample"
    if (("f1", a) in wide.columns) and (("f1", b) in wide.columns):
        diff = pd.DataFrame({"fold": wide.index,
                             "f1_diff": (wide["f1"][a] - wide["f1"][b]).values,
                             "pr_auc_diff": (wide["pr_auc"][a] - wide["pr_auc"][b]).values})
        text += (f"\n## Fold-wise difference {a} - {b}\n\n" + md(diff) +
                 f"\n\n{a} is better in {int((diff.f1_diff > 0).sum())} of {len(diff)} folds (F1) "
                 f"and {int((diff.pr_auc_diff > 0).sum())} of {len(diff)} folds (PR-AUC).\n")
    (RESULTS / "cv_results.md").write_text(text, encoding="utf-8")
    print(text)
    plot(per)


def plot(per):
    order = [m for m in LABELS if m in set(per.model)] + sorted(set(per.model) - set(LABELS))
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, metric, title in [(axes[0], "f1", "Fraud-class F1"), (axes[1], "pr_auc", "PR-AUC")]:
        for i, run in enumerate(order):
            v = per[per.model == run][metric].values
            ax.scatter(v, np.full(len(v), i), s=36, color=colors[i % len(colors)], zorder=3)
            ax.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color="#333333", linewidth=2)
            ax.text(v.mean(), i + 0.38, f"{v.mean():.3f}", ha="center", fontsize=8, color="#444444")
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([LABELS.get(r, r) for r in order])
        ax.set_xlim(0, 1)
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    fig.suptitle("5-fold group-aware cross-validation: dots = folds, bar = mean",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(RESULTS / "figures/cv_folds.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-folds", action="store_true")
    ap.add_argument("--classical", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.make_folds:
        make_folds()
    if a.classical:
        classical()
    if a.summarize:
        summarize()
