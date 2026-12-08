"""Report figures required by the course template: ROC curves and confusion matrices.

Uses only saved test-set predictions (results/preds_<run>.csv) and validation thresholds
(results/results_table.csv). Nothing is re-trained.

Outputs: results/figures/roc_curves.png, results/figures/confusion_matrices.png
Run: python scripts/12_figures.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
RUNS = [("m1_tfidf_lr_oversample", "M1 TF-IDF+LR (oversampling)", "#257de0"),
        ("m3_distilbert", "M3 DistilBERT", "#f47230"),
        ("m3_distilbert_lora", "M3 DistilBERT + LoRA", "#ee7fac"),
        ("m4_distilbert_meta", "M4 DistilBERT + metadata", "#00b894"),
        ("m3_roberta", "M3 RoBERTa", "#f2a600"),
        ("m2_meta", "M2 metadata only", "#8a8a8a")]


def available():
    return [r for r in RUNS if (RESULTS / f"preds_{r[0]}.csv").exists()]


def test_preds(run):
    return pd.read_csv(RESULTS / f"preds_{run}.csv").query("split == 'test'")


def roc():
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    for run, label, color in available():
        p = test_preds(run)
        fpr, tpr, _ = roc_curve(p.y_true, p.prob)
        ax.plot(fpr, tpr, color=color, linewidth=2,
                label=f"{label} (AUC {roc_auc_score(p.y_true, p.prob):.3f})")
    ax.plot([0, 1], [0, 1], color="#bbbbbb", linestyle="--", linewidth=1, label="chance (0.500)")
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate (recall)")
    ax.set_title("ROC curves, EMSCAD test set (107 frauds / 2,383)", loc="left", fontsize=11)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.grid(color="#eeeeee", linewidth=0.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "roc_curves.png", dpi=160)
    plt.close(fig)


def confusions():
    thr = pd.read_csv(RESULTS / "results_table.csv").set_index("model")["threshold"]
    runs = [r for r in available() if r[0] in thr.index]
    cols = 3
    rows = int(np.ceil(len(runs) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.3 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (run, label, _) in zip(axes, runs):
        p = test_preds(run)
        cm = confusion_matrix(p.y_true, (p.prob >= thr[run]).astype(int), labels=[0, 1])
        ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                share = cm[i, j] / cm[i].sum()
                ax.text(j, i, f"{cm[i, j]}\n({share:.1%})", ha="center", va="center",
                        fontsize=9, color="white" if share > 0.5 else "#222222")
        ax.set_xticks([0, 1], ["legit", "fraud"])
        ax.set_yticks([0, 1], ["legit", "fraud"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{label}\nthreshold {thr[run]:.3f}", fontsize=9)
    for ax in axes[len(runs):]:
        ax.axis("off")
    fig.suptitle("Confusion matrices, EMSCAD test set (row-normalised colour)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / "confusion_matrices.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    roc()
    confusions()
    print("wrote figures/roc_curves.png, figures/confusion_matrices.png:",
          [r[0] for r in available()])
