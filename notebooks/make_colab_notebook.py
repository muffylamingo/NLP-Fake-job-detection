"""Builds notebooks/colab_demo.ipynb (kept as a script so the notebook is easy to review and regenerate).

Run: python notebooks/make_colab_notebook.py
"""
import json
from pathlib import Path

REPO = "https://github.com/muffylamingo/NLP-Fake-job-detection.git"
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(True)})


md("""
# Detecting Fraudulent Job Postings: Colab demo

**Can detectors trained on past scams catch today's?** This notebook reruns the project on Google Colab:

1. Setup: clone the repository and install the packages.
2. Download EMSCAD and run the leakage-aware preprocessing (near-duplicate groups, group-aware split).
3. Train the classical models live (M1 TF-IDF + logistic regression, M2 metadata only) and check that the numbers reproduce.
4. Show the full results: main table, ROC / confusion matrices, 5-fold cross-validation, modern stress test, explanations.
5. Open the interactive Gradio demo.

The transformer models (DistilBERT, RoBERTa, LoRA) were fine-tuned on an RTX 4060 GPU with `scripts/05_train_transformer.py`. Their predictions are stored in `results/`, so the tables below include them without retraining. An optional GPU cell at the end shows LoRA fine-tuning running on Colab.

Runtime: about 5-10 minutes on a standard (CPU) Colab runtime.
""")

md("## 1. Setup")
code(f"""
!git clone -q {REPO} project
%cd project
!pip install -q imbalanced-learn kagglehub gradio shap peft
""")

md("""
## 2. Data and leakage-aware preprocessing

EMSCAD (Employment Scam Aegean Dataset): 17,880 postings, 866 fraudulent.
If the download fails, upload `fake_job_postings.csv` from
https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction into `data/raw/` and run the cell again.
""")
code("""
!python scripts/01_download.py
""")
code("""
# cleaning, placeholder normalisation, duplicate removal, near-duplicate groups, group-aware 70/15/15 split
!python scripts/03_preprocess.py
from IPython.display import Markdown, display
display(Markdown(open("results/split_report.md", encoding="utf-8").read()))
""")

md("""
## 3. Train the classical models live

`04_train_classical.py` trains M1 (three class-imbalance variants), M2 (metadata only) and the random-split control.
We keep a copy of the predictions stored in the repository and compare them with the fresh run: same code, same seed,
so the numbers should reproduce.
""")
code("""
import shutil, os
os.makedirs("/tmp/committed", exist_ok=True)
shutil.copy("results/preds_m1_tfidf_lr.csv", "/tmp/committed/preds_m1_tfidf_lr.csv")

!python scripts/04_train_classical.py

import pandas as pd
old = pd.read_csv("/tmp/committed/preds_m1_tfidf_lr.csv").set_index("job_id").prob
new = pd.read_csv("results/preds_m1_tfidf_lr.csv").set_index("job_id").prob
print(f"Reproducibility check, M1: max |Colab - repository| probability difference = {(new - old.reindex(new.index)).abs().max():.6f}")
""")

md("""
## 4. Results

### 4.1 Main table (EMSCAD test set, 107 frauds / 2,383 postings)
Thresholds are chosen on validation; 95% bootstrap confidence intervals; paired bootstrap comparisons.
""")
code("""
!python scripts/06_results.py > /dev/null
display(Markdown(open("results/results_table.md", encoding="utf-8").read()))
display(Markdown(open("results/comparisons.md", encoding="utf-8").read()))
""")

md("### 4.2 ROC curves, precision-recall curves and confusion matrices")
code("""
!python scripts/12_figures.py
from IPython.display import Image
for f in ["roc_curves.png", "pr_curves.png", "confusion_matrices.png"]:
    display(Image(f"results/figures/{f}", width=850))
""")

md("""
### 4.3 Leakage control: random split vs group-aware split
Scams with a near-copy in the training data are all caught on a random split; the others are not.
""")
code("""
display(Markdown(open("results/control_split.md", encoding="utf-8").read()))
""")

md("""
### 4.4 5-fold group-aware cross-validation
Folds keep near-duplicate groups together; the main test set is not used.
`scripts/11_cv.py --make-folds --classical` reruns the classical part (DistilBERT folds need a GPU).
""")
code("""
display(Markdown(open("results/cv_results.md", encoding="utf-8").read().split("## Per fold")[0]))
display(Image("results/figures/cv_folds.png", width=850))
""")

md("""
### 4.5 Modern stress test (H3)
304 synthetic present-day postings (50% scams), metadata independent of the label, EMSCAD-validation thresholds.
""")
code("""
display(Markdown(open("results/stress_results.md", encoding="utf-8").read()))
display(Image("results/figures/stress_by_type.png", width=700))
""")

md("### 4.6 What did the model learn? (explanations and error analysis)")
code("""
!python scripts/09_explain.py --no-shap
display(Image("results/figures/top_ngrams.png", width=850))
display(Markdown(open("results/error_analysis.md", encoding="utf-8").read()))
""")

md("""
## 5. Interactive demo (Gradio)

Paste a job posting or click one of the examples. On Colab only M1 is available (it was trained above);
the phrases behind each decision are highlighted. Stop the cell to close the demo.
""")
code("""
import sys
sys.path.insert(0, "app"); sys.path.insert(0, ".")
import app
app.build().launch(share=True, debug=True)
""")

md("""
## 6. Optional (GPU runtime, about 5 minutes): LoRA fine-tuning on Colab

Runtime -> Change runtime type -> T4 GPU, then run the setup and preprocessing cells again and this cell.
It trains DistilBERT with LoRA adapters (1.09% of the parameters trainable) for one epoch and writes its predictions to
`results/colab/`, without touching the stored results.
""")
code("""
!python scripts/05_train_transformer.py --model distilbert-base-uncased --text-col text \\
    --run-name colab_lora_1epoch --lora --lr 5e-4 --epochs 1 --results-dir results/colab --no-save-model
""")

nb = {"cells": cells,
      "metadata": {"colab": {"provenance": []},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = Path(__file__).with_name("colab_demo.ipynb")
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", out, "with", len(cells), "cells")
