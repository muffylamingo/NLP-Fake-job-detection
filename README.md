# Fake Job Posting Detection

NLP course project. Detects fraudulent job postings on the EMSCAD dataset with classical and
transformer models, analyses text vs. metadata shortcuts, and tests generalisation on a modern
synthetic stress-test set. See `docs/proposal.pdf`.

## Run on Google Colab
Open [`notebooks/colab_demo.ipynb`](https://colab.research.google.com/github/muffylamingo/NLP-Fake-job-detection/blob/main/notebooks/colab_demo.ipynb): it downloads the data, reruns preprocessing and the classical models (results reproduce exactly), shows all results and opens the Gradio demo.

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |    macOS/Linux: source .venv/bin/activate
# install PyTorch FIRST (otherwise a dependency pulls the CPU-only build from PyPI),
# e.g. for an NVIDIA GPU:
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pytest -q
```

## Pipeline
| Step | Command |
|---|---|
| Download data | `python scripts/01_download.py` |
| EDA | `python scripts/02_eda.py` |
| Preprocess + split | `python scripts/03_preprocess.py` |
| Classical models (M1, M2) | `python scripts/04_train_classical.py` |
| Transformers (M3, M4) | `python scripts/05_train_transformer.py --model distilbert-base-uncased --text-col text --run-name m3_distilbert` (also `text_meta` → `m4_distilbert_meta`, `roberta-base` → `m3_roberta`) |
| Results table | `python scripts/06_results.py` |
| Stress-set metadata slots | `python scripts/07a_stress_slots.py` (already done; `--force` overwrites) |
| Build stress-test set | `python scripts/07b_build_stress_set.py` |
| Evaluate stress test | `python scripts/08_eval_stress.py` |
| Explainability + error analysis | `python scripts/09_explain.py` |
| Length analysis | `python scripts/10_length_analysis.py` |
| Demo | `python app/app.py` |

Report: `docs/latex/main.pdf` (LaTeX source `docs/latex/main.tex`). Slides: `docs/slides.pptx`.
Stress-test protocol: `data/stress_test/README.md`.

## Main findings
- Group-aware split (near-duplicate scam campaigns kept together): all text models reach
  fraud-class F1 0.74–0.78; transformers are not significantly better than TF-IDF.
- A random split inflates F1 by 0.047; scams with a near-copy in training are all caught.
- On a controlled modern stress-test set, recall falls from 0.63–0.72 to 0.09–0.24 and
  ROC-AUC from ~0.97 to 0.57–0.68: models learned 2014 job types, not scam mechanisms.

## Demo
- **Colab:** the notebook trains M1 live, so the demo offers M1 with highlighted phrases.
- **Local (`python app/app.py`):** with the trained transformers in `models/` (not in git, created by
  `05_train_transformer.py`), the same demo also offers M3 DistilBERT, M3 DistilBERT + LoRA and
  M4 DistilBERT + metadata.

## AI assistance
Claude (Anthropic) was used as a coding and debugging assistant and to draft parts of the report
text, which the author then revised and rewrote. The research questions, design decisions, review
of the stress-test postings and interpretation of results are the author's own.
