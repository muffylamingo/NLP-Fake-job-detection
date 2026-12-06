# Fake Job Posting Detection

NLP course project. Detects fraudulent job postings on the EMSCAD dataset with classical and
transformer models, analyses text vs. metadata shortcuts, and tests generalisation on a modern
synthetic stress-test set. See `docs/proposal.pdf`.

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
| Transformers (M3, M4) | `python scripts/05_train_transformer.py --help` |
| Results table | `python scripts/06_results.py` |
| Build stress-test set | `python scripts/07_build_stress_set.py` |
| Evaluate stress test | `python scripts/08_eval_stress.py` |
| Explainability | `python scripts/09_explain.py` |
| Demo | `python app/app.py` |
