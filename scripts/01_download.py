"""Phase 1a: download EMSCAD (Kaggle) into data/raw/fake_job_postings.csv.

Usage (repo root):  python scripts/01_download.py
If kagglehub fails, download the CSV manually from
https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
and put it in data/raw/, then run this script again to print the summary.
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

DATASET = "shivamb/real-or-fake-fake-jobposting-prediction"
FILENAME = "fake_job_postings.csv"
TARGET = ROOT / "data" / "raw" / FILENAME


def download():
    import kagglehub

    src_dir = Path(kagglehub.dataset_download(DATASET))
    matches = list(src_dir.rglob(FILENAME))
    if not matches:
        raise FileNotFoundError(f"{FILENAME} not found in {src_dir}")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(matches[0], TARGET)
    print(f"copied {matches[0]} -> {TARGET}")


def main():
    if TARGET.exists():
        print(f"{TARGET.relative_to(ROOT)} already exists, skipping download")
    else:
        download()

    df = pd.read_csv(TARGET)
    print(f"shape: {df.shape}")
    counts = df["fraudulent"].value_counts().sort_index()
    rates = df["fraudulent"].value_counts(normalize=True).sort_index()
    for label, name in [(0, "legitimate"), (1, "fraudulent")]:
        print(f"{name:>11}: {counts[label]:>6}  ({rates[label]:.2%})")


if __name__ == "__main__":
    main()
