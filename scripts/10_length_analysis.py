"""Input length vs performance (supports the 512-token truncation discussion in the report).

- Share of EMSCAD test postings longer than 512 DistilBERT tokens (these are truncated).
- Fraud-class F1 / recall on short (<= 512 tokens) vs long (> 512) test postings for
  M1 (oversample), M3 and M4, each at its validation threshold.
- Median input length in words: EMSCAD vs stress set.

Output: results/length_analysis.csv / .md
Run: python scripts/10_length_analysis.py
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from transformers import AutoTokenizer

from src.metrics_utils import evaluate

RESULTS = ROOT / "results"
RUNS = ["m1_tfidf_lr_oversample", "m3_distilbert", "m4_distilbert_meta"]


def md(frame, floatfmt=".3f"):
    head = "| " + " | ".join(map(str, frame.columns)) + " |\n|" + "---|" * frame.shape[1]
    body = ["| " + " | ".join(format(v, floatfmt) if isinstance(v, float) else str(v)
                              for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([head] + body)


def main():
    df = pd.read_csv(ROOT / "data/processed/processed.csv")
    test = df[df.split == "test"].set_index("job_id")
    tok = AutoTokenizer.from_pretrained(ROOT / "models/m3_distilbert")
    n_tok = pd.Series([len(ids) for ids in tok(test.text.tolist())["input_ids"]], index=test.index)
    long = n_tok > 512
    thr = pd.read_csv(RESULTS / "results_table.csv").set_index("model")["threshold"]

    rows = []
    for run in RUNS:
        p = pd.read_csv(RESULTS / f"preds_{run}.csv").query("split == 'test'").set_index("job_id")
        for name, mask in [("short (<= 512 tokens)", ~long), ("long (> 512 tokens)", long)]:
            idx = mask[mask].index
            e = evaluate(p.y_true[idx], p.prob[idx], thr[run])
            rows.append({"model": run, "subset": name, "postings": len(idx),
                         "frauds": int(p.y_true[idx].sum()), "recall": e["recall"], "f1": e["f1"]})
    tab = pd.DataFrame(rows)
    tab.to_csv(RESULTS / "length_analysis.csv", index=False)

    st = pd.read_csv(ROOT / "data/stress_test/stress_test.csv")
    words = lambda s: float(s.str.split().str.len().median())
    lengths = pd.DataFrame([
        {"set": "EMSCAD (all, after cleaning)", "median_words": words(df.text)},
        {"set": "EMSCAD test", "median_words": words(test.text)},
        {"set": "stress set", "median_words": words(st.text)}])
    shares = pd.DataFrame([
        {"class": "all", "share_over_512_tokens": float(long.mean())},
        {"class": "fraudulent", "share_over_512_tokens": float(long[test.fraudulent == 1].mean())},
        {"class": "legitimate", "share_over_512_tokens": float(long[test.fraudulent == 0].mean())}])
    text = ("# Input length and performance (EMSCAD test set)\n\nTokens = DistilBERT tokens of the "
            "`text` input; postings over 512 tokens are truncated by the transformers.\n\n"
            + md(shares) + "\n\n## Performance by length (validation thresholds)\n\n" + md(tab)
            + "\n\nSubsets are small (63 and 44 frauds); read as an observation, not a test.\n\n"
            "## Median input length in words\n\n" + md(lengths, ".0f") + "\n")
    (RESULTS / "length_analysis.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
