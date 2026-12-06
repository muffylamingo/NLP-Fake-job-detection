"""Phase 2: preprocessing + the fixed data split (run ONCE).

Usage (repo root):  python scripts/03_preprocess.py [--force] [--sim-threshold 0.8]

Steps
1. build `text` (five text fields with [FIELD] markers, placeholders normalised) and `text_meta`
2. drop exact duplicates of `text`
3. near-duplicate groups: TF-IDF cosine similarity > threshold, connected components.
   EMSCAD fraud postings come in template "campaigns"; a random split would put copies of
   the same template in train and test (measured in Phase 1: ~30% of test fraud postings).
4. `split`        : group-aware stratified 70/15/15 (every group stays in one split) -> MAIN split
   `split_random` : plain stratified 70/15/15 (the usual random split)       -> CONTROL only
5. write data/processed/processed.csv and results/split_report.md
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from src.preprocess import build_text, meta_prefix

RAW = ROOT / "data" / "raw" / "fake_job_postings.csv"
OUT = ROOT / "data" / "processed" / "processed.csv"
REPORT = ROOT / "results" / "split_report.md"
SEED = 42
SPLITS = ["train", "val", "test"]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite an existing processed.csv")
    ap.add_argument("--sim-threshold", type=float, default=0.8,
                    help="cosine similarity above which two postings are near-duplicates")
    return ap.parse_args()


def tfidf_matrix(texts):
    """L2-normalised TF-IDF rows, used ONLY to find near-duplicates (no labels involved)."""
    return TfidfVectorizer(sublinear_tf=True, min_df=2).fit_transform(texts)


def near_duplicate_groups(X, threshold, chunk=2000):
    """Connected components of the graph 'cosine similarity > threshold'."""
    n = X.shape[0]
    rows, cols = [], []
    for start in range(0, n, chunk):
        S = (X[start:start + chunk] @ X.T).tocoo()
        keep = (S.data > threshold) & (S.row + start != S.col)
        rows.append(S.row[keep] + start)
        cols.append(S.col[keep])
    r, c = np.concatenate(rows), np.concatenate(cols)
    graph = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    return labels


def group_split(y, groups):
    """Stratified, group-aware 70/15/15: 20 folds of ~5% -> 3 test, 3 val, 14 train."""
    folds = np.empty(len(y), dtype=int)
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    for k, (_, idx) in enumerate(sgkf.split(np.zeros(len(y)), y, groups)):
        folds[idx] = k
    return np.where(folds < 3, "test", np.where(folds < 6, "val", "train"))


def random_split(y):
    """Plain stratified 70/15/15 (what most EMSCAD papers do). Control experiment only."""
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=SEED)
    out = np.empty(len(y), dtype=object)
    out[tr], out[va], out[te] = "train", "val", "test"
    return out


def split_table(df, col):
    t = df.groupby(col).agg(rows=("fraudulent", "size"), fraud=("fraudulent", "sum"),
                            fraud_rate=("fraudulent", "mean")).reindex(SPLITS)
    t["share"] = t["rows"] / t["rows"].sum()
    return t[["rows", "share", "fraud", "fraud_rate"]]


def cross_split_similarity(X, df, col, thresholds=(0.7, 0.8, 0.9)):
    """Share of val/test postings whose most similar TRAIN posting exceeds each threshold."""
    train = (df[col] == "train").values
    out = []
    for part in ["val", "test"]:
        mask = (df[col] == part).values
        sim = (X[mask] @ X[train].T).max(axis=1).toarray().ravel()
        y = df.loc[mask, "fraudulent"].values
        for label, name in [(1, "fraudulent"), (0, "legitimate")]:
            row = {"split_column": col, "part": part, "class": name, "n": int((y == label).sum())}
            for t in thresholds:
                row[f"near_copy_in_train>{t}"] = float((sim[y == label] > t).mean())
            out.append(row)
    return pd.DataFrame(out)


def md(frame, floatfmt=".3f"):
    frame = frame.reset_index() if frame.index.name else frame
    head = "| " + " | ".join(map(str, frame.columns)) + " |\n|" + "---|" * frame.shape[1]
    body = ["| " + " | ".join(format(v, floatfmt) if isinstance(v, float) else str(v)
                              for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([head] + body)


def main():
    args = parse_args()
    if OUT.exists() and not args.force:
        print(f"{OUT.relative_to(ROOT)} already exists. The split is fixed; use --force only if "
              "you really want to rebuild it (every model must then be retrained).")
        return

    df = pd.read_csv(RAW)
    n_raw = len(df)
    df["text"] = df.apply(build_text, axis=1)
    df["text_meta"] = df.apply(meta_prefix, axis=1) + df["text"]

    empty = df["text"].str.strip() == ""
    conflicting = df.groupby("text")["fraudulent"].transform("nunique") > 1
    print(f"empty texts: {int(empty.sum())}   rows whose exact text has conflicting labels: "
          f"{int(conflicting.sum())} (dropped)")
    df = df[~empty & ~conflicting]
    before = len(df)
    df = df.drop_duplicates("text").reset_index(drop=True)
    n_dupes = before - len(df)
    print(f"exact duplicates removed: {n_dupes}   ->  {len(df)} rows, {int(df.fraudulent.sum())} fraud")

    X = tfidf_matrix(df["text"])
    df["group_id"] = near_duplicate_groups(X, args.sim_threshold)
    sizes = df["group_id"].map(df["group_id"].value_counts())
    mixed = df.groupby("group_id")["fraudulent"].nunique() > 1
    fraud_in_multi = float((sizes[df.fraudulent == 1] > 1).mean())
    print(f"near-duplicate groups (cos > {args.sim_threshold}): {df.group_id.nunique()}, "
          f"largest {sizes.max()}, rows in multi-posting groups {int((sizes > 1).sum())}, "
          f"fraud postings in a multi-posting group {fraud_in_multi:.1%}, "
          f"groups with both labels {int(mixed.sum())}")

    y = df["fraudulent"].values
    df["split"] = group_split(y, df["group_id"].values)
    df["split_random"] = random_split(y)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"wrote {OUT.relative_to(ROOT)}  shape={df.shape}")

    main_t, rand_t = split_table(df, "split"), split_table(df, "split_random")
    leak = pd.concat([cross_split_similarity(X, df, "split"),
                      cross_split_similarity(X, df, "split_random")])
    print("\nMAIN split (group-aware):\n", main_t.round(4).to_string())
    print("\nCONTROL split (random):\n", rand_t.round(4).to_string())
    print("\nnear-copy leakage (share of val/test postings with a near-copy in train):\n",
          leak.round(3).to_string(index=False))

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join([
        "# Data split report", "",
        f"- Raw rows: {n_raw}; exact duplicate texts removed: {n_dupes}; final rows: {len(df)} "
        f"({int(df.fraudulent.sum())} fraudulent)",
        f"- Contact placeholders (#URL_/#EMAIL_/#PHONE_<hash>#) normalised to [URL]/[EMAIL]/[PHONE]",
        f"- Near-duplicate groups: TF-IDF cosine > {args.sim_threshold}, connected components -> "
        f"{df.group_id.nunique()} groups, largest {int(sizes.max())} postings; "
        f"{fraud_in_multi:.1%} of fraudulent postings belong to a multi-posting group; "
        f"{int(mixed.sum())} groups contain both labels",
        "- `split` (MAIN): stratified group-aware 70/15/15 (StratifiedGroupKFold, 20 folds, seed 42)",
        "- `split_random` (CONTROL): plain stratified 70/15/15 (seed 42), used only to measure "
        "how much a random split inflates scores", "",
        "## Main split (group-aware)", "", md(main_t), "",
        "## Control split (random)", "", md(rand_t), "",
        "## Near-copy leakage", "",
        "Share of val/test postings whose most similar training posting exceeds the cosine "
        "threshold (TF-IDF, same vectoriser used for grouping).", "",
        md(leak), "",
    ]), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
