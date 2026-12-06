"""Phase 1b: exploratory data analysis on the raw EMSCAD file.

Usage (repo root):  python scripts/02_eda.py
Outputs: results/figures/eda_*.png and results/eda_summary.md
"""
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
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

from src.preprocess import TEXT_COLS, clean

RAW = ROOT / "data" / "raw" / "fake_job_postings.csv"
FIG = ROOT / "results" / "figures"
SUMMARY = ROOT / "results" / "eda_summary.md"

LABELS = {0: "legitimate", 1: "fraudulent"}
COLORS = {0: "#4C72B0", 1: "#DD8452"}
MISSING_COLS = ["company_profile", "description", "requirements", "benefits",
                "salary_range", "department", "employment_type"]
FLAG_COLS = ["has_company_logo", "has_questions", "telecommuting"]
PLACEHOLDER = re.compile(r"#(URL|EMAIL|PHONE)_[0-9a-f]+#")


def md_table(frame, floatfmt=".3f"):
    """Small markdown table writer (avoids the optional `tabulate` dependency)."""
    frame = frame.reset_index()
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in frame.iterrows():
        cells = [str(int(v)) if isinstance(v, (float, np.floating)) and float(v).is_integer()
                 and abs(v) >= 1 else format(v, floatfmt) if isinstance(v, (float, np.floating))
                 else str(v) for v in row.values]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def savefig(fig, name):
    path = FIG / f"eda_{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path.relative_to(ROOT)


def class_distribution(df, out):
    counts = df["fraudulent"].value_counts().sort_index()
    table = pd.DataFrame({"count": counts, "share": counts / counts.sum()})
    table.index = [LABELS[i] for i in table.index]
    table.index.name = "class"

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(table.index, table["count"], color=[COLORS[0], COLORS[1]])
    for bar, share in zip(bars, table["share"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{share:.1%}",
                ha="center", va="bottom")
    ax.set_ylabel("Number of postings")
    ax.set_title("Class distribution (EMSCAD)")
    out.append(("Class distribution", table, savefig(fig, "class_distribution")))


def missing_fields(df, out):
    table = pd.DataFrame({LABELS[k]: g[MISSING_COLS].isna().mean()
                          for k, g in df.groupby("fraudulent")})
    table.index.name = "field"
    table["difference"] = table["fraudulent"] - table["legitimate"]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(MISSING_COLS))
    w = 0.38
    ax.bar(x - w / 2, table["legitimate"], w, label="legitimate", color=COLORS[0])
    ax.bar(x + w / 2, table["fraudulent"], w, label="fraudulent", color=COLORS[1])
    ax.set_xticks(x, MISSING_COLS, rotation=30, ha="right")
    ax.set_ylabel("Share of postings with field empty")
    ax.set_title("Missing fields by class")
    ax.legend()
    out.append(("Missing-field rate by class", table, savefig(fig, "missing_fields")))


def binary_flags(df, out):
    table = df.groupby("fraudulent")[FLAG_COLS].mean().T
    table.columns = [LABELS[c] for c in table.columns]
    table.index.name = "flag"

    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(FLAG_COLS))
    w = 0.38
    ax.bar(x - w / 2, table["legitimate"], w, label="legitimate", color=COLORS[0])
    ax.bar(x + w / 2, table["fraudulent"], w, label="fraudulent", color=COLORS[1])
    ax.set_xticks(x, FLAG_COLS)
    ax.set_ylabel("Mean (share with flag = 1)")
    ax.set_title("Binary metadata flags by class")
    ax.legend()
    out.append(("Binary flags (mean) by class", table, savefig(fig, "binary_flags")))


def text_length(df, out):
    length = df["description"].fillna("").str.len()
    table = length.groupby(df["fraudulent"]).describe()[["mean", "25%", "50%", "75%"]]
    table.index = [LABELS[i] for i in table.index]
    table.index.name = "class"

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    data = [length[df.fraudulent == k].clip(lower=1) for k in (0, 1)]
    ax.boxplot(data, tick_labels=[LABELS[0], LABELS[1]], showfliers=False)
    ax.set_yscale("log")
    ax.set_ylabel("Description length (characters, log scale)")
    ax.set_title("Description length by class")
    out.append(("Description length (characters)", table, savefig(fig, "text_length")))


def contact_placeholders(df, out):
    """EMSCAD anonymised contacts as #URL_<hash>#, #EMAIL_<hash>#, #PHONE_<hash>#."""
    text = df[TEXT_COLS].fillna("").agg(" ".join, axis=1)
    rows = {}
    for kind in ["URL", "EMAIL", "PHONE"]:
        pat = re.compile(rf"#{kind}_[0-9a-f]+#")
        has = text.str.contains(pat)
        fraud_tokens = text[df.fraudulent == 1].str.findall(pat).explode().dropna()
        rows[kind] = {
            "share_legitimate": has[df.fraudulent == 0].mean(),
            "share_fraudulent": has[df.fraudulent == 1].mean(),
            "unique_hashes": text.str.findall(pat).explode().dropna().nunique(),
            "max_fraud_posts_sharing_one_hash": int(fraud_tokens.value_counts().max()),
        }
    table = pd.DataFrame(rows).T
    table.index.name = "placeholder"
    out.append(("Anonymised contact placeholders", table, None))


def top_words(df, out, k=20):
    def normalise(s):
        return clean(PLACEHOLDER.sub(" ", s))

    text = df[TEXT_COLS].fillna("").agg(" ".join, axis=1).map(normalise)
    fig, axes = plt.subplots(1, 2, figsize=(11, 6))
    tables = []
    for ax, label in zip(axes, (0, 1)):
        vec = CountVectorizer(stop_words=list(ENGLISH_STOP_WORDS), token_pattern=r"(?u)\b[a-zA-Z]{2,}\b")
        counts = vec.fit_transform(text[df.fraudulent == label]).sum(axis=0).A1
        order = np.argsort(counts)[::-1][:k]
        words = vec.get_feature_names_out()[order]
        freq = counts[order]
        ax.barh(words[::-1], freq[::-1], color=COLORS[label])
        ax.set_title(f"Top {k} words: {LABELS[label]}")
        ax.set_xlabel("Count")
        tables.append(pd.Series(words, name=LABELS[label]))
    table = pd.concat(tables, axis=1)
    table.index = range(1, k + 1)
    table.index.name = "rank"
    out.append((f"Top {k} words per class (stop words removed)", table, savefig(fig, "top_words")))

    # raw frequency is dominated by generic job words; the smoothed log-ratio shows
    # which words are over-represented in each class (words seen >= 30 times overall)
    vec = CountVectorizer(stop_words=list(ENGLISH_STOP_WORDS), token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
                          min_df=5)
    X = vec.fit_transform(text)
    words = vec.get_feature_names_out()
    c_f = X[(df.fraudulent == 1).values].sum(axis=0).A1
    c_l = X[(df.fraudulent == 0).values].sum(axis=0).A1
    keep = (c_f + c_l) >= 30
    log_ratio = np.log((c_f + 1) / (c_f.sum() + len(words))) - np.log((c_l + 1) / (c_l.sum() + len(words)))
    log_ratio = np.where(keep, log_ratio, np.nan)
    fraud_idx = np.argsort(np.nan_to_num(log_ratio, nan=-np.inf))[::-1][:k]
    legit_idx = np.argsort(np.nan_to_num(log_ratio, nan=np.inf))[:k]
    table = pd.DataFrame({
        "fraud_word": words[fraud_idx], "fraud_log_ratio": log_ratio[fraud_idx],
        "fraud_count": c_f[fraud_idx],
        "legit_word": words[legit_idx], "legit_log_ratio": log_ratio[legit_idx],
    }, index=range(1, k + 1))
    table.index.name = "rank"

    fig, axes = plt.subplots(1, 2, figsize=(11, 6))
    for ax, idx, label in ((axes[0], legit_idx, 0), (axes[1], fraud_idx, 1)):
        ax.barh(words[idx][::-1], np.abs(log_ratio[idx][::-1]), color=COLORS[label])
        ax.set_title(f"Most over-represented in {LABELS[label]}")
        ax.set_xlabel("|log frequency ratio| (smoothed)")
    out.append((f"Top {k} over-represented words per class (log ratio, total count >= 30)",
                table, savefig(fig, "distinctive_words")))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW)
    out = []
    class_distribution(df, out)
    missing_fields(df, out)
    binary_flags(df, out)
    text_length(df, out)
    contact_placeholders(df, out)
    top_words(df, out)

    text = df[TEXT_COLS].fillna("").agg(" ".join, axis=1)
    lines = ["# EDA summary (EMSCAD, raw file)", "",
             f"- Rows: {len(df)}, columns: {df.shape[1]}",
             f"- Exact duplicate postings on the five text fields: {int(text.duplicated().sum())}",
             ""]
    for title, table, fig in out:
        lines += [f"## {title}", "", md_table(table), ""]
        if fig:
            lines += [f"Figure: `{fig.as_posix()}`", ""]
    SUMMARY.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {SUMMARY.relative_to(ROOT)} and {sum(1 for *_, f in out if f)} figures")


if __name__ == "__main__":
    main()
