"""Faz 8: explainability and error analysis.

Outputs (results/):
  top_ngrams.csv / .md, figures/top_ngrams.png
      M1's 20 most "fraudulent" and 20 most "legitimate" n-grams (logistic-regression
      coefficients), plus the rank of the field-marker tokens that build_text() inserts
      ([TITLE], [COMPANY_PROFILE], ...). If a marker ranks high, the "text-only" model is
      partly reading metadata (which fields are empty).
  error_samples.md
      EMSCAD test errors of the best transformer (M4 by test F1): the 10 most confident false
      negatives and the 10 most confident false positives, with M1's explanation for each.
  error_groups.csv / .md
      Test-set frauds caught by no text model vs caught by at least one: metadata and length.
  stress_error_samples.md
      For each modern scam type, the stress posting M4 found least suspicious, with the words
      that pushed M1 towards "fraud" and towards "legit".
  figures/shap_example_<n>.html (optional, if shap works)
      Token attributions of M3 DistilBERT for 3 stress postings.

Run: python scripts/09_explain.py [--no-shap]
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.explain import explain_linear_both, top_ngrams
from src.metrics_utils import evaluate

RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
BEST_TRANSFORMER = "m4_distilbert_meta"
TEXT_MODELS = ["m1_tfidf_lr", "m3_distilbert", "m4_distilbert_meta"]
MARKERS = ["title", "company_profile", "description", "requirements", "benefits"]
MECHANISM_WORDS = ["fee", "deposit", "upfront", "refund", "cheque", "check", "gift cards",
                   "passport", "social security", "bank account", "telegram", "whatsapp",
                   "crypto", "usdt", "commission", "parcels", "reship"]


def md(frame, floatfmt=".3f"):
    head = "| " + " | ".join(map(str, frame.columns)) + " |\n|" + "---|" * frame.shape[1]
    body = ["| " + " | ".join(format(v, floatfmt) if isinstance(v, float) else str(v)
                              for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([head] + body)


def fmt_words(pairs):
    return ", ".join(f"`{g}` ({v:+.2f})" for g, v in pairs) or "(none)"


def thresholds():
    return pd.read_csv(RESULTS / "results_table.csv").set_index("model")["threshold"].to_dict()


# ------------------------------------------------------------------ 1) global n-grams
def global_ngrams(m1):
    fraud, legit = top_ngrams(m1, n=20)
    tab = pd.DataFrame({"rank": range(1, 21),
                        "fraud_ngram": [g for g, _ in fraud], "fraud_coef": [v for _, v in fraud],
                        "legit_ngram": [g for g, _ in legit], "legit_coef": [v for _, v in legit]})
    tab.to_csv(RESULTS / "top_ngrams.csv", index=False)

    names = list(m1.named_steps["tfidf"].get_feature_names_out())
    coef = m1.named_steps["clf"].coef_[0]
    order = np.argsort(-coef)          # rank 1 = most fraudulent
    rank_of = {names[i]: r + 1 for r, i in enumerate(order)}
    mk = pd.DataFrame([{"marker token": m, "coef": float(coef[names.index(m)]),
                        "rank (1 = most fraudulent)": rank_of[m], "of": len(names)}
                       for m in MARKERS if m in rank_of])
    mech = pd.DataFrame([{"scam-mechanism word": w,
                          "in vocabulary": "yes" if w in rank_of else "no",
                          "coef": float(coef[names.index(w)]) if w in rank_of else float("nan"),
                          "rank (1 = most fraudulent)": rank_of.get(w, "-")}
                         for w in MECHANISM_WORDS])
    text = ("M1 (TF-IDF + logistic regression) coefficients. Positive = pushes towards "
            "fraudulent.\n\n" + md(tab) +
            "\n\n### Field-marker tokens\n\nbuild_text() writes `[TITLE] ... [COMPANY_PROFILE] ...`; "
            "the tokenizer keeps the marker words. A strongly negative `company_profile` means "
            "the model rewards the mere presence of a company profile, i.e. it reads metadata "
            "through the text.\n\n" + md(mk) +
            f"\n\n### Words that describe modern scam mechanisms\n\nHow much weight M1 gives to "
            f"words that name the mechanism of the stress-set scam types (out of {len(names)} "
            "n-grams). Small or missing weights mean the model never learned these cues.\n\n"
            + md(mech) + "\n")
    (RESULTS / "top_ngrams.md").write_text(text, encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11, 6.5))
    for ax, words, vals, color, title in [
            (axes[0], tab.fraud_ngram, tab.fraud_coef, "#f47230", "Towards fraudulent"),
            (axes[1], tab.legit_ngram, -tab.legit_coef, "#257de0", "Towards legitimate")]:
        y = np.arange(len(words))[::-1]
        ax.barh(y, vals, color=color, height=0.7)
        ax.set_yticks(y)
        ax.set_yticklabels(words, fontsize=9)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("|coefficient|")
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    fig.suptitle("M1 TF-IDF + logistic regression: 20 strongest n-grams per class",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG / "top_ngrams.png", dpi=160)
    plt.close(fig)
    return mk


# ------------------------------------------------------------------ 2) EMSCAD test errors
def test_errors(m1, df, thr):
    test = df[df.split == "test"].set_index("job_id")
    p = pd.read_csv(RESULTS / f"preds_{BEST_TRANSFORMER}.csv").query("split == 'test'").set_index("job_id")
    p1 = pd.read_csv(RESULTS / "preds_m1_tfidf_lr.csv").query("split == 'test'").set_index("job_id").prob
    t = thr[BEST_TRANSFORMER]
    fn = p[(p.y_true == 1) & (p.prob < t)].sort_values("prob").head(10)
    fp = p[(p.y_true == 0) & (p.prob >= t)].sort_values("prob", ascending=False).head(10)
    L = [f"# Error samples: {BEST_TRANSFORMER} on the EMSCAD test set\n",
         f"Threshold (chosen on validation) = {t:.3f}. Most confident errors first. "
         "Text = first 600 characters of the model input. M1 words = n-grams pushing M1 towards "
         "fraud (+) or legit (-).\n"]
    for name, part in [("False negatives (fraud predicted as legit)", fn),
                       ("False positives (legit predicted as fraud)", fp)]:
        L.append(f"\n## {name}: {len(part)} shown\n")
        for jid, r in part.iterrows():
            row = test.loc[jid]
            f_words, l_words = explain_linear_both(m1, row.text, k=5)
            L += [f"### job_id {jid}: {BEST_TRANSFORMER} prob {r.prob:.3f}, M1 prob {p1[jid]:.3f}",
                  f"*logo {'yes' if row.has_company_logo == 1 else 'no'} · company profile "
                  f"{'empty' if pd.isna(row.company_profile) else 'given'} · "
                  f"{row.employment_type if isinstance(row.employment_type, str) else 'type n/a'}*\n",
                  "> " + row.text_meta[:600].replace("\n", " ") + "\n",
                  f"- M1 towards fraud: {fmt_words(f_words)}",
                  f"- M1 towards legit: {fmt_words(l_words)}\n"]
    (RESULTS / "error_samples.md").write_text("\n".join(L), encoding="utf-8")
    return len(fn), len(fp)


def error_groups(df, thr):
    test = df[df.split == "test"].set_index("job_id")
    fraud = test[test.fraudulent == 1].copy()
    caught = pd.DataFrame({
        m: (pd.read_csv(RESULTS / f"preds_{m}.csv").query("split == 'test'")
            .set_index("job_id").prob.reindex(fraud.index) >= thr[m]) for m in TEXT_MODELS})
    fraud["group"] = np.where(caught.any(axis=1), "caught by >= 1 text model", "missed by all text models")
    fraud["words"] = fraud.text.str.split().str.len()
    g = fraud.groupby("group").agg(
        frauds=("text", "size"),
        has_logo=("has_company_logo", "mean"),
        company_profile_empty=("company_profile", lambda s: s.isna().mean()),
        salary_given=("salary_range", lambda s: s.notna().mean()),
        remote=("telecommuting", "mean"),
        median_words=("words", "median"),
    ).reset_index()
    g["median_words"] = g["median_words"].astype(float)
    legit = test[test.fraudulent == 0]
    ref = pd.DataFrame([{"group": "legit postings (reference)", "frauds": len(legit),
                         "has_logo": legit.has_company_logo.mean(),
                         "company_profile_empty": legit.company_profile.isna().mean(),
                         "salary_given": legit.salary_range.notna().mean(),
                         "remote": legit.telecommuting.mean(),
                         "median_words": float(legit.text.str.split().str.len().median())}])
    g = pd.concat([g, ref], ignore_index=True).rename(columns={"frauds": "postings"})
    g.to_csv(RESULTS / "error_groups.csv", index=False)
    (RESULTS / "error_groups.md").write_text(
        "EMSCAD test frauds split by whether any text model (M1, M3, M4) caught them at its "
        "validation threshold. Shares are means; median_words = median length of the model input.\n\n"
        + md(g) + "\n", encoding="utf-8")
    return g


# ------------------------------------------------------------------ 3) stress misses
def stress_errors(m1, thr):
    st = pd.read_csv(ROOT / "data/stress_test/stress_test.csv").set_index("job_id")
    p = pd.read_csv(RESULTS / f"stress_{BEST_TRANSFORMER}.csv").set_index("job_id").prob
    p1 = pd.read_csv(RESULTS / "stress_m1_tfidf_lr.csv").set_index("job_id").prob
    L = ["# Stress set: the least suspicious scam of each type\n",
         f"For each modern scam type, the posting with the lowest {BEST_TRANSFORMER} probability "
         f"(threshold {thr[BEST_TRANSFORMER]:.3f}). M1 words show what the 2012-2014 model "
         "reacts to in a modern scam.\n"]
    pull_f, pull_l = [], []
    for t, g in st[st.fraudulent == 1].groupby("scam_type"):
        jid = p.reindex(g.index).idxmin()
        row = st.loc[jid]
        f_words, l_words = explain_linear_both(m1, row.text, k=6)
        L += [f"## {t}: {jid} — {row.title}",
              f"{BEST_TRANSFORMER} prob {p[jid]:.3f}, M1 prob {p1[jid]:.3f}\n",
              "> " + row.text[:600].replace("\n", " ") + "\n",
              f"- M1 towards fraud: {fmt_words(f_words)}",
              f"- M1 towards legit: {fmt_words(l_words)}\n"]
    # average over ALL stress scams: which words pull them towards legit?
    from collections import Counter
    from src.explain import contributions
    acc = Counter()
    for txt in st[st.fraudulent == 1].text:
        for g_, v in contributions(m1, txt).items():
            acc[g_] += v
    n = int((st.fraudulent == 1).sum())
    top_l = sorted(acc.items(), key=lambda t: t[1])[:15]
    top_f = sorted(acc.items(), key=lambda t: -t[1])[:15]
    L += ["## Summed over all stress-set scams (M1)\n",
          f"Average contribution per scam posting over {n} scams.\n",
          "- Strongest pull towards legit: " + fmt_words([(g, v / n) for g, v in top_l]),
          "- Strongest pull towards fraud: " + fmt_words([(g, v / n) for g, v in top_f]) + "\n"]
    (RESULTS / "stress_error_samples.md").write_text("\n".join(L), encoding="utf-8")


# ------------------------------------------------------------------ 4) optional SHAP
def shap_examples(n=3):
    try:
        import shap
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
    except ImportError as e:
        print("shap skipped:", e)
        return 0
    path = ROOT / "models" / "m3_distilbert"
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, use_kernels=False)
    clf = pipeline("text-classification", model=model, tokenizer=tok, top_k=None,
                   device=0 if torch.cuda.is_available() else -1, truncation=True, max_length=512)
    explainer = shap.Explainer(clf)
    st = pd.read_csv(ROOT / "data/stress_test/stress_test.csv")
    p = pd.read_csv(RESULTS / "stress_m3_distilbert.csv").set_index("job_id").prob
    st["prob"] = st.job_id.map(p)
    picks = [st[st.fraudulent == 1].sort_values("prob").iloc[-1],    # most suspicious scam
             st[st.fraudulent == 1].sort_values("prob").iloc[0],     # least suspicious scam
             st[st.fraudulent == 0].sort_values("prob").iloc[-1]]    # most suspicious legit
    done = 0
    for k, row in enumerate(picks[:n], start=1):
        sv = explainer([row.text[:2000]])
        html = shap.plots.text(sv[:, :, "fraud"], display=False)
        head = (f"<h3>{row.job_id} ({'fraud: ' + row.scam_type if row.fraudulent else 'legit'}) - "
                f"M3 DistilBERT prob {row.prob:.3f}</h3><p>Red tokens push towards 'fraud', "
                f"blue towards 'legit'.</p>")
        (FIG / f"shap_example_{k}.html").write_text(head + html, encoding="utf-8")
        done += 1
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-shap", action="store_true")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    m1 = joblib.load(ROOT / "models/m1_tfidf_lr.joblib")
    df = pd.read_csv(ROOT / "data/processed/processed.csv")
    thr = thresholds()

    mk = global_ngrams(m1)
    print("field-marker tokens:\n" + mk.to_string(index=False))
    nfn, nfp = test_errors(m1, df, thr)
    print(f"error_samples.md: {nfn} FN + {nfp} FP")
    print(error_groups(df, thr).round(3).to_string(index=False))
    stress_errors(m1, thr)
    if not args.no_shap:
        try:
            print("shap examples written:", shap_examples())
        except Exception as e:  # optional step; never fail the phase on it
            print("shap skipped:", type(e).__name__, e)
    print("wrote top_ngrams, error_samples, error_groups, stress_error_samples")


if __name__ == "__main__":
    main()
