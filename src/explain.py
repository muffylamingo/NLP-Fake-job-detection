"""Explanations for the linear text model (M1: TF-IDF + logistic regression).

For a linear model the explanation is exact, not an approximation: the log-odds of "fraud"
is intercept + sum_i tfidf_i * coef_i, so each n-gram contributes tfidf_i * coef_i.
Positive contributions push towards "fraudulent", negative ones towards "legitimate".
"""
import numpy as np


def _parts(pipeline):
    """Return (vectorizer, classifier) from a fitted sklearn / imblearn pipeline."""
    steps = pipeline.named_steps
    return steps["tfidf"], steps["clf"]


def contributions(pipeline, text):
    """All non-zero n-gram contributions for one text, as {ngram: tfidf * coef}."""
    vec, clf = _parts(pipeline)
    x = vec.transform([text]).tocoo()
    names = vec.get_feature_names_out()
    coef = clf.coef_[0]
    return {names[j]: float(v * coef[j]) for j, v in zip(x.col, x.data)}


def explain_linear(pipeline, text, k=8):
    """The k n-grams that push this text most towards "fraudulent": [(ngram, contribution)],
    largest first. Only positive contributions are returned; an empty list means nothing in
    the text points towards fraud."""
    c = contributions(pipeline, text)
    pos = sorted(((g, v) for g, v in c.items() if v > 0), key=lambda t: -t[1])
    return pos[:k]


def explain_linear_both(pipeline, text, k=8):
    """(top k towards fraud, top k towards legit) for one text."""
    c = contributions(pipeline, text)
    ranked = sorted(c.items(), key=lambda t: -t[1])
    fraud = [(g, v) for g, v in ranked if v > 0][:k]
    legit = [(g, v) for g, v in reversed(ranked) if v < 0][:k]
    return fraud, legit


def top_ngrams(pipeline, n=20):
    """Global view: the n n-grams with the largest positive coefficient (most "fraudulent")
    and the n with the most negative coefficient (most "legitimate"), as [(ngram, coef)]."""
    vec, clf = _parts(pipeline)
    names = vec.get_feature_names_out()
    coef = clf.coef_[0]
    order = np.argsort(coef)
    fraud = [(names[i], float(coef[i])) for i in order[::-1][:n]]
    legit = [(names[i], float(coef[i])) for i in order[:n]]
    return fraud, legit
