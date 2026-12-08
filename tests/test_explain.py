"""Tests for src/explain.py on a tiny hand-made pipeline (no data files needed)."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.explain import contributions, explain_linear, explain_linear_both, top_ngrams


def _toy_pipeline():
    texts = ["pay the fee upfront now", "send fee and pay deposit", "upfront deposit wire money",
             "software engineer python team", "nurse hospital shift team", "python developer office"]
    y = [1, 1, 1, 0, 0, 0]
    pipe = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression(C=10))])
    return pipe.fit(texts, y)


def test_contributions_sum_to_log_odds():
    pipe = _toy_pipeline()
    text = "pay the fee to join our python team"
    c = contributions(pipe, text)
    logit = pipe.named_steps["clf"].intercept_[0] + sum(c.values())
    p = pipe.predict_proba([text])[0, 1]
    assert np.isclose(1 / (1 + np.exp(-logit)), p)


def test_explain_linear_returns_fraud_words_first():
    pipe = _toy_pipeline()
    out = explain_linear(pipe, "pay the fee upfront for this python job", k=3)
    assert len(out) <= 3 and all(v > 0 for _, v in out)
    assert [v for _, v in out] == sorted((v for _, v in out), reverse=True)
    assert {"fee", "upfront", "pay"} & {g for g, _ in out}
    assert "python" not in {g for g, _ in out}


def test_explain_linear_empty_for_unknown_words():
    assert explain_linear(_toy_pipeline(), "completely unseen vocabulary here") == []


def test_both_directions_and_top_ngrams():
    pipe = _toy_pipeline()
    fraud, legit = explain_linear_both(pipe, "pay fee python team", k=2)
    assert all(v > 0 for _, v in fraud) and all(v < 0 for _, v in legit)
    top_f, top_l = top_ngrams(pipe, n=3)
    assert len(top_f) == 3 and len(top_l) == 3
    assert top_f[0][1] > 0 > top_l[0][1]
