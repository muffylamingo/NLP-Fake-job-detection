"""Core tests. Data-dependent tests are skipped until the files exist."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.metrics_utils import best_threshold, bootstrap_ci, evaluate, paired_bootstrap
from src.preprocess import TEXT_COLS, build_meta, build_text, clean, meta_prefix

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed" / "processed.csv"
RESULTS = ROOT / "results"


def _row(**kw):
    base = {c: None for c in TEXT_COLS}
    base.update({"has_company_logo": 0, "salary_range": None, "telecommuting": 0,
                 "has_questions": 0, "employment_type": None,
                 "required_experience": None, "required_education": None})
    base.update(kw)
    return base


# ---------------------------------------------------------------- preprocess
def test_clean_removes_html_and_urls():
    out = clean("<b>Apply</b> now at http://scam.example/x &amp; www.site.com   today")
    assert "<b>" not in out and "http" not in out and "www." not in out
    assert "&" in out and "URL" in out and "  " not in out


def test_clean_normalises_emscad_placeholders():
    # EMSCAD anonymises contacts as #KIND_<hash>#; hashes act as fraudster fingerprints,
    # so they are mapped to the same generic tokens the stress-test set uses
    out = clean("Mail #EMAIL_0a1b2c# or call #PHONE_ff00#, visit #URL_abc123#/apply")
    assert "#" not in out
    assert out.count("[EMAIL]") == 1 and out.count("[PHONE]") == 1 and out.count("[URL]") == 1
    assert clean("see [URL] and [EMAIL]") == "see [URL] and [EMAIL]"  # stress-set format is stable


def test_build_text_order_and_skips_empty():
    row = _row(title="Clerk", company_profile="  ", description="Earn money",
               benefits="Health")
    text = build_text(row)
    assert text == "[TITLE] Clerk [DESCRIPTION] Earn money [BENEFITS] Health"


def test_build_text_accepts_dict_with_missing_keys():
    assert build_text({"title": "Clerk"}) == "[TITLE] Clerk"


def test_meta_prefix():
    p = meta_prefix(_row(has_company_logo=1, salary_range="30-40k", employment_type="Full-time"))
    assert p.startswith("[LOGO] yes [SALARY] given [REMOTE] no")
    assert "[TYPE] Full-time" in p


def test_build_meta_alignment():
    train = pd.DataFrame([_row(employment_type="Full-time", description="abc"),
                          _row(employment_type="Part-time", description="abcd")])
    new = pd.DataFrame([_row(employment_type="Contract", description="x")])
    cols = list(build_meta(train).columns)
    aligned = build_meta(new).reindex(columns=cols, fill_value=0)
    assert list(aligned.columns) == cols
    assert aligned["description_len"].iloc[0] == 1


# ---------------------------------------------------------------- metrics
def test_majority_baseline_shows_accuracy_trap():
    y = np.array([0] * 95 + [1] * 5)
    m = evaluate(y, np.zeros(100))
    assert m["accuracy"] == pytest.approx(0.95)
    assert m["f1"] == 0 and m["recall"] == 0


def test_best_threshold_perfect_separation():
    y = np.array([0, 0, 0, 1, 1])
    prob = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    thr = best_threshold(y, prob)
    assert evaluate(y, prob, thr)["f1"] == 1.0


def test_bootstrap_ci_bounds():
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.1).astype(int)
    prob = np.clip(y * 0.6 + rng.random(400) * 0.5, 0, 1)
    lo, hi = bootstrap_ci(y, prob, 0.5, "f1", n=200)
    assert 0 <= lo <= hi <= 1


def test_paired_bootstrap_identical_models_is_zero():
    rng = np.random.default_rng(1)
    y = (rng.random(300) < 0.1).astype(int)
    prob = rng.random(300)
    mean, (lo, hi) = paired_bootstrap(y, prob, 0.5, prob, 0.5, n=100)
    assert mean == 0 and lo == 0 and hi == 0


# ---------------------------------------------------------------- data contracts
@pytest.mark.skipif(not PROCESSED.exists(), reason="processed.csv not created yet")
def test_split_integrity():
    df = pd.read_csv(PROCESSED)
    assert set(df["split"]) == {"train", "val", "test"}
    assert df["job_id"].is_unique
    assert not df["text"].duplicated().any(), "duplicate texts would leak across splits"
    share = df["split"].value_counts(normalize=True)
    assert share["train"] == pytest.approx(0.70, abs=0.01)
    assert share["val"] == pytest.approx(0.15, abs=0.01)
    assert share["test"] == pytest.approx(0.15, abs=0.01)
    rates = df.groupby("split")["fraudulent"].mean()
    assert rates.max() - rates.min() < 0.01, "stratification broken"
    assert not df["text"].str.contains(r"#(?:URL|EMAIL|PHONE)_[0-9a-fA-F]+#").any(), \
        "hashed contact placeholders must be normalised"


@pytest.mark.skipif(not PROCESSED.exists(), reason="processed.csv not created yet")
def test_near_duplicate_groups_stay_in_one_split():
    df = pd.read_csv(PROCESSED, usecols=["group_id", "split"])
    assert df.groupby("group_id")["split"].nunique().max() == 1, "a template leaks across splits"


@pytest.mark.skipif(not PROCESSED.exists(), reason="processed.csv not created yet")
def test_control_random_split_is_stratified():
    df = pd.read_csv(PROCESSED, usecols=["split_random", "fraudulent"])
    share = df["split_random"].value_counts(normalize=True)
    assert share["train"] == pytest.approx(0.70, abs=0.01)
    rates = df.groupby("split_random")["fraudulent"].mean()
    assert rates.max() - rates.min() < 0.01


@pytest.mark.skipif(not (PROCESSED.exists() and list(RESULTS.glob("preds_*.csv"))),
                    reason="no prediction files yet")
def test_prediction_files_follow_contract():
    df = pd.read_csv(PROCESSED)
    expected = set(df.loc[df.split.isin(["val", "test"]), "job_id"])
    for path in RESULTS.glob("preds_*.csv"):
        p = pd.read_csv(path)
        assert list(p.columns) == ["job_id", "split", "y_true", "prob"], path.name
        assert set(p["split"]) == {"val", "test"}, path.name
        assert p["prob"].between(0, 1).all(), path.name
        assert set(p["job_id"]) == expected, f"{path.name}: rows do not match val+test"
