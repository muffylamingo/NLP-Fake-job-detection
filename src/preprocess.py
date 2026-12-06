"""Shared preprocessing for every model. Import from here; do not duplicate this logic."""
import html
import re

import pandas as pd

TEXT_COLS = ["title", "company_profile", "description", "requirements", "benefits"]

# Columns a stress-test posting must have (missing ones are filled with None)
STRESS_COLS = TEXT_COLS + [
    "has_company_logo", "salary_range", "telecommuting", "has_questions",
    "employment_type", "required_experience", "required_education",
    "fraudulent", "scam_type",
]


# EMSCAD replaced contacts with hashed placeholders (#URL_<hash>#, #EMAIL_<hash>#, #PHONE_<hash>#).
# The same hash recurs across many postings of one fraudster, so keeping it would let a model
# memorise identities. We keep only the kind ("[EMAIL]"), the format the stress-test set uses.
PLACEHOLDER_RE = re.compile(r"#(URL|EMAIL|PHONE)_[0-9a-fA-F]+#")


def clean(s):
    """Unescape HTML entities, normalise contact placeholders, strip tags and URLs,
    collapse whitespace."""
    s = html.unescape(str(s))
    s = PLACEHOLDER_RE.sub(lambda m: f" [{m.group(1)}] ", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"http\S+|www\.\S+", " [URL] ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def build_text(row):
    """Concatenate the text fields with [FIELD] markers, in a fixed order.

    Works with a DataFrame row or a plain dict. Empty / missing fields are skipped.
    """
    parts = []
    for col in TEXT_COLS:
        val = row[col] if col in row else None
        if pd.notna(val) and str(val).strip():
            parts.append(f"[{col.upper()}] {clean(val)}")
    return " ".join(parts)


def meta_prefix(row):
    """M4: metadata serialised as text, prepended to the posting (so truncation never cuts it)."""
    return (f"[LOGO] {'yes' if row['has_company_logo'] == 1 else 'no'} "
            f"[SALARY] {'given' if pd.notna(row['salary_range']) else 'not given'} "
            f"[REMOTE] {'yes' if row['telecommuting'] == 1 else 'no'} "
            f"[QUESTIONS] {'yes' if row['has_questions'] == 1 else 'no'} "
            f"[TYPE] {row['employment_type'] if pd.notna(row['employment_type']) else 'unknown'} ")


def build_meta(frame):
    """M2: numeric metadata features. Align new data with training columns via
    build_meta(new).reindex(columns=train_cols, fill_value=0)."""
    meta = pd.DataFrame({
        "has_company_logo": frame["has_company_logo"],
        "has_questions": frame["has_questions"],
        "telecommuting": frame["telecommuting"],
        "salary_given": frame["salary_range"].notna().astype(int),
        "company_profile_empty": frame["company_profile"].isna().astype(int),
        "requirements_empty": frame["requirements"].isna().astype(int),
        "benefits_empty": frame["benefits"].isna().astype(int),
        "description_len": frame["description"].fillna("").str.len(),
    })
    cats = frame[["employment_type", "required_experience", "required_education"]].fillna("Unknown")
    return pd.concat([meta, pd.get_dummies(cats, dtype=int)], axis=1)
