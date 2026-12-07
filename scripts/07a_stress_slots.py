"""Faz 6, step 1: draw the metadata "slots" for the synthetic stress-test set.

Why this script exists: if the LLM that writes the postings also picks the metadata
(logo, salary, remote, empty fields, ...) it will unconsciously make scams look
"scammy" (no logo, no company profile) and a metadata-only model would win for the
wrong reason. Instead, every posting gets a pre-drawn slot, and both classes receive
EXACTLY the same multiset of values for every metadata attribute. Metadata is then
independent of the label by construction (CLAUDE.md rule 10), and the posting text is
written to fit its slot.

A few legit categories need a fixed value to be coherent (a part-time job is
Part-time, an internship asks for "Internship" experience, a hospital nurse is not
remote). Those values are pulled out of the legit class's own multiset first, so the
class marginals stay identical.

Output: data/stress_test/slots.csv (one row per posting to write, grouped in batches)
Run: python scripts/07a_stress_slots.py [--force]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

SEED = 42
OUT = ROOT / "data/stress_test/slots.csv"

# 7 modern scam types x 22 and 8 legit categories x 19 (buffer above the ~280 target,
# because manual review will delete some postings).
FRAUD_TYPES = ["task_scam", "reshipping", "fake_check", "messaging_app_interview",
               "upfront_fee", "identity_harvest", "fake_recruiter"]
LEGIT_CATS = ["software", "healthcare", "retail", "logistics", "education",
              "customer_support_remote", "internship", "part_time"]
FRAUD_BATCHES = [11, 11]
LEGIT_BATCHES = [10, 9]

# Same target proportions for BOTH classes. None = field missing in the posting.
MARGINALS = {
    "has_company_logo": {1: 0.50, 0: 0.50},
    "salary_given": {1: 0.35, 0: 0.65},
    "telecommuting": {1: 0.40, 0: 0.60},
    "has_questions": {1: 0.40, 0: 0.60},
    "company_profile_given": {1: 0.60, 0: 0.40},
    "requirements_given": {1: 0.85, 0: 0.15},
    "benefits_given": {1: 0.55, 0: 0.45},
    "employment_type": {"Full-time": 0.50, "Part-time": 0.20, "Contract": 0.10,
                        "Temporary": 0.05, "Other": 0.05, None: 0.10},
    "required_experience": {"Entry level": 0.25, "Mid-Senior level": 0.15,
                            "Associate": 0.12, "Internship": 0.13,
                            "Not Applicable": 0.10, None: 0.25},
    "required_education": {"Bachelor's Degree": 0.25, "High School or equivalent": 0.20,
                           "Unspecified": 0.15, "Certification": 0.05,
                           "Master's Degree": 0.03, None: 0.32},
    # target length of the description field, in words
    "length": {"short (40-80 words)": 0.35, "medium (90-150 words)": 0.45,
               "long (160-240 words)": 0.20},
}

# Coherence constraints for legit categories only: {category: {attribute: value}}
LEGIT_FIXED = {
    "part_time": {"employment_type": "Part-time"},
    "internship": {"required_experience": "Internship"},
    "customer_support_remote": {"telecommuting": 1},
    "healthcare": {"telecommuting": 0},
    "retail": {"telecommuting": 0},
    "logistics": {"telecommuting": 0},
}


def multiset(props, n):
    """Exactly n values with the given proportions (largest-remainder rounding)."""
    keys = list(props)
    raw = np.array([props[k] * n for k in keys])
    counts = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - counts))[: n - counts.sum()]:
        counts[i] += 1
    return [k for k, c in zip(keys, counts) for _ in range(c)]


def assign(slots, attr, rng, fixed):
    """Fill one attribute for one class: fixed values first, the rest shuffled."""
    pool = multiset(MARGINALS[attr], len(slots))
    values = [None] * len(slots)
    free = []
    for i, cat in enumerate(slots["scam_type"]):
        want = fixed.get(cat, {}).get(attr, "__free__")
        if want == "__free__":
            free.append(i)
        else:
            if want not in pool:
                raise ValueError(f"constraint {cat}.{attr}={want!r} exceeds the class marginal")
            pool.remove(want)
            values[i] = want
    rng.shuffle(pool)
    for i, v in zip(free, pool):
        values[i] = v
    return values


def build_class(types, batch_sizes, fraudulent, rng, fixed):
    rows = []
    for t in types:
        for b, n in enumerate(batch_sizes, start=1):
            for k in range(n):
                rows.append({"batch": f"{'fraud' if fraudulent else 'legit'}_{t}_{b:02d}",
                             "pos_in_batch": k + 1, "fraudulent": fraudulent,
                             "scam_type": t if fraudulent else t})
    slots = pd.DataFrame(rows)
    for attr in MARGINALS:
        slots[attr] = assign(slots, attr, rng, fixed)
    if not fraudulent:
        slots["scam_type"] = "legit"
    return slots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite existing slots.csv")
    args = ap.parse_args()
    if OUT.exists() and not args.force:
        sys.exit(f"{OUT} exists; postings may already be written against it. Use --force.")

    rng = np.random.default_rng(SEED)
    fraud = build_class(FRAUD_TYPES, FRAUD_BATCHES, 1, rng, {})
    legit = build_class(LEGIT_CATS, LEGIT_BATCHES, 0, rng, LEGIT_FIXED)
    legit.insert(4, "legit_category", legit["batch"].str.replace(r"^legit_|_\d\d$", "", regex=True))
    fraud.insert(4, "legit_category", "")
    slots = pd.concat([fraud, legit], ignore_index=True)
    slots.insert(0, "slot_id", [f"S{i + 1:03d}" for i in range(len(slots))])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    slots.to_csv(OUT, index=False)

    print(f"wrote {OUT.relative_to(ROOT)}: {len(slots)} slots "
          f"({(slots.fraudulent == 1).sum()} fraud, {(slots.fraudulent == 0).sum()} legit), "
          f"{slots.batch.nunique()} batches")
    print("\nshare per class (must be ~equal in both columns):")
    for attr in MARGINALS:
        tab = pd.crosstab(slots[attr].fillna("None"), slots.fraudulent, normalize="columns")
        print(f"\n{attr}\n{tab.round(3).to_string()}")


if __name__ == "__main__":
    main()
