"""Faz 6, step 2: validate the hand-written JSON batches and build the stress-test set.

Checks every batch in data/stress_test/raw/ against its slots in data/stress_test/slots.csv:
  - keys are exactly STRESS_COLS,
  - metadata equals the pre-drawn slot (so metadata stays independent of the label),
  - description length is inside the slot's length bucket,
  - no raw URLs / e-mails / phone numbers (only [URL] / [EMAIL] / [PHONE]),
  - no duplicated titles or opening sentences across the whole set.
Postings deleted during manual review are listed in data/stress_test/review_log.md
(lines starting with "- DELETE <batch> #<pos>") and are skipped.

Then it writes data/stress_test/stress_test.csv with job_id ST-<slot number> (stable under deletions), text, text_meta,
split="stress", and prints class / type counts and metadata means per class.

Run:  python scripts/07b_build_stress_set.py            (all 30 batches must exist)
      python scripts/07b_build_stress_set.py --check    (validate existing batches only)
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.preprocess import STRESS_COLS, build_meta, build_text, meta_prefix

ST = ROOT / "data/stress_test"
LENGTH_RANGES = {"short": (40, 80), "medium": (90, 150), "long": (160, 240)}
CONTACT_RE = re.compile(r"https?://|www\.|\b[\w.+-]+@[\w-]+\.\w+|\+?\d[\d\s().-]{7,}\d")
DELETE_RE = re.compile(r"^- DELETE (\S+) #(\d+)", re.M)


def deleted_postings():
    log = ST / "review_log.md"
    if not log.exists():
        return set()
    return {(b, int(p)) for b, p in DELETE_RE.findall(log.read_text(encoding="utf-8"))}


def check_item(it, s):
    errs = []
    if list(it) != STRESS_COLS:
        errs.append(f"keys differ: {sorted(set(it) ^ set(STRESS_COLS))}")
        return errs
    for k in ["has_company_logo", "telecommuting", "has_questions"]:
        if it[k] != int(s[k]):
            errs.append(f"{k}={it[k]} (slot {s[k]})")
    for k in ["employment_type", "required_experience", "required_education"]:
        if it[k] != s[k]:
            errs.append(f"{k}={it[k]!r} (slot {s[k]!r})")
    if bool(it["salary_range"]) != bool(int(s["salary_given"])):
        errs.append("salary given/missing does not match slot")
    if it["salary_range"] and not re.fullmatch(r"\d+-\d+", it["salary_range"]):
        errs.append(f"salary format {it['salary_range']!r}")
    for f in ["company_profile", "requirements", "benefits"]:
        if bool(str(it[f]).strip()) != bool(int(s[f + "_given"])):
            errs.append(f"{f} presence does not match slot")
    n = len(str(it["description"]).split())
    lo, hi = LENGTH_RANGES[s["length"].split()[0]]
    if not lo <= n <= hi:
        errs.append(f"description {n} words, slot wants {lo}-{hi}")
    if it["fraudulent"] != int(s["fraudulent"]) or it["scam_type"] != s["scam_type"]:
        errs.append("label / scam_type does not match slot")
    text = " ".join(str(it[c]) for c in STRESS_COLS[:5])
    if CONTACT_RE.search(text):
        errs.append(f"raw contact detail: {CONTACT_RE.search(text).group(0)!r}")
    return errs


def load_batches(slots, require_all):
    rows, problems, missing = [], [], []
    deleted = deleted_postings()
    for batch, sl in slots.groupby("batch", sort=False):
        path = ST / "raw" / f"{batch}.json"
        if not path.exists():
            missing.append(batch)
            continue
        items = json.loads(path.read_text(encoding="utf-8"))
        if len(items) != len(sl):
            problems.append(f"{batch}: {len(items)} postings, {len(sl)} slots")
            continue
        for it, (_, s) in zip(items, sl.iterrows()):
            for e in check_item(it, s):
                problems.append(f"{batch} #{s['pos_in_batch']} ({s['slot_id']}): {e}")
            if (batch, int(s["pos_in_batch"])) not in deleted:
                rows.append({**it, "batch": batch, "pos_in_batch": int(s["pos_in_batch"]),
                             "slot_id": s["slot_id"]})
    if missing and require_all:
        problems.append(f"missing batches: {missing}")
    df = pd.DataFrame(rows)
    if len(df):
        for col in ["title"]:
            dup = df[df[col].str.lower().duplicated(keep=False)]
            problems += [f"duplicate {col}: {t!r}" for t in sorted(set(dup[col]))]
        first = df["description"].str.split(r"(?<=[.!?])\s", n=1, regex=True).str[0].str.lower()
        dup = df[first.duplicated(keep=False)]
        problems += [f"duplicate opening sentence in {b} #{p}" for b, p in zip(dup.batch, dup.pos_in_batch)]
    return df, problems, missing, len(deleted)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="validate existing batches, write nothing")
    args = ap.parse_args()

    slots = pd.read_csv(ST / "slots.csv", keep_default_na=False)
    df, problems, missing, n_deleted = load_batches(slots, require_all=not args.check)
    print(f"batches present: {slots.batch.nunique() - len(missing)}/{slots.batch.nunique()}, "
          f"postings kept: {len(df)}, deleted in review: {n_deleted}")
    if problems:
        print("\nPROBLEMS:")
        print("\n".join(f"  - {p}" for p in problems))
        sys.exit(1)
    print("all checks passed")
    if args.check:
        return

    df = df.replace("", None)
    # job_id follows the slot (S142 -> ST-142), so IDs stay stable when postings are deleted
    df.insert(0, "job_id", "ST-" + df["slot_id"].str[1:])
    df["text"] = df.apply(build_text, axis=1)
    df["text_meta"] = df.apply(meta_prefix, axis=1) + df["text"]
    df["split"] = "stress"
    out = ST / "stress_test.csv"
    df.to_csv(out, index=False)
    print(f"\nwrote {out.relative_to(ROOT)}: {len(df)} postings")

    # Spreadsheet for the manual review (opens cleanly in Excel thanks to utf-8-sig).
    sheet = df[["job_id", "batch", "pos_in_batch", "fraudulent", "scam_type", "title",
                "company_profile", "description", "requirements", "benefits"]].copy()
    sheet["keep (y/n)"] = ""
    sheet["reason if n"] = ""
    sheet.to_csv(ST / "review_sheet.csv", index=False, encoding="utf-8-sig")
    print(f"wrote {(ST / 'review_sheet.csv').relative_to(ROOT)} for manual review")

    print("\nclass / type counts:")
    print(df.groupby(["fraudulent", "scam_type"]).size().to_string())
    meta = build_meta(df)
    cols = ["has_company_logo", "salary_given", "telecommuting", "has_questions",
            "company_profile_empty", "requirements_empty", "benefits_empty", "description_len"]
    print("\nmetadata means per class (should be close):")
    print(meta[cols].groupby(df["fraudulent"]).mean().T.round(3).to_string())


if __name__ == "__main__":
    main()
