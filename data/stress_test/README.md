# Modern stress-test set: generation protocol

Purpose: test whether models trained on EMSCAD (postings from 2012–2014) detect **today's** job
scams. The set is synthetic, balanced (~50% fraudulent) and never used for training, threshold
selection or any other tuning.

## Files

| File | What it is |
|---|---|
| `slots.csv` | Pre-drawn metadata for every posting (`scripts/07a_stress_slots.py`, seed 42) |
| `PROMPT_TEMPLATE.md` | The single prompt template used for every batch, with the type descriptions |
| `raw/<fraud\|legit>_<type>_<01\|02>.json` | 30 batches of postings, keys = `src/preprocess.py: STRESS_COLS` |
| `review_log.md` | Manual review: what was deleted and why |
| `review_sheet.csv` | The same postings as a spreadsheet, used for the manual review |
| `stress_test.csv` | Final set (`scripts/07b_build_stress_set.py`): job_id `ST-001…`, `text`, `text_meta`, `split = "stress"` |

## Generation

- **Writer:** Claude Opus 5.5 (`claude-opus-5-5`), inside Claude Code, on 7 December 2026.
  One model and one prompt template for both classes (CLAUDE.md rule 10).
- **Fraud types (7 × 22 = 154):** `task_scam`, `reshipping`, `fake_check`,
  `messaging_app_interview`, `upfront_fee`, `identity_harvest`, `fake_recruiter`.
- **Legit categories (8 × 19 = 152):** `software`, `healthcare`, `retail`, `logistics`,
  `education`, `customer_support_remote`, `internship`, `part_time`.
  More postings were written than the ~280 target so that the manual review can delete some.
- **Metadata independent of the label by construction.** The writer did not choose metadata.
  `07a_stress_slots.py` gives both classes exactly the same multiset of values for
  `has_company_logo`, salary given, `telecommuting`, `has_questions`, empty company profile /
  requirements / benefits, `employment_type`, `required_experience`, `required_education`
  and a description-length bucket. A few legit categories need a fixed value to stay coherent
  (part-time → Part-time, internship → Internship, remote support → remote, hospital / shop /
  warehouse → on-site); those values come out of the legit class's own pool, so class
  marginals stay equal. The writer then wrote the text fields to fit each slot, and a merge
  step copied the slot metadata into the JSON unchanged.
- **Realism rules (same for both classes):** varied tone, length and writing quality; several
  scams are subtle and professional; several legit postings contain scam-like surface cues
  ("urgent hiring", "no experience needed", remote, no salary, no company profile).
- **Privacy / safety:** fictional company names only; contact details only as `[EMAIL]`,
  `[PHONE]`, `[URL]` (the same tokens that `clean()` produces for EMSCAD's hashed placeholders).

## Automatic checks (`07b_build_stress_set.py`)

Every posting is checked against its slot: exact key set, metadata equal to the slot, salary
format `<min>-<max>`, field presence, description length inside its bucket
(short 40–80, medium 90–150, long 160–240 words), no raw URL / e-mail / phone number, no
duplicated title or opening sentence across the set. The build stops on any failure.

Result before manual review (306 postings):

| Metadata (mean) | legit | fraud |
|---|---|---|
| has_company_logo | 0.500 | 0.500 |
| salary given | 0.349 | 0.351 |
| telecommuting | 0.401 | 0.403 |
| has_questions | 0.401 | 0.403 |
| company_profile empty | 0.401 | 0.403 |
| requirements empty | 0.151 | 0.149 |
| benefits empty | 0.447 | 0.448 |
| description length (chars) | 600 | 609 |

Copy check (TF-IDF 1–2-gram cosine): no pair of stress postings above 0.21, and no stress
posting above 0.17 against any EMSCAD posting (EMSCAD near-duplicate threshold was 0.8).

## Manual review

Every posting was read by the project author. Postings judged unrealistic, internally
inconsistent, or too similar to another posting are listed in `review_log.md` as
`- DELETE <batch> #<position> — <reason>` and are skipped when the set is rebuilt.

**After manual review: 304 postings (152 fraud, 152 legit).** Two fraud postings were deleted
because the text did not support the label (ST-135, ST-141; see `review_log.md`). Metadata
shares stay equal (e.g. logo 0.500 / 0.500, remote 0.401 / 0.408).

## Known limitations (state these in the report)

1. **Single synthetic author.** All postings come from one LLM, so both classes share its
   style. This avoids a style difference *between* classes, but the set may be more uniform
   than real postings, and the scams reflect the model's idea of each scam type.
2. **Shorter than EMSCAD.** Median text length is about 126 words vs about 371 in EMSCAD
   (median description ~95 vs ~122–151 words). Truncation at 512 tokens almost never applies here.
3. **Prevalence ~50% vs ~4.8% in EMSCAD.** Precision, F1 and PR-AUC are not comparable between
   the two sets (CLAUDE.md rule 13); compare recall, false-alarm rate and ROC-AUC.
4. **Metadata carries no signal by design**, so a metadata-only model (M2) is expected to fall
   to chance on this set; that is a property of the set, not a finding (CLAUDE.md rule 14).
5. **Slot-imposed metadata can look odd.** For example, 16 of 22 reshipping scams have
   `telecommuting = 0` although the work is home-based. Real scam postings often leave the
   remote flag unset as well, so this was kept.
6. English only; one point in time (December 2026).
