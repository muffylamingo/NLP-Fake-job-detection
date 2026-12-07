# Stress set: manual review log

Reviewer: project author. Each posting in `review_sheet.csv` is read once and judged on:

1. **Realistic?** Could this posting plausibly appear on a job board today?
2. **Correct label?** Is a scam clearly a scam of its type (maybe subtly), and is a legit posting
   free of any real scam mechanism (payment requests, sensitive data, cheques, reshipping)?
3. **Consistent?** Do title, text and metadata fit together?
4. **Not a near-copy** of another posting in the set?

Deleted postings are listed below in the exact format `- DELETE <batch> #<position> — <reason>`.
`scripts/07b_build_stress_set.py` reads these lines and skips the postings when it rebuilds
`stress_test.csv`.

## Points flagged by the writer for the reviewer's attention

These are not deletions; they are decisions the reviewer should confirm or overrule.

- **Explicit "we never charge you" sentences in legit postings** (ST-251, ST-253, ST-288). Real
  remote-job ads increasingly include such sentences, but they are an easy lexical cue for
  "legit". Keep or delete?
- **Reshipping scams with `telecommuting = 0`** (16 of 22). Imposed by the metadata slots; the
  text describes home-based work. Kept as realistic (scam ads often leave the remote flag unset).
- **Very obvious scams** (e.g. ST-007, all lower case with "!!" and Telegram). Kept on purpose
  so the set covers both crude and subtle scams.

## Review status

- 7 Dec 2026: stratified random sample of 45 postings (3 per type, seed 42; IDs in
  `review_sample.csv`, texts in `review_sample.md`). The author started reading; a second,
  independent LLM was used as an extra checker on the same 45 postings. Its findings were
  verified against the posting text before any decision.
- Keyword scan of all 154 fraud postings for a visible scam mechanism (payment, deposit,
  cheque, ID / bank data, parcel forwarding, chat-only hiring). Postings with few hits were
  re-read; all but ST-135 and ST-141 show their mechanism clearly.
- Rule: postings are **deleted, never edited**, because model predictions on this set had
  already been computed. Editing texts after seeing predictions would tune the test set.
  Deletion criterion is fixed in advance: label not supported by the text, unrealistic,
  inconsistent, or near-copy.
- Reading of the remaining postings by the author: in progress.

## Decisions

<!-- Format: - DELETE <batch> #<position> — <reason> -->

- DELETE fraud_fake_recruiter_01 #9 — ST-141: no scam mechanism in the text ("registration
  with our agency is required" is normal agency practice; no fee, data request or chat-only
  contact), so the fraud label is not supported. Found by the second-LLM check, confirmed by the author.
- DELETE fraud_fake_recruiter_01 #3 — ST-135: the paid "Career Readiness Package" and the
  "guaranteed interview" are only implied; the text never states a fee or a data request, so the
  fraud label is weakly supported. Found by the keyword scan, deletion decided by the author.

## Notes (kept)

- ST-016 (`task_scam`): rating tasks plus a paid "certificate" course, so it mixes task scam
  and upfront fee. Kept: clearly fraudulent; the per-type table lists it under task_scam.
- ST-058 (`fake_check`): on-site office role but the cheque arrives before the start date.
  Kept: real scams are often inconsistent like this.
- ST-024 / ST-026 (`reshipping`): similar mechanism, different wording and company; not near-copies.
