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

## Decisions

<!-- Example: - DELETE fraud_task_scam_01 #7 — unrealistic, reads like a parody -->

_Review not yet done._
