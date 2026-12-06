# Control experiment: how much does a random split inflate the score?

Identical model (m1_tfidf_lr) and settings; only the split differs. The two test sets are different postings, so the comparison is unpaired: read it together with the CIs.

| split | threshold | precision | recall | f1 | f1_95ci | pr_auc | pr_auc_95ci |
|---|---|---|---|---|---|---|---|
| random split (control) | 0.665 | 0.907 | 0.729 | 0.808 | [0.740, 0.864] | 0.861 | [0.802, 0.914] |
| group-aware split (main) | 0.618 | 0.971 | 0.626 | 0.761 | [0.681, 0.826] | 0.829 | [0.769, 0.881] |

F1 difference (random - group-aware): +0.047

## Inside the random-split test set

Near-copy = same near-duplicate group (TF-IDF cosine > 0.8) as at least one training posting. Same model, same threshold.

| random-split test subset | postings | fraudulent | recall | precision | f1 |
|---|---|---|---|---|---|
| no near-copy in train | 1453 | 67 | 0.567 | 0.884 | 0.691 |
| near-copy in train | 929 | 40 | 1.000 | 0.930 | 0.964 |
