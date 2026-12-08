# Input length and performance (EMSCAD test set)

Tokens = DistilBERT tokens of the `text` input; postings over 512 tokens are truncated by the transformers.

| class | share_over_512_tokens |
|---|---|
| all | 0.402 |
| fraudulent | 0.411 |
| legitimate | 0.402 |

## Performance by length (validation thresholds)

| model | subset | postings | frauds | recall | f1 |
|---|---|---|---|---|---|
| m1_tfidf_lr_oversample | short (<= 512 tokens) | 1425 | 63 | 0.635 | 0.708 |
| m1_tfidf_lr_oversample | long (> 512 tokens) | 958 | 44 | 0.750 | 0.846 |
| m3_distilbert | short (<= 512 tokens) | 1425 | 63 | 0.556 | 0.648 |
| m3_distilbert | long (> 512 tokens) | 958 | 44 | 0.818 | 0.900 |
| m4_distilbert_meta | short (<= 512 tokens) | 1425 | 63 | 0.587 | 0.673 |
| m4_distilbert_meta | long (> 512 tokens) | 958 | 44 | 0.909 | 0.920 |

Subsets are small (63 and 44 frauds); read as an observation, not a test.

## Median input length in words

| set | median_words |
|---|---|
| EMSCAD (all, after cleaning) | 371 |
| EMSCAD test | 332 |
| stress set | 126 |
