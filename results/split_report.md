# Data split report

- Raw rows: 17880; exact duplicate texts removed: 2006; final rows: 15874 (713 fraudulent)
- Contact placeholders (#URL_/#EMAIL_/#PHONE_<hash>#) normalised to [URL]/[EMAIL]/[PHONE]
- Near-duplicate groups: TF-IDF cosine > 0.8, connected components -> 10775 groups, largest 221 postings; 44.3% of fraudulent postings belong to a multi-posting group; 9 groups contain both labels
- `split` (MAIN): stratified group-aware 70/15/15 (StratifiedGroupKFold, 20 folds, seed 42)
- `split_random` (CONTROL): plain stratified 70/15/15 (seed 42), used only to measure how much a random split inflates scores

## Main split (group-aware)

| split | rows | share | fraud | fraud_rate |
|---|---|---|---|---|
| train | 11112 | 0.700 | 499 | 0.045 |
| val | 2379 | 0.150 | 107 | 0.045 |
| test | 2383 | 0.150 | 107 | 0.045 |

## Control split (random)

| split_random | rows | share | fraud | fraud_rate |
|---|---|---|---|---|
| train | 11111 | 0.700 | 499 | 0.045 |
| val | 2381 | 0.150 | 107 | 0.045 |
| test | 2382 | 0.150 | 107 | 0.045 |

## Near-copy leakage

Share of val/test postings whose most similar training posting exceeds the cosine threshold (TF-IDF, same vectoriser used for grouping).

| split_column | part | class | n | near_copy_in_train>0.7 | near_copy_in_train>0.8 | near_copy_in_train>0.9 |
|---|---|---|---|---|---|---|
| split | val | fraudulent | 107 | 0.056 | 0.000 | 0.000 |
| split | val | legitimate | 2272 | 0.254 | 0.000 | 0.000 |
| split | test | fraudulent | 107 | 0.065 | 0.000 | 0.000 |
| split | test | legitimate | 2276 | 0.323 | 0.000 | 0.000 |
| split_random | val | fraudulent | 107 | 0.449 | 0.355 | 0.280 |
| split_random | val | legitimate | 2274 | 0.500 | 0.377 | 0.269 |
| split_random | test | fraudulent | 107 | 0.421 | 0.374 | 0.318 |
| split_random | test | legitimate | 2275 | 0.503 | 0.386 | 0.267 |
