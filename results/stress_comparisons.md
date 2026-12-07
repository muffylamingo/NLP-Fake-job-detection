Paired bootstrap on the stress set (A - B, same resampled postings).

| A | B | metric | diff | diff_95ci | significant |
|---|---|---|---|---|---|
| m3_distilbert | m1_tfidf_lr | recall | 0.052 | [0.000, 0.102] | no |
| m3_distilbert | m1_tfidf_lr | roc_auc | -0.020 | [-0.078, 0.037] | no |
| m4_distilbert_meta | m3_distilbert | recall | 0.100 | [0.055, 0.150] | yes |
| m4_distilbert_meta | m3_distilbert | roc_auc | 0.040 | [0.006, 0.075] | yes |
| m3_roberta | m3_distilbert | recall | 0.059 | [0.013, 0.108] | yes |
| m3_roberta | m3_distilbert | roc_auc | -0.038 | [-0.087, 0.011] | no |
| m4_distilbert_meta | m1_tfidf_lr | recall | 0.152 | [0.092, 0.222] | yes |
| m4_distilbert_meta | m1_tfidf_lr | roc_auc | 0.020 | [-0.040, 0.083] | no |
