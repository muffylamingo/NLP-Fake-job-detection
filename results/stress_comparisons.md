Paired bootstrap on the stress set (A - B, same resampled postings).

| A | B | metric | diff | diff_95ci | significant |
|---|---|---|---|---|---|
| m3_distilbert | m1_tfidf_lr | recall | 0.052 | [0.006, 0.101] | yes |
| m3_distilbert | m1_tfidf_lr | roc_auc | -0.021 | [-0.081, 0.039] | no |
| m4_distilbert_meta | m3_distilbert | recall | 0.100 | [0.055, 0.152] | yes |
| m4_distilbert_meta | m3_distilbert | roc_auc | 0.040 | [0.009, 0.074] | yes |
| m3_roberta | m3_distilbert | recall | 0.060 | [0.013, 0.107] | yes |
| m3_roberta | m3_distilbert | roc_auc | -0.039 | [-0.087, 0.009] | no |
| m4_distilbert_meta | m1_tfidf_lr | recall | 0.152 | [0.093, 0.222] | yes |
| m4_distilbert_meta | m1_tfidf_lr | roc_auc | 0.019 | [-0.042, 0.083] | no |
| m3_distilbert_lora | m3_distilbert | recall | 0.080 | [0.035, 0.129] | yes |
| m3_distilbert_lora | m3_distilbert | roc_auc | 0.066 | [0.026, 0.107] | yes |
