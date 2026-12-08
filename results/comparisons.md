# Paired bootstrap comparisons (test set)

Difference A - B computed on the SAME 1000 resamples of the test set, each model at its own validation threshold. Significant = the 95% CI excludes 0.

| A | B | f1_diff | f1_diff_95ci | f1_significant | pr_auc_diff | pr_auc_diff_95ci | pr_auc_significant |
|---|---|---|---|---|---|---|---|
| m1_tfidf_lr | m1_tfidf_lr_noweight | 0.018 | [-0.025, 0.057] | no | 0.012 | [0.001, 0.025] | yes |
| m1_tfidf_lr_oversample | m1_tfidf_lr | 0.003 | [-0.036, 0.045] | no | 0.009 | [0.002, 0.016] | yes |
| m1_tfidf_lr | m2_meta | 0.360 | [0.253, 0.458] | yes | 0.498 | [0.396, 0.590] | yes |
| m3_distilbert | m1_tfidf_lr | -0.005 | [-0.065, 0.057] | no | -0.016 | [-0.068, 0.031] | no |
| m4_distilbert_meta | m3_distilbert | 0.026 | [-0.017, 0.071] | no | 0.016 | [-0.004, 0.039] | no |
| m3_roberta | m3_distilbert | -0.015 | [-0.068, 0.040] | no | -0.054 | [-0.113, -0.001] | yes |
| m3_distilbert_lora | m3_distilbert | 0.000 | [-0.050, 0.054] | no | 0.017 | [-0.020, 0.053] | no |
| m4_distilbert_meta | m1_tfidf_lr_oversample | 0.018 | [-0.039, 0.080] | no | -0.009 | [-0.053, 0.034] | no |
