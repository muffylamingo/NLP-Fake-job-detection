# Paired bootstrap comparisons (test set)

Difference A - B computed on the SAME 1000 resamples of the test set, each model at its own validation threshold. Significant = the 95% CI excludes 0.

| A | B | f1_diff | f1_diff_95ci | f1_significant | pr_auc_diff | pr_auc_diff_95ci | pr_auc_significant |
|---|---|---|---|---|---|---|---|
| m1_tfidf_lr | m1_tfidf_lr_noweight | 0.018 | [-0.025, 0.057] | no | 0.012 | [0.001, 0.025] | yes |
| m1_tfidf_lr_oversample | m1_tfidf_lr | 0.003 | [-0.036, 0.045] | no | 0.009 | [0.002, 0.016] | yes |
| m1_tfidf_lr | m2_meta | 0.360 | [0.253, 0.458] | yes | 0.498 | [0.396, 0.590] | yes |
