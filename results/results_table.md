# Main results (EMSCAD test set, group-aware split)

Test set: 2383 postings, 107 fraudulent (random-classifier PR-AUC = 0.045). Precision/recall/F1 are for the fraud class at the threshold chosen on validation. 95% CIs: bootstrap, 1000 resamples. Accuracy is shown only to contrast with the majority baseline.

| model | threshold | precision | recall | f1 | f1_95ci | pr_auc | pr_auc_95ci | roc_auc | accuracy |
|---|---|---|---|---|---|---|---|---|---|
| m1_tfidf_lr_oversample | 0.490 | 0.869 | 0.682 | 0.764 | [0.696, 0.822] | 0.837 | [0.779, 0.888] | 0.969 | 0.981 |
| m1_tfidf_lr | 0.618 | 0.971 | 0.626 | 0.761 | [0.681, 0.826] | 0.829 | [0.769, 0.881] | 0.966 | 0.982 |
| m3_distilbert_lora | 0.473 | 0.897 | 0.654 | 0.757 | [0.686, 0.821] | 0.828 | [0.762, 0.883] | 0.974 | 0.981 |
| m4_distilbert_meta | 0.751 | 0.856 | 0.720 | 0.782 | [0.720, 0.836] | 0.827 | [0.764, 0.882] | 0.972 | 0.982 |
| m1_tfidf_lr_noweight | 0.113 | 0.864 | 0.654 | 0.745 | [0.671, 0.808] | 0.816 | [0.755, 0.873] | 0.961 | 0.980 |
| m3_distilbert | 0.881 | 0.877 | 0.664 | 0.755 | [0.678, 0.820] | 0.810 | [0.743, 0.868] | 0.970 | 0.981 |
| m3_roberta | 0.031 | 0.776 | 0.710 | 0.741 | [0.674, 0.802] | 0.757 | [0.679, 0.833] | 0.968 | 0.978 |
| m2_meta | 0.738 | 0.338 | 0.486 | 0.398 | [0.324, 0.470] | 0.322 | [0.248, 0.420] | 0.876 | 0.934 |
| majority (always legit) | nan | 0.000 | 0.000 | 0.000 | - | 0.045 | - | 0.500 | 0.955 |
