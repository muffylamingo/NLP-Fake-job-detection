# Main results (EMSCAD test set, group-aware split)

Test set: 2383 postings, 107 fraudulent (random-classifier PR-AUC = 0.045). Precision/recall/F1 are for the fraud class at the threshold chosen on validation. 95% CIs: bootstrap, 1000 resamples. Accuracy is shown only to contrast with the majority baseline.

| model | threshold | precision | recall | f1 | f1_95ci | pr_auc | pr_auc_95ci | roc_auc | accuracy |
|---|---|---|---|---|---|---|---|---|---|
| m1_tfidf_lr_oversample | 0.490 | 0.869 | 0.682 | 0.764 | [0.696, 0.822] | 0.837 | [0.779, 0.888] | 0.969 | 0.981 |
| m1_tfidf_lr | 0.618 | 0.971 | 0.626 | 0.761 | [0.681, 0.826] | 0.829 | [0.769, 0.881] | 0.966 | 0.982 |
| m1_tfidf_lr_noweight | 0.113 | 0.864 | 0.654 | 0.745 | [0.671, 0.808] | 0.816 | [0.755, 0.873] | 0.961 | 0.980 |
| m2_meta | 0.738 | 0.338 | 0.486 | 0.398 | [0.324, 0.470] | 0.322 | [0.248, 0.420] | 0.876 | 0.934 |
| majority (always legit) | nan | 0.000 | 0.000 | 0.000 | - | 0.045 | - | 0.500 | 0.955 |
