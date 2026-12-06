# Class-imbalance strategies (M1, test set)

Same TF-IDF + logistic regression; only the imbalance handling differs. PR-AUC is threshold-free and is in results_table.md.

| model | threshold | value | precision | recall | f1 |
|---|---|---|---|---|---|
| m1_tfidf_lr_noweight | default 0.5 | 0.500 | 1.000 | 0.159 | 0.274 |
| m1_tfidf_lr_noweight | tuned on val | 0.113 | 0.864 | 0.654 | 0.745 |
| m1_tfidf_lr | default 0.5 | 0.500 | 0.841 | 0.692 | 0.759 |
| m1_tfidf_lr | tuned on val | 0.618 | 0.971 | 0.626 | 0.761 |
| m1_tfidf_lr_oversample | default 0.5 | 0.500 | 0.866 | 0.664 | 0.751 |
| m1_tfidf_lr_oversample | tuned on val | 0.490 | 0.869 | 0.682 | 0.764 |
