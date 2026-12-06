# Same predictions, different metric conventions

This project reports F1 of the fraud class. Averaged F1 (macro / weighted) and accuracy are dominated by the ~95% legitimate class, which is why numbers in the literature are not directly comparable unless the convention is stated.

| model | fraud_class_f1 (ours) | macro_f1 | weighted_f1 | accuracy |
|---|---|---|---|---|
| m1_tfidf_lr_oversample | 0.764 | 0.877 | 0.980 | 0.981 |
| majority (always legit) | 0.000 | 0.489 | 0.933 | 0.955 |
