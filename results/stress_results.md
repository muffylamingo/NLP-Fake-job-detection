Thresholds were chosen on EMSCAD validation and applied unchanged. Stress set: 305 postings, 50% fraud; EMSCAD test: ~4.5% fraud.
Columns marked * (F1) depend on class prevalence and are NOT comparable between the two sets; judge H3 by recall, false-alarm rate and ROC-AUC (CLAUDE.md rule 13). m2_meta is expected to fail by design: stress-set metadata is independent of the label (rule 14).

| model | threshold | test_recall | stress_recall | stress_recall_95ci | recall_drop | test_false_alarm | stress_false_alarm | stress_false_alarm_95ci | test_roc_auc | stress_roc_auc | stress_roc_auc_95ci | test_f1* | stress_f1* | stress_f1_95ci* | f1_drop* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m1_tfidf_lr | 0.618 | 0.626 | 0.085 | [0.046, 0.132] | 0.541 | 0.001 | 0.013 | [0.000, 0.033] | 0.966 | 0.630 | [0.573, 0.689] | 0.761 | 0.155 | [0.087, 0.230] | 0.607 |
| m2_meta | 0.738 | 0.486 | 0.105 | [0.062, 0.157] | 0.381 | 0.045 | 0.105 | [0.059, 0.158] | 0.876 | 0.502 | [0.436, 0.567] | 0.398 | 0.173 | [0.106, 0.250] | 0.225 |
| m3_distilbert | 0.881 | 0.664 | 0.137 | [0.086, 0.197] | 0.526 | 0.004 | 0.020 | [0.000, 0.046] | 0.970 | 0.610 | [0.550, 0.674] | 0.755 | 0.237 | [0.154, 0.325] | 0.518 |
| m4_distilbert_meta | 0.751 | 0.720 | 0.235 | [0.169, 0.309] | 0.484 | 0.006 | 0.020 | [0.000, 0.046] | 0.972 | 0.651 | [0.589, 0.710] | 0.782 | 0.375 | [0.286, 0.464] | 0.407 |
| m3_roberta | 0.031 | 0.710 | 0.196 | [0.137, 0.263] | 0.514 | 0.010 | 0.066 | [0.033, 0.105] | 0.968 | 0.571 | [0.509, 0.634] | 0.741 | 0.311 | [0.227, 0.398] | 0.431 |
