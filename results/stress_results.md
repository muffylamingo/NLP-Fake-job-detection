Thresholds were chosen on EMSCAD validation and applied unchanged. Stress set: 304 postings, 50% fraud; EMSCAD test: ~4.5% fraud.
Columns marked * (F1) depend on class prevalence and are NOT comparable between the two sets; judge H3 by recall, false-alarm rate and ROC-AUC (CLAUDE.md rule 13). m2_meta is expected to fail by design: stress-set metadata is independent of the label (rule 14).

| model | threshold | test_recall | stress_recall | stress_recall_95ci | recall_drop | test_false_alarm | stress_false_alarm | stress_false_alarm_95ci | test_roc_auc | stress_roc_auc | stress_roc_auc_95ci | test_f1* | stress_f1* | stress_f1_95ci* | f1_drop* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m1_tfidf_lr | 0.618 | 0.626 | 0.086 | [0.044, 0.132] | 0.541 | 0.001 | 0.013 | [0.000, 0.033] | 0.966 | 0.633 | [0.576, 0.694] | 0.761 | 0.156 | [0.084, 0.231] | 0.606 |
| m2_meta | 0.738 | 0.486 | 0.105 | [0.058, 0.156] | 0.381 | 0.045 | 0.105 | [0.059, 0.158] | 0.876 | 0.504 | [0.440, 0.569] | 0.398 | 0.174 | [0.099, 0.250] | 0.225 |
| m3_distilbert | 0.881 | 0.664 | 0.138 | [0.086, 0.196] | 0.525 | 0.004 | 0.020 | [0.000, 0.046] | 0.970 | 0.613 | [0.553, 0.673] | 0.755 | 0.239 | [0.155, 0.322] | 0.517 |
| m4_distilbert_meta | 0.751 | 0.720 | 0.237 | [0.168, 0.309] | 0.483 | 0.006 | 0.020 | [0.000, 0.046] | 0.972 | 0.654 | [0.593, 0.712] | 0.782 | 0.377 | [0.284, 0.465] | 0.405 |
| m3_roberta | 0.031 | 0.710 | 0.197 | [0.135, 0.259] | 0.513 | 0.010 | 0.066 | [0.033, 0.105] | 0.968 | 0.574 | [0.510, 0.636] | 0.741 | 0.312 | [0.226, 0.395] | 0.429 |
| m3_distilbert_lora | 0.473 | 0.654 | 0.217 | [0.155, 0.282] | 0.437 | 0.004 | 0.033 | [0.007, 0.066] | 0.974 | 0.679 | [0.619, 0.737] | 0.757 | 0.347 | [0.262, 0.432] | 0.409 |
