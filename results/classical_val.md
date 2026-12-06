# Classical models: VALIDATION results

Threshold = F1-maximising threshold on validation (`best_threshold`). `@0.5` columns use the default 0.5 threshold. Test results: see results_table.md.

| model | val_threshold | val_precision | val_recall | val_f1 | val_pr_auc | val_recall@0.5 | val_f1@0.5 |
|---|---|---|---|---|---|---|---|
| m1_tfidf_lr_noweight | 0.113 | 0.824 | 0.701 | 0.758 | 0.793 | 0.112 | 0.202 |
| m1_tfidf_lr | 0.618 | 0.959 | 0.664 | 0.785 | 0.822 | 0.738 | 0.763 |
| m1_tfidf_lr_oversample | 0.490 | 0.842 | 0.748 | 0.792 | 0.835 | 0.729 | 0.780 |
| m2_meta | 0.738 | 0.340 | 0.477 | 0.397 | 0.335 | 0.701 | 0.312 |
| m1_tfidf_lr_randomsplit (control, random split) | 0.665 | 0.910 | 0.757 | 0.827 | 0.870 | 0.832 | 0.798 |

## M2 permutation importance (validation, PR-AUC drop)

| feature | pr_auc_drop_mean | pr_auc_drop_std |
|---|---|---|
| company_profile_empty | 0.1915 | 0.0272 |
| has_company_logo | 0.1353 | 0.0282 |
| description_len | 0.0529 | 0.0158 |
| required_education_Bachelor's Degree | 0.0505 | 0.0179 |
| required_experience_Mid-Senior level | 0.0419 | 0.0165 |
| required_experience_Entry level | 0.0372 | 0.0123 |
| has_questions | 0.0347 | 0.0307 |
| salary_given | 0.0234 | 0.0051 |
| required_experience_Associate | 0.0224 | 0.0110 |
| required_education_Unknown | 0.0222 | 0.0084 |
| required_education_High School or equivalent | 0.0217 | 0.0117 |
| required_experience_Unknown | 0.0176 | 0.0076 |
