# EDA summary (EMSCAD, raw file)

- Rows: 17880, columns: 18
- Exact duplicate postings on the five text fields: 1814

## Class distribution

| class | count | share |
|---|---|---|
| legitimate | 17014 | 0.952 |
| fraudulent | 866 | 0.048 |

Figure: `results/figures/eda_class_distribution.png`

## Missing-field rate by class

| field | legitimate | fraudulent | difference |
|---|---|---|---|
| company_profile | 0.160 | 0.678 | 0.518 |
| description | 0.000 | 0.001 | 0.001 |
| requirements | 0.149 | 0.178 | 0.028 |
| benefits | 0.402 | 0.420 | 0.018 |
| salary_range | 0.845 | 0.742 | -0.102 |
| department | 0.647 | 0.613 | -0.034 |
| employment_type | 0.190 | 0.278 | 0.088 |

Figure: `results/figures/eda_missing_fields.png`

## Binary flags (mean) by class

| flag | legitimate | fraudulent |
|---|---|---|
| has_company_logo | 0.819 | 0.327 |
| has_questions | 0.502 | 0.289 |
| telecommuting | 0.041 | 0.074 |

Figure: `results/figures/eda_binary_flags.png`

## Description length (characters)

| class | mean | 25% | 50% | 75% |
|---|---|---|---|---|
| legitimate | 1221.220 | 616 | 1027 | 1589 |
| fraudulent | 1154.835 | 462.500 | 844.500 | 1541 |

Figure: `results/figures/eda_text_length.png`

## Anonymised contact placeholders

| placeholder | share_legitimate | share_fraudulent | unique_hashes | max_fraud_posts_sharing_one_hash |
|---|---|---|---|---|
| URL | 0.315 | 0.308 | 1822 | 85 |
| EMAIL | 0.068 | 0.201 | 392 | 38 |
| PHONE | 0.026 | 0.091 | 159 | 24 |

## Top 20 words per class (stop words removed)

| rank | legitimate | fraudulent |
|---|---|---|
| 1 | experience | work |
| 2 | work | experience |
| 3 | team | skills |
| 4 | business | team |
| 5 | company | company |
| 6 | skills | time |
| 7 | new | service |
| 8 | customer | management |
| 9 | management | business |
| 10 | sales | customer |
| 11 | development | position |
| 12 | working | ability |
| 13 | services | data |
| 14 | time | engineering |
| 15 | service | project |
| 16 | years | services |
| 17 | people | required |
| 18 | marketing | industry |
| 19 | design | new |
| 20 | ability | solutions |

Figure: `results/figures/eda_top_words.png`

## Top 20 over-represented words per class (log ratio, total count >= 30)

| rank | fraud_word | fraud_log_ratio | fraud_count | legit_word | legit_log_ratio |
|---|---|---|---|---|---|
| 1 | aker | 8.232 | 166 | tidewater | -4.079 |
| 2 | subsea | 8.171 | 156 | european | -3.969 |
| 3 | accion | 7.432 | 74 | game | -3.812 |
| 4 | novation | 7.225 | 60 | asia | -3.789 |
| 5 | overviewaker | 7.103 | 53 | awesome | -3.727 |
| 6 | recruitng | 6.899 | 43 | greece | -3.686 |
| 7 | makeing | 6.899 | 43 | abroad | -3.678 |
| 8 | fiit | 6.899 | 43 | athens | -3.523 |
| 9 | onlyclick | 6.876 | 42 | berlin | -3.507 |
| 10 | expro | 6.828 | 40 | olds | -3.498 |
| 11 | candidatescontinued | 6.698 | 35 | tefl | -3.496 |
| 12 | anyperkrelocation | 6.698 | 35 | tesol | -3.491 |
| 13 | bonues | 6.698 | 35 | novitex | -3.480 |
| 14 | scientifically | 6.698 | 35 | celta | -3.479 |
| 15 | aecom | 6.698 | 35 | valor | -3.435 |
| 16 | gary | 6.032 | 36 | institute | -3.350 |
| 17 | typist | 5.660 | 50 | interactive | -3.339 |
| 18 | netgear | 5.599 | 35 | turned | -3.328 |
| 19 | tenured | 5.599 | 35 | reimbursedexcellent | -3.327 |
| 20 | lawson | 5.176 | 54 | vend | -3.319 |

Figure: `results/figures/eda_distinctive_words.png`
