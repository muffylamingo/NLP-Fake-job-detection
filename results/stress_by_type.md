Share of postings flagged as fraud, per type. Scam types: higher is better (detection rate). Legit categories: lower is better (false-alarm rate).

| group | type | n | measure | m1_tfidf_lr | m2_meta | m3_distilbert | m4_distilbert_meta | m3_roberta | m3_distilbert_lora |
|---|---|---|---|---|---|---|---|---|---|
| scam type | task_scam | 22 | detected | 0.045 | 0.136 | 0.045 | 0.227 | 0.045 | 0.227 |
| scam type | reshipping | 22 | detected | 0.136 | 0.182 | 0.227 | 0.318 | 0.273 | 0.182 |
| scam type | fake_check | 22 | detected | 0.182 | 0.136 | 0.227 | 0.364 | 0.364 | 0.318 |
| scam type | messaging_app_interview | 22 | detected | 0.045 | 0.045 | 0.045 | 0.136 | 0.182 | 0.091 |
| scam type | upfront_fee | 22 | detected | 0.000 | 0.045 | 0.000 | 0.091 | 0.045 | 0.045 |
| scam type | identity_harvest | 22 | detected | 0.136 | 0.136 | 0.364 | 0.409 | 0.455 | 0.409 |
| scam type | fake_recruiter | 20 | detected | 0.050 | 0.050 | 0.050 | 0.100 | 0.000 | 0.250 |
| legit category | software | 19 | false alarm | 0.000 | 0.105 | 0.000 | 0.000 | 0.000 | 0.000 |
| legit category | healthcare | 19 | false alarm | 0.053 | 0.263 | 0.053 | 0.053 | 0.263 | 0.105 |
| legit category | retail | 19 | false alarm | 0.000 | 0.105 | 0.053 | 0.053 | 0.053 | 0.053 |
| legit category | logistics | 19 | false alarm | 0.000 | 0.105 | 0.000 | 0.000 | 0.000 | 0.000 |
| legit category | education | 19 | false alarm | 0.000 | 0.158 | 0.000 | 0.000 | 0.000 | 0.000 |
| legit category | customer_support_remote | 19 | false alarm | 0.053 | 0.000 | 0.000 | 0.000 | 0.053 | 0.000 |
| legit category | internship | 19 | false alarm | 0.000 | 0.105 | 0.000 | 0.000 | 0.000 | 0.000 |
| legit category | part_time | 19 | false alarm | 0.000 | 0.000 | 0.053 | 0.053 | 0.158 | 0.105 |
