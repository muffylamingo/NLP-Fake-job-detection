M1 (TF-IDF + logistic regression) coefficients. Positive = pushes towards fraudulent.

| rank | fraud_ngram | fraud_coef | legit_ngram | legit_coef |
|---|---|---|---|---|
| 1 | link url | 3.181 | our | -2.714 |
| 2 | assistant | 3.112 | company_profile | -2.494 |
| 3 | data entry | 2.660 | web | -1.880 |
| 4 | using below | 2.584 | digital | -1.828 |
| 5 | below link | 2.583 | english | -1.814 |
| 6 | apply using | 2.399 | companies | -1.720 |
| 7 | administrative | 2.376 | clients | -1.689 |
| 8 | earn | 2.320 | growing | -1.621 |
| 9 | link | 2.318 | client | -1.583 |
| 10 | phone | 2.277 | building | -1.561 |
| 11 | description apply | 2.193 | our clients | -1.547 |
| 12 | title | 2.160 | it | -1.541 |
| 13 | money | 2.087 | of our | -1.535 |
| 14 | description | 2.040 | team | -1.524 |
| 15 | per | 1.935 | based | -1.492 |
| 16 | entry | 1.902 | mobile | -1.470 |
| 17 | receptionist | 1.885 | re | -1.414 |
| 18 | clerk | 1.862 | media | -1.387 |
| 19 | high school | 1.802 | that | -1.365 |
| 20 | email | 1.795 | we | -1.364 |

### Field-marker tokens

build_text() writes `[TITLE] ... [COMPANY_PROFILE] ...`; the tokenizer keeps the marker words. A strongly negative `company_profile` means the model rewards the mere presence of a company profile, i.e. it reads metadata through the text.

| marker token | coef | rank (1 = most fraudulent) | of |
|---|---|---|---|
| title | 2.160 | 12 | 100000 |
| company_profile | -2.494 | 99999 | 100000 |
| description | 2.040 | 14 | 100000 |
| requirements | 1.327 | 59 | 100000 |
| benefits | 1.112 | 95 | 100000 |

### Words that describe modern scam mechanisms

How much weight M1 gives to words that name the mechanism of the stress-set scam types (out of 100000 n-grams). Small or missing weights mean the model never learned these cues.

| scam-mechanism word | in vocabulary | coef | rank (1 = most fraudulent) |
|---|---|---|---|
| fee | yes | 0.457 | 1258 |
| deposit | yes | 0.163 | 6823 |
| upfront | yes | 0.150 | 7451 |
| refund | no | nan | - |
| cheque | no | nan | - |
| check | yes | -0.237 | 97762 |
| gift cards | no | nan | - |
| passport | yes | -0.159 | 95294 |
| social security | yes | -0.037 | 60985 |
| bank account | yes | -0.008 | 18420 |
| telegram | no | nan | - |
| whatsapp | yes | -0.046 | 69041 |
| crypto | yes | -0.029 | 49384 |
| usdt | no | nan | - |
| commission | yes | 0.198 | 5617 |
| parcels | yes | -0.084 | 86452 |
| reship | no | nan | - |
