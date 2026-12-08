# Detecting Fraudulent Job Postings with Transformer Models: Can Detectors Trained on Past Scams Catch Today's?

**Mustafa Yusuf Özkan (22091000281)** · Natural Language Processing · December 2026
Code and data: https://github.com/muffylamingo/NLP-Fake-job-detection

> Draft. Every number is copied from a file under `results/` (file named in brackets).
> `[TODO]` marks items that must be filled in before submission.
> [TODO: adapt section order and length to the course's report template.]

---

## Abstract

Fake job postings are used to steal money and personal data from job seekers, and platforms
need automatic screening. We compare a TF-IDF + logistic-regression baseline, a metadata-only
gradient-boosting model, fine-tuned DistilBERT and RoBERTa, and a DistilBERT model that also
reads the metadata, on the Employment Scam Aegean Dataset (EMSCAD). Many EMSCAD scams are
near-copies of one another, so we split the data by near-duplicate group. Under this
leakage-free split, all text models reach a fraud-class F1 between 0.741 and 0.782 on the
test set, and none differs significantly from the TF-IDF baseline (paired bootstrap). A
control experiment shows that a random split inflates F1 by 0.047, and that the model finds
every scam with a near-copy in training (recall 1.000) but only 56.7% of the others. To test
whether detectors trained on 2012–2014 data recognise today's scams, we built a controlled
synthetic stress-test set of 304 postings in which metadata is independent of the label.
Recall falls from 0.626–0.720 to 0.086–0.237 and ROC-AUC from about 0.97 to 0.57–0.65. The
explanations of the linear model show why: it learned which job types were scammed in 2014
(data entry, administrative assistant), not how scams work. Words such as *passport*,
*WhatsApp* or *crypto* even point towards "legitimate". We release the code, the stress set
and an explainable Gradio demo.

---

## 1. Introduction

Online recruitment fraud (ORF) uses fake job postings to collect personal data (identity
documents, bank details) or to make applicants pay "training fees", equipment or other
advance payments [1]. Platforms receive far more postings than they can review by hand, so
automatic screening is needed. Published detectors trained on EMSCAD [1, 2] report F1 scores
around 0.93–0.94 [3, 5]. Two questions remain open. Do these scores hold when evaluation
avoids near-duplicate leakage and uses imbalance-aware metrics? And do detectors trained on
postings from 2012–2014 still work on the scams of today, which use crypto payouts,
messaging-app interviews and fake recruiters?

**Contributions.**

1. **Leakage-aware evaluation.** We show that EMSCAD contains many near-duplicate scam
   "campaigns". We evaluate on a group-aware split, report fraud-class metrics with
   bootstrap confidence intervals and paired tests, and quantify the inflation caused by a
   random split with a control experiment.
2. **Modern stress test.** We build a synthetic stress-test set of present-day scam types and
   legitimate postings in which metadata is independent of the label by construction. We
   measure how far models trained on 2012–2014 data fall.
3. **Shortcut and error analysis with an explainable demo.** We compare text, metadata and
   combined models, inspect what the linear model actually learned, and deliver a Gradio demo
   that shows the phrases behind each decision.

**Hypotheses** (from the proposal). H1: transformer models outperform the TF-IDF baseline in
fraud-class F1 and PR-AUC. H2: metadata alone is a surprisingly strong predictor, revealing
shortcut features. H3: all models lose performance on the modern stress-test set, and the drop
is smaller for transformer models than for the TF-IDF baseline.

## 2. Related Work

**Problem definition and dataset.** Vidros et al. [1] characterised online recruitment fraud
and released EMSCAD: 17,880 job ads from a real applicant tracking system, 866 of them
fraudulent. They evaluated bag-of-words representations with classical classifiers. The
Kaggle distribution [2] is the version used here.

**Classical and ensemble approaches.** Lal et al. [3] proposed ORFDetector, an ensemble
reporting an average F1 of 94% on EMSCAD. Ullah and Jamjoom [4] built an ensemble-based
framework for detecting and preventing recruitment fraud and compared several classical
learners.

**Transformer approaches.** Taneja et al. [5] fine-tuned BERT [7] on EMSCAD (Fraud-BERT) and
reported an F1 of 0.93. Akram et al. [6] applied BERT and RoBERTa [9] with SMOTE [10]
oversampling, argued that existing benchmarks are outdated, and merged postings from several
sources.

**Evaluation under imbalance and explanation.** Saito and Rehmsmeier [11] show that
precision-recall analysis is more informative than ROC analysis on imbalanced data, which
motivates PR-AUC as our primary threshold-free metric. SHAP [12] provides token attributions
for non-linear models.

**Gap.** Most prior studies report a single random split, often with accuracy or averaged F1,
which is hard to interpret under a 95/5 class ratio (Section 5.3). Few separate the
contribution of text from that of metadata. How a model trained on the original benchmark
behaves on present-day scams has received little controlled evaluation.

## 3. Data

**EMSCAD.** 17,880 postings, 18 columns, 866 fraudulent (4.8%) [`eda_summary.md`]. Each
posting has five text fields (title, company profile, description, requirements, benefits) and
structured metadata (company logo, screening questions, telecommuting, salary range,
employment type, required experience and education).

**Exploratory findings** [`eda_summary.md`, `figures/eda_*.png`].

- The company profile is missing in 67.8% of fraudulent vs 16.0% of legitimate postings.
- A company logo is present in 32.7% of fraudulent vs 81.9% of legitimate postings.
  Metadata is therefore highly predictive, which motivates the shortcut analysis.
- EMSCAD anonymised contact details as hashed placeholders (`#EMAIL_<hash>#` and similar).
  The same hash recurs across many scams: one e-mail hash appears in 38 fraudulent postings
  and one URL hash in 85. Kept as tokens, these hashes would act as fraudster fingerprints.
  We map them to generic `[EMAIL]`, `[PHONE]` and `[URL]` tokens.

**Preprocessing** [`split_report.md`].

- **Text.** HTML is unescaped and removed, URLs and placeholders are normalised, and the five
  fields are concatenated in a fixed order with field markers (`[TITLE] … [DESCRIPTION] …`),
  so that title and company profile always fit in the 512-token window.
- **Exact duplicates.** 2,006 exact duplicates of the cleaned text are removed, leaving 15,874
  postings, 713 fraudulent. (The raw file contains 1,814 exact duplicates on the five
  original fields; normalising placeholders reveals more.)
- **Near-duplicate groups.** Postings with TF-IDF cosine similarity > 0.8 are linked, and
  connected components form groups (10,775 groups, the largest with 221 postings). 44.3% of
  fraudulent postings belong to a multi-posting group, i.e. a scam campaign.

**Split.** We deviate from the proposal's plain stratified split. The main split is a
stratified, group-aware 70/15/15 split (StratifiedGroupKFold, 20 folds, seed 42), so that each
campaign lies entirely in one part.

| part | postings | fraudulent |
|---|---|---|
| train | 11,112 | 499 |
| validation | 2,379 | 107 |
| test | 2,383 | 107 |

With a plain random split, 37.4% of test frauds have a near-copy (cosine > 0.8) in training;
with the group-aware split, 0% do [`split_report.md`]. The random split is kept only for the
control experiment (Section 5.3).

## 4. Method

### 4.1 Models

| ID | Model | Input |
|---|---|---|
| M1 | TF-IDF (word 1–2-grams, min_df 2, 100k features, sublinear tf) + logistic regression | text |
| M2 | Histogram gradient boosting | metadata only |
| M3 | Fine-tuned DistilBERT [8] and RoBERTa-base [9] | text |
| M4 | DistilBERT with metadata serialised as text and prepended (`[LOGO] no [SALARY] given …`) | text + metadata |

M2's features are the binary flags, salary given, empty company profile / requirements /
benefits, description length and one-hot employment type, experience and education. The last
four go slightly beyond the proposal's list and describe presence or length only, not content.

**Transformer training** (same for all): 3 epochs, AdamW, learning rate 2×10⁻⁵, batch size 16,
weight decay 0.01, maximum length 512 tokens, fp16, seed 42. We use class-weighted cross
entropy with fraud weight √(neg/pos) = √(10,613/499) ≈ 4.61. The proposal estimated ≈4.4
before duplicate removal. The checkpoint with the best validation PR-AUC is kept. Training
ran offline on one RTX 4060 Laptop GPU; remote "hub kernels" of the transformers library were
disabled for reproducibility.

### 4.2 Class imbalance and thresholds

For M1 we compare no weighting, class-weighted loss (`balanced`) and random oversampling
(imblearn pipeline, training folds only). For every model, the decision threshold that
maximises F1 on the validation set is applied unchanged to the test set and the stress set.

### 4.3 Evaluation

- **Metrics.** Fraud-class precision, recall and F1. PR-AUC is the primary threshold-free
  metric (random baseline = prevalence = 0.045 on the test set); ROC-AUC is secondary.
  Accuracy is shown only next to the majority baseline.
- **Uncertainty.** 95% bootstrap confidence intervals (1,000 resamples). Paired bootstrap
  tests compare models on the same resampled postings; a difference is called significant
  when its 95% interval excludes 0.

### 4.4 Modern stress-test set

[`data/stress_test/README.md`, `PROMPT_TEMPLATE.md`]

- **Contents.** Seven present-day scam types (task scams with crypto payouts, reshipping,
  fake cheques, messaging-app interviews, upfront fees, identity harvesting, fake recruiters;
  22 postings each) and eight legitimate categories (software, healthcare, retail, logistics,
  education, remote customer support, internships, part-time; 19 each).
- **Generation.** All postings were written by one LLM (Claude Opus 5.5, December 2026) from a
  single prompt template, with fictional companies and `[EMAIL]/[PHONE]/[URL]` placeholders.
  The template asks for subtle, professional scams and for legitimate postings with
  scam-like surface cues ("urgent hiring", "no experience needed").
- **Metadata independent of the label by construction.** The writer did not choose metadata.
  A script drew every posting's metadata (logo, salary given, remote, screening questions,
  empty fields, employment type, experience, education, length bucket) so that both classes
  receive the same multiset of values. Examples: logo 0.500 / 0.500, remote 0.401 / 0.408,
  mean description length 600 / 611 characters (legit / fraud).
- **Checks.** Automatic checks verify keys, metadata, length and the absence of real contact
  details. No stress posting exceeds TF-IDF cosine 0.21 with another or 0.17 with any EMSCAD
  posting.
- **Review.** A stratified random sample of 45 postings (3 per type) was reviewed by the
  author, with a second LLM as an additional checker. All 154 scams were also screened for a
  visible scam mechanism. Two scams whose label the text did not support were deleted (no
  postings were edited after predictions had been computed). **Final set: 304 postings,
  152 fraudulent** [`review_log.md`].
  [TODO: if the author finishes reading all postings before submission, write "all 304
  postings were manually reviewed"; otherwise keep the sample description.]

Because the stress set is 50% fraudulent and the EMSCAD test set 4.5%, precision, F1 and
PR-AUC are not comparable across the two sets. H3 is judged by recall, false-alarm rate (share
of legitimate postings flagged) and ROC-AUC.

### 4.5 Explainability

For M1 the contribution of an n-gram to the log-odds is exactly its TF-IDF value times its
coefficient (verified in `tests/test_explain.py`). For DistilBERT we compute SHAP [12]
attributions for three stress-set examples.

## 5. Experiments and Results

### 5.1 Main results (Table 1)

[`results_table.md`] EMSCAD test set: 2,383 postings, 107 fraudulent. Thresholds were chosen
on validation; 95% bootstrap CIs are in brackets.

| Model | Precision | Recall | F1 [95% CI] | PR-AUC [95% CI] | ROC-AUC |
|---|---|---|---|---|---|
| M1 TF-IDF + LR, oversampling | 0.869 | 0.682 | 0.764 [0.696, 0.822] | **0.837** [0.779, 0.888] | 0.969 |
| M1 TF-IDF + LR, class weight | 0.971 | 0.626 | 0.761 [0.681, 0.826] | 0.829 [0.769, 0.881] | 0.966 |
| M4 DistilBERT + metadata | 0.856 | **0.720** | **0.782** [0.720, 0.836] | 0.827 [0.764, 0.882] | 0.972 |
| M1 TF-IDF + LR, no weighting | 0.864 | 0.654 | 0.745 [0.671, 0.808] | 0.816 [0.755, 0.873] | 0.961 |
| M3 DistilBERT | 0.877 | 0.664 | 0.755 [0.678, 0.820] | 0.810 [0.743, 0.868] | 0.970 |
| M3 RoBERTa | 0.776 | 0.710 | 0.741 [0.674, 0.802] | 0.757 [0.679, 0.833] | 0.968 |
| M2 metadata only | 0.338 | 0.486 | 0.398 [0.324, 0.470] | 0.322 [0.248, 0.420] | 0.876 |
| Majority (always legit) | 0.000 | 0.000 | 0.000 | 0.045 | 0.500 |

The majority baseline reaches 95.5% accuracy with F1 = 0; all text models reach 97.8–98.2%
accuracy, which is why accuracy is not used. The best model, M1 with oversampling, catches 73
of 107 frauds with 11 false alarms among 2,276 legitimate postings
[`figures/confusion_m1_tfidf_lr_oversample.png`]. PR curves: `figures/pr_curves.png`.

**Paired comparisons** [`comparisons.md`]:

| A − B | F1 difference [95% CI] | PR-AUC difference [95% CI] |
|---|---|---|
| M3 DistilBERT − M1 | −0.005 [−0.065, 0.057] | −0.016 [−0.068, 0.031] |
| M4 − M1 oversampling | +0.018 [−0.039, 0.080] | −0.009 [−0.053, 0.034] |
| RoBERTa − DistilBERT | −0.015 [−0.068, 0.040] | −0.054 [−0.113, −0.001] |
| M1 − M2 | +0.360 [0.253, 0.458] | +0.498 [0.396, 0.590] |

**H1: not supported.** No transformer is significantly better than the TF-IDF baseline in F1
or PR-AUC. RoBERTa has a significantly lower PR-AUC than DistilBERT. It was still improving at
the last epoch (validation PR-AUC 0.658 → 0.706 → 0.781) and its validation-selected threshold
is 0.031, which suggests under-training with our fixed, untuned schedule. [TODO: confirm the
epoch values from the training log if quoted; they are not in a results file.]

**Input length** [`length_analysis.md`]. 40.2% of test postings exceed 512 tokens and are
truncated for the transformers. Truncation does not explain the missing transformer advantage:

| | short (≤ 512 tokens, 63 frauds) | long (> 512 tokens, 44 frauds) |
|---|---|---|
| M1 oversampling, F1 | 0.708 | 0.846 |
| M3 DistilBERT, F1 | 0.648 | 0.900 |
| M4, F1 | 0.673 | 0.920 |

Transformers do better than M1 on the long postings and worse on the short ones (small
subsets; an observation, not a test).

### 5.2 Class imbalance (Table 2)

[`imbalance_table.md`, `comparisons.md`]

| M1 variant | F1 at threshold 0.5 | F1 at validation threshold | Recall at 0.5 |
|---|---|---|---|
| no weighting | 0.274 | 0.745 | 0.159 |
| class weight | 0.759 | 0.761 | 0.692 |
| oversampling | 0.751 | 0.764 | 0.664 |

Without any countermeasure, the default threshold finds only 15.9% of frauds. Threshold tuning
alone raises F1 from 0.274 to 0.745. Class weighting vs no weighting (+0.018 [−0.025, 0.057])
and oversampling vs class weighting (+0.003 [−0.036, 0.045]) do not differ significantly in
F1, while their PR-AUC gains are small but significant (+0.012 [0.001, 0.025] and
+0.009 [0.002, 0.016]). In this data, **threshold tuning is the decisive step**.

### 5.3 Leakage control and metric conventions

[`control_split.md`, `metric_conventions.md`]

**Random vs group-aware split.** The same M1 model reaches F1 0.808 [0.740, 0.864] on a random
split vs 0.761 [0.681, 0.826] on the group-aware split (+0.047; different test sets, so the
comparison is unpaired). The stronger evidence lies inside the random-split test set:

| Random-split test frauds | n | Recall | F1 |
|---|---|---|---|
| with a near-copy in training | 40 | 1.000 | 0.964 |
| without a near-copy | 67 | 0.567 | 0.691 |

Scores on a random split partly measure memorisation of scam campaigns.

**Metric conventions.** The same M1 predictions give fraud-class F1 0.764, macro F1 0.877,
weighted F1 0.980 and accuracy 0.981. The useless majority baseline already has weighted
F1 0.933. Published F1 values around 0.93 [3, 5] are therefore not comparable with ours unless
the averaging convention and the split are stated.

### 5.4 Text vs metadata ablation (Table 3)

[`results_table.md`, `comparisons.md`, `classical_val.md`]

| Input | Model | F1 | PR-AUC |
|---|---|---|---|
| text only | M1 TF-IDF + LR | 0.761 | 0.829 |
| text only | M3 DistilBERT | 0.755 | 0.810 |
| metadata only | M2 | 0.398 | 0.322 |
| text + metadata | M4 DistilBERT + metadata | 0.782 | 0.827 |

- **Metadata alone.** It is far above chance: PR-AUC 0.322 vs 0.045, ROC-AUC 0.876. M2 relies
  mostly on an empty company profile (validation PR-AUC drop 0.19 under permutation) and on a
  missing logo (0.14).
- **Text vs metadata.** Metadata is far weaker than text (M1 − M2 F1 +0.360 [0.253, 0.458]).
- **Adding metadata to text.** M4 − M3 is +0.026 F1 [−0.017, 0.071] and +0.016 PR-AUC
  [−0.004, 0.039], both not significant.
- **Caveat: field markers.** The "text-only" models are not fully free of metadata. The field
  marker `company_profile` is M1's second strongest "legitimate" feature (coefficient −2.49)
  [`top_ngrams.md`], so M1 partly learns whether the company profile is empty.
- **Verdict on H2: partially supported.** Metadata is a real shortcut signal, and it even
  leaks into the text models through field markers, but it is far from sufficient on its own.

### 5.5 Modern stress test (Table 4)

[`stress_results.md`, `stress_comparisons.md`, `stress_by_type.md`, `figures/stress_by_type.png`]
Stress set: 304 postings, 50% fraud. Thresholds come from EMSCAD validation.

| Model | Recall: test → stress [95% CI] | False-alarm rate: test → stress | ROC-AUC: test → stress [95% CI] |
|---|---|---|---|
| M1 TF-IDF + LR | 0.626 → 0.086 [0.044, 0.132] | 0.001 → 0.013 | 0.966 → 0.633 [0.576, 0.694] |
| M3 DistilBERT | 0.664 → 0.138 [0.086, 0.196] | 0.004 → 0.020 | 0.970 → 0.613 [0.553, 0.673] |
| M4 DistilBERT + metadata | 0.720 → 0.237 [0.168, 0.309] | 0.006 → 0.020 | 0.972 → 0.654 [0.593, 0.712] |
| M3 RoBERTa | 0.710 → 0.197 [0.135, 0.259] | 0.010 → 0.066 | 0.968 → 0.574 [0.510, 0.636] |
| M2 metadata only* | 0.486 → 0.105 | 0.045 → 0.105 | 0.876 → 0.504 |

\*M2's collapse is expected by design: stress-set metadata carries no label information.
F1 (prevalence-dependent, not comparable across sets) falls from 0.741–0.782 to 0.156–0.377.

A sanity check confirmed that the saved models reproduce their EMSCAD test predictions
exactly, so the drop comes from the data and not from the pipeline.

**Detection rate per scam type** (range over the five models) [`stress_by_type.md`]:

| Group | Scam type | Detection rate |
|---|---|---|
| rarely caught | upfront fee | 0.000–0.091 |
| rarely caught | fake recruiter | 0.000–0.100 |
| rarely caught | messaging-app interview | 0.045–0.182 |
| rarely caught | task scam | 0.045–0.227 |
| best caught | fake cheque | 0.136–0.364 |
| best caught | reshipping | 0.136–0.318 |
| best caught | identity harvesting | 0.136–0.455 |

False-alarm rates per legitimate category stay at or below 0.053 for M1, M3 and M4 (up to
0.263 for RoBERTa and M2 on healthcare).

**Paired comparisons on the stress set** [`stress_comparisons.md`]:

| A − B | Recall difference [95% CI] | ROC-AUC difference [95% CI] |
|---|---|---|
| M3 DistilBERT − M1 | +0.052 [0.006, 0.101] | −0.021 [−0.081, 0.039] |
| M4 − M3 | +0.100 [0.055, 0.152] | +0.040 [0.009, 0.074] |
| M4 − M1 | +0.152 [0.093, 0.222] | +0.019 [−0.042, 0.083] |

**H3, first part ("all models lose performance"): supported, strongly.** Models that catch
63–72% of 2012–2014 scams catch 9–24% of modern ones while still rarely flagging legitimate
postings. ROC-AUC near 0.6 shows that no threshold would fix this.

**H3, second part ("the drop is smaller for transformers"): partially supported.**
Transformers keep a significantly higher recall, but the gain is small (+0.052 for DistilBERT)
and their ranking ability (ROC-AUC) is not better than TF-IDF's. M4's advantage over M3 cannot
come from metadata, which is uninformative here; it more likely reflects run-to-run variation
between two separately trained models (one seed each).

## 6. Error Analysis

[`error_analysis.md`, `top_ngrams.md`, `figures/top_ngrams.png`, `error_samples.md`,
`error_groups.md`, `stress_error_samples.md`]

1. **The text model learned job types, not scam mechanisms.**
   - M1's strongest fraud n-grams are occupations common among 2012–2014 scams: *assistant*,
     *data entry*, *administrative*, *receptionist*, *clerk*, plus *earn* and *money*.
   - Its strongest legitimate n-grams are tech-company vocabulary: *our*, *web*, *digital*,
     *clients*, *team*.
   - Words naming modern scam mechanisms carry little or the wrong weight: *fee* +0.457
     (rank 1,258 of 100,000), *deposit* +0.163, *passport* −0.159, *check* −0.237,
     *whatsapp* −0.046, *crypto* −0.029.
   - *telegram*, *usdt*, *cheque* and *reship* are not in the vocabulary at all.
2. **Metadata leaks through field markers.** The marker word `company_profile` is the second
   strongest legitimate feature (−2.49). *title* (+2.16) and *description* (+2.04) push towards
   fraud because they weigh more in short postings with empty fields.
3. **Campaign templates.** Boilerplate of a few repeated scam campaigns (*link url*,
   *apply using*, *below link*) ranks among the top fraud n-grams. The group-aware split keeps
   these templates out of the test set, but they occupy much of the model.
4. **Missed EMSCAD frauds are short and look ordinary.**
   - 27 of 107 test frauds are caught by none of M1, M3 and M4.
   - Their median length is 157 words vs 380.5 for caught frauds, and 37.0% state a salary
     vs 22.5%.
   - The most confident misses read like normal tech ads (e.g. mobile developer postings);
     some may be label noise, which we cannot verify.
5. **False positives share the scam job types.** The most confident false alarms are genuine
   reception, administrative, call-centre and work-from-home postings.
6. **Modern scams look "legitimate" to the model.**
   - Over all stress-set scams, the strongest average pull towards legitimate comes from
     *our* (−0.09) and `company_profile` (−0.03): polished corporate wording and a filled-in
     profile.
   - The ten stress scams flagged by all three text models confirm point 1: nine of their ten
     titles contain "Assistant" or "Data Entry".

The SHAP examples for DistilBERT (`figures/shap_example_1–3.html`) are illustrations only, not
a systematic analysis.

## 7. Demo

`app/app.py` (Gradio) takes the five text fields and optional metadata, lets the user choose
M1, M3 or M4, and returns the fraud probability, the decision at the validation threshold and,
for M1, the phrases pushing towards each class, highlighted in the text. Every result carries
a note that the models were trained on 2012–2014 data and caught only 9–24% of modern scams in
our stress test. The examples include one modern scam that the models catch (ST-116), one they
miss (ST-002) and a scam-looking legitimate posting (ST-159).

## 8. Limitations

1. **Synthetic stress set.**
   - One LLM wrote all postings. Both classes share its style, which avoids a style difference
     between classes, but part of the drop may come from a style shift (polished, short texts:
     median 126 words vs 371 in EMSCAD [`length_analysis.md`]) rather than from new scam types.
     The higher detection of scam types that already existed in 2014 (identity harvesting,
     cheques) suggests that type novelty explains at least part of it.
   - The review covered a 45-posting sample plus a screen of all scams.
     [TODO: update if the full review is completed.]
2. **Single data source and period.** All training data come from one applicant tracking
   system, 2012–2014, English only.
3. **Truncation.** 40.2% of test postings exceed 512 tokens; the end of these postings is not
   seen by the transformers.
4. **No hyper-parameter search and one seed per transformer.** RoBERTa was probably
   under-trained, and differences between transformer runs (e.g. M4 vs M3) may partly be seed
   variance.
5. **Small test set.** Only 107 test frauds; hence the wide confidence intervals and our
   reliance on paired tests.
6. **Field markers.** The text models can read field emptiness through the markers, so the
   text/metadata separation is not perfectly clean.
7. **Possible label noise in EMSCAD,** suggested by some confidently missed "frauds".

## 9. Conclusion and Future Work

Under a leakage-free split, a TF-IDF + logistic-regression model is as good as fine-tuned
transformers on EMSCAD (F1 ≈ 0.76, PR-AUC ≈ 0.83), and random splits overstate performance
because scams come in near-duplicate campaigns. The more important result concerns time:
detectors trained on 2012–2014 postings miss 76–91% of present-day scams while still rarely
raising false alarms, because they learned which jobs were scammed back then rather than how
scams work. Transformers degrade only slightly less.

**Future work.**

- Collect real, recent labelled scam postings to confirm the stress-test result.
- Retrain without field markers to remove the metadata leak.
- Add mechanism-level features (payment requests, chat-app contact, requests for identity
  documents) or rationales.
- Use multiple seeds and modest hyper-parameter tuning for the transformers.
- Update the training data continuously as scam tactics change.

## References

[1] S. Vidros, C. Kolias, G. Kambourakis and L. Akoglu, "Automatic Detection of Online Recruitment Frauds: Characteristics, Methods, and a Public Dataset," *Future Internet*, vol. 9, no. 1, p. 6, 2017. doi:10.3390/fi9010006

[2] S. Bansal, "Real / Fake Job Posting Prediction," Kaggle dataset (EMSCAD), 2020. https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction

[3] S. Lal, R. Jiaswal, N. Sardana, A. Verma, A. Kaur and R. Mourya, "ORFDetector: Ensemble Learning Based Online Recruitment Fraud Detection," in *Proc. 12th Int. Conf. on Contemporary Computing (IC3)*, IEEE, 2019.

[4] Z. Ullah and M. Jamjoom, "A smart secured framework for detecting and averting online recruitment fraud using ensemble machine learning techniques," *PeerJ Computer Science*, 9:e1234, 2023. doi:10.7717/peerj-cs.1234

[5] K. Taneja, J. Vashishtha et al., "Fraud-BERT: transformer based context aware online recruitment fraud detection," *Discover Computing*, Springer, 2025. doi:10.1007/s10791-025-09502-8

[6] N. Akram, R. Irfan, A. S. Al-Shamayleh, A. Kousar, A. Qaddos, M. Imran and A. Akhunzada, "Online Recruitment Fraud (ORF) Detection Using Deep Learning Approaches," *IEEE Access*, 2024. doi:10.1109/ACCESS.2024.3435670

[7] J. Devlin, M.-W. Chang, K. Lee and K. Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," in *Proc. NAACL-HLT*, 2019.

[8] V. Sanh, L. Debut, J. Chaumond and T. Wolf, "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter," arXiv:1910.01108, 2019.

[9] Y. Liu et al., "RoBERTa: A Robustly Optimized BERT Pretraining Approach," arXiv:1907.11692, 2019.

[10] N. V. Chawla, K. W. Bowyer, L. O. Hall and W. P. Kegelmeyer, "SMOTE: Synthetic Minority Over-sampling Technique," *Journal of Artificial Intelligence Research*, vol. 16, pp. 321–357, 2002.

[11] T. Saito and M. Rehmsmeier, "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets," *PLoS ONE*, vol. 10, no. 3, e0118432, 2015.

[12] S. M. Lundberg and S.-I. Lee, "A Unified Approach to Interpreting Model Predictions," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2017.
