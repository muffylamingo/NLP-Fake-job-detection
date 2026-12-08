# Error analysis: summary (Faz 8)

Written from `top_ngrams.md`, `error_samples.md`, `error_groups.md` and
`stress_error_samples.md` (all produced by `scripts/09_explain.py`). Every number below is
copied from those files.

1. **The text model learned job types, not scam mechanisms.** M1's strongest "fraud"
   n-grams are occupations and job vocabulary common among 2012–2014 scams (`assistant`,
   `data entry`, `administrative`, `receptionist`, `clerk`, `high school`, `earn`, `money`);
   its strongest "legit" n-grams are tech-company vocabulary (`our`, `web`, `digital`,
   `clients`, `team`, `mobile`). Words that name the mechanism of modern scams carry little
   or even the wrong weight: `fee` +0.457 (rank 1,258 of 100,000), `deposit` +0.163,
   `passport` −0.159, `check` −0.237, `whatsapp` −0.046, `crypto` −0.029; `telegram`,
   `usdt`, `cheque` and `reship` are not in the vocabulary at all.
2. **The "text-only" model partly reads metadata.** `build_text()` writes field markers such
   as `[COMPANY_PROFILE]`; the marker word `company_profile` is M1's second strongest "legit"
   feature (coef −2.49, rank 99,999 of 100,000), while `title` (+2.16) and `description`
   (+2.04) push towards fraud because they weigh more in short postings with empty fields.
   So part of M1's signal is "which fields are empty", the same shortcut M2 uses.
3. **Campaign templates still dominate.** Top fraud n-grams include `link url`, `using below`,
   `below link`, `apply using` and `description apply`, the boilerplate of a few repeated
   scam campaigns ("apply using below link [URL]"). The group-aware split keeps each campaign
   inside one split, so this does not leak into test, but the model spends much of its
   capacity on these templates.
4. **Missed frauds are short and look like ordinary postings.** 27 of the 107 test frauds are
   caught by none of M1, M3, M4. Their median input length is 157 words vs 380.5 for the
   caught frauds, and 37% state a salary vs 22.5% (`error_groups.md`). The most confident
   false negatives read like normal tech job ads (e.g. Android / iOS developer postings of a
   mobile software house, a UX designer, a quant analyst). Some of these may be label noise
   in EMSCAD; we cannot verify that.
5. **False positives share the scam job types.** The most confident false positives are
   legitimate reception, administrative, call-centre and work-from-home postings
   (`error_samples.md`): the same occupation shortcut as in point 1, applied to honest ads.
6. **Why modern scams slip through.** Over all stress-set scams, the strongest average pull
   towards "legit" comes from `our` (−0.09) and `company_profile` (−0.03): polished corporate
   wording ("our clients", "our team") and a filled-in company profile, which the stress set
   gives to scams and legit postings alike. The modern scam cues (deposits, crypto payouts,
   chat-app hiring, passport requests) are exactly the words point 1 shows the model never
   learned.
7. **The few modern scams that are caught confirm point 1.** Only 10 stress-set scams are
   flagged by all three text models (M1, M3, M4 at their validation thresholds): ST-026,
   ST-030, ST-033, ST-049, ST-054, ST-059, ST-074, ST-114, ST-116, ST-131. Nine of their ten
   titles contain "Assistant" or "Data Entry" (e.g. "Package Handling Assistant", "Remote Data
   Entry Operator"); the tenth is "Receiving Agent Needed ASAP". The models catch modern scams
   when they look like 2014 job types, not when they show a modern scam mechanism. (List
   computed from `stress_<run>.csv` and the thresholds in `results_table.csv`.)

**Caveat.** Points 1–3 and 6 describe M1 exactly (linear model). For the transformers we only
have three SHAP examples (`figures/shap_example_*.html`), which are illustrations, not a
systematic analysis.
