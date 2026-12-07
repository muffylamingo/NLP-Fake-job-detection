# Stress-set generation prompt (one template for both classes)

Every batch in `raw/` was written by the same model (Claude Opus 5.5, `claude-opus-5-5`,
inside Claude Code, December 2026) from this single template. Only the `{...}` fields
change between batches. The metadata for each posting comes from `slots.csv`
(`scripts/07a_stress_slots.py`), never from the writer, so it is independent of the label.

---

```text
Write {n} job postings for an online job board, as a JSON array.

Class: {class}                       # "fraudulent" or "legitimate"
Type:  {type}                        # scam type or legit job category
What this type is: {type_description}

Hard rules
1. Each element has exactly these keys: title, company_profile, description,
   requirements, benefits, has_company_logo, salary_range, telecommuting,
   has_questions, employment_type, required_experience, required_education,
   fraudulent, scam_type.
2. Copy the metadata of posting i from slot i below WITHOUT changing it:
   has_company_logo, telecommuting, has_questions, employment_type,
   required_experience, required_education (empty = "").
   If salary_given = 1, write salary_range as "<min>-<max>" (numbers only,
   e.g. "32000-38000" yearly or "18-22" hourly); otherwise "".
   If company_profile_given / requirements_given / benefits_given = 0, that field is "".
   Make the text consistent with the slot (e.g. telecommuting = 0 means an on-site role).
3. Description length must match the slot's length bucket.
4. Company names are fictional; no real companies, people, brands or domains.
   Contact details are written only as [EMAIL], [PHONE] or [URL].
5. Write new text; do not copy or paraphrase postings from any dataset.
6. fraudulent = {label}; scam_type = "{scam_type}".

Realism rules (identical for both classes)
- Vary tone, length, structure and writing quality across the batch: some postings are
  polished corporate text, some are short and informal, a few have small typos.
- Fraudulent postings imitate real ones. Several should be subtle: professional wording,
  plausible company profile, the scam only visible in one or two details.
- Legitimate postings are not perfect either: some are terse, some say "urgent hiring"
  or "no experience needed", some are remote or omit salary, as real ads do.
- No two postings in the batch share a title or an opening sentence.

Slots:
{slots_table}
```

---

## Type descriptions

### Fraudulent (scam_type)
| type | description |
|---|---|
| task_scam | Paid "online tasks" (rating products, liking videos, app reviews, "order optimisation"). Commissions shown in a dashboard; the worker is later asked to deposit money to unlock task sets or withdraw earnings; payouts often in crypto (USDT); onboarding via a chat app. |
| reshipping | "Package inspector", "logistics coordinator", "quality control from home": receive parcels at home, inspect, relabel with prepaid labels and forward; paid per package. (The goods are bought with stolen cards.) |
| fake_check | Remote admin / assistant role. The company mails a check to buy "equipment from our approved vendor"; the worker deposits it and sends the remainder by transfer or gift cards before the check bounces. |
| messaging_app_interview | The whole hiring process happens by text on Telegram / WhatsApp / Signal with a "hiring manager"; instant offer without a call; later asks for personal data, purchases or fees. |
| upfront_fee | The job requires the candidate to pay first: training, certification, background check, starter kit, visa or work-permit processing, "refundable after the first month". |
| identity_harvest | "Data entry", "HR onboarding" or "payroll setup" that collects ID scans, social security / national ID numbers, date of birth and bank login or account details at the application stage. |
| fake_recruiter | Someone posing as a recruiter or headhunter for a (fictional) prestigious company; unusually high pay, vague duties, personal email or chat contact, pressure to move fast, often overseas relocation. |

### Legitimate (job category)
| type | description |
|---|---|
| software | Software engineering / data / QA / DevOps roles at product companies, agencies or startups. |
| healthcare | Nurses, care assistants, pharmacy technicians, medical receptionists, lab staff; on-site. |
| retail | Store associates, cashiers, shift supervisors, visual merchandisers; on-site. |
| logistics | Warehouse operatives, forklift drivers, delivery drivers, dispatchers, inventory clerks; on-site. |
| education | Teachers, tutors (in person or online), teaching assistants, curriculum designers. |
| customer_support_remote | Remote customer support / help-desk / chat support agents. |
| internship | Internships in any field (marketing, engineering, finance, design, research). |
| part_time | Part-time jobs in any field (cafes, tutoring, admin, events, campus jobs). |
