# Stress set: the least suspicious scam of each type

For each modern scam type, the posting with the lowest m4_distilbert_meta probability (threshold 0.751). M1 words show what the 2012-2014 model reacts to in a modern scam.

## fake_check: ST-062 — Temporary Event Logistics Coordinator
m4_distilbert_meta prob 0.000, M1 prob 0.347

> [TITLE] Temporary Event Logistics Coordinator [COMPANY_PROFILE] Bellmont Events organises corporate conferences, product launches and trade shows. [DESCRIPTION] Bellmont Events needs a temporary Event Logistics Coordinator for a three-month conference season. You will help coordinate venues, catering, transport and signage for several corporate events. The position requires an event management certification. Our team works on the move, so all onboarding happens online, and your manager will contact you by email and text message. Coordinators are responsible for paying several small suppliers o

- M1 towards fraud: `email` (+0.13), `money` (+0.10), `phone` (+0.08), `coordinator` (+0.08), `per` (+0.07), `and phone` (+0.06)
- M1 towards legit: `temporary` (-0.05), `companies` (-0.05), `clients` (-0.04), `by` (-0.04), `our` (-0.04), `company_profile` (-0.04)

## fake_recruiter: ST-151 — Remote Engineering Manager
m4_distilbert_meta prob 0.000, M1 prob 0.094

> [TITLE] Remote Engineering Manager [COMPANY_PROFILE] Halvard Technical Search finds senior engineering talent for technology companies. [DESCRIPTION] Halvard Technical Search is recruiting a Remote Engineering Manager for one of the best-known technology companies in the world. The role leads a team of fifteen engineers working on cloud infrastructure. The compensation package is outstanding and includes a substantial equity grant. Our client wants a discreet process, so interviews are conducted by our senior partner on Telegram. Successful candidates will receive an offer letter through our a

- M1 towards fraud: `engineering` (+0.12), `compensation package` (+0.07), `engineering manager` (+0.05), `package` (+0.05), `copies` (+0.04), `fee` (+0.04)
- M1 towards legit: `our` (-0.12), `search` (-0.11), `companies` (-0.11), `cloud` (-0.07), `agency` (-0.06), `client` (-0.06)

## identity_harvest: ST-121 — Part-Time Remote Research Assistant
m4_distilbert_meta prob 0.000, M1 prob 0.384

> [TITLE] Part-Time Remote Research Assistant [COMPANY_PROFILE] Ellery Bloom Insights is a market research firm conducting surveys for consumer brands and universities. [DESCRIPTION] Ellery Bloom Insights is looking for part-time remote Research Assistants to help with online survey projects. You will test survey links, clean response data and summarise results in spreadsheets. Hours are flexible, and most assistants work 10 to 15 hours per week. Before we can give you access to our research platform, you must complete our researcher registration. Registration requires your full name, date of bi

- M1 towards fraud: `assistant` (+0.19), `part time` (+0.18), `per` (+0.16), `work from` (+0.11), `from home` (+0.11), `full name` (+0.08)
- M1 towards legit: `our` (-0.09), `research` (-0.07), `firm` (-0.06), `date` (-0.06), `university` (-0.05), `insights` (-0.05)

## messaging_app_interview: ST-088 — Dental Office Receptionist
m4_distilbert_meta prob 0.000, M1 prob 0.347

> [TITLE] Dental Office Receptionist [COMPANY_PROFILE] Brookfield Family Dental is a modern dental practice offering general, cosmetic and children's dentistry. [DESCRIPTION] Brookfield Family Dental is looking for a friendly and organised Dental Office Receptionist to join our team. You will greet patients, manage appointment bookings, answer phone calls and handle basic billing. Our practice manager is very busy with patients during the day, so we have moved our first interviews to WhatsApp. After you apply, our practice manager will send you a message with interview questions. You can reply w

- M1 towards fraud: `receptionist` (+0.23), `phone` (+0.14), `link` (+0.13), `reception` (+0.08), `practice` (+0.08), `send` (+0.08)
- M1 towards legit: `our` (-0.12), `team` (-0.05), `the day` (-0.05), `previous` (-0.05), `new` (-0.05), `company_profile` (-0.04)

## reshipping: ST-028 — Warehouse Assistant - Satellite Receiving
m4_distilbert_meta prob 0.000, M1 prob 0.278

> [TITLE] Warehouse Assistant - Satellite Receiving [COMPANY_PROFILE] Nordcrest Distribution operates a network of satellite receiving points for our cross-border e-commerce clients. [DESCRIPTION] Nordcrest Distribution is recruiting Warehouse Assistants for its satellite receiving network. Instead of travelling to a large warehouse, assistants receive inbound packages at their own address within their city, inspect them and forward them to our hub using our labels. This model allows us to serve customers faster and gives our assistants a full-time position close to home. You will receive daily 

- M1 towards fraud: `assistant` (+0.19), `high school` (+0.12), `requirements high` (+0.09), `email` (+0.08), `home` (+0.07), `assistants` (+0.06)
- M1 towards legit: `warehouse` (-0.14), `our` (-0.12), `satellite` (-0.06), `clients` (-0.06), `lift` (-0.05), `company_profile` (-0.05)

## task_scam: ST-020 — Brand Visibility Specialist
m4_distilbert_meta prob 0.000, M1 prob 0.111

> [TITLE] Brand Visibility Specialist [COMPANY_PROFILE] Quillmark Analytics is a brand performance consultancy. We combine data science with a dedicated team of specialists to increase visibility for our clients' products across marketplaces and app stores. [DESCRIPTION] Quillmark is hiring Brand Visibility Specialists for our city office. Specialists execute visibility campaigns for clients by completing structured engagement tasks on our proprietary platform and documenting results for the account team. You will receive a base salary and task commission. Specialists maintain a campaign balance

- M1 towards fraud: `office` (+0.08), `master` (+0.06), `balance` (+0.05), `hiring` (+0.05), `to increase` (+0.03), `and` (+0.03)
- M1 towards legit: `our` (-0.11), `clients` (-0.09), `campaigns` (-0.08), `english` (-0.07), `our clients` (-0.06), `campaign` (-0.06)

## upfront_fee: ST-108 — Remote Software Testing Intern
m4_distilbert_meta prob 0.000, M1 prob 0.153

> [TITLE] Remote Software Testing Intern [COMPANY_PROFILE] Cobaltline Labs is a quality assurance company testing websites and mobile apps for start-ups and enterprises. [DESCRIPTION] Cobaltline Labs is offering remote internships in software testing for computer science and engineering students. Interns join real client projects and learn manual testing, test case design and bug reporting under the guidance of experienced QA engineers. The internship lasts three months and includes: - a structured onboarding course in software testing fundamentals, - weekly mentoring sessions with a senior test

- M1 towards fraud: `link` (+0.13), `computer` (+0.07), `engineering` (+0.07), `email` (+0.06), `fee` (+0.05), `apply` (+0.04)
- M1 towards legit: `testing` (-0.10), `client` (-0.09), `software` (-0.09), `internship` (-0.07), `mobile` (-0.05), `computer science` (-0.04)

## Summed over all stress-set scams (M1)

Average contribution per scam posting over 152 scams.

- Strongest pull towards legit: `our` (-0.09), `company_profile` (-0.03), `we` (-0.02), `is` (-0.02), `client` (-0.02), `by` (-0.01), `will` (-0.01), `are` (-0.01), `on` (-0.01), `you` (-0.01), `complete` (-0.01), `team` (-0.01), `first` (-0.01), `of` (-0.01), `remote` (-0.01)
- Strongest pull towards fraud: `assistant` (+0.06), `title` (+0.04), `part time` (+0.04), `and` (+0.04), `description` (+0.04), `your` (+0.03), `to` (+0.03), `per` (+0.02), `email` (+0.02), `home` (+0.02), `requirements` (+0.02), `send` (+0.02), `phone` (+0.02), `hiring` (+0.02), `work from` (+0.02)
