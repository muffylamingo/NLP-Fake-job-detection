# Error samples: m4_distilbert_meta on the EMSCAD test set

Threshold (chosen on validation) = 0.751. Most confident errors first. Text = first 600 characters of the model input. M1 words = n-grams pushing M1 towards fraud (+) or legit (-).


## False negatives (fraud predicted as legit): 10 shown

### job_id 17830: m4_distilbert_meta prob 0.000, M1 prob 0.053
*logo no · company profile empty · type n/a*

> [LOGO] no [SALARY] not given [REMOTE] no [QUESTIONS] no [TYPE] unknown [TITLE] Android Developer [DESCRIPTION] inFullMobile Sp. z o.o. is a mobile software development house, specializing in the client side of mobile software for clients all around the globe. We are a young company, where you can make the difference, the company structure is horizontal so everyone has a say. We are looking for the best of the best JAVA developers, some out of the box thinking, the courage to get involved with the bleeding edge technologies and projects. [REQUIREMENTS] • A proven track record in Android / JAVA 

- M1 towards fraud: `phone` (+0.08), `standards` (+0.04), `the area` (+0.04), `to detail` (+0.03), `out of` (+0.03)
- M1 towards legit: `mobile` (-0.11), `android` (-0.07), `english` (-0.06), `software` (-0.06), `about` (-0.05)

### job_id 17612: m4_distilbert_meta prob 0.000, M1 prob 0.053
*logo no · company profile empty · type n/a*

> [LOGO] no [SALARY] not given [REMOTE] no [QUESTIONS] no [TYPE] unknown [TITLE] ObjC Developer [DESCRIPTION] inFullMobile sp. z o.o. is a mobile software development house, specializing in the client side of mobile software for clients all around the globe. We are a young company, where you can make the difference, the company structure is horizontal so everyone has a say. We are looking for the best of the best ObjC developers, some out of the box thinking, the courage to get involved with the bleeding edge technologies and projects. [REQUIREMENTS] What we expect:• A proven track record in C/C

- M1 towards fraud: `phone` (+0.09), `standards` (+0.05), `to detail` (+0.04), `out of` (+0.04), `detail` (+0.04)
- M1 towards legit: `mobile` (-0.12), `english` (-0.07), `software` (-0.07), `about` (-0.06), `we` (-0.05)

### job_id 17689: m4_distilbert_meta prob 0.000, M1 prob 0.153
*logo no · company profile empty · Full-time*

> [LOGO] no [SALARY] given [REMOTE] no [QUESTIONS] no [TYPE] Full-time [TITLE] User Experience Designer | Mobile [DESCRIPTION] We are looking for UX Designer to help us continuously innovate and revamp our products to keep us at the top of the market. [REQUIREMENTS] Be adept and experienced in various User Research and Usability Testing Methodologies· Understand and Analyze User Research Data to determine UX Key Differentiators· Conduct Usability Reviews & Competitive Evaluation of Mobile Apps· Generate User Scenarios based on domain understanding and analysis· Define Navigation Models and Infor

- M1 towards fraud: `proficient with` (+0.07), `skills proficient` (+0.05), `ux` (+0.05), `proficient` (+0.05), `and` (+0.05)
- M1 towards legit: `mobile` (-0.13), `user` (-0.11), `designer` (-0.09), `testing` (-0.06), `us` (-0.06)

### job_id 17668: m4_distilbert_meta prob 0.000, M1 prob 0.092
*logo no · company profile empty · Full-time*

> [LOGO] no [SALARY] given [REMOTE] no [QUESTIONS] yes [TYPE] Full-time [TITLE] Quant Analyst [DESCRIPTION] Our client is an award winning High-Frequency Prop. Trading firm specializing in trading Fixed Income, Equity, and oil options looking for an experience Quant. They're based in the city, and they're looking for a Quant Analyst with a very strong academic background and 2-5 years of experience to join their team. The position reports to the Head of Financial Engineering and you would be working with other Quants in the team. [REQUIREMENTS] The Quant Analyst would be responsible for: Statist

- M1 towards fraud: `income` (+0.07), `engineering` (+0.07), `oil` (+0.06), `front office` (+0.04), `to` (+0.04)
- M1 towards legit: `client` (-0.09), `our` (-0.08), `our client` (-0.07), `of our` (-0.06), `re` (-0.05)

### job_id 17741: m4_distilbert_meta prob 0.001, M1 prob 0.133
*logo no · company profile empty · Other*

> [LOGO] no [SALARY] not given [REMOTE] no [QUESTIONS] no [TYPE] Other [TITLE] Brand & Logo Design Contest [DESCRIPTION] Calling all hungry, young & fresh designers!!!! We want you for a brand & logo design contest. Local startup business is looking for identity designs. Who are we:This Goes ToWhat we do:Our core promise to our clients is to help them to build legacy through their belongings. Our website will be designed with abilities to assign personal stories (ascribe individualized narrative) to things (items, objects, belongings) and share (dedicate) those with loved ones.Our Brand Pillars:

- M1 towards fraud: `cash` (+0.09), `me` (+0.09), `years ago` (+0.05), `to` (+0.05), `my` (+0.05)
- M1 towards legit: `our` (-0.12), `it` (-0.07), `we` (-0.07), `our clients` (-0.07), `web` (-0.07)

### job_id 5662: m4_distilbert_meta prob 0.001, M1 prob 0.190
*logo no · company profile empty · Part-time*

> [LOGO] no [SALARY] not given [REMOTE] no [QUESTIONS] no [TYPE] Part-time [TITLE] Account Manager [DESCRIPTION] Account ManagerJoin a growing team that combines the excitement of a startup with the stability of the biggest name in personal development!Qualified candidates will have 3-5 years recent experience working in a Sales or Business Development type positions within the people management, learning and development or education.The Sales and Marketing manager develops and maintains relationships with new and existing teams and individuals. Ensures client satisfaction and develops new busin

- M1 towards fraud: `high school` (+0.10), `requirements high` (+0.08), `000` (+0.07), `develops` (+0.06), `customer service` (+0.06)
- M1 towards legit: `marketing` (-0.09), `client` (-0.08), `learning` (-0.06), `startup` (-0.05), `media` (-0.05)

### job_id 2010: m4_distilbert_meta prob 0.001, M1 prob 0.086
*logo no · company profile empty · Full-time*

> [LOGO] no [SALARY] not given [REMOTE] no [QUESTIONS] no [TYPE] Full-time [TITLE] Java Developer [DESCRIPTION] Director of Quality AssuranceNomis is searching for a Director of Quality Assurance to lead our Quality Engineering group and own the quality and consistency of product development, customer implementation, and operations.Who We Are & What We BuildOur top-notch people, proven Hadoop technology stack, and complex analytics are tackling big data challenges at banks every day to deliver mission critical customer, pricing, and product mix insights that benefit banks and their customers. Ou

- M1 towards fraud: `offshore` (+0.10), `engineering` (+0.07), `customer` (+0.06), `quality engineering` (+0.05), `and` (+0.04)
- M1 towards legit: `testing` (-0.07), `our` (-0.06), `software` (-0.05), `non` (-0.05), `web` (-0.05)

### job_id 4808: m4_distilbert_meta prob 0.001, M1 prob 0.927
*logo no · company profile empty · Full-time*

> [LOGO] no [SALARY] not given [REMOTE] no [QUESTIONS] no [TYPE] Full-time [TITLE] Administrative Assistant [DESCRIPTION] Arise Virtual Solutions is a work-at-home business process outsourcing company we have an immediate opening for a mid-level administrative assistant for our corporate office in Miramar, FL. The successful candidate must be an aggressive self-starter that possesses strong organizational and communication skills while working under strict timelines.Hilscher-Clarke Electric Company is an equal opportunity employer.Primary Responsibilities:- Provide administrative support to Proj

- M1 towards fraud: `assistant` (+0.23), `administrative` (+0.22), `administrative assistant` (+0.18), `data entry` (+0.15), `word` (+0.12)
- M1 towards legit: `an` (-0.04), `our` (-0.04), `software` (-0.03), `working` (-0.03), `experience` (-0.03)

### job_id 17513: m4_distilbert_meta prob 0.001, M1 prob 0.456
*logo yes · company profile given · type n/a*

> [LOGO] yes [SALARY] not given [REMOTE] no [QUESTIONS] no [TYPE] unknown [TITLE] Call Center Representative [COMPANY_PROFILE] We are a nationwide recruiting and training firm that recruits and trains entry-level employees in the skilled trade industries. [DESCRIPTION] Want to work in a fast-paced, dynamic environment where your efforts are rewarded?We are hiring FULL TIME call center sales representatives in Stratford, NJ. Just a 20 min drive or ride on the PATCO Speedline from downtown Philly.The average rep earns $15/hour, and our most successful reps earn $20+/hour.REGISTER FOR AN INTERVIEW-

- M1 towards fraud: `phone` (+0.21), `earn` (+0.20), `entry` (+0.13), `call` (+0.11), `rep` (+0.10)
- M1 towards legit: `us` (-0.09), `clean` (-0.07), `company_profile we` (-0.07), `firm` (-0.07), `want` (-0.07)

### job_id 2653: m4_distilbert_meta prob 0.001, M1 prob 0.539
*logo yes · company profile given · Full-time*

> [LOGO] yes [SALARY] given [REMOTE] yes [QUESTIONS] no [TYPE] Full-time [TITLE] Administrative Assistant [COMPANY_PROFILE] Gary Cartwright established Cartwright Property Management in 2007 to help manage the HOAs that were created when his development company would develop a residential or multi-family community. He has developed numerous single-family, duplex, townhome and apartment communities. Gary is a General Contractor holding an Unlimited Building license and he is a licensed real estate agent in North Carolina. Gary is also a partner in a sister real estate company. His experience as a

- M1 towards fraud: `assistant` (+0.26), `administrative assistant` (+0.20), `administrative` (+0.19), `title administrative` (+0.12), `word` (+0.08)
- M1 towards legit: `building` (-0.05), `property management` (-0.05), `community` (-0.05), `clients` (-0.05), `growing` (-0.04)


## False positives (legit predicted as fraud): 10 shown

### job_id 16971: m4_distilbert_meta prob 0.998, M1 prob 0.733
*logo yes · company profile empty · Contract*

> [LOGO] yes [SALARY] not given [REMOTE] yes [QUESTIONS] yes [TYPE] Contract [TITLE] Customer Service - Work From Home [DESCRIPTION] Do you have 1+ year of customer service/call center experience? Are you looking for flexibility in scheduling and the availability to work from home? We are currently hiring customer service agents with flexible scheduling and you can work from anywhere! This is not a sales position and you do not make outbound calls. Calls you will be taking will be inbound customer service calls!Visit our website at [URL] and click on "Get Started" to complete a job application. 

- M1 towards fraud: `work from` (+0.19), `from home` (+0.18), `customer service` (+0.14), `internet` (+0.14), `home` (+0.12)
- M1 towards legit: `digital` (-0.06), `and you` (-0.05), `greater` (-0.04), `our` (-0.04), `year` (-0.03)

### job_id 1670: m4_distilbert_meta prob 0.996, M1 prob 0.747
*logo no · company profile empty · Full-time*

> [LOGO] no [SALARY] given [REMOTE] no [QUESTIONS] no [TYPE] Full-time [TITLE] Office PA/Receptionist [DESCRIPTION] Job Duties Include: • Deliveries and pick ups as needed (must have reliable transportation) • Scanning Documents • Answering multi line phone system • Placing orders for office supplies • Greeting clients • Light data entry • General daily support for our Clients We are looking for someone who: • Is reliable • Is punctual, • Is eager to learn, • Can quickly prioritize job responsibilities • Can work independently but also in a team environment • Has excellent customer service skill

- M1 towards fraud: `data entry` (+0.23), `receptionist` (+0.19), `title office` (+0.16), `entry` (+0.12), `phone` (+0.12)
- M1 towards legit: `clients` (-0.11), `our clients` (-0.08), `our` (-0.06), `learning` (-0.05), `about` (-0.05)

### job_id 13114: m4_distilbert_meta prob 0.995, M1 prob 0.444
*logo no · company profile empty · Temporary*

> [LOGO] no [SALARY] not given [REMOTE] no [QUESTIONS] no [TYPE] Temporary [TITLE] Sales Support Representative/ $20hr [DESCRIPTION] Act as the primary, often self-directed, inside liaison between the company and assigned customers, increasing sales by providing high service levels at assigned accounts. Respond to all customer phone calls, emails, letters and faxes in a timely, effective and professional manner. Consistently provide outstanding service to customers. Assume total responsibility for the administration and accuracy of all process transactions for assigned customers. Manage and dire

- M1 towards fraud: `administrative` (+0.10), `professional manner` (+0.09), `phone` (+0.08), `manner` (+0.07), `assigned` (+0.06)
- M1 towards legit: `in all` (-0.05), `all` (-0.05), `team` (-0.04), `by` (-0.04), `branch` (-0.04)

### job_id 10644: m4_distilbert_meta prob 0.994, M1 prob 0.347
*logo no · company profile empty · Temporary*

> [LOGO] no [SALARY] not given [REMOTE] no [QUESTIONS] no [TYPE] Temporary [TITLE] Reception/ FOH [DESCRIPTION] Our clients are looking for reliable professional temps with at least three months office / reception experience. You will be happy to work on an ad hoc basis with early morning calls to work ! Duties will include meeting and greeting , answering incoming calls , general admin, all with a smile ! you must be available asap as we are busy ! [REQUIREMENTS] FOH Experience

- M1 towards fraud: `reception` (+0.16), `answering` (+0.15), `calls` (+0.12), `admin` (+0.10), `duties` (+0.10)
- M1 towards legit: `our clients` (-0.11), `clients` (-0.09), `our` (-0.08), `experience` (-0.04), `with at` (-0.04)

### job_id 1570: m4_distilbert_meta prob 0.987, M1 prob 0.286
*logo yes · company profile given · type n/a*

> [LOGO] yes [SALARY] not given [REMOTE] no [QUESTIONS] yes [TYPE] unknown [TITLE] Market Segment Sales Manager - Industrial/OEM [COMPANY_PROFILE] StepBeyond Solutions Inc. Talent Acquisition & Search Consulting The StepBeyond talent acquisition system includes a network of experts in their fields. StepBeyond utilizes the latest technology in marketing system management. [DESCRIPTION] Base Salary plus opportunity for [URL] in the West - near a major airport. While the final territory may vary, the territory is expected to include most States and Provinces west of the Mississippi River.Mandatory 

- M1 towards fraud: `rep` (+0.10), `personnel` (+0.07), `assigned` (+0.06), `and sales` (+0.05), `or mechanical` (+0.04)
- M1 towards legit: `marketing` (-0.06), `selling` (-0.04), `search` (-0.04), `acquisition` (-0.03), `in the` (-0.03)

### job_id 4214: m4_distilbert_meta prob 0.971, M1 prob 0.294
*logo no · company profile empty · Full-time*

> [LOGO] no [SALARY] not given [REMOTE] yes [QUESTIONS] no [TYPE] Full-time [TITLE] Plant Engineering Sales Director [DESCRIPTION] Title: Plant Engineering Sales DirectorLocation: Chicago, IL/ Houston,TX/San Jose,CA/ Edison,NJ/Atlanta, GA.This person must have experience in laying out NEW PLANTS / Factories / Manufacturing Facilities for the mentioned industries (Civil and engineering side of it)Job Details:Sales Manager/ Director for selling Building / Factory design, architectural and Construction management based Engineering Services (herein referred to as Plant Engineering) into the CPG (Con

- M1 towards fraud: `engineering` (+0.11), `engineering design` (+0.05), `calls` (+0.05), `plant` (+0.04), `atlanta ga` (+0.04)
- M1 towards legit: `building` (-0.09), `client` (-0.09), `clients` (-0.06), `based` (-0.06), `new` (-0.04)

### job_id 4573: m4_distilbert_meta prob 0.954, M1 prob 0.385
*logo no · company profile empty · type n/a*

> [LOGO] no [SALARY] not given [REMOTE] no [QUESTIONS] no [TYPE] unknown [TITLE] CARETAKER COUPLE LIVE IN [DESCRIPTION] Job Vacancy: caretakersComes with a fully furnished stone house permanent not seasonal. job is part time, mainly cleaning and looking after holiday cottages and maintaining them /gardens this is a job for a couple who have some other form of income work unpaid for 12 hours a week (between you) then extra paid at £8 /hr (when available not guaranteed further work) plenty of free time1 bed roomed furnished detached stone cottage included you pay for electric and oil at cost . an 

- M1 towards fraud: `income` (+0.23), `bed` (+0.13), `part time` (+0.12), `oil` (+0.11), `no` (+0.08)
- M1 towards legit: `due` (-0.05), `been` (-0.05), `due to` (-0.03), `who have` (-0.03), `of` (-0.03)

### job_id 16974: m4_distilbert_meta prob 0.940, M1 prob 0.216
*logo yes · company profile given · Contract*

> [LOGO] yes [SALARY] not given [REMOTE] no [QUESTIONS] yes [TYPE] Contract [TITLE] Electricians Needed in El Reno, OK [COMPANY_PROFILE] We bring you strong solutions!With the complexity of electrical systems today, you need and deserve the best. Cummings Electrical, Inc. hires the most talented electrical technicians in the market. We provide them with on-going training, the best tools and equipment, and top-notch support. Cummings Electrical, Inc. realizes that we only succeed when our customers are successful.Many members of the management staff of Cummings Electrical, Inc. have been serving 

- M1 towards fraud: `work from` (+0.05), `duties` (+0.05), `ok` (+0.05), `equipment` (+0.04), `customer` (+0.04)
- M1 towards legit: `our` (-0.05), `been` (-0.04), `we` (-0.04), `inc` (-0.03), `centers` (-0.03)

### job_id 4849: m4_distilbert_meta prob 0.924, M1 prob 0.323
*logo no · company profile empty · Full-time*

> [LOGO] no [SALARY] given [REMOTE] no [QUESTIONS] no [TYPE] Full-time [TITLE] Sales\Tradeshow associate for wholesale store [DESCRIPTION] compensation: Salary: $10-15 an hour based on experience, 5% commission over sales goal. HigheJob Title: Sales associate Store Location: Los Angeles, Fashion district Tradeshows: All over the United StatesCompany Overview: Ole Trading Inc is your one stop wholesale source for Hair Accessories, Fashion Crystal Jewelry and Jewelry Displays.Job Summary:Full time commissioned Sales position. Job Duties:Responsible for clientele development with a focus on custome

- M1 towards fraud: `10` (+0.08), `per` (+0.08), `title sales` (+0.08), `customer service` (+0.06), `title` (+0.06)
- M1 towards legit: `based on` (-0.09), `based` (-0.08), `english` (-0.07), `associate` (-0.06), `on experience` (-0.06)

### job_id 9275: m4_distilbert_meta prob 0.838, M1 prob 0.307
*logo yes · company profile empty · Part-time*

> [LOGO] yes [SALARY] not given [REMOTE] no [QUESTIONS] yes [TYPE] Part-time [TITLE] Part-Time/Per-Diem Paramedic [DESCRIPTION] Reporting to the Chief Operating Officer, the Emergency Medical Technician – Paramedic(EMT-P) is responsible for following organizational direction and meeting establishedexpectation when performing required operational duties; and for assessment, treatmentand transport of ill or injured patients at the Advanced Life Support Level. This will beaccomplished through effective communication, initiative and insight, with a foundationof sound technical and professional knowl

- M1 towards fraud: `patient care` (+0.06), `duties` (+0.05), `professional manner` (+0.05), `high school` (+0.05), `part time` (+0.04)
- M1 towards legit: `agency` (-0.04), `lift` (-0.03), `new` (-0.03), `york` (-0.03), `new york` (-0.03)
