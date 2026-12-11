# Video senaryosu (hedef: ~13 dk, 10-15 dk aralÄ±ÄŸÄ±)

Her bÃ¶lÃ¼mde: **[AÃ‡]** ekranda ne aÃ§Ä±k olacak, **[GÃ–STER]** neyi iÅŸaret edeceksin, **[SÃ–YLE]** okuyacaÄŸÄ±n metin (Ä°ngilizce, rapor Ä°ngilizce olduÄŸu iÃ§in).
Okurken kelimesi kelimesine okumak zorunda deÄŸilsin; kendi cÃ¼mlelerinle sÃ¶ylemen daha doÄŸal olur.

## Ã‡ekimden Ã–NCE (yaklaÅŸÄ±k 15 dk)

1. Colab'da `notebooks/colab_demo.ipynb` aÃ§ (README'deki "Run on Google Colab" bölümündeki link) â†’ **Runtime > Run all**. ~7 dk sÃ¼rer.
   Son hÃ¼crelerden Gradio demosu bir `https://....gradio.live` linki verir. Bu Ã§alÄ±ÅŸÄ±rken videoyu Ã§ekeceksin.
   (LoRA hÃ¼cresi opsiyonel, GPU ister, Ã§alÄ±ÅŸtÄ±rma.)
2. AynÄ± anda aÃ§Ä±k sekmeler: rapor PDF'i (`docs/latex/main.pdf`), Colab notebook, Gradio linki, GitHub repo sayfasÄ±.
3. KayÄ±t: Windows'ta **Win + Alt + R** (Xbox Game Bar) ya da OBS. TarayÄ±cÄ±yÄ± tam ekran yap, yakÄ±nlaÅŸtÄ±rma %110-125.
4. Slayt kullanacaksan aÅŸaÄŸÄ±daki baÅŸlÄ±klar slayt baÅŸlÄ±klarÄ± olabilir; slayt yoksa rapordaki ÅŸekilleri gÃ¶stermen yeterli.

---

## 0. GiriÅŸ â€” 0:00-0:45

**[AÃ‡]** Rapor PDF'inin 1. sayfasÄ± (baÅŸlÄ±k + abstract) ya da baÅŸlÄ±k slaytÄ±.
**[SÃ–YLE]**
> Hello, I am Mustafa Yusuf Ã–zkan, Software Engineering, HaliÃ§ University. My NLP project is "Detecting Fraudulent Job Postings with Transformer Models: Can Detectors Trained on Past Scams Catch Today's?"
> In this video I will explain the problem, the data and the method, show the results, run the code on Google Colab, and finish with a live demo.

## 1. Problem ve motivasyon â€” 0:45-2:00

**[AÃ‡]** PDF BÃ¶lÃ¼m 1 Introduction (ya da slayt).
**[SÃ–YLE]**
> Fake job postings are used to steal money and personal data from job seekers. Most research uses one dataset, EMSCAD, from 2012 to 2014, and reports very high scores, often above 0.9 F1 or 98% accuracy.
> I asked three questions. First, do transformers really beat a simple TF-IDF baseline? Second, how much do the models rely on metadata, like a missing company logo, instead of the text? Third, and most important: today's scams look different â€” crypto tasks, fake recruiters on WhatsApp or Telegram, upfront fees. Can a detector trained on 2012â€“2014 data catch them?

## 2. Veri ve sÄ±zÄ±ntÄ± (leakage) â€” 2:00-3:15

**[AÃ‡]** PDF BÃ¶lÃ¼m 5.1-5.2 + Åekil 2 (EDA: logo / company profile grafiÄŸi).
**[GÃ–STER]** company profile boÅŸ olma oranlarÄ±.
**[SÃ–YLE]**
> EMSCAD has 17,880 postings, of which 866 are fraudulent, so less than 5%. After normalising the hashed emails, phones and URLs and removing exact duplicates, 15,874 postings remain.
> An important finding: many scams are near-copies of each other â€” the same campaign posted again and again. If one copy is in training and another in test, the model just memorises it. So I grouped near-duplicates with TF-IDF cosine similarity above 0.8 and used a group-aware split: 70% train, 15% validation, 15% test, and a group never crosses the split.
> Metadata is also very telling: 67.8% of scams have no company profile, against 16% of real postings.

## 3. YÃ¶ntem â€” 3:15-4:45

**[AÃ‡]** PDF Åekil 1 (workflow diyagramÄ±), sonra Algorithm 1.
**[GÃ–STER]** Diyagramda soldan saÄŸa kutularÄ± takip et.
**[SÃ–YLE]**
> I compare four model families. M1 is TF-IDF with logistic regression. M2 uses only metadata, with gradient boosting. M3 is DistilBERT and RoBERTa, fine-tuned on the text; I also trained DistilBERT with LoRA, which updates only 1.09% of the parameters. M4 is DistilBERT with the metadata written into the text.
> Because the data is imbalanced, the decision threshold is chosen on the validation set, and the test set is never used for tuning. All results have 95% bootstrap confidence intervals, and I use paired bootstrap tests to compare models. I also ran 5-fold group-aware cross-validation.
> For the third question I built a modern stress set: 304 synthetic postings, half scams and half legitimate, covering six modern scam types. Metadata was assigned randomly, independent of the label, so only the text can carry the signal. I reviewed all of them manually.

## 4. Colab: kod Ã§alÄ±ÅŸÄ±yor â€” 4:45-6:15

**[AÃ‡]** Colab notebook, en Ã¼stten.
**[GÃ–STER]** SÄ±rayla kaydÄ±r:
1. Setup hÃ¼cresi (git clone + pip install).
2. Preprocessing hÃ¼cresinin Ã§Ä±ktÄ±sÄ±: split raporu (train / val / test sayÄ±larÄ±).
3. "Train the classical models live" hÃ¼cresi: kaydedilmiÅŸ tahminlerle yeni Ã§alÄ±ÅŸtÄ±rmanÄ±n **aynÄ±** Ã§Ä±ktÄ±ÄŸÄ±nÄ± gÃ¶steren satÄ±r.
**[SÃ–YLE]**
> Here is the Colab notebook. It clones the repository, downloads EMSCAD and runs the same leakage-aware preprocessing â€” you can see the split sizes here.
> Then it trains the classical models live. This check compares the new predictions with the ones stored in the repository: they are identical, so the results are reproducible. The transformers were trained on my local GPU, and the notebook has an optional LoRA cell for a Colab GPU.

## 5. SonuÃ§lar (EMSCAD) â€” 6:15-8:15

**[AÃ‡]** Colab'da sÄ±rayla: 4.1 ana tablo, 4.2 ROC + confusion matrix, 4.3 leakage control, 4.4 CV.
**[GÃ–STER]** Tabloda F1 ve PR-AUC sÃ¼tunlarÄ±; ROC'ta M2'nin alÃ§ak eÄŸrisi; leakage tablosunda 1.000 vs 0.567.
**[SÃ–YLE]**
> On the EMSCAD test set all text models reach a fraud-class F1 between 0.74 and 0.78, and ROC-AUC around 0.97. But the paired tests show that no transformer is significantly better than the TF-IDF baseline. So my first hypothesis is not supported.
> Metadata alone is much better than chance, but far weaker than text â€” you can see M2's lower ROC curve.
> This table shows why leakage matters: on a random split, scams that have a near-copy in training are all caught â€” recall 1.0 â€” while the others are caught only 57% of the time. And the same predictions give a fraud-class F1 of 0.76 but a weighted F1 of 0.98. That explains part of the very high numbers in the literature.
> The 5-fold cross-validation confirms it: TF-IDF around 0.74 F1, DistilBERT 0.72, and the difference is smaller than the variation between folds.

## 6. Modern stres testi (ana sonuÃ§) â€” 8:15-9:45

**[AÃ‡]** Colab 4.5 (stress tablosu + scam type grafiÄŸi) ya da PDF Tablo 5 + Åekil 7.
**[GÃ–STER]** Recall sÃ¼tunu (test â†’ stress), ROC-AUC sÃ¼tunu, grafikte upfront fee / crypto Ã§ubuklarÄ±.
**[SÃ–YLE]**
> This is the main result. With the same thresholds, recall drops from 0.63â€“0.72 on EMSCAD to only 0.09â€“0.24 on modern scams. The false-alarm rate stays low, so the models are not confused â€” they simply do not recognise the new scams. ROC-AUC falls from 0.97 to 0.57â€“0.68, so no threshold can fix it.
> By type: upfront fees, fake recruiters, messaging-app interviews and crypto task scams are almost never caught. Older types like identity harvesting and fake cheques are caught more often.
> Transformers have a slightly higher recall, and LoRA keeps the best ROC-AUC, 0.68 â€” but even LoRA catches only about 22% of modern scams.

## 7. Model ne Ã¶ÄŸrenmiÅŸ? â€” 9:45-10:45

**[AÃ‡]** Colab 4.6 (top n-grams grafiÄŸi) ya da PDF Åekil 8.
**[GÃ–STER]** Turuncu tarafta "assistant", "data entry"; mavi tarafta "company_profile".
**[SÃ–YLE]**
> The explanation shows why. The strongest fraud words are job types that were common in old scams: assistant, data entry, administrative. Words for modern scam mechanisms â€” fee, passport, whatsapp, crypto â€” have little or even the wrong weight, and telegram or usdt are not even in the vocabulary.
> Also, "company_profile" is a strong legitimate feature: the text model partly learns whether the profile field is empty â€” the same shortcut as the metadata model.
> In short, the detectors learned the job market of 2012â€“2014, not how fraud works.

## 8. CanlÄ± demo (Gradio) â€” 10:45-12:30

**[AÃ‡]** Gradio linki (Colab'daki demo hÃ¼cresi).
**[GÃ–STER]** Alttaki "Examples" listesinden sÄ±rayla tÄ±kla â†’ **Analyse**:
1. **ST-116 "Part-Time Remote Data Entry"** (gerÃ§ek: sahte, kimlik toplama) â†’ model **sahte** diyor (olasÄ±lÄ±k ~0.73). KÄ±rmÄ±zÄ± vurgulanan "data entry" kelimelerini gÃ¶ster.
2. **ST-002 "Product Rating Associate"** (gerÃ§ek: sahte, kripto/gÃ¶rev dolandÄ±rÄ±cÄ±lÄ±ÄŸÄ±) â†’ model **gerÃ§ek** diyor (~0.40). "Bak, modern dolandÄ±rÄ±cÄ±lÄ±ÄŸÄ± kaÃ§Ä±rÄ±yor" de.
3. **ST-159 "IT Support Technician â€“ URGENT START"** (gerÃ§ek: meÅŸru) â†’ model **gerÃ§ek** diyor (~0.25).
**[SÃ–YLE]**
> Here is the demo. I paste a posting, and the model gives a fraud probability and highlights the words behind its decision â€” red pushes towards fraud, blue towards legitimate.
> The first example is a data-entry scam â€” it is caught, mostly because of the words "data entry".
> The second one is a modern task scam â€” rating products for crypto payments. The model says legitimate. This is exactly the failure we measured.
> The third is a real IT job with an urgent start, and it is correctly classified as legitimate.

(Ä°stersen kendi uydurduÄŸun kÄ±sa bir ilan da yapÄ±ÅŸtÄ±rabilirsin, Ã¶r. "Pay a $50 training fee, interview on Telegram".)

## 9. KarÅŸÄ±laÅŸtÄ±rma, sonuÃ§ ve sÄ±nÄ±rlÄ±lÄ±klar â€” 12:30-13:30

**[AÃ‡]** PDF Tablo 6 (karÅŸÄ±laÅŸtÄ±rma), sonra BÃ¶lÃ¼m 8.
**[SÃ–YLE]**
> Compared with published work, our scores look lower, but those studies use random splits and often averaged scores. Under a leakage-aware evaluation, a simple linear model is as good as transformers on EMSCAD, and none of the models is ready for today's scams.
> Limitations: the stress set is synthetic and written by one language model, so part of the drop may come from style; the data comes from one source; long postings are truncated at 512 tokens; and I used one seed per transformer.
> Future work: collect real, recent labelled scams, remove field markers, and add features for scam mechanisms like payment requests and chat-app contact.

## 10. KapanÄ±ÅŸ â€” 13:30-13:45

**[AÃ‡]** GitHub repo sayfasÄ±.
**[SÃ–YLE]**
> All the code, the stress set and the Colab notebook are on GitHub. Thank you for watching.

---

### Zaman Ã¶zeti
| BÃ¶lÃ¼m | SÃ¼re |
|---|---|
| 0 GiriÅŸ | 0:45 |
| 1 Problem | 1:15 |
| 2 Veri + leakage | 1:15 |
| 3 YÃ¶ntem | 1:30 |
| 4 Colab kod | 1:30 |
| 5 SonuÃ§lar | 2:00 |
| 6 Stres testi | 1:30 |
| 7 AÃ§Ä±klanabilirlik | 1:00 |
| 8 Demo | 1:45 |
| 9 SonuÃ§ | 1:00 |
| 10 KapanÄ±ÅŸ | 0:15 |
| **Toplam** | **~13:45** |

SÃ¼re 15'i geÃ§erse Ã¶nce 4. bÃ¶lÃ¼mÃ¼ kÄ±salt (sadece reproduce satÄ±rÄ±nÄ± gÃ¶ster), sonra 2. bÃ¶lÃ¼mÃ¼.

