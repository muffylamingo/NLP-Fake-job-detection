# Video senaryosu (hedef: ~13 dk, 10-15 dk aralığı)

Her bölümde: **[AÇ]** ekranda ne açık olacak, **[GÖSTER]** neyi işaret edeceksin, **[SÖYLE]** okuyacağın metin (İngilizce, rapor İngilizce olduğu için).
Okurken kelimesi kelimesine okumak zorunda değilsin; kendi cümlelerinle söylemen daha doğal olur.

## Çekimden ÖNCE (yaklaşık 15 dk)

1. Colab'da `notebooks/colab_demo.ipynb` aç (README'deki "Run on Google Colab" bölümündeki link) → **Runtime > Run all**. ~7 dk sürer.
   Son hücrelerden Gradio demosu bir `https://....gradio.live` linki verir. Bu çalışırken videoyu çekeceksin.
   (LoRA hücresi opsiyonel, GPU ister, çalıştırma.)
2. Aynı anda açık sekmeler: rapor PDF'i (`docs/latex/main.pdf`), Colab notebook, Gradio linki, GitHub repo sayfası.
3. Kayıt: Windows'ta **Win + Alt + R** (Xbox Game Bar) ya da OBS. Tarayıcıyı tam ekran yap, yakınlaştırma %110-125.
4. Slayt kullanacaksan aşağıdaki başlıklar slayt başlıkları olabilir; slayt yoksa rapordaki şekilleri göstermen yeterli.

---

## 0. Giriş — 0:00-0:45

**[AÇ]** Rapor PDF'inin 1. sayfası (başlık + abstract) ya da başlık slaytı.
**[SÖYLE]**
> Hello, I am Mustafa Yusuf Özkan, Software Engineering, Haliç University. My NLP project is "Detecting Fraudulent Job Postings with Transformer Models: Can Detectors Trained on Past Scams Catch Today's?"
> In this video I will explain the problem, the data and the method, show the results, run the code on Google Colab, and finish with a live demo.

## 1. Problem ve motivasyon — 0:45-2:00

**[AÇ]** PDF Bölüm 1 Introduction (ya da slayt).
**[SÖYLE]**
> Fake job postings are used to steal money and personal data from job seekers. Most research uses one dataset, EMSCAD, from 2012 to 2014, and reports very high scores, often above 0.9 F1 or 98% accuracy.
> I asked three questions. First, do transformers really beat a simple TF-IDF baseline? Second, how much do the models rely on metadata, like a missing company logo, instead of the text? Third, and most important: today's scams look different — crypto tasks, fake recruiters on WhatsApp or Telegram, upfront fees. Can a detector trained on 2012–2014 data catch them?

## 2. Veri ve sızıntı (leakage) — 2:00-3:15

**[AÇ]** PDF Bölüm 5.1-5.2 + Şekil 2 (EDA: logo / company profile grafiği).
**[GÖSTER]** company profile boş olma oranları.
**[SÖYLE]**
> EMSCAD has 17,880 postings, of which 866 are fraudulent, so less than 5%. After normalising the hashed emails, phones and URLs and removing exact duplicates, 15,874 postings remain.
> An important finding: many scams are near-copies of each other — the same campaign posted again and again. If one copy is in training and another in test, the model just memorises it. So I grouped near-duplicates with TF-IDF cosine similarity above 0.8 and used a group-aware split: 70% train, 15% validation, 15% test, and a group never crosses the split.
> Metadata is also very telling: 67.8% of scams have no company profile, against 16% of real postings.

## 3. Yöntem — 3:15-4:45

**[AÇ]** PDF Şekil 1 (workflow diyagramı), sonra Algorithm 1.
**[GÖSTER]** Diyagramda soldan sağa kutuları takip et.
**[SÖYLE]**
> I compare four model families. M1 is TF-IDF with logistic regression. M2 uses only metadata, with gradient boosting. M3 is DistilBERT and RoBERTa, fine-tuned on the text; I also trained DistilBERT with LoRA, which updates only 1.09% of the parameters. M4 is DistilBERT with the metadata written into the text.
> Because the data is imbalanced, the decision threshold is chosen on the validation set, and the test set is never used for tuning. All results have 95% bootstrap confidence intervals, and I use paired bootstrap tests to compare models. I also ran 5-fold group-aware cross-validation.
> For the third question I built a modern stress set: 304 synthetic postings, half scams and half legitimate, covering six modern scam types. Metadata was assigned randomly, independent of the label, so only the text can carry the signal. I reviewed all of them manually.

## 4. Colab: kod çalışıyor — 4:45-6:15

**[AÇ]** Colab notebook, en üstten.
**[GÖSTER]** Sırayla kaydır:
1. Setup hücresi (git clone + pip install).
2. Preprocessing hücresinin çıktısı: split raporu (train / val / test sayıları).
3. "Train the classical models live" hücresi: kaydedilmiş tahminlerle yeni çalıştırmanın **aynı** çıktığını gösteren satır.
**[SÖYLE]**
> Here is the Colab notebook. It clones the repository, downloads EMSCAD and runs the same leakage-aware preprocessing — you can see the split sizes here.
> Then it trains the classical models live. This check compares the new predictions with the ones stored in the repository: they are identical, so the results are reproducible. The transformers were trained on my local GPU, and the notebook has an optional LoRA cell for a Colab GPU.

## 5. Sonuçlar (EMSCAD) — 6:15-8:15

**[AÇ]** Colab'da sırayla: 4.1 ana tablo, 4.2 ROC + confusion matrix, 4.3 leakage control, 4.4 CV.
**[GÖSTER]** Tabloda F1 ve PR-AUC sütunları; ROC'ta M2'nin alçak eğrisi; leakage tablosunda 1.000 vs 0.567.
**[SÖYLE]**
> On the EMSCAD test set all text models reach a fraud-class F1 between 0.74 and 0.78, and ROC-AUC around 0.97. But the paired tests show that no transformer is significantly better than the TF-IDF baseline. So my first hypothesis is not supported.
> Metadata alone is much better than chance, but far weaker than text — you can see M2's lower ROC curve.
> This table shows why leakage matters: on a random split, scams that have a near-copy in training are all caught — recall 1.0 — while the others are caught only 57% of the time. And the same predictions give a fraud-class F1 of 0.76 but a weighted F1 of 0.98. That explains part of the very high numbers in the literature.
> The 5-fold cross-validation confirms it: TF-IDF around 0.74 F1, DistilBERT 0.72, and the difference is smaller than the variation between folds.

## 6. Modern stres testi (ana sonuç) — 8:15-9:45

**[AÇ]** Colab 4.5 (stress tablosu + scam type grafiği) ya da PDF Tablo 5 + Şekil 7.
**[GÖSTER]** Recall sütunu (test → stress), ROC-AUC sütunu, grafikte upfront fee / crypto çubukları.
**[SÖYLE]**
> This is the main result. With the same thresholds, recall drops from 0.63–0.72 on EMSCAD to only 0.09–0.24 on modern scams. The false-alarm rate stays low, so the models are not confused — they simply do not recognise the new scams. ROC-AUC falls from 0.97 to 0.57–0.68, so no threshold can fix it.
> By type: upfront fees, fake recruiters, messaging-app interviews and crypto task scams are almost never caught. Older types like identity harvesting and fake cheques are caught more often.
> Transformers have a slightly higher recall, and LoRA keeps the best ROC-AUC, 0.68 — but even LoRA catches only about 22% of modern scams.

## 7. Model ne öğrenmiş? — 9:45-10:45

**[AÇ]** Colab 4.6 (top n-grams grafiği) ya da PDF Şekil 8.
**[GÖSTER]** Turuncu tarafta "assistant", "data entry"; mavi tarafta "company_profile".
**[SÖYLE]**
> The explanation shows why. The strongest fraud words are job types that were common in old scams: assistant, data entry, administrative. Words for modern scam mechanisms — fee, passport, whatsapp, crypto — have little or even the wrong weight, and telegram or usdt are not even in the vocabulary.
> Also, "company_profile" is a strong legitimate feature: the text model partly learns whether the profile field is empty — the same shortcut as the metadata model.
> In short, the detectors learned the job market of 2012–2014, not how fraud works.

## 8. Canlı demo (Gradio) — 10:45-12:30

**[AÇ]** Gradio linki (Colab'daki demo hücresi).
**[GÖSTER]** Alttaki "Examples" listesinden sırayla tıkla → **Analyse**:
1. **ST-116 "Part-Time Remote Data Entry"** (gerçek: sahte, kimlik toplama) → model **sahte** diyor (olasılık ~0.73). Kırmızı vurgulanan "data entry" kelimelerini göster.
2. **ST-002 "Product Rating Associate"** (gerçek: sahte, kripto/görev dolandırıcılığı) → model **gerçek** diyor (~0.40). "Bak, modern dolandırıcılığı kaçırıyor" de.
3. **ST-159 "IT Support Technician – URGENT START"** (gerçek: meşru) → model **gerçek** diyor (~0.25).
**[SÖYLE]**
> Here is the demo. I paste a posting, and the model gives a fraud probability and highlights the words behind its decision — red pushes towards fraud, blue towards legitimate.
> The first example is a data-entry scam — it is caught, mostly because of the words "data entry".
> The second one is a modern task scam — rating products for crypto payments. The model says legitimate. This is exactly the failure we measured.
> The third is a real IT job with an urgent start, and it is correctly classified as legitimate.

(İstersen kendi uydurduğun kısa bir ilan da yapıştırabilirsin, ör. "Pay a $50 training fee, interview on Telegram".)

## 9. Karşılaştırma, sonuç ve sınırlılıklar — 12:30-13:30

**[AÇ]** PDF Tablo 6 (karşılaştırma), sonra Bölüm 8.
**[SÖYLE]**
> Compared with published work, our scores look lower, but those studies use random splits and often averaged scores. Under a leakage-aware evaluation, a simple linear model is as good as transformers on EMSCAD, and none of the models is ready for today's scams.
> Limitations: the stress set is synthetic and written by one language model, so part of the drop may come from style; the data comes from one source; long postings are truncated at 512 tokens; and I used one seed per transformer.
> Future work: collect real, recent labelled scams, remove field markers, and add features for scam mechanisms like payment requests and chat-app contact.

## 10. Kapanış — 13:30-13:45

**[AÇ]** GitHub repo sayfası.
**[SÖYLE]**
> All the code, the stress set and the Colab notebook are on GitHub. Thank you for watching.

---

### Zaman özeti
| Bölüm | Süre |
|---|---|
| 0 Giriş | 0:45 |
| 1 Problem | 1:15 |
| 2 Veri + leakage | 1:15 |
| 3 Yöntem | 1:30 |
| 4 Colab kod | 1:30 |
| 5 Sonuçlar | 2:00 |
| 6 Stres testi | 1:30 |
| 7 Açıklanabilirlik | 1:00 |
| 8 Demo | 1:45 |
| 9 Sonuç | 1:00 |
| 10 Kapanış | 0:15 |
| **Toplam** | **~13:45** |

Süre 15'i geçerse önce 4. bölümü kısalt (sadece reproduce satırını göster), sonra 2. bölümü.

