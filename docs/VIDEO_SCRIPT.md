# Video senaryosu (hedef: ~14,5 dk, 10-15 dk aralığı)

Ekranda üç şey dönüşümlü açık olacak: **slaytlar** (`docs/slides.pptx`, 20 slayt), **Colab** (kod + Colab demosu) ve **yerel demo** (bilgisayarında, 4 model).
Her bölümde: **[AÇ]** ekranda ne açık, **[GÖSTER]** neyi işaret edeceksin, **[SÖYLE]** okuyacağın metin (İngilizce).
Kelimesi kelimesine okumak zorunda değilsin; kendi cümlelerinle söylemen daha doğal olur. Slaytların altındaki konuşma notları da aynı özeti taşıyor.

## Çekimden ÖNCE (yaklaşık 15 dk)

1. **Colab:** README'deki "Run on Google Colab" bölümündeki link → `notebooks/colab_demo.ipynb` → **Runtime > Run all** (~7 dk).
   Demo hücresi bir `https://....gradio.live` linki verir; o sekme açık kalsın. LoRA hücresini çalıştırma (GPU ister).
2. **Yerel demo:** PowerShell'de çalıştır, `http://127.0.0.1:7860` adresini tarayıcıda aç:
   ```powershell
   cd "C:\Users\hp\Desktop\nlp mini project\fake-job-detector"; .venv\Scripts\python.exe app\app.py
   ```
   İlk model seçiminde transformer yüklenirken birkaç saniye bekler; çekimden önce her modeli bir kez dene ki videoda hızlı açılsın.
3. **Slaytlar:** `docs/slides.pptx`'i PowerPoint'te aç, gösteri modunda (F5) başla. Pencereler arası geçiş: **Alt + Tab**.
4. Kayıt: **Win + Alt + R** (Xbox Game Bar) ya da OBS. Tarayıcı yakınlaştırması %110-125.

## ⏩ Hızlı geçilecek yerler (süre 15 dk'yı geçiyorsa)

Aşağıdaki bölümlerde de ilgili cümlenin hemen altında **(⏩ KISA: ...)** olarak yazıyor.

İlk çekimde 4. bölümün sonu ~7 dk'ya geldi (plan 5:55). Aşağıdakilerle toplam ~3 dk kazanılır → 14-15 dk.

| Bölüm | Kısa hali | Kazanç |
|---|---|---|
| 2 Veri (Slayt 3) | Sadece *"17,880 postings, only 866 are scams."* Diğer sayıları okuma. | ~20 sn |
| 3 Yöntem (Slayt 5) | Tek cümle: *"Clean, split by groups, train, tune the threshold on validation, evaluate."* | ~20 sn |
| 3 Yöntem (Slayt 7) | Her model için yarım cümle: *"M1 TF-IDF, M2 metadata only, M3 DistilBERT, RoBERTa and LoRA, M4 DistilBERT with metadata."* | ~20 sn |
| 4 Colab | Adım A ve E'yi atla; sadece B, C, D. | ~30 sn |
| 5 Sonuçlar (Slayt 9) | Tek cümle: *"The ROC curves confirm it; M1 has precision 0.87 and recall 0.68."* | ~20 sn |
| 6 Stres (Slayt 13) | Tek cümle: *"New scam types are almost never caught."* | ~20 sn |
| 8b Yerel demo | ST-002'yi sadece **DistilBERT** ve **LoRA** ile çalıştır, M4'ü atla (tablo zaten Slayt 16'da). | ~20 sn |
| 9 Sonuç (Slayt 17) | Tek cümle: *"Published scores use random splits, so they are not comparable."* | ~20 sn |

**Kayıt ipuçları**
- Model yüklenirken / sayfa açılırken kaydı durdur (Win + Alt + R), boş bekleme olmasın.
- Bölümleri ayrı ayrı çekip birleştirebilirsin; hata olursa sadece o parçayı yeniden çek.
- 15:30'a kadar büyük ihtimalle sorun olmaz; 16 dk'yı geçmemeye çalış.

---

## 0. Giriş — 0:00-0:40 · Slayt 1

**[SÖYLE]**
> Hello, I am Mustafa Yusuf Özkan, Software Engineering, Haliç University. My NLP project is "Detecting Fraudulent Job Postings with Transformer Models: Can Detectors Trained on Past Scams Catch Today's?"
> I will explain the problem, the data and the method, show the results, run the code on Google Colab, and finish with two demos: the Colab demo and a more detailed local demo with all the transformer models.

## 1. Problem — 0:40-1:40 · Slayt 2

**[GÖSTER]** H1, H2, H3 kartları.
**[SÖYLE]**
> Fake job postings steal money and personal data from job seekers. Most research uses one dataset, EMSCAD, from 2012 to 2014, and reports very high scores, often above 0.9 F1 or 98% accuracy.
> I asked three questions. H1: do transformers really beat a simple TF-IDF baseline? H2: how much do models rely on metadata, like a missing company logo? H3, the most important one: today's scams look different — crypto tasks, fake recruiters on WhatsApp or Telegram, upfront fees. Can a detector trained on 2012–2014 data catch them?

## 2. Veri ve sızıntı — 1:40-3:10 · Slayt 3, 4

**[AÇ]** Önce birkaç saniye Kaggle'daki veri seti sayfası: https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction , sonra Slayt 3.
**[GÖSTER]** Kaggle sayfasında başlık ve dosya listesi. Slayt 3: büyük sayılar + grafik. Slayt 4: 0.808 vs 0.761, alttaki 1.000 vs 0.567.
**[SÖYLE]**
> (Kaggle) This is the dataset I used: EMSCAD, the Employment Scam Aegean Dataset, available on Kaggle.
> (Slayt 3) EMSCAD has 17,880 postings and only 866 are fraudulent. I normalised the hashed emails, phones and URLs and removed exact duplicates; 15,874 postings remain. Metadata is very telling: 67.8% of scams have no company profile, against 16% of real postings.
> **(⏩ KISA: sadece "EMSCAD has 17,880 postings and only 866 are scams." de, gerisini okuma — ~20 sn)**
> (Slayt 4) Many scams are copies of the same campaign. If one copy is in training and another in test, the model just memorises it. So I linked postings with TF-IDF cosine similarity above 0.8 into groups and used a group-aware split — a group never crosses train, validation and test.
> The effect is clear: the same model gets 0.81 F1 on a random split and 0.76 on the group-aware split. Inside the random split, scams with a near-copy in training are all caught, the others only 57% of the time.

## 3. Yöntem — 3:10-4:40 · Slayt 5, 6, 7

**[GÖSTER]** Slayt 5: 1'den 6'ya adımlar. Slayt 6: pseudocode (sadece göster, açıklama). Slayt 7: M1-M4 kartları.
**[SÖYLE]**
> The pipeline: clean, group-aware split, train, choose the decision threshold on validation — never on test — and evaluate with 95% bootstrap confidence intervals, paired tests and 5-fold cross-validation. The last step is the modern stress test and the explanations.
> **(⏩ KISA: "Clean, split by groups, train, tune the threshold on validation, evaluate." — ~20 sn)**
> (Slayt 6) Here is the pseudocode of the whole benchmark; it is Algorithm 1 in the report.
> (Slayt 7) I compare four model families. M1 is TF-IDF with logistic regression. M2 uses only metadata. M3 is DistilBERT and RoBERTa, fine-tuned on the text, plus DistilBERT with LoRA, which trains only 1.09% of the parameters. M4 is DistilBERT with the metadata written into the text.
> **(⏩ KISA: "M1 TF-IDF, M2 metadata only, M3 DistilBERT, RoBERTa and LoRA, M4 DistilBERT with metadata." — ~20 sn)**

## 4. Colab: kod çalışıyor — 4:40-5:55 · Colab notebook

**[AÇ]** Colab sekmesi (notebook önceden "Run all" ile çalışmış olmalı). En üstten başla, adım adım aşağı kaydır.
Her adımda önce kaydır, imleçle işaret et, sonra cümleyi söyle. Acele etme; her adım ~10-15 sn.

**Adım A — En üst (başlık hücresi)** **(⏩ KISA: bu adımı atla)**
- [GÖSTER] "Detecting Fraudulent Job Postings: Colab demo" başlığı ve altındaki 1-5 numaralı liste.
- [SÖYLE] *"This is the Colab notebook. It reruns the whole project: setup, data, training, results and the demo."*

**Adım B — "1. Setup" hücresi**
- [GÖSTER] `!git clone ...` ve `!pip install ...` satırları.
- [SÖYLE] *"First it clones my GitHub repository and installs the packages."*

**Adım C — "2. Data and leakage-aware preprocessing" (veri hücresinin çıktısı, "Data split report")**
- [GÖSTER] 1) En üstteki madde: **"final rows: 15874 (713 fraudulent)"**. 2) "Main split (group-aware)" tablosu: **train 11112 / val 2379 / test 2383, test'te 107 fraud**. 3) En alttaki "Near-copy leakage" tablosu: `split | test | fraudulent` satırında **>0.8 sütunu 0.000**, `split_random | test | fraudulent` satırında **0.374**.
- [SÖYLE] *"It downloads EMSCAD from Kaggle and runs the preprocessing: 15,874 postings remain after removing duplicates. This is the group-aware split, with 107 scams in the test set. And this table is the leakage check: with my split, no test scam has a near-copy in training — zero. With a random split, 37% of the test scams do."*

**Adım D — "3. Train the classical models live" hücresi**
- [GÖSTER] Hücre çıktısının **en son satırı**: `Reproducibility check, M1: max |Colab - repository| probability difference = 0.000000`
- [SÖYLE] *"Then it trains the classical models live here on Colab. This line compares the new predictions with the ones stored in my repository: the difference is zero, so the results reproduce exactly."*

**Adım E — "4. Results" başlıklarını hızlıca geç** **(⏩ KISA: bu adımı atla)**
- [GÖSTER] 4.1'den 4.6'ya kadar başlıkları kaydırarak geç (tablo ve grafiklerde durma).
- [SÖYLE] *"The transformer models were fine-tuned on my own GPU, and their predictions are stored in the repository, so these tables include all models. The notebook rebuilds every table and figure — I will explain them on the slides."*

(İpucu: Adım D'deki satır tam olarak 0.000000 değilse "the difference is practically zero" de.)

## 5. EMSCAD sonuçları — 5:55-7:40 · Slayt 8, 9, 10

**[GÖSTER]** Slayt 8: çubuklar 0.74-0.78, en altta M2 0.40. Slayt 9: ROC'ta M2'nin alçak eğrisi. Slayt 10: "2 of 5".
**[SÖYLE]**
> On the EMSCAD test set every text model reaches a fraud-class F1 between 0.74 and 0.78. The paired bootstrap tests show that no transformer is significantly better than TF-IDF, so H1 is not supported. Metadata alone gets 0.40: far above chance, but far below text — H2 is only partially supported.
> (Slayt 9) The ROC curves of the text models are all close to the top-left corner, around 0.97; M2 is clearly lower. M1 with oversampling has precision 0.87 and recall 0.68: it finds 73 of 107 scams with only 11 false alarms.
> **(⏩ KISA: "The ROC curves confirm it; M1 has precision 0.87 and recall 0.68." — ~20 sn)**
> (Slayt 10) 5-fold group-aware cross-validation confirms this: TF-IDF around 0.74, DistilBERT 0.72, DistilBERT wins only 2 of 5 folds, and the fold-to-fold variation is larger than the gap.

## 6. Modern stres testi — 7:40-9:25 · Slayt 11, 12, 13

**[GÖSTER]** Slayt 11: 304 + yedi tür. Slayt 12: lacivert vs turuncu çubuklar. Slayt 13: "New mechanisms" kutusu.
**[SÖYLE]**
> For H3 I built a modern stress set: 304 synthetic postings, half scams and half legitimate, covering seven scam types. Both classes were written by the same model with the same prompt, the metadata was drawn at random so only the text carries the signal, and I reviewed all postings manually.
> (Slayt 12) This is the main result. With the same thresholds, recall drops from 0.63–0.72 to only 0.09–0.24. The false-alarm rate stays low, so the models are not confused — they simply do not recognise the new scams. ROC-AUC falls from 0.97 to 0.57–0.68, so no threshold can fix it. LoRA keeps the best ROC-AUC, but even LoRA catches only 22% of modern scams.
> (Slayt 13) By type: upfront fees, fake recruiters, messaging-app interviews and crypto task scams are almost never caught; older types like identity harvesting and fake cheques are caught more often.
> **(⏩ KISA: "New scam types are almost never caught." — ~20 sn)**

## 7. Model ne öğrenmiş — 9:25-10:15 · Slayt 14

**[GÖSTER]** Turuncu tarafta "assistant", "data entry"; sağdaki dört kart.
**[SÖYLE]**
> The explanations show why. The strongest fraud words are job types common in old scams: assistant, data entry, administrative. Words for modern mechanisms — fee, passport, whatsapp, crypto — have little or even the wrong weight, and telegram or usdt are not even in the vocabulary. The detectors learned the job market of 2012–2014, not how fraud works.

## 8a. Colab demosu — 10:15-11:30 · Slayt 15 → Colab Gradio sekmesi

**[AÇ]** Önce slayt 15'i kısaca göster, sonra Colab'daki gradio.live sekmesine geç.
**[GÖSTER]** Alttaki "Examples" listesinden sırayla tıkla → **Analyse**:
1. ST-116 "Part-Time Remote Data Entry" → **sahte** (~0.73). Kırmızı vurgulanan "data entry" kelimelerini göster.
2. ST-002 "Product Rating Associate" → **gerçek** (~0.40). Kaçırdığını göster.
3. ST-159 "IT Support Technician – URGENT START" → **gerçek** (~0.25), doğru.
**[SÖYLE]**
> This is the demo running on Google Colab. It uses M1, which the notebook trained a few minutes ago. I paste a posting, and it gives a fraud probability and highlights the words behind the decision — red pushes towards fraud, blue towards legitimate.
> The data-entry scam is caught, mostly because of the words "data entry". The second one is a modern task scam — rating products for crypto payments — and M1 says legitimate. This is exactly the failure we measured. The real IT job is correctly classified as legitimate.

## 8b. Gelişmiş yerel demo — 11:30-13:00 · Yerel demo (127.0.0.1:7860) → Slayt 16

**[AÇ]** Yerel demo sekmesi.
**[GÖSTER]**
1. Üstteki **Model** listesini aç: M1, M3 DistilBERT, M3 + LoRA, M4 seçenekleri görünsün.
2. ST-002 örneğine tıkla. Modeli sırayla **M3 DistilBERT** (~0.004, gerçek), **M4** (~0.03, gerçek) **(⏩ KISA: M4'ü atla)**, **M3 + LoRA** (~0.48, **sahte**) seçip her birinde **Analyse**'a bas.
3. Vaktin kalırsa ST-116'yı M3 DistilBERT ile çalıştır (~0.99, sahte).
4. Sonra slayt 16'ya geç: dört modelin tablosu.
**[SÖYLE]**
> This is the same app running locally, with all the fine-tuned transformers loaded from my GPU: DistilBERT, the LoRA version and M4 with metadata.
> On the crypto task scam, full fine-tuned DistilBERT is almost certain it is legitimate — 0.4%. M4 says the same **(⏩ KISA: bu cümleyi atla)**. Only the LoRA model flags it, just above its threshold. That matches the stress test, where LoRA had the best ROC-AUC.
> (Slayt 16) Here are all four models on the three postings. Transformers are very confident, but confident is not the same as correct: almost 1.0 on the old-style data-entry scam, almost 0.0 on the modern one. And none of them raises a false alarm on the real IT job.

## 9. Karşılaştırma ve sonuç — 13:00-14:15 · Slayt 17, 18, 19

**[GÖSTER]** Slayt 17: tabloda "This work" satırları. Slayt 18: H1-H3. Slayt 19: iki sütun.
**[SÖYLE]**
> Compared with published work, our scores look lower, but those studies use random splits and often averaged scores — the same predictions give 0.76 fraud-class F1 and 0.98 weighted F1.
> **(⏩ KISA: "Published scores use random splits, so they are not comparable." — ~20 sn)**
> (Slayt 18) So: H1 is not supported, H2 is partially supported, and for H3 the drop is strongly supported, while "transformers drop less" holds only for LoRA. Detectors trained on 2012–2014 data miss 76 to 91% of present-day scams.
> (Slayt 19) Limitations: the stress set is synthetic and written by one language model, there is one data source, long postings are truncated at 512 tokens, and I used one seed per transformer. Future work: real recent scams, no field markers, and features for scam mechanisms like payment requests and chat-app contact.

## 10. Kapanış — 14:15-14:30 · Slayt 20

**[SÖYLE]**
> All the code, the stress set and the Colab notebook are on GitHub. Thank you for watching.

---

### Zaman özeti
| Bölüm | Ekran | Süre |
|---|---|---|
| 0 Giriş | Slayt 1 | 0:40 |
| 1 Problem | Slayt 2 | 1:00 |
| 2 Veri + sızıntı | Slayt 3-4 | 1:30 |
| 3 Yöntem | Slayt 5-7 | 1:30 |
| 4 Kod | Colab | 1:15 |
| 5 Sonuçlar | Slayt 8-10 | 1:45 |
| 6 Stres testi | Slayt 11-13 | 1:45 |
| 7 Açıklanabilirlik | Slayt 14 | 0:50 |
| 8a Colab demosu | Slayt 15 + Colab Gradio | 1:15 |
| 8b Yerel demo | Yerel Gradio + Slayt 16 | 1:30 |
| 9 Sonuç | Slayt 17-19 | 1:15 |
| 10 Kapanış | Slayt 20 | 0:15 |
| **Toplam** | | **~14:30** |

Süre 15'i geçerse: önce 4. bölümü kısalt (sadece "aynı tahminler" satırını göster), sonra slayt 9'u atla.
