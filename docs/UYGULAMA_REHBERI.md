# Claude Code ile Uygulama Rehberi: Sahte İş İlanı Tespiti

Bu rehber proposal'daki planı (M1–M4, ablation, modern stres testi, açıklanabilirlik, demo) Claude Code ile **10 faza** böler. Her fazda şunlar var:

- **Hedef:** fazın sonunda elinde ne olacak
- **Prompt:** Claude Code'a yapıştıracağın metin
- **Kontrol et:** Claude "bitti" dedikten sonra senin bakacağın şeyler
- **Commit:** fazın kapanışı

Prompt'lar kısa çünkü kalıcı kurallar `CLAUDE.md`'de duruyor ve Claude Code bu dosyayı her oturumda kendiliğinden okuyor. Klasör yapısı, veri sözleşmeleri, run isimleri, "eşik val'de seçilir" gibi kurallar orada. Bir kuralı değiştirmek istersen prompt'a yazmak yerine `CLAUDE.md`'yi güncelle.

---

## 0. Başlangıç klasöründe ne var

| Dosya | Durum |
|---|---|
| `CLAUDE.md` | Proje bağlamı, kurallar, faz durum listesi |
| `src/preprocess.py` | Hazır ve test edildi: `build_text`, `meta_prefix`, `build_meta` |
| `src/metrics_utils.py` | Hazır ve test edildi: `evaluate`, `best_threshold`, `bootstrap_ci`, `paired_bootstrap`, `save_preds` |
| `tests/test_core.py` | 11 test. Veri gelene kadar 2'si atlanır (skip) |
| `scripts/05_train_transformer.py` | Hazır ama henüz GPU'da çalıştırılmadı; Faz 5'te önce `--smoke` ile denenecek |
| `docs/proposal.pdf` | Proposal'ın son hali |
| `requirements.txt`, `.gitignore`, `pytest.ini`, `README.md` | Hazır |

Diğer script'leri (`01`–`04`, `06`–`09`) ve `app/app.py`'yi Claude Code fazlar içinde yazacak.

---

## 1. Kurulum (senin yapacakların)

**1.1 Klasör ve git**
```bash
# zip'i aç, klasöre gir
cd fake-job-detector
git init
git add -A
git commit -m "starter: CLAUDE.md, src modules, tests, proposal"
```
GitHub'da boş bir repo açıp `git remote add origin ...` ile bağla. Veri ve modeller `.gitignore`'da, repoya girmez.

**1.2 Python ortamı**
```bash
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# Windows (cmd):         .venv\Scripts\activate
# macOS / Linux:         source .venv/bin/activate
pip install -r requirements.txt
```
PowerShell "running scripts is disabled" hatası verirse aynı işi cmd'de yap.

**1.3 Ekran kartını kontrol et.** HP Victus modellerinin çoğunda NVIDIA ekran kartı var ama VRAM miktarı modele göre değişiyor:
```bash
nvidia-smi
```

| Sonuç | Transformer eğitimi nerede |
|---|---|
| NVIDIA, 8 GB+ | Yerelde, varsayılan ayarlarla |
| NVIDIA, 6 GB | Yerelde, `--batch-size 8 --grad-accum 2` |
| NVIDIA, 4 GB | DistilBERT yerelde `--batch-size 4 --grad-accum 4 --grad-checkpointing`; RoBERTa Colab'da |
| Komut yok / AMD / hata | Hepsi Colab'da (Faz 5B) |

Yerelde "CUDA out of memory" hatası alırsan tabloda bir alt satırın ayarlarına geç.

**1.4 PyTorch kur.** https://pytorch.org/get-started/locally/ adresindeki seçiciden işletim sistemini, `pip`'i ve NVIDIA kartın varsa CUDA sürümünü seç (yoksa CPU), verdiği komutu venv içinde çalıştır. Doğrula:
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
NVIDIA kartın varsa `True` görmelisin.

**1.5 Testler**
```bash
pytest -q        # beklenen: 9 passed, 2 skipped
```

**1.6 Claude Code'u proje klasöründe başlat** ve ilk mesaj olarak bunu yaz:
```text
CLAUDE.md ve docs/UYGULAMA_REHBERI.md dosyalarını oku. Projeyi bana 5 maddede özetle,
değişmez kuralları kendi cümlelerinle tekrar et ve belirsiz gördüğün bir şey varsa sor.
Henüz kod yazma.
```
Özetinde bir eksik ya da yanlış anlama varsa şimdi düzelt; sonraki fazların hepsi bu anlayışın üstüne kurulacak.

---

## 2. Çalışma düzeni

1. Her faz için prompt'u yapıştır. Prompt'lar "önce planını yaz, onayımı bekle" diye bitiyor; planı okuyup onay ver.
2. Claude Code yazsın, çalıştırsın, hata çıkarsa kendisi düzeltsin. Çıktıları zaten kendisi görüyor, hata mesajını sana kopyalatmasına gerek yok.
3. **Kontrol et** listesini sen kontrol et. Sayılara bakmadan commit atma.
4. Commit at (Claude'a "fazı commit'le" diyebilirsin), sonra Claude'a `CLAUDE.md`'deki durum listesini güncellet.
5. Bir faz bitmeden sonrakine geçme. Yeni bir faza yeni bir oturumla başlamak bağlamı temiz tutar; `CLAUDE.md` her seferinde yine okunur.

**Her fazda şüphelenmen gereken üç durum:**
- Bir test F1'i 0,99–1,00 çıkıyorsa büyük ihtimalle veri sızıntısı (leakage) var.
- Claude "test setine göre seçtim/ayarladım" diyorsa dur; bu, kural 3'ün ihlali.
- `pytest -q` kırmızıysa o faz bitmemiştir.

---

## 3. Fazlar

### Faz 1: Veri indirme + EDA

**Hedef:** `data/raw/fake_job_postings.csv`, EDA grafikleri ve `results/eda_summary.md`.

**Prompt:**
```text
Faz 1'i yap.

1) scripts/01_download.py: kagglehub ile "shivamb/real-or-fake-fake-jobposting-prediction"
   setini indir, fake_job_postings.csv'yi data/raw/'a kopyala. Dosya zaten varsa indirme.
   Sonda shape'i ve fraudulent dağılımını (adet + oran) yazdır.

2) scripts/02_eda.py: data/raw/ dosyasından şunları üret:
   - sınıf dağılımı bar grafiği
   - şu alanların sınıfa göre boş kalma oranı (gruplu bar): company_profile, description,
     requirements, benefits, salary_range, department, employment_type
   - has_company_logo, has_questions, telecommuting ortalamaları sınıfa göre
   - metin uzunluğu (description karakter sayısı) dağılımı, sınıfa göre boxplot, log ölçek
   - her sınıfta en sık 20 kelime (sklearn ENGLISH_STOP_WORDS hariç)
   Grafikleri results/figures/eda_*.png (dpi=200, İngilizce etiketler), tüm sayısal
   tabloları results/eda_summary.md'ye yaz.

3) İkisini çalıştır. Sonra eda_summary.md'ye bakarak en belirgin 3 bulguyu bana Türkçe söyle.

Önce planını kısaca yaz, onayımı bekle.
```

**Kontrol et:**
- Shape `(17880, 18)`, dağılım 17.014 / 866 olmalı.
- `company_profile` ve `has_company_logo` farkı sahte ilanlarda belirgin mi? Bu bulgu M2'nin neden güçlü çıkabileceğini önceden açıklıyor.
- Grafikleri aç, etiketler okunuyor mu bak.

`kagglehub` indiremezse dosyayı Kaggle sayfasından elle indirip `data/raw/` içine koy, script'i tekrar çalıştır.

**Commit:** `faz 1: download + EDA`

---

### Faz 2: Ön işleme + bölme

**Hedef:** `data/processed/processed.csv`. Bütün modeller bu tek dosyayı ve içindeki bölmeyi kullanacak.

**Prompt:**
```text
Faz 2: scripts/03_preprocess.py yaz ve çalıştır.

- data/raw/fake_job_postings.csv'yi oku.
- src.preprocess'teki build_text ile "text", meta_prefix + text ile "text_meta" sütunlarını üret.
- "text" üzerinden drop_duplicates yap, kaç satır silindiğini yazdır. Aynı metin farklı
  etiketlerle geçiyorsa onların sayısını da ayrıca raporla.
- Seed 42, tabakalı bölme: önce %70 train / %30 geri kalan, sonra geri kalanı yarı yarıya val/test.
- "split" sütununu ekle, data/processed/processed.csv'ye yaz.
- Split başına satır sayısı, sahte sayısı ve sahte oranını tablo olarak yazdır.
- processed.csv zaten varsa üzerine YAZMA; ancak --force verilirse yazsın.

Sonra pytest -q çalıştır; test_split_integrity artık atlanmamalı ve geçmeli.
Önce planını kısaca yaz, onayımı bekle.
```

**Kontrol et:**
- Üç split'te sahte oranı neredeyse aynı (yaklaşık 0,048) olmalı.
- Test setinde 130 civarı sahte ilan olmalı.
- `pytest -q` → 10 passed, 1 skipped.

**Commit:** `faz 2: preprocessing + fixed split`

---

### Faz 3: Klasik modeller (M1 ×3, M2)

**Hedef:** 4 tahmin dosyası (`results/preds_*.csv`) ve 2 kayıtlı model.

**Prompt:**
```text
Faz 3: scripts/04_train_classical.py yaz ve çalıştır.

M1 (üç varyant, hepsi aynı vektörleştirici):
  TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=100_000, sublinear_tf=True)
  + LogisticRegression(max_iter=2000)
  - m1_tfidf_lr_noweight   : class_weight yok
  - m1_tfidf_lr            : class_weight="balanced"
  - m1_tfidf_lr_oversample : imblearn pipeline + RandomOverSampler(random_state=42)
M2:
  - m2_meta : src.preprocess.build_meta + HistGradientBoostingClassifier(class_weight="balanced", random_state=42)

Hepsi sadece train'e fit edilsin; val+test olasılıkları save_preds ile kaydedilsin.
Kaydet: models/m1_tfidf_lr.joblib (tüm pipeline), models/m2_meta.joblib = (model, list(meta_columns)).
Her model için sadece VALIDATION sonuçlarını yazdır: best_threshold, o eşikteki F1, PR-AUC.
Test sonuçlarına bu fazda bakma.

Sonra pytest -q. Önce planını kısaca yaz, onayımı bekle.
```

**Kontrol et:**
- `noweight` modelinin recall'u diğerlerinden düşük mü? Dengesizliğin etkisi raporda tam olarak bu karşılaştırmayla gösterilecek.
- `m2_meta`'nın val PR-AUC'u, yani sadece meta ile ne kadar ileri gidilebildiği.
- `pytest -q` yeşil; `test_prediction_files_follow_contract` artık çalışıyor olmalı.

**Commit:** `faz 3: classical models M1 x3, M2`

---

### Faz 4: Sonuç tablosu script'i

**Hedef:** Her yeni model eklendiğinde tekrar çalıştırılacak tek değerlendirme script'i.

**Prompt:**
```text
Faz 4: scripts/06_results.py yaz ve çalıştır.

- results/preds_*.csv dosyalarının hepsini oku (results/smoke/ hariç).
- Her model: eşik = best_threshold(val), test'te evaluate(...) + F1 için bootstrap_ci (n=1000).
- Bir "majority (always legit)" satırı ekle: test'te her şeye 0 olasılık.
- Tabloyu test PR-AUC'a göre sırala; results/results_table.csv ve results/results_table.md
  olarak yaz. Sütunlar: model, threshold, precision, recall, f1, f1_95ci, pr_auc, roc_auc, accuracy.
- results/figures/pr_curves.png: tüm modellerin test PR eğrileri tek grafikte; yatay kesikli
  çizgi = test sahte oranı (random baseline).
- results/figures/confusion_<en_iyi_model>.png: test PR-AUC'u en yüksek modelin confusion matrix'i.
- --compare A B argümanı: A ve B'nin test tahminlerini job_id'ye göre hizala, paired_bootstrap
  ile F1 farkını ve %95 GA'yı yazdır; sonucu results/comparisons.md'ye ekle.

Çalıştır, sonra --compare m1_tfidf_lr m1_tfidf_lr_noweight ve --compare m1_tfidf_lr m2_meta.
Tabloyu bana göster. Önce planını kısaca yaz, onayımı bekle.
```

**Kontrol et:**
- Majority satırında accuracy yaklaşık 0,95 ama F1 0 olmalı. Bu satır raporda "accuracy neden yanıltıcı" argümanının kanıtı.
- Güven aralıkları geniş mi? Küçük F1 farkları bu yüzden anlamsız olabilir.

**Commit:** `faz 4: results table, PR curves, paired comparisons`

---

### Faz 5: Transformer'lar (M3a, M4, M3b)

Kurulumda (1.3) seçtiğin yola göre 5A ya da 5B.

#### 5A: Yerel NVIDIA GPU

**Prompt:**
```text
Faz 5: scripts/05_train_transformer.py hazır geldi ama henüz hiç çalıştırılmadı.
1) Önce şunu çalıştır:
   python scripts/05_train_transformer.py --model distilbert-base-uncased --text-col text --run-name m3_distilbert --smoke
   Hata çıkarsa script'i düzelt (veri sözleşmesine ve CLI argümanlarına dokunma) ve tekrar dene.
2) Smoke geçince nvidia-smi çıktıma göre üç tam eğitim için önerdiğin komutları
   (batch-size / grad-accum / grad-checkpointing ayarlarıyla) ve smoke süresinden yola çıkan
   kaba süre tahminini yaz. Tam eğitimleri BAŞLATMA; ben ayrı bir terminalde çalıştıracağım.
```

Tam eğitimleri **ayrı bir terminalde kendin** çalıştır (venv aktif, repo kökünde). Uzun süren işleri Claude Code oturumuna bağlamamak daha güvenli:
```bash
python scripts/05_train_transformer.py --model distilbert-base-uncased --text-col text      --run-name m3_distilbert
python scripts/05_train_transformer.py --model distilbert-base-uncased --text-col text_meta --run-name m4_distilbert_meta
python scripts/05_train_transformer.py --model roberta-base            --text-col text      --run-name m3_roberta
```
(VRAM ayarlarını Claude'un önerdiği şekilde ekle.) Laptop'u prize tak ve eğitim sırasında uyku moduna girmesini kapat.

#### 5B: Colab

**Prompt:**
```text
Faz 5 (Colab yolu): notebooks/colab_train.ipynb oluştur. Hücreler:
1) Google Drive'ı bağla, MyDrive/fake-job-detector klasörüne geç (repo'yu processed.csv dahil
   oraya yükleyeceğim).
2) pip install -q datasets accelerate; transformers sürümünü yazdır, 4.46'dan eskiyse güncelle.
3) GPU'yu doğrula (torch.cuda.get_device_name).
4) 05_train_transformer.py'yi --smoke ile çalıştır.
5) Üç tam run için ayrı hücreler: m3_distilbert, m4_distilbert_meta, m3_roberta.
6) results/preds_m3_*.csv, results/preds_m4_*.csv ve models/m3_*, models/m4_* klasörlerini
   tek bir transformer_outputs.zip'e koyan hücre.
Önce planını kısaca yaz, onayımı bekle.
```
Sonra kendin yap:
1. Repo klasörünü `data/processed/processed.csv` dahil zip'leyip Drive'a `MyDrive/fake-job-detector` olarak çıkar.
2. Colab'da GPU'yu aç (Runtime → Change runtime type → T4 GPU) ve notebook'u sırayla çalıştır.
3. `transformer_outputs.zip`'i indirip yerel repoda aç.

#### 5A ve 5B'nin ortak kapanışı

**Prompt:**
```text
Transformer tahmin dosyaları geldi. pytest -q çalıştır, sonra 06_results.py'yi çalıştır ve
şu karşılaştırmaları yap: --compare m3_distilbert m1_tfidf_lr, --compare m4_distilbert_meta m3_distilbert,
--compare m3_roberta m3_distilbert. Sonuç tablosunu ve H1 (transformer > TF-IDF) hakkında
güven aralıklarına dayanan kısa yorumunu yaz.
```

**Kontrol et:**
- `pytest -q` yeşil mi? Contract testi, transformer tahminlerinin doğru satırlara ait olduğunu da doğruluyor.
- M4, M3a'dan anlamlı ölçüde iyi mi? Ablation'ın cevabı burada.

**Commit:** `faz 5: transformer models M3a, M3b, M4`

---

### Faz 6: Modern stres seti üretimi

**Hedef:** Gözden geçirilmiş, ~280–300 sentetik ilan: `data/stress_test/stress_test.csv`.

Proposal'da "a single large language model" diye yazdık. İlanları Claude Code'un kendisi üretebilir. Raporda hangi modeli ve hangi tarihi kullandığını belirtmen yeterli.

**Prompt:**
```text
Faz 6: modern stres seti. CLAUDE.md kural 10'a uy.

Sahte türler (her tür 20 ilan = 2 parti × 10):
  task_scam (like/yorum görevleri, kripto ödeme), reshipping (kargo yeniden gönderme),
  fake_check (ekipman için çek + fark iadesi), messaging_app_interview (WhatsApp/Telegram mülakatı),
  upfront_fee (eğitim/sertifika/vize ücreti), identity_harvest ("veri girişi" bahanesiyle
  kimlik/banka bilgisi), fake_recruiter (işe alım uzmanı taklidi, kurgusal şirketle)
Gerçek kategoriler (her biri 18 ilan = 2 parti × 9):
  software, healthcare, retail, logistics, education, customer_support_remote, internship, part_time

Her parti ayrı bir JSON dosyası olsun: data/stress_test/raw/<fraud|legit>_<tür>_<01|02>.json
JSON array; her elemanın anahtarları tam olarak src/preprocess.py'deki STRESS_COLS.
fraudulent 0/1; scam_type gerçeklerde "legit". salary_range yoksa "".
- Uzunluk, ton ve yazım kalitesi çeşitli olsun; sahte ilanların bir kısmı profesyonel ve ince olsun.
- Meta alanları sınıfla ilişkili olmasın: sahte ilanların bir kısmında has_company_logo=1 ve maaş
  olsun, gerçeklerin bir kısmı uzaktan ve maaşsız olsun.
- EMSCAD'deki ilanları kopyalama, tamamen yeni yaz. Sadece kurgusal şirket isimleri kullan;
  iletişim bilgileri [EMAIL] / [PHONE] / [URL] olsun.

İlk iki partiyi (fraud_task_scam_01 ve legit_software_01) üret ve DUR; birer örneği bana göster.
Onayımdan sonra kalanları üret.

Hepsi bitince scripts/07_build_stress_set.py yaz ve çalıştır:
JSON'ları birleştir, eksik sütunları None yap, "" değerlerini None'a çevir,
job_id = ST-001..., text ve text_meta üret, split="stress", data/stress_test/stress_test.csv'ye yaz.
Sınıf ve tür dağılımını yazdır; has_company_logo, salary verilmiş mi, telecommuting
ortalamalarını sınıfa göre yazdır (arada belirgin fark olmamalı).
Ayrıca data/stress_test/README.md'ye üretim protokolünü yaz: hangi model, tarih, türler, kurallar.
```

**Kontrol et (asıl iş burada senin):**
- İlanları oku. Gerçekçi olmayanları ve birbirinin kopyası gibi duranları sildir; neyi neden sildiğini `data/stress_test/review_log.md`'ye yazdır. Raporda "manually reviewed" demenin dayanağı bu dosya.
- Meta ortalamaları iki sınıfta yakın mı?
- Silmelerden sonra `07_build_stress_set.py`'yi tekrar çalıştır.

**Commit:** `faz 6: synthetic stress-test set + review log`

---

### Faz 7: Stres testi değerlendirmesi

**Hedef:** H3'ün cevabı: modeller bugünkü dolandırıcılıklarda ne kadar düşüyor, hangi türler kaçıyor?

**Prompt:**
```text
Faz 7: scripts/08_eval_stress.py yaz ve çalıştır.

- data/stress_test/stress_test.csv'yi oku.
- Olasılıkları üret: M1 (models/m1_tfidf_lr.joblib, "text"); M2 ((model, cols) yükle,
  build_meta(st).reindex(columns=cols, fill_value=0)); M3/M4 (models/<run>/, 512 token
  truncation, batch'li inference, GPU varsa GPU). Her biri için save_preds(..., prefix="stress").
- Eşikleri results/results_table.csv'den al (val'de seçilmiş olanlar), yeniden seçme.
- results/stress_results.csv + .md: model, test_f1, stress_f1, f1_drop, stress_f1_95ci,
  test_recall, stress_recall, stress_false_alarm_rate (gerçek ilanlarda sahte denme oranı).
- Stres F1'i en yüksek model için scam_type bazında tespit oranı tablosu (gerçeklerde yanlış alarm
  oranı) → results/stress_by_type.md ve results/figures/stress_by_type.png (yatay bar).
Sonuçları bana yorumla: H3 destekleniyor mu, hangi türler kaçıyor?
Önce planını kısaca yaz, onayımı bekle.
```

**Kontrol et:**
- 2014'te yaygın olmayan türler (`task_scam`, `messaging_app_interview`) daha mı çok kaçıyor? Öyleyse bu, projenin en güçlü bulgusu.
- Düşüş, transformer'larda TF-IDF'e göre daha mı az (H3'ün ikinci yarısı)?

**Commit:** `faz 7: stress-test evaluation`

---

### Faz 8: Açıklanabilirlik + hata analizi

**Prompt:**
```text
Faz 8.

1) src/explain.py: explain_linear(pipeline, text, k=8) fonksiyonu. m1_tfidf_lr pipeline'ından
   vektörleştirici ve logistic regression'ı alsın, her n-gram'ın katkısını
   (tfidf değeri × katsayı) hesaplayıp en büyük k tanesini (ngram, katkı) listesi olarak dönsün.
   Ayrıca top_ngrams(pipeline, n=20) -> (en_sahte, en_gercek). tests/test_explain.py ile test et
   (küçük bir sahte pipeline üzerinde).
2) scripts/09_explain.py:
   - en "sahte" ve en "gerçek" 20 n-gram → results/top_ngrams.md + results/figures/top_ngrams.png
   - en iyi transformer'ın test setindeki hatalarından 10 false negative + 10 false positive
     (metnin ilk 600 karakteri, olasılık, eşik) → results/error_samples.md
   - aynı 20 örnek için M1'in explain_linear çıktısını da ekle
   - opsiyonel: shap kuruluysa en iyi transformer için 3 örneğin token katkılarını HTML olarak
     results/figures/shap_example_<n>.html'e yaz (metni 2000 karakterde kırp)
3) error_samples.md'yi oku ve hata örüntülerini 5 maddede özetle (rapordaki Error Analysis için).
Önce planını kısaca yaz, onayımı bekle.
```

**Kontrol et:** En "sahte" n-gram'lar mantıklı mı (para, ödeme, evden çalışma vb.)? Listede saçma ya da veri kalıntısı gibi duran ifadeler varsa raporda bunu dürüstçe yaz; bu da bir bulgu.

**Commit:** `faz 8: explainability + error analysis`

---

### Faz 9: Gradio demo

**Prompt:**
```text
Faz 9: app/app.py (Gradio).
- Girdi: title, company profile, description, requirements, benefits için 5 metin kutusu.
- src.preprocess.build_text ile birleştir; models/m1_tfidf_lr.joblib ile olasılık;
  eşik = results/results_table.csv'deki m1_tfidf_lr eşiği.
- Çıktı: gr.Label (fraudulent / legitimate olasılıkları) + gr.Markdown
  (karar + src.explain.explain_linear ile sahteliğe iten ifadeler).
- models/m3_distilbert varsa bir dropdown ile model seçilebilsin
  (gerekçe sadece M1 için gösterilsin, transformer seçiliyse bunu belirt).
- examples: stres setinden 1 sahte + 1 gerçek ilan.
- python app/app.py ile localhost'ta açılsın. Arayüz İngilizce olsun.
Çalıştır, açıldığını doğrula. Önce planını kısaca yaz, onayımı bekle.
```

**Kontrol et:** Tarayıcıda aç, örnek ilanları dene, boş girdide hata vermediğini gör. Sunumda canlı göstereceksin.

**Commit:** `faz 9: Gradio demo`

---

### Faz 10: Rapor taslağı

**Prompt:**
```text
Faz 10: docs/report_draft.md (akademik İngilizce).

Yapı: Abstract; Introduction (katkılar 3 madde); Related Work (proposal'daki bölümü genişlet);
Data (EMSCAD, EDA bulguları, dengesizlik, ön işleme, duplicate temizliği);
Method (M1–M4, dengesizlik yöntemleri, eşik seçimi, stres setinin üretim protokolü);
Experiments and Results:
  Tablo 1 ana sonuçlar (results_table.md), Tablo 2 dengesizlik yöntemleri (m1 varyantları),
  Tablo 3 ablation (metin / meta / ikisi), Tablo 4 stres testi (stress_results.md + stress_by_type.md),
  şekiller results/figures/'tan;
Error Analysis (Faz 8 özeti); Limitations (sentetik stres seti, 512 token kesmesi,
tek veri kaynağı, sadece İngilizce); Conclusion and Future Work.

Kurallar: sayıları SADECE results/ altındaki dosyalardan al; H1–H3 için güven aralıklarına
dayanarak "supported / partially supported / not supported" de; abartma; eksik yerde [TODO].
Kaynakçayı proposal'daki 12 kaynakla aynı numaralarla kullan.
```

**Kontrol et:** Rapordaki her sayıyı `results/` dosyalarıyla tek tek karşılaştır. Her iddiayı oku ve "bunu gerçekten gösterdik mi?" diye sor.

**Commit:** `faz 10: report draft`

---

## 4. Sık yapılan hatalar

1. **Accuracy raporlamak.** %95'i her şeye "gerçek" diyen model de alıyor.
2. **Vektörleştiriciyi veya oversampling'i bütün veriye uygulamak.** Pipeline kullan, sadece train'e fit et.
3. **Eşiği test setinde seçmek.**
4. **Bölmeyi yeniden yapmak.** `processed.csv` bir kez üretilir (`--force` olmadan üzerine yazılmaz).
5. **Duplicate ilanları temizlememek.** Skor şişer.
6. **Stres setinde sadece sahte ilanları LLM'e yazdırmak.** İki sınıf da aynı kaynaktan olmalı.
7. **Güven aralığı vermeden "A, B'den iyi" demek.** Test setinde yalnızca yaklaşık 130 sahte ilan var.
8. **Claude'un yazdığı sayıyı kontrol etmeden rapora koymak.** Kaynak her zaman `results/` dosyaları.

---

## Ek A: Haftalık takvim (proposal ile aynı)

| Hafta | Fazlar |
|---|---|
| 1 | Kurulum, Faz 1 |
| 2 | Faz 2, 3, 4 |
| 3 | Faz 5: M3a (DistilBERT) |
| 4 | Faz 5: M4, M3b; dengesizlik karşılaştırması |
| 5 | Faz 6, 7 |
| 6 | Faz 8, 9 |
| 7 | Faz 10, sunum |

Vakit daralırsa en son M3b (RoBERTa) kalsın. Proposal'daki hiçbir hipotez ona bağlı değil.

## Ek B: Stres seti JSON örneği

```json
[
  {
    "title": "Remote Product Review Associate",
    "company_profile": "Quorvex Digital is a fast-growing e-commerce optimisation agency.",
    "description": "Complete simple online tasks such as rating products and liking videos. Earn daily commissions credited to your account. Contact our hiring coordinator on [PHONE] via WhatsApp to start today.",
    "requirements": "Smartphone, 1-2 hours a day, no experience needed.",
    "benefits": "Daily payouts in USDT, flexible hours.",
    "has_company_logo": 1,
    "salary_range": "300-900 USD/week",
    "telecommuting": 1,
    "has_questions": 0,
    "employment_type": "Part-time",
    "required_experience": "Not Applicable",
    "required_education": "Unspecified",
    "fraudulent": 1,
    "scam_type": "task_scam"
  }
]
```
