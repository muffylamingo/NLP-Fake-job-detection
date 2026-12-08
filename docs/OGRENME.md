# Öğrenme Defteri: Sahte İş İlanı Tespiti

Bu dosya projeyi **sunabilecek kadar anlamak** için. Her faz dört parçadan oluşuyor:

1. **Konu**: kavram nedir, neden var?
2. **Projemde ne oldu**: bu fazda gerçekte ne yaptık, hangi sayılar çıktı?
3. **Günlük hayattan örnek**
4. **Hobilerden örnek**: D&D, oyunlar, anime

Bir faz bitince bölümü buraya eklenir. Sayılar her zaman `results/` altındaki dosyalardan alınır.

---

## Büyük resim (sunumun ilk slaytı)

**Problem:** İş ilanı sitelerinde sahte ilanlar var. Amaçları ya paranı ("eğitim ücreti", "ekipman parası") ya da kimlik/banka bilgini almak. Siteler her ilanı elle kontrol edemez, otomatik bir filtre lazım.

**Ne yapıyoruz:** Bir ilanı okuyup "bu ilanın sahte olma olasılığı %X, çünkü şu ifadeler şüpheli" diyen bir NLP sistemi.

**Veri:** EMSCAD. 2012–2014 yıllarından 17.880 gerçek ilan, bunların sadece 866'sı (%4,8) sahte.

**Projenin asıl sorusu (katkı):**
1. Model ilanın **metnini** mi anlıyor, yoksa "logo yok", "maaş yazılmamış" gibi **kısayollara** mı bakıyor? (ablation)
2. 2014 verisiyle eğitilen model **bugünün** dolandırıcılıklarını (kripto ile ödenen "like at" görevleri, WhatsApp mülakatları...) yakalayabiliyor mu? (stres testi)
3. Sonuçları tek bir sayı olarak değil, **güven aralığıyla** veriyoruz (bootstrap).
4. Demo, kararın **gerekçesini** de gösteriyor (açıklanabilirlik).

**Modeller:**

| Kod | Model | Ne görüyor | Neden var |
|---|---|---|---|
| M1 | TF-IDF + Logistic Regression | Sadece metin | Klasik, hızlı taban çizgisi (baseline) |
| M2 | Gradient Boosting | Sadece meta (logo, maaş, uzaktan çalışma...) | Kısayollar ne kadar güçlü? |
| M3 | DistilBERT / RoBERTa | Sadece metin | Bağlamı anlayan modern model |
| M4 | DistilBERT | Metin + meta (metne çevrilmiş) | Hibrit; M3 ile kıyaslanınca metaya ne kadar yaslandığı görülür |

**Hipotezler:**
- **H1:** Transformer'lar (M3) TF-IDF'ten (M1) daha iyi.
- **H2:** Sadece meta (M2) şaşırtıcı derecede güçlü, yani kısayol riski var.
- **H3:** Bütün modeller modern stres setinde düşer; transformer'lar daha az düşer.

> 🎲 **D&D benzetmesi (bütün proje):** Şehrin lonca panosunda görev ilanları asılı. Bazıları sahte: "Mağaraya gel, önce 50 altın 'ekipman ücreti' öde" diyen tuzaklar. Biz loncanın katibine (modele) eski kayıtlardan "hangi ilanlar tuzak çıktı" öğretiyoruz. Sonra iki şeyi test ediyoruz: Katip ilanı **okuyarak** mı karar veriyor, yoksa sadece "mühür var mı yok mu"ya (logo = meta) mı bakıyor? Ve 10 yıl önceki tuzaklarla eğitilen katip, bugünün yeni numaralarını (büyülü kristal ile ödeme = kripto) fark edebiliyor mu?

---

## Faz durumu

| Faz | Konu | Durum |
|---|---|---|
| 0 | Kurulum: venv, git, GPU | ✅ |
| 1 | Veri indirme + keşifsel analiz (EDA) | ✅ |
| 2 | Ön işleme + train/val/test bölme | ✅ |
| 3 | Klasik modeller (M1 ×3, M2) | ✅ |
| 4 | Sonuç tablosu, güven aralıkları | ✅ |
| 5 | Transformer'lar (M3, M4) | ✅ |
| 6 | Modern stres seti üretimi | ✅ |
| 7 | Stres testi değerlendirmesi | ✅ |
| 8 | Açıklanabilirlik + hata analizi | ✅ |
| 9 | Gradio demo | ✅ |
| 10 | Rapor taslağı | ✅ |

---

## Faz 0: Kurulum

### Konu

**Sanal ortam (venv):** Projeye özel, izole bir Python kurulumu. Bu projenin kütüphane sürümleri bilgisayardaki diğer projeleri bozmaz, onlar da bunu bozmaz. `requirements.txt`, ortamı başka bir bilgisayarda aynen kurmanın tarifi.

**Git ve `.gitignore`:** Git kodun her halinin fotoğrafını (commit) saklar; bir şey bozulursa geri dönersin. `.gitignore` git'e "bunları takip etme" der. Bizde üç tür dosya dışarıda kalıyor:
- **Büyük ve tekrar üretilebilen** dosyalar: ham veri, işlenmiş veri, eğitilmiş modeller (yüzlerce MB). Script'lerle yeniden üretilebildikleri için repoya koymaya gerek yok.
- **Gizli** dosyalar: `.env`, `kaggle.json` (API anahtarı). Bunlar GitHub'a giderse herkes görür.
- **Çöp** dosyalar: `__pycache__`, `.venv`.

Stres seti JSON'ları ve sonuç tabloları ise küçük ve **elle/emekle üretildiği** için repoya giriyor.

**Seed (tohum) ve tekrarlanabilirlik:** Rastgele bölme, model başlangıç ağırlıkları gibi her şey "rastgele"; seed sabitlenince (bizde her yerde 42) kod her çalıştığında aynı sonucu verir. Hoca kodu çalıştırınca aynı tabloyu görmeli.

**GPU ve CUDA:** Transformer eğitimi milyonlarca matris çarpımı demek. GPU bunları paralel yapar; CUDA, PyTorch'un NVIDIA kartla konuşma dili.

### Projemde ne oldu

- Bilgisayarda **RTX 4060 Laptop, 8 GB VRAM** var. Rehberdeki tabloya göre bu "yerelde, varsayılan ayarlarla" satırı; Colab'a gerek yok.
- Python 3.13 ile `.venv` kuruldu; `requirements.txt` + CUDA'lı PyTorch (cu128) yüklendi.
- `.gitignore`'a starter'dakilere ek olarak gizli dosyalar (`.env`, `kaggle.json`), `.pytest_cache`, zip'ler ve Gradio önbelleği eklendi.
- `pytest -q`: veri olmadığı için veri testleri atlanıyor, geri kalanı geçiyor.

### Günlük hayat örneği

**venv:** Her yemek için ayrı tencere kullanmak. Mantıyı yaptığın tencerede aynı anda tatlı pişirirsen tatlar karışır.
**.gitignore:** Taşınırken kutulara her şeyi koyarsın ama çöp poşetini ve kasadaki parayı koymazsın: biri gereksiz, öbürü gizli.
**Seed:** Bir yemek tarifinde "bir tutam tuz" yerine "5 gram tuz" yazmak. Herkes aynı tadı alır.

### Hobilerden örnek

- **Oyun (save/commit):** Git commit'leri oyundaki **save noktaları** gibi. Boss'tan önce kaydedersin; ölürsen (kod bozulursa) son kayda dönersin. `.gitignore` ise save dosyasına geçici önbelleği ve grafik ayarlarını koymamak.
- **Oyun (seed):** Minecraft'ta aynı **world seed**'i giren herkes aynı dünyayı görür. Bizim `seed=42` de aynı bölmeyi ve aynı sonuçları garantiliyor.
- **D&D (venv):** Her kampanyanın kendi karakter sayfası ve kural seti (homebrew) vardır. Bir kampanyadaki ev kuralı öbürüne sızmaz; venv de projeleri böyle ayırır.
- **Anime (GPU):** GPU, *Naruto*'daki **gölge klonları** gibi: tek bir güçlü ninja (CPU) yerine binlerce klon aynı anda basit işleri (çarpma) yapar.

---

## Faz 1: Veri indirme + Keşifsel Veri Analizi (EDA)

### Konu

**EDA (Exploratory Data Analysis):** Model kurmadan önce veriye bakmak: kaç örnek var, sınıflar dengeli mi, hangi alanlar boş, sınıflar arasında gözle görülür farklar neler? Amaç iki şey: (1) modelin neyi öğrenebileceğini önceden tahmin etmek, (2) **tuzakları** (sızıntı, kısayol, kopya veri) model kandırmadan önce yakalamak.

**Sınıf dengesizliği (class imbalance):** Bir sınıf çok nadir olduğunda "hep çoğunluk sınıfını söyle" stratejisi yüksek doğruluk (accuracy) alır ama hiçbir işe yaramaz. Bu yüzden accuracy yerine sahte sınıfın precision / recall / F1 değerlerine ve PR-AUC'a bakacağız.

**Eksik değer bir sinyal olabilir:** "Şirket profili boş" bilgisi, profilin içeriği kadar önemli olabilir. Ama bu bir **kısayol** (shortcut) riskidir: model ilanı anlamadan "boşsa sahte" demeyi öğrenebilir, dolandırıcı da sadece o alanı doldurarak modeli atlatır.

**Log-oran (log ratio):** "En sık kelimeler" iki sınıfta da aynı çıkar (work, experience, team), çünkü her iş ilanında bunlar geçer. Bir kelimenin bir sınıfta **diğerine göre ne kadar fazla** geçtiğine bakmak çok daha bilgilendiricidir: `log(sahtede sıklığı / gerçekte sıklığı)`.

**Veri sızıntısı (data leakage):** Modelin test sırasında, gerçek hayatta elinde olmayacak bir ipucunu kullanması. Sonuç olarak skor şişer ama model gerçekte o kadar iyi değildir.

### Projemde ne oldu

Kaynak: `results/eda_summary.md`, `results/figures/eda_*.png`

- **Boyut ve denge:** 17.880 ilan, 866 sahte (**%4,84**). Her şeye "gerçek" diyen model %95,2 accuracy alır, F1'i ise 0 olur.
- **En güçlü meta farkı:** Şirket profili sahte ilanların **%67,8'inde boş**, gerçeklerin sadece %16'sında. Şirket logosu gerçeklerin %81,9'unda, sahtelerin sadece %32,7'sinde var. Bu, **M2'nin (sadece meta) güçlü çıkacağının** ve H2'nin muhtemelen destekleneceğinin ilk işareti.
- **Metin uzunluğu:** Sahte ilanlar biraz daha kısa (medyan 845'e karşı 1.027 karakter), ama dağılımlar büyük ölçüde örtüşüyor; tek başına güçlü bir sinyal değil.
- **Anonimleştirilmiş iletişim bilgisi:** EMSCAD'de linkler, e-postalar ve telefonlar `#EMAIL_9f3a...#` gibi hash'li yer tutuculara çevrilmiş. Sahte ilanlarda e-posta (%20 vs. %7) ve telefon (%9 vs. %3) daha sık. Bu meşru bir sinyal: dolandırıcı seni platform dışına çekmek ister. **Ama** aynı e-posta hash'i 38 sahte ilanda, aynı URL hash'i 85 sahte ilanda geçiyor. Bunlar dolandırıcının **parmak izi**. Model bunları ezberlerse "dolandırıcılığı" değil "bu kişiyi" tanımayı öğrenir. → Faz 2'de hepsini tek tip `[EMAIL]`, `[URL]`, `[PHONE]` yapacağız. Böylece "e-posta var" bilgisi korunur, kimlik gider; stres setiyle de aynı biçimde olur.
- **Projenin en önemli EDA bulgusu: sahte ilanlar "kampanya" hâlinde geliyor.** Sahte ilanlarda en orantısız geçen kelimeler genel dolandırıcılık kelimeleri değil:
  - Taklit edilen şirket adları: *aker, subsea, accion, novation, expro, aecom, netgear*
  - Aynı şekilde tekrarlanan yazım hataları: *recruitng, makeing, fiit, bonues* (her biri tam 35–43 kez)

  Yani bir dolandırıcı aynı şablonu onlarca kez küçük değişikliklerle yayınlamış. Tam kopyaları sildikten sonra bile sahte ilanların **%32'sinin %90'dan fazla benzeyen bir kardeşi** var. Rastgele bölmede bu kardeşlerden biri train'e, biri test'e düşerse model test ilanını "hatırlar"; skor şişer.
- **Gerçek ilanlarda da kısayol var:** *greece, athens, berlin, european, tefl* gibi kelimeler. EMSCAD Yunan bir şirketin (Workable) sisteminden toplandığı için gerçek ilanlarda Avrupa/Yunanistan ağırlıklı. Model "Yunanistan geçiyorsa gerçek" diye bir coğrafya kısayolu öğrenebilir.

### Günlük hayattan örnek

- **Dengesizlik:** Havalimanında bavulların %99,9'u temiz. "Hepsi temiz" diyen bir güvenlik görevlisi %99,9 doğruluğa sahip ama tek işi olan şeyi (tehlikeli bavulu bulmayı) hiç yapmıyor.
- **Eksik alan sinyali:** Sana gelen bir iş teklifinde şirket adı, web sitesi, adres yoksa şüphelenirsin. Ama bunu bilen bir dolandırıcı sahte bir şirket profili yazıp bu kontrolü kolayca geçer.
- **Parmak izi / kampanya:** Polis bir dolandırıcıyı telefon numarasından yakalıyor. Bu, o dolandırıcı için işe yarar; ama numarasını değiştiren yeni bir dolandırıcıyı yakalamaz. Polis "dolandırıcılığın yöntemini" değil, "bir numarayı" öğrenmiş olur.
- **Kopya veri:** Sınavda, çalışma kâğıdındaki soruların aynısı çıkarsa yüksek not alırsın ama konuyu bildiğin kanıtlanmaz.

### Hobilerden örnek

- **D&D (dengesizlik):** Zindandaki sandıkların 20'de biri **mimic**. "Hiçbir sandık mimic değildir" diyen oyuncu %95 haklı çıkar... ve ilk mimic'te ölür. Önemli olan %95 değil, o %5'i yakalamak.
- **D&D (parmak izi):** DM, kampanyadaki her hain NPC'ye tembellikten "Gary" adını veriyor. Oyuncular kısa sürede "Gary = hain" demeyi öğrenir; olay örgüsünü çözmeyi değil. *(Gerçekten de "gary" kelimesi sahte ilanlarda en orantısız geçen 16. kelime çıktı!)* Yeni bir DM'in haini "Bob" olursa bu oyuncular hiçbir şey fark etmez.
- **Oyun (kopya veri ve ezber):** Bir speedrunner bir bölümü ezberleyerek çok hızlı bitirir. Bu, oyunu iyi oynadığını göstermez; **randomizer** (rastgele harita) açınca gerçek beceri ortaya çıkar. Bizim yakın-kopya temizliğimiz ve stres setimiz, modelin "randomizer modu".
- **Oyun (kısayol):** Bir oyunda düşmanlar hep kırmızı zırh giyiyorsa "kırmızı = düşman" diye ateş edersin. Mavi zırhlı bir casus gelince fark etmezsin. Logo/şirket profili de bizim "kırmızı zırhımız".
- **Anime:** *Death Note*'ta L, Kira'yı yaptığı öldürmelerin **örüntüsünden** (saatler, kurbanlar) bulur; tek bir ipucuna (yüz, isim) bağlı kalmaz. Biz de modelin tek bir yüzeysel ipucuna değil, dolandırıcılığın örüntüsüne bakmasını istiyoruz.

---

## Faz 2: Ön işleme + Veri Bölme (sızıntısız)

### Konu

**Ön işleme (preprocessing):** Ham veriyi modelin okuyabileceği tek bir biçime getirmek. Bizde:
- Beş metin alanı (başlık, şirket profili, açıklama, gereksinimler, yan haklar) `[TITLE] ... [DESCRIPTION] ...` işaretleriyle tek bir metne birleştiriliyor. Sıra sabit: başlık ve şirket profili her zaman başta, böylece transformer'ın 512 token sınırında kesilmiyorlar.
- HTML etiketleri ve linkler temizleniyor.

**Train / Validation / Test (70/15/15):**

| Parça | Görevi | Sınav benzetmesi |
|---|---|---|
| Train | Model buradan öğrenir | Ders çalışmak |
| Validation | Ayarlar burada seçilir (eşik, en iyi epoch) | Deneme sınavı |
| Test | Sadece en sonda, **bir kez** bakılır | Final sınavı |

**Tabakalı bölme (stratified split):** Her parçada sahte ilan oranı aynı tutulur. Yoksa şans eseri test setine çok az sahte ilan düşebilir.

**Veri sızıntısı ve yakın-kopyalar:** Test setinde train'dekinin neredeyse aynısı olan örnekler varsa test "yeni sorular sınavı" olmaktan çıkar, "ezber sınavı" olur. Çözüm **grup duyarlı bölme (group-aware split):** önce birbirine çok benzeyen ilanları aynı **gruba** koyarız, sonra her grubu bütün olarak tek bir parçaya göndeririz. Bir grubun bir kısmı train'de, bir kısmı test'te olamaz.

**Benzerlik nasıl ölçülüyor?** Her ilan TF-IDF ile bir vektöre çevriliyor (hangi kelimeler, ne kadar ayırt edici). İki vektör arasındaki **kosinüs benzerliği** 1'e yakınsa metinler neredeyse aynıdır. 0,8'in üstündeki çiftler birbirine bağlanıyor, birbirine bağlı ilanlar da aynı grup oluyor (**connected components**). Bu adımda etiket (sahte/gerçek) hiç kullanılmıyor, sadece metin benzerliğine bakılıyor.

**Kontrol deneyi:** Bir değişkenin etkisini ölçmek için her şeyi aynı tutup sadece o değişkeni değiştirmek. Bizde değişen tek şey bölme yöntemi.

### Projemde ne oldu

Kaynak: `results/split_report.md`

- **Yer tutucular:** `#EMAIL_9f3a...#` gibi hash'li yer tutucular `[EMAIL]`, `[URL]`, `[PHONE]` yapıldı (`src/preprocess.py` → `clean()`, testi `tests/test_core.py`'de). Model artık "ilanda e-posta var" bilgisini görüyor ama hangi dolandırıcının e-postası olduğunu göremiyor.
- **Tam kopyalar:** Normalizasyondan sonra **2.006** birebir aynı ilan silindi. Kalan: **15.874 ilan, 713 sahte (%4,49)**. Aynı metnin hem sahte hem gerçek etiketli geçtiği bir durum yok.
- **Yakın-kopya grupları** (kosinüs > 0,8):
  - Toplam 10.775 grup var; en büyüğü 221 ilan.
  - **Sahte ilanların %44,3'ü** başka ilanlarla aynı grupta, yani bir "kampanyanın" parçası.
  - 9 grupta hem sahte hem gerçek ilan var: dolandırıcılar gerçek ilanları kopyalayıp yayınlamış.
- **İki bölme üretildi:**
  - `split` (**ana bölme**, A seçeneği): grup duyarlı, tabakalı 70/15/15 → 11.112 / 2.379 / 2.383 ilan, her parçada sahte oranı %4,49–4,50, test'te **107 sahte ilan**.
  - `split_random` (**sadece kontrol deneyi için**): klasik rastgele tabakalı 70/15/15.
- **Sızıntı ölçümü** (test'teki sahte ilanların kaçının train'de %80'den fazla benzeyen kopyası var?):

| Bölme | Kopyası olan test sahte ilanı | Kopyası olan test gerçek ilanı |
|---|---|---|
| Rastgele (kontrol) | **%37,4** | %38,6 |
| Grup duyarlı (ana) | **%0** | %0 |

  Grup bölmede bile 0,7 eşiğinde gerçek ilanların %32'sinin train'de benzeri var. Sebep: aynı şirketin farklı ilanları aynı "şirket profili" paragrafını paylaşıyor. Bu bir şablon kopyası değil, aynı şirketin farklı işi; kabul edilebilir.
- **Proposal'dan sapma (raporda açıkça yazılacak):** Proposal "stratified random split" diyordu. Grup duyarlı bölmeye geçtik, çünkü EDA'da sızıntı bulduk. Oranlar (70/15/15) ve tabakalama aynen korundu. Proposal "test'te yaklaşık 130 sahte ilan" diyordu, tam kopyalar silinince 107 oldu.

### Günlük hayattan örnek

- **Grup duyarlı bölme:** Bir öğretmen final sınavını hazırlarken çalışma kâğıdındaki soruların sadece sayılarını değiştirip sorarsa sınav ezberi ölçer. İyi öğretmen her soru tipinin ya çalışma kâğıdında ya sınavda olmasına dikkat eder, ikisinde birden değil.
- **Kontrol deneyi:** Yeni bir ilacın etkisini ölçerken bir gruba ilaç, bir gruba plasebo verilir; geri kalan her şey aynıdır. Fark, ilacın etkisidir. Bizde "ilaç" = sızıntısız bölme.
- **Tabakalama:** Bir anket yaparken sadece bir mahalleye sorarsan sonuç yanlı olur; her mahalleden nüfusu oranında kişiye sorarsın.

### Hobilerden örnek

- **Oyun:** Bir oyunun **hard modunu** test etmek isteyen bir geliştirici, oyuncunun zaten ezberlediği haritaları kullanmaz. "Oyuncu gerçekten iyi mi?" sorusunu yeni haritalarla test eder. Grup bölme, test setini "hiç görülmemiş haritalara" çeviriyor.
- **D&D:** DM oyuncularına aynı bulmacayı sadece rengini değiştirerek ikinci kez sorarsa oyuncular çözümü hatırlar ve zeki görünür. İyi bir DM yeni bulmaca tipi getirir. Yakın-kopya grupları da "aynı bulmacanın renk değiştirmiş halleri".
- **Anime (kontrol deneyi):** *Dr. Stone*'da Senku bir şeyin işe yarayıp yaramadığını görmek için tek bir şeyi değiştirip deneyi tekrarlar. Biz de M1'i aynen tutup sadece bölmeyi değiştireceğiz; aradaki fark sızıntının bedeli.

---

## Faz 3: Klasik Modeller (M1 ×3, M2)

### Konu

**TF-IDF (Term Frequency – Inverse Document Frequency):** Metni sayılara çevirmenin klasik yolu. Her kelimeye (ve kelime ikilisine, yani **bigram**'a: "data entry", "wire transfer") bir ağırlık verilir:
- **TF:** kelime bu ilanda kaç kez geçiyor? Çok geçiyorsa önemli olabilir.
- **IDF:** kelime kaç ilanda geçiyor? Her ilanda geçen "work" gibi kelimeler ayırt edici değildir, ağırlığı düşürülür. Nadir kelimeler öne çıkar.

Sonuç: her ilan ~100.000 boyutlu, çoğu sıfır olan bir vektör. Kelime sırasını bilmez ("bag of words"); bu yüzden transformer'larla kıyaslıyoruz.

**Logistic Regression:** Her kelimeye bir katsayı öğrenir. Pozitif katsayı sahteliğe, negatif katsayı gerçekliğe iter. Katsayılar toplanır ve **sigmoid** fonksiyonu toplamı 0–1 arası bir olasılığa çevirir. Basit, hızlı ve **açıklanabilir**: hangi kelimenin ne kadar ittiğini doğrudan okuyabiliriz (Faz 8'de demo bunu gösterecek).

**Dengesizlikle başa çıkmanın üç yolu** (proposal 7.3):
1. **Class weight (sınıf ağırlığı):** Sahte bir ilanı kaçırmanın cezası ~20 kat daha büyük olur. Model nadir sınıfı ciddiye almak zorunda kalır.
2. **Oversampling (aşırı örnekleme):** Train setindeki sahte ilanlar kopyalanır, böylece sınıflar dengelenir. **Sadece train'e** uygulanır; test'e uygulamak sahte bir başarı yaratır.
3. **Eşik ayarı (threshold tuning):** Model bir olasılık verir; "sahte" demek için varsayılan çizgi 0,5'tir. Bu çizgiyi validation'da F1'i en yüksek yapan noktaya kaydırırız.

**Gradient Boosting (M2):** Çok sayıda küçük karar ağacı arka arkaya eğitilir; her yeni ağaç öncekilerin hatalarını düzeltmeye çalışır. Tablo şeklindeki (meta) verilerde çok güçlüdür.

**Permutation importance:** "Bu özellik ne kadar önemli?" sorusunun cevabı. O sütunu rastgele karıştırıp modelin performansının ne kadar düştüğüne bakarız. Çok düşüyorsa model o özelliğe çok yaslanıyor demektir.

**PR-AUC:** Bütün eşikler üzerinden precision-recall eğrisinin altındaki alan. Eşikten bağımsızdır ve dengesiz veride ROC-AUC'tan daha dürüsttür. **Rastgele bir modelin PR-AUC'u sahte oranına eşittir: ~0,045.** Bu sayı her sonucu kıyaslayacağımız taban çizgisi.

### Projemde ne oldu

Kaynak: `results/classical_val.md`. Bunlar **validation** sonuçları; test sonuçları Faz 4'te tek seferde açılacak.

| Model | Eşik (val'de seçilen) | Precision | Recall | F1 | PR-AUC | Recall @0,5 eşiği |
|---|---|---|---|---|---|---|
| M1 ağırlıksız | 0,113 | 0,824 | 0,701 | 0,758 | 0,793 | **0,112** |
| M1 class weight | 0,618 | 0,959 | 0,664 | 0,785 | 0,822 | 0,738 |
| M1 oversample | 0,490 | 0,842 | 0,748 | 0,792 | 0,835 | 0,729 |
| M2 sadece meta | 0,738 | 0,340 | 0,477 | 0,397 | 0,335 | 0,701 |
| *Kontrol: M1 class weight, rastgele bölme* | 0,665 | 0,910 | 0,757 | 0,827 | 0,870 | 0,832 |

**Bulgular (val'e göre, test'te güven aralığıyla doğrulanacak):**

1. **Dengesizliğin etkisi çok net.** Hiçbir önlem almayan M1, varsayılan 0,5 eşiğinde sahte ilanların sadece **%11'ini** yakalıyor. Model "emin değilsem gerçek derim" stratejisini öğrenmiş.
2. **Eşik ayarı tek başına bunu büyük ölçüde kurtarıyor.** Aynı ağırlıksız model, eşik 0,113'e indirilince recall %70'e, F1 0,758'e çıkıyor. Yani bu veride "hangi dengesizlik yöntemi?" sorusundan çok "eşiği ayarladın mı?" sorusu önemli. Class weight (0,785) ve oversampling (0,792) arasındaki fark çok küçük; muhtemelen güven aralıkları içinde kalacak.
3. **Sadece meta (M2):** PR-AUC 0,335. Rastgeleden (~0,045) **7 kat** iyi, ama metinden (0,82) çok geride. M2'nin en çok yaslandığı iki özellik **şirket profili boş mu** (PR-AUC'u 0,19 düşürüyor) ve **logo var mı** (0,14). EDA'daki tahmin tuttu. H2 için ön yorum: meta tek başına anlamlı bir sinyal taşıyor ("kısayol" var), ama "şaşırtıcı derecede güçlü" demek için yeterli değil. Kesin karar Faz 4'te, test ve güven aralığıyla verilecek.
4. **Kontrol deneyinin ilk işareti:** Aynı model rastgele bölmede val F1 0,827 / PR-AUC 0,870 alıyor; grup bölmede 0,785 / 0,822. Sızıntı skoru yukarı itiyor gibi görünüyor. Kesin sayı Faz 4'te, test setinde.

### Günlük hayattan örnek

- **TF-IDF:** Bir gazete arşivinde "ve", "bir" kelimeleri her haberde geçer, bir şey anlatmaz. "Deprem" kelimesi ise sadece bazı haberlerde geçer ve o haberin ne hakkında olduğunu hemen söyler.
- **Eşik ayarı:** Duman dedektörünün hassasiyeti. Çok hassassa ekmek kızartınca öter (yanlış alarm), çok duyarsızsa gerçek yangını kaçırır. Doğru ayarı **tatbikatta** (validation) yaparsın, gerçek yangında (test) değil.
- **Oversampling:** Ehliyet sınavına çalışırken zor soru tiplerini daha çok tekrar etmek.
- **Permutation importance:** Bir takımdan bir oyuncuyu çıkarıp maç sonuçlarına bakmak. Takım çok kötüleşiyorsa o oyuncu kritikti.

### Hobilerden örnek

- **D&D (Logistic Regression + eşik):** Bir **Perception check** gibi: her ipucu bir modifier (+2 "wire transfer", +3 "no experience needed", −2 "company profile var"). Modifier'lar toplanır, sonuç **DC** ile karşılaştırılır. Eşik ayarı = DC'yi seçmek. DC'yi düşürürsen tuzakları daha çok yakalarsın ama boş yere daha çok alarm çalarsın.
- **D&D (class weight):** Bir tuzağı kaçırmak partiye 20d6 hasar yazdırır, boş bir duvarı gereksiz yere aramak sadece 10 dakika kaybettirir. Akıllı bir rogue bu yüzden şüpheli her yeri arar. Class weight, modele bu "hasar farkını" öğretiyor.
- **Anime (TF-IDF):** *One Piece*'te "nakama" kelimesi neredeyse her bölümde geçer, bir bölümü tanımlamaz (düşük IDF). "Gear 5" ise sadece belirli bölümlerde geçer ve o bölümü hemen ele verir (yüksek IDF).
- **Oyun (Gradient Boosting):** Her yamada (patch) geliştiriciler bir önceki yamanın en büyük sorununu düzeltir. Yüzlerce küçük yamanın toplamı dengeli bir oyun çıkarır. Boosting'deki her küçük ağaç böyle bir yama.
- **Oyun (permutation importance):** Raid'de healer'ı çıkarınca wipe oranı ikiye katlanıyorsa healer kritik demektir. M2'nin "healer"ı şirket profili, "tank"ı logo.

---

## Faz 4: Sonuç Tablosu, Güven Aralıkları, Kontrol Deneyi

### Konu

**Test setine tek bakış:** Bu faza kadar sadece validation'a baktık. Burada her modelin eşiği **validation'da** seçiliyor ve test setine **olduğu gibi** uygulanıyor. Test seti hiçbir seçim için kullanılmıyor; bu sınavın "finali".

**Bootstrap güven aralığı (confidence interval):** Test setinden aynı büyüklükte, **iadeli** (bir ilan birden çok seçilebilir) rastgele örnekler 1.000 kez çekilir ve her seferinde F1 hesaplanır. Bu 1.000 F1'in ortadaki %95'i güven aralığıdır. Sorduğu soru şu: "Biraz farklı bir test seti gelseydi skor ne kadar oynardı?" Test setinde sadece 107 sahte ilan olduğu için aralıklar geniş çıkar. Bu dürüst bir bilgidir.

**Paired bootstrap:** İki modeli karşılaştırırken her iki model **aynı** yeniden örneklenmiş ilanlar üzerinde değerlendirilir ve farkları hesaplanır. Farkın %95 aralığı 0'ı içermiyorsa fark **anlamlıdır**. İki ayrı aralığın örtüşmesine bakmaktan daha güçlü bir testtir, çünkü "o örnekte iki model de zorlandı" etkisini ortadan kaldırır.

**Metrik konvansiyonları:** "F1" tek bir şey değildir:
- **Sahte sınıf F1'i (bizim kullandığımız):** sadece sahte ilanları ne kadar iyi bulduğuna bakar.
- **Macro F1:** iki sınıfın F1'inin ortalaması.
- **Weighted F1:** sınıfların büyüklüğüne göre ağırlıklı ortalama. %95'i gerçek olan bir veride bu sayı neredeyse "gerçek ilanları tanıma başarısı"dır.

Bir makale hangi F1'i kullandığını yazmıyorsa sayısı bizimkiyle kıyaslanamaz.

### Projemde ne oldu

Kaynaklar: `results/results_table.md`, `imbalance_table.md`, `metric_conventions.md`, `control_split.md`, `comparisons.md`, `figures/pr_curves.png`

**Ana tablo (test: 2.383 ilan, 107 sahte):**

| Model | Precision | Recall | F1 [%95 GA] | PR-AUC [%95 GA] |
|---|---|---|---|---|
| M1 oversample | 0,869 | 0,682 | **0,764** [0,696; 0,822] | **0,837** [0,779; 0,888] |
| M1 class weight | 0,971 | 0,626 | 0,761 [0,681; 0,826] | 0,829 [0,769; 0,881] |
| M1 ağırlıksız (eşik ayarlı) | 0,864 | 0,654 | 0,745 [0,671; 0,808] | 0,816 [0,755; 0,873] |
| M2 sadece meta | 0,338 | 0,486 | 0,398 [0,324; 0,470] | 0,322 [0,248; 0,420] |
| Hep "gerçek" diyen (majority) | 0 | 0 | 0 | 0,045 |

En iyi model 107 sahte ilanın **73'ünü** yakalıyor; 2.276 gerçek ilandan sadece **11'ine** yanlış alarm veriyor (`figures/confusion_m1_tfidf_lr_oversample.png`). Majority modelin accuracy'si %95,5, F1'i 0: accuracy neden yanıltıcı, işte kanıtı.

**1) Kontrol deneyi: projenin en güçlü bulgusu.** Aynı model, aynı ayarlar, tek fark bölme yöntemi:

| Bölme | F1 | PR-AUC |
|---|---|---|
| Rastgele (literatürdeki gibi) | 0,808 | 0,861 |
| Grup duyarlı (bizim) | 0,761 | 0,829 |

Fark +0,047. İki test seti farklı ilanlardan oluştuğu için bu fark tek başına kesin değil (güven aralıkları örtüşüyor). Asıl kanıt rastgele bölmenin **kendi içinde**: aynı model, aynı eşik, aynı test seti, ama ilanlar ikiye ayrılıyor:

| Rastgele bölmenin test ilanları | Sahte ilan sayısı | Recall | F1 |
|---|---|---|---|
| Train'de yakın kopyası **olan** | 40 | **1,000** | **0,964** |
| Train'de yakın kopyası **olmayan** | 67 | 0,567 | 0,691 |

Model, kopyasını daha önce gördüğü sahte ilanların **hepsini** yakalıyor; gerçekten yeni olanların ise sadece **yarısını**. Yani literatürdeki F1 ≈ 0,93 gibi skorların önemli bir kısmı büyük ihtimalle **ezberden** geliyor.

**2) Metrik konvansiyonu farkı.** Bizim en iyi modelin aynı tahminleri:

| Metrik | Değer |
|---|---|
| Sahte sınıf F1 (bizim) | 0,764 |
| Macro F1 | 0,877 |
| Weighted F1 | **0,980** |
| Accuracy | 0,981 |

Hiçbir işe yaramayan majority modelin bile weighted F1'i 0,933! "F1 = 0,93" diyen bir makale weighted F1 kullanıyorsa, bu sayı neredeyse hiçbir şey söylemiyor.

**3) Dengesizlik (`imbalance_table.md`, `comparisons.md`):**
- Hiçbir önlem almayan model 0,5 eşiğinde F1 **0,274** (recall %16) alıyor. Eşik validation'da ayarlanınca **0,745**.
- Class weight ile ağırlıksız model arasındaki F1 farkı +0,018 [−0,025; 0,057] → **anlamlı değil**. Oversample ile class weight arasındaki fark +0,003 → anlamlı değil.
- PR-AUC farkları küçük de olsa anlamlı (+0,012 ve +0,009); yani sıralama kalitesi biraz iyileşiyor.
- **Sonuç:** Bu veride dengesizlikle başa çıkmanın en kritik adımı **eşik ayarı**. Yöntemler arasındaki fark ikincil.

**4) H2 (meta kısayolu):**
- M2 rastgeleden **7 kat** iyi (PR-AUC 0,322'ye karşı 0,045; ROC-AUC 0,876).
- Ama metin modelinin (M1) F1'i M2'den **0,36 daha yüksek** [0,25; 0,46], anlamlı.
- **Hüküm: kısmen destekleniyor.** Meta tek başına ciddi bir sinyal taşıyor ve kısayol riski gerçek, ama metin çok daha güçlü. M3 ile M4 karşılaştırması (Faz 5) "metin + meta"nın metne ne kattığını gösterecek.

### Günlük hayattan örnek

- **Güven aralığı:** Seçim anketlerinde "%42 ± 3" denir; bu 39 ile 45 arası demektir. Bir aday %42, öbürü %44 alıyorsa "ikincisi önde" demek yanlıştır, fark hata payı içindedir.
- **Paired karşılaştırma:** İki koşucuyu farklı günlerde, farklı rüzgârda koşturup süreleri kıyaslamak yerine aynı pistte, aynı anda koşturmak.
- **Kontrol deneyindeki ezber:** Ehliyet sınavının soru bankasını ezberleyen biri sınavda 100 alır, ama trafikte yeni bir durumla karşılaşınca ne yapacağını bilemez.
- **Weighted F1:** "Okulumuzun başarı ortalaması %98" deniyor, ama okulun %95'i zaten kolay dersler. Asıl merak ettiğin zor dersteki başarı.

### Hobilerden örnek

- **D&D (güven aralığı):** Bir karakterin d20 ile 3 atışta 18, 19, 20 getirmesi şanslı olduğunu gösterir, iyi olduğunu değil. 1.000 kez atsan ortalamayı ve dağılımı görürsün. Bootstrap, test setiyle "1.000 kez zar atmak".
- **Oyun (kontrol deneyi):** Bir bot, eğitildiği haritalarda %100 kazanıyor ama yeni haritalarda %57'de kalıyor. Tam olarak bizim kopya olan / olmayan sahte ilan farkımız. E-spor analizcileri bu yüzden botları **görülmemiş haritalarda** test eder.
- **Oyun (weighted F1):** "K/D oranın 0,98" demek, bütün kill'lerin yardımsız bot kill'i ise etkileyici değildir. Hangi metriğin neyi saydığını bilmeden iki oyuncuyu kıyaslayamazsın.
- **Anime:** *Haikyuu!!*'da antrenman maçında rakibin bütün hareketlerini ezberleyen takım, resmi maçta taktik değiştiren rakibe karşı zorlanır. Gerçek beceri, görülmemiş rakipte belli olur.

---

## Faz 5: Transformer Modelleri (M3 DistilBERT, M4 DistilBERT+meta, M3b RoBERTa)

### Konu

**Transformer nedir?** TF-IDF bir ilanı "hangi kelime kaç kez geçiyor" listesine çevirir; kelime sırası ve bağlam kaybolur. Transformer ise her kelimeyi cümledeki **diğer bütün kelimelere bakarak** (attention) temsil eder. "No experience needed, earn $500 daily" ile "Daily standup, 5 years experience needed" aynı kelimeleri içerse de transformer için çok farklı iki cümledir.

**Ön eğitim + ince ayar (pre-training + fine-tuning):** DistilBERT ve RoBERTa milyarlarca kelimelik genel metinle **önceden** eğitilmiş; dili zaten "biliyorlar". Biz sadece üstüne küçük bir sınıflandırma katmanı ekleyip 11.112 ilanla **ince ayar** yapıyoruz. Sıfırdan eğitmeye göre çok az veri ve süre yeter.

**Kullandığımız modeller:**
- **DistilBERT:** BERT'in "damıtılmış", %40 küçük ve ~2 kat hızlı versiyonu (66M parametre).
- **RoBERTa-base:** BERT'in daha uzun ve daha fazla veriyle eğitilmiş versiyonu (125M parametre). Genelde daha güçlü ama daha yavaş.
- **M4:** Aynı DistilBERT, ama metnin başına meta bilgi yazı olarak ekleniyor (`[LOGO: no] [COMPANY_PROFILE: empty] ...`). M3 ile M4 arasındaki **tek fark** meta bilgi, bu yüzden "meta ne katıyor?" sorusunun temiz testi (ablation).

**Ayarlar (hepsinde aynı, değiştirmedik):** 3 epoch, öğrenme oranı 2e-5, batch 16, en fazla 512 token, seed 42, fp16. Dengesizlik için **ağırlıklı kayıp**: sahte ilandaki hata ≈ 4,6 kat ağır sayılıyor (√(10.613/499) ≈ 4,6; tam oran ~21 kat olurdu, bu çok agresif bulunduğu için yaygın orta yol olan karekök seçildi, ayrıca denenmedi). Her epoch sonunda validation'a bakılıyor ve **validation PR-AUC'u en iyi olan** checkpoint saklanıyor. Eşik yine validation'da seçiliyor; test setine hiç dokunulmuyor.

**512 token sınırı:** Bu modeller bir seferde en fazla 512 token (kelime parçası) okuyabilir; fazlası kesilir. Test ilanlarının **%40'ı** bu sınırı aşıyor (sahte ve gerçekte oran aynı: %41 / %40). Başlık ve şirket profili başta olduğu için kesilen kısım genelde ilanın sonu (gereksinimler, yan haklar).

### Projemde ne oldu

Kaynaklar: `results/results_table.md`, `results/comparisons.md`, `results/preds_m3_*.csv`, `results/preds_m4_*.csv`

**Eğitim:** RTX 4060 Laptop (8 GB) üzerinde. DistilBERT ~8 dk, RoBERTa ~15 dk. İlk denemede bir sorun çıktı: transformers 5.x, `kernels` paketi kuruluysa her eğitim/değerlendirme geçişinde Hugging Face'ten hazır GPU kodu ("hub kernel") indiriyor. İnternet bir an kopunca eğitim son adımda çöktü. Bunu kapattık (`USE_HUB_KERNELS=NO`, `use_kernels=False`) ve eğitimi tamamen çevrimdışı (`HF_HUB_OFFLINE=1`) çalıştırdık. Böylece sonuçlar "o gün Hub'da ne vardı"ya bağlı değil; **tekrarlanabilir**.

**Test sonuçları (2.383 ilan, 107 sahte):**

| Model | Precision | Recall | F1 [%95 GA] | PR-AUC [%95 GA] | Yakalanan / yanlış alarm |
|---|---|---|---|---|---|
| **M4 DistilBERT + meta** | 0,856 | **0,720** | **0,782** [0,720; 0,836] | 0,827 [0,764; 0,882] | 77 / 13 |
| M1 TF-IDF (oversample) | 0,869 | 0,682 | 0,764 [0,696; 0,822] | **0,837** [0,779; 0,888] | 73 / 11 |
| M1 TF-IDF (class weight) | 0,971 | 0,626 | 0,761 [0,681; 0,826] | 0,829 [0,769; 0,881] | 67 / 2 |
| M3 DistilBERT | 0,877 | 0,664 | 0,755 [0,678; 0,820] | 0,810 [0,743; 0,868] | 71 / 10 |
| M3b RoBERTa | 0,776 | 0,710 | 0,741 [0,674; 0,802] | 0,757 [0,679; 0,833] | 76 / 22 |

**Paired bootstrap karşılaştırmaları (`comparisons.md`):**

| Karşılaştırma | F1 farkı [%95 GA] | PR-AUC farkı [%95 GA] | Anlamlı mı? |
|---|---|---|---|
| M3 DistilBERT − M1 TF-IDF | −0,005 [−0,065; 0,057] | −0,016 [−0,068; 0,031] | Hayır |
| M4 (+meta) − M3 | +0,026 [−0,017; 0,071] | +0,016 [−0,004; 0,039] | Hayır |
| M4 − M1 oversample (en iyi ikisi) | +0,018 [−0,039; 0,080] | −0,009 [−0,053; 0,034] | Hayır |
| RoBERTa − DistilBERT | −0,015 [−0,068; 0,040] | **−0,054** [−0,113; −0,001] | Sadece PR-AUC (sınırda) |

**Yorum:**

1. **H1 (transformer > TF-IDF) bu test setinde desteklenmiyor.** DistilBERT ile TF-IDF arasındaki fark sıfıra çok yakın ve anlamsız. Yani sızıntısız bölmede, 2014 tipi dolandırıcılıklar için TF-IDF zaten yeterince iyi. H1'in asıl sınavı Faz 7: **yeni tip** dolandırıcılıklarda bağlamı anlayan model daha iyi genelliyor mu?

2. **"Metin kesiliyor, o yüzden geride" tahminimiz yanlış çıktı.** Test ilanlarını uzunluğa göre ayırınca:

   | | Kısa ilanlar (≤512 token, 63 sahte) | Uzun ilanlar (>512 token, 44 sahte) |
   |---|---|---|
   | M1 TF-IDF (oversample) F1 | **0,708** | 0,846 |
   | M3 DistilBERT F1 | 0,648 | 0,900 |
   | M4 DistilBERT+meta F1 | 0,673 | **0,920** |

   Transformer'lar, metnin bir kısmını göremedikleri **uzun** ilanlarda TF-IDF'ten daha iyi. Zorlandıkları yer **kısa** ilanlar; orada okunacak bağlam az, ve TF-IDF birkaç şüpheli kelimeyi yakalamakla yetiniyor. (Alt gruplar küçük, bu bir gözlem; anlamlılık testi değil.)

3. **Modeller büyük ölçüde aynı ilanlarda yanılıyor.** 107 sahte ilandan 65'ini hem M1 hem M3 yakalıyor, **28'ini hiçbiri** yakalayamıyor; sadece M1'in yakaladığı 8, sadece M3'ün yakaladığı 6 ilan var. Bu 28 "kimsenin bulamadığı" ilan Faz 8'deki hata analizinin malzemesi.

4. **H2 / meta ablation (M4 vs M3):** Meta eklemek F1'i +0,026, recall'u 0,664'ten 0,720'ye çıkarıyor (6 sahte ilan daha), ama fark **istatistiksel olarak anlamlı değil**. Faz 4'teki hükümle uyumlu: meta gerçek bir sinyal, ama metnin yanında küçük bir katkı. Hiçbir modeli "metayı ezberliyor" diye suçlayacak kanıt yok.

5. **RoBERTa neden DistilBERT'ten kötü?** Daha büyük model her zaman daha iyi değil. 3 epoch ve sabit öğrenme oranıyla (ayar yapmadık) RoBERTa'nın validation PR-AUC'u epoch'lar boyunca 0,66 → 0,71 → 0,78 diye yavaş yükseldi; hâlâ öğreniyordu. Olasılıkları da çok düşük kalibre: validation'da seçilen eşik **0,031**, yani model sahte ilanlara bile düşük olasılık veriyor ve en çok yanlış alarmı (22) o veriyor. Hiperparametre araması yapmadık ve tek seed kullandık; bu bir sınırlılık olarak raporlanıyor. Projenin sorusu "en yüksek skor" değil, "aynı koşullarda kim nasıl davranıyor".

**Kısa özet:** Sızıntısız bölmede bütün metin modelleri F1 ≈ 0,74–0,78 bandında ve aralarındaki farklar anlamsız. En iyi sayılar M4'te, ama "M4 en iyisi" demiyoruz; diyebileceğimiz şu: "transformer'lar, eski tip dolandırıcılıklarda TF-IDF'e üstünlük sağlamıyor".

### Günlük hayattan örnek

- **Transformer ve TF-IDF:** TF-IDF, bir mektubu kelimeleri kesip torbaya atarak inceleyen biri; "acil", "para", "havale" kelimelerini sayar. Transformer mektubu baştan sona **okuyan** biri. Dolandırıcılık mektupları çoğunlukla aynı kelimeleri kullanıyorsa kelime sayan da yeterince iyi iş çıkarır, ki bizim test setinde olan bu.
- **Ön eğitim + ince ayar:** Türkçeyi zaten bilen birine "dolandırıcılık maili nasıl anlaşılır" kursu vermek ile bir bebeğe hem dili hem bu işi öğretmek arasındaki fark.
- **Kısa ilanlar:** Üç satırlık bir SMS'in dolandırıcılık olup olmadığını anlamak, iki sayfalık bir sözleşmeden daha zordur. Bağlam azsa okuma becerisi az işe yarar.
- **Büyük model her zaman iyi değil:** Daha güçlü bir arabayı alıp ayarlarına hiç dokunmadan, kısa bir pistte sadece üç tur atarsan eski arabanı geçemeyebilir.

### Hobilerden örnek

- **D&D:** TF-IDF, ilanları anahtar kelime listesiyle tarayan bir muhafız: "50 altın peşin", "gizli görev" görürse alarm verir. Transformer, ilanı okuyup **niyeti** anlamaya çalışan bir bilge (Insight check). Eski tuzakların hepsi aynı kalıp sözleri kullanıyorsa muhafız da bilge kadar iyi. Bilgenin farkı, **yeni** kalıplarla yazılmış tuzaklarda ortaya çıkmalı; bunu Faz 7'de test edeceğiz.
- **Oyun (RoBERTa):** Yüksek seviyeli bir karakter alıp yeteneklerini hiç dağıtmadan ve sadece 3 dövüşle oynarsan, iyi build'lenmiş düşük seviyeli karakteri yenemeyebilirsin. Ham güç, ayar olmadan yetmiyor.
- **Anime:** *Death Note*'ta L, Kira'yı sadece "kim öldü" listesine (kelime sayımı) bakarak değil, ölümlerin **zamanlamasından ve bağlamından** (attention) yakalar. Ama ipuçları zaten açıksa sıradan polis de suçluyu bulur. Transformer'ın değeri, ipuçlarının gizlendiği yeni vakalarda.

---

## Faz 6: Modern Stres Seti (sentetik veri üretimi)

### Konu

**Dağılım kayması (distribution shift):** Model, eğitildiği verideki kalıpları öğrenir. Dünya değişince (yeni dolandırıcılık türleri, yeni kanallar, yeni dil) gerçek hayattaki veri eğitim verisine benzemez olur. Normal test seti bunu ölçemez, çünkü eğitim verisiyle aynı dönemden gelir. **Stres testi**, modeli bilerek farklı ve zor bir veriyle sınamaktır.

**Neden sentetik veri?** EMSCAD 2012–2014 dönemine ait. Bugünün dolandırıcılıklarını (kripto ile ödenen "like at" görevleri, WhatsApp/Telegram mülakatları, sahte çek) içeren etiketli ve açık bir veri seti yok. Proposal'daki plan gereği bu ilanları **tek bir dil modeliyle** ürettik ve elle gözden geçirdik.

**Kısayolu kapatmak:** İlanları yazan model, meta bilgileri (logo, maaş, şirket tanıtımı...) de kendisi seçseydi farkında olmadan sahte ilanları "logosuz, tanıtımsız" yapardı. O zaman sadece metaya bakan bir model bile kazanırdı ve test, metni anlamayı ölçmezdi. Bu yüzden meta değerleri önceden **kura ile** dağıtıldı ve iki sınıfa birebir aynı oranlar verildi.

### Projemde ne oldu

Kaynaklar: `data/stress_test/README.md`, `PROMPT_TEMPLATE.md`, `slots.csv`, `review_log.md`, `scripts/07a_stress_slots.py`, `scripts/07b_build_stress_set.py`

- **306 ilan yazıldı:** 7 dolandırıcılık tipi × 22 (task_scam, reshipping, fake_check, messaging_app_interview, upfront_fee, identity_harvest, fake_recruiter) ve 8 gerçek iş kategorisi × 19 (yazılım, sağlık, perakende, lojistik, eğitim, uzaktan destek, staj, yarı zamanlı).
- **Aynı yazar, aynı şablon:** Hepsini aynı model (Claude Opus 5.5) aynı şablonla yazdı. Sahte ilanların bir kısmı profesyonel ve ince yazıldı; gerçek ilanların bir kısmına bilerek "acil alım", "deneyim gerekmez" gibi şüpheli görünen ifadeler kondu (zor negatifler).
- **Meta kurayla dağıtıldı:** Logolu ilan oranı iki sınıfta da %50,0; uzaktan çalışma oranı %40,1'e karşı %40,8; açıklama uzunluğu ortalaması 600'e karşı 611 karakter.
- **Otomatik kontroller:** Script her ilanı kontrol ediyor: alanlar doğru mu, meta kurayla aynı mı, uzunluk hedef aralıkta mı, gerçek telefon/e-posta/link kalmış mı, başlık tekrarı var mı. Kopya kontrolünde en benzer iki stres ilanı arasındaki benzerlik 0,21; herhangi bir stres ilanının EMSCAD'e en yüksek benzerliği 0,17 (kopya eşiğimiz 0,8).
- **İnceleme:** Her tipten rastgele 3 ilan seçildi (45 ilan). Bu örneklemi yazar okudu; ikinci bir dil modeli ek kontrolcü olarak kullanıldı. Ayrıca 154 sahte ilanın hepsi "dolandırıcılık mekanizması metinde görünüyor mu?" diye tarandı. Etiketi metinle desteklenmeyen **2 ilan silindi** (ST-135, ST-141). **Son set: 304 ilan, 152 sahte, 152 gerçek.**
- **Kural: silme var, düzenleme yok.** Modellerin bu setteki tahminleri inceleme bitmeden görülmüştü. Tahminleri gördükten sonra metin değiştirmek, test setini sonuca göre ayarlamak olurdu.
- **Sınırlılıklar:**
  - Tek bir yapay zekâ yazdığı için üslup tek tip olabilir.
  - İlanlar EMSCAD'den kısa: ortalama 126 kelimeye karşı 371.
  - Sahte ilan oranı %50, EMSCAD'de %4,5. Bu yüzden F1 ve precision iki set arasında kıyaslanamaz.

### Günlük hayattan örnek

- **Stres testi:** Ehliyet sınavını hep güneşli havada, boş yollarda geçen biri ilk karlı gecede zorlanır. Sürücü kursunun asıl sınavı, hiç görmediği koşullardır.
- **Meta kurası:** Bir tadım yarışmasında bütün şaraplar aynı şişeye konur. Etiket, şişe ve fiyat görünmez. Jüri sadece tadına bakarak karar vermek zorunda kalır.
- **Silme, düzenleme değil:** Sınav kâğıtları okunduktan sonra "şu soru kötüydü" diye soru iptal edilebilir. Ama soruyu, öğrencilerin cevaplarına bakıp değiştirmek hile olur.

### Hobilerden örnek

- **D&D:** Dungeon Master oyuncuların hiç görmediği yeni bir canavar tasarlar. Eski Monster Manual'daki canavarları ezberleyen oyuncu, yeni canavarın zayıf noktasını bilmez. Stres seti, katibe getirdiğimiz "yeni canavar".
- **Oyun:** Bir oyunun yeni sezonunda (patch) meta değişir. Eski sezonun en iyi taktikleri yeni sezonda işe yaramaz. Eski sezonun verisiyle eğitilen bir bot, yeni sezonda kaybetmeye başlar.
- **Anime:** *Hunter x Hunter*'daki Hunter sınavında her aşama öncekinden farklı bir beceri ister. Sınav, adayın ezberini değil uyum sağlama yeteneğini ölçer.

---

## Faz 7: Stres Testi Değerlendirmesi (H3)

### Konu

**Eşiği değiştirmeden test:** Her modelin eşiği EMSCAD validation'da seçildi ve stres setine **aynen** uygulandı. Gerçek hayatta da model kurulduktan sonra eşik her gün yeniden ayarlanmaz.

**Hangi metrik?** Stres setinde sahte oranı %50, EMSCAD testinde %4,5. Precision ve F1 bu orana bağlıdır; iki set arasında kıyaslanamaz. Bu yüzden orana bağlı olmayan üç ölçüye bakılır:
- **Recall (yakalama oranı):** Sahte ilanların yüzde kaçı yakalandı?
- **Yanlış alarm oranı:** Gerçek ilanların yüzde kaçına "sahte" dendi?
- **ROC-AUC:** Model, rastgele bir sahte ilana rastgele bir gerçek ilandan daha yüksek şüphe puanı veriyor mu? 1,0 mükemmel, 0,5 yazı-tura.

### Projemde ne oldu

Kaynaklar: `results/stress_results.md`, `results/stress_comparisons.md`, `results/stress_by_type.md`, `results/figures/stress_by_type.png`, `scripts/08_eval_stress.py`

**Önce kontrol:** Kaydedilmiş beş modelin EMSCAD test tahminlerini birebir tekrar ürettiği doğrulandı (fark 0,0000). Yani aşağıdaki düşüş koddan değil, veriden geliyor.

| Model | Recall: EMSCAD test → stres | Yanlış alarm: test → stres | ROC-AUC: test → stres [%95 GA] |
|---|---|---|---|
| M1 TF-IDF | 0,626 → **0,086** | 0,001 → 0,013 | 0,966 → **0,633** [0,576; 0,694] |
| M3 DistilBERT | 0,664 → **0,138** | 0,004 → 0,020 | 0,970 → **0,613** [0,553; 0,673] |
| M4 DistilBERT + meta | 0,720 → **0,237** | 0,006 → 0,020 | 0,972 → **0,654** [0,593; 0,712] |
| M3b RoBERTa | 0,710 → **0,197** | 0,010 → 0,066 | 0,968 → **0,574** [0,510; 0,636] |
| M2 sadece meta | 0,486 → 0,105 | 0,045 → 0,105 | 0,876 → 0,504 (tasarım gereği yazı-tura) |

**Yorum:**

1. **H3'ün ilk kısmı güçlü şekilde destekleniyor: bütün modeller çöküyor.** Eski ilanlarda sahtelerin %63–72'sini yakalayan modeller, yeni tip dolandırıcılıkların sadece %9–24'ünü yakalıyor. Yanlış alarm oranları ise düşük kalıyor (%1–7). Yani modeller her şeye alarm vermiyor; **yeni dolandırıcılıkları hiç fark etmiyorlar**. ROC-AUC'nin 0,97'den 0,57–0,65'e inmesi, sorunun eşikte değil modelin "sahte" kavramında olduğunu gösteriyor. Eşiği düşürmek de kurtarmaz.

2. **H3'ün ikinci kısmı ("transformer'lar daha az düşer") zayıf.** DistilBERT, TF-IDF'ten 5 puan fazla yakalıyor (+0,052 [0,006; 0,101], anlamlı ama küçük). Sıralama yeteneklerinde ise fark yok (ROC-AUC farkı −0,021 [−0,081; 0,039]).

3. **Hangi tipler kaçıyor?** 2014'te pek olmayan tipler neredeyse hiç yakalanmıyor:

   | Tip | Yakalama aralığı |
   |---|---|
   | upfront_fee (peşin ücret) | %0–9 |
   | fake_recruiter (sahte işe alım uzmanı) | %0–10 |
   | messaging_app_interview (WhatsApp/Telegram mülakatı) | %5–18 |
   | task_scam (kripto görev dolandırıcılığı) | %5–23 |

   2014'te de var olan tipler daha iyi yakalanıyor: identity_harvest (kimlik toplama) %14–45, fake_check (sahte çek) %14–36. Bu, "model eski kalıpları tanıyor, yenileri tanımıyor" açıklamasını destekliyor.

4. **M4 neden M3'ten iyi?** Stres setinde meta bilgisi sınıfla ilişkisiz, yani metanın kendisi yardım edemez. M4'ün farkı (recall +0,100, ROC-AUC +0,040) büyük ihtimalle ayrı bir eğitim çalıştırmasının metni biraz farklı öğrenmesinden geliyor. Tek seed ile bunu metaya bağlayamayız; raporda sınırlılık olarak yazılıyor.

5. **Dürüst uyarı:** Düşüşün bir kısmı yeni dolandırıcılık **tiplerinden**, bir kısmı ilanları bir yapay zekânın **yazmış olmasından** (farklı üslup, daha kısa metinler) gelebilir. Bu ikisini tam ayıramıyoruz. Gerçek ilanlarda yanlış alarmın düşük kalması ve eski tiplerin daha iyi yakalanması, açıklamanın en azından bir kısmının tip yeniliği olduğunu gösteriyor.

### Günlük hayattan örnek

- **Antivirüs:** İmza tabanlı eski bir antivirüs bilinen virüsleri mükemmel yakalar, ama yeni çıkmış bir virüse "temiz" der. Bizim modeller de 2014'ün dolandırıcılıklarını tanıyor, 2026'nınkileri tanımıyor.
- **Banka dolandırıcılığı:** Eskiden dolandırıcılar mektupla "mirasa konacaksınız" diye yazardı. Bugün SMS ile kargo linki gönderiyorlar. Mektup dolandırıcılığını tanımayı öğrenen biri, kargo SMS'ine kanabilir.

### Hobilerden örnek

- **D&D:** Lonca katibi 10 yıl önceki tuzak ilanlarını mükemmel tanıyor: "50 altın peşin ekipman ücreti". Ama yeni nesil tuzakçılar artık "büyülü kristalle ödenen görev" ve "fısıltı taşıyla gizli mülakat" kullanıyor. Katip bunlara bakıp "normal ilan" diyor. Bilge (transformer) muhafızdan (TF-IDF) biraz daha iyi, ama o da çoğunu kaçırıyor.
- **Oyun:** Eski sezonun replay'leriyle eğitilmiş bir anti-cheat sistemi, yeni çıkan hile türünü yakalayamaz. Çözüm, sistemi yeni örneklerle düzenli olarak yeniden eğitmek.
- **Anime:** *Naruto*'da Kakashi'nin Sharingan'ı gördüğü tekniği kopyalayabilir. Ama hiç görmediği bir kekkei genkai karşısında hazırlıksız yakalanır. Model de sadece "gördüğü" dolandırıcılıkları tanıyor.

---

## Faz 8: Açıklanabilirlik + Hata Analizi

### Konu

**Açıklanabilirlik:** Modelin "sahte" demesinin nedenini görmek. Bunu sormanın iki yolu var:
- **Global soru:** Model genel olarak hangi kelimelere önem veriyor?
- **Yerel soru:** Bu ilan için hangi kelimeler kararı etkiledi?

**Lojistik regresyonda açıklama kesin:** TF-IDF + lojistik regresyon (M1) doğrusal bir model. Bir ilanın "sahte" puanı, her kelimenin (TF-IDF değeri × katsayı) katkısının toplamı. Yani kelime katkılarını yaklaşık değil, **tam olarak** hesaplayabiliyoruz. `tests/test_explain.py` bu katkıların toplamının modelin olasılığını birebir verdiğini test ediyor.

**Transformer'larda SHAP:** Transformer doğrusal değil. SHAP, kelimeleri tek tek gizleyip modelin cevabının ne kadar değiştiğine bakarak yaklaşık katkılar hesaplar. Yavaş ve yaklaşık bir yöntem olduğu için sadece 3 örnekte kullandık.

**Hata analizi:** Skor bize *ne kadar* hata yapıldığını söyler, hata örnekleri *ne tür* hata yapıldığını. Modelin en emin olduğu yanlışlara bakmak, neyi yanlış öğrendiğini en hızlı gösteren yoldur.

### Projemde ne oldu

Kaynaklar: `src/explain.py`, `scripts/09_explain.py`, `results/top_ngrams.md`, `results/figures/top_ngrams.png`, `results/error_samples.md`, `results/error_groups.md`, `results/stress_error_samples.md`, `results/error_analysis.md`, `results/figures/shap_example_*.html`

1. **Model dolandırıcılığın nasıl yapıldığını değil, hangi iş tiplerinin sahte çıktığını öğrenmiş.**
   - **En "sahte" kelimeler:** `assistant`, `data entry`, `administrative`, `receptionist`, `clerk`, `earn`, `money`.
   - **En "gerçek" kelimeler:** `our`, `web`, `digital`, `clients`, `team`, `mobile`; teknoloji şirketlerinin dili.
   - **Bugünün dolandırıcılık kelimelerinin ağırlığı çok küçük, hatta ters:** `fee` sadece +0,46. `passport` (−0,16), `check` (−0,24), `whatsapp` ve `crypto` ise modeli **gerçek** ilan yönüne itiyor. `telegram`, `usdt`, `cheque` ve `reship` kelimeleri modelin sözlüğünde hiç yok.
   - **Faz 7'deki çöküşün en net açıklaması bu.**

2. **"Sadece metin" modeli aslında biraz metayı okuyor.** Metni birleştirirken alanların başına `[COMPANY_PROFILE]` gibi etiketler koyuyoruz. `company_profile` kelimesi M1'in **en güçlü ikinci "gerçek" sinyali** (katsayı −2,49). Yani model "şirket tanıtımı yazılmış mı?" bilgisini, sadece metaya bakan M2 ile aynı kısayolu kullanarak metin üzerinden alıyor. Bu, Faz 3–5'teki "metin vs meta" karşılaştırmasını yorumlarken akılda tutulması gereken dürüst bir bulgu.

3. **Kampanya şablonları:** `link url`, `apply using`, `below link` gibi ifadeler birkaç dolandırıcılık kampanyasının hazır kalıpları ("apply using below link"). Grup duyarlı bölme sayesinde bu kalıplar test setine sızmıyor, ama modelin "dikkatinin" önemli bir kısmını kaplıyorlar.

4. **Hiçbir modelin yakalayamadığı 27 sahte ilan** (test setindeki 107 sahte ilandan):
   - Daha kısalar: medyan 157 kelime, yakalananlarda 380.
   - Normal teknoloji ilanlarına benziyorlar: mobil uygulama geliştirici, UX tasarımcı gibi. Bunların bir kısmı EMSCAD'de yanlış etiketlenmiş olabilir, ama doğrulayamıyoruz.

5. **Yanlış alarmlar:** Model en emin olduğu yanlış alarmları gerçek resepsiyon, sekreterlik, çağrı merkezi ve evden çalışma ilanlarına veriyor. 1. maddedeki iş tipi kısayolunun yan etkisi.

6. **Yeni dolandırıcılıklar neden kaçıyor?** Stres setindeki sahte ilanları "gerçek" yönüne en çok iten kelime `our`. Yani "our clients, our team" gibi kurumsal dil ve doldurulmuş şirket tanıtımı modeli kandırıyor.

### Günlük hayattan örnek

- **Kısayol öğrenme:** Bir öğretmen geçmiş yıllarda kopya çekenlerin hep arka sırada oturduğunu fark edip sadece arka sırayı izlerse, ön sıradaki kopyacıyı hiç görmez. Model de "sekreterlik ilanı = şüpheli" kısayolunu öğrenmiş.
- **Kesin açıklama:** Market fişinde toplam tutarın hangi üründen ne kadar geldiğini tek tek görebilirsin. Doğrusal modelin açıklaması da böyle bir fiş.

### Hobilerden örnek

- **D&D:** Loncanın muhafızı yıllar içinde "tuzak ilanların hep 'yardımcı' ve 'kâtip' aradığını" fark etmiş, ama tuzağın asıl işareti olan "önce altın öde" cümlesine hiç dikkat etmemiş. Yeni tuzakçılar "deneyimli büyücü" arayıp kristalle ödeme isteyince muhafız hiçbir şey fark etmiyor.
- **Oyun:** Bir bot, rakibin oyuncu adına (iş tipi) bakarak "hile yapıyor" diye karar veriyorsa, hilenin kendisini (mekanizma) hiç tanımıyor demektir. Adı değişen hileci rahatça geçer.
- **Anime:** *Detective Conan*'da sıradan polis "hep o tip insanlar suçlu" diye önyargıyla karar verir. Conan ise suçun nasıl işlendiğine (mekanizma) bakar. Bizim modelimiz şimdilik polis gibi düşünüyor.

---

## Faz 9: Gradio Demo

### Konu

**Gradio:** Python'da birkaç satırla bir makine öğrenmesi modeline web arayüzü yapan bir kütüphane. Metin kutuları, düğmeler ve sonuç kutuları hazır geliyor. `python app/app.py` komutu bilgisayarda yerel bir site açıyor (`http://127.0.0.1:7860`).

**Neden demo?** Sayılar ve tablolar bir modelin ne yaptığını soyut anlatır. Demo ise bir ilanı yapıştırıp sonucu ve gerekçesini **anında** görmeyi sağlar. Video sunumda projeyi en somut gösteren parça bu.

### Projemde ne oldu

Kaynak: `app/app.py`

- **Girdi:**
  - 5 metin kutusu: başlık, şirket tanıtımı, açıklama, gereksinimler, yan haklar.
  - Açılır bir bölümde meta bilgileri: logo, uzaktan çalışma, maaş yazılı mı, eleme soruları, çalışma tipi.
- **Model seçimi:** M1 TF-IDF (açıklamalı), M3 DistilBERT, M4 DistilBERT + meta.
- **Çıktı:**
  - Sahte ve gerçek olasılıkları.
  - Karar ve kullanılan eşik. Eşikler validation'da seçilen eşiklerin aynısı.
  - M1 seçiliyse kararı veren ifadeler, ve metnin içinde renklendirilmiş hâli (kırmızı: sahte yönüne, mavi: gerçek yönüne).
- **Dürüst uyarı:** Her sonucun altında şu not var: "Bu modeller 2012–2014 ilanlarıyla eğitildi; modern dolandırıcılıkların sadece %9–24'ünü yakaladı. Düşük skor ilanın güvenli olduğunu kanıtlamaz."
- **Hazır örnekler** (stres setinden):
  - ST-116, veri girişi kılıfında kimlik toplayan bir ilan: modeller **yakalıyor**.
  - ST-002, kripto görev dolandırıcılığı: modeller **kaçırıyor**.
  - ST-159, "acil alım" yazan gerçek bir IT ilanı.
  - Böylece videoda hem başarı hem başarısızlık gösterilebiliyor.
- **Tarayıcıda test edildi:**
  - ST-116 için M1 %73 olasılıkla "sahte" dedi.
  - Gerekçe olarak `data entry`, `part time`, `home`, `income` ifadelerini gösterdi.
  - Asıl tehlikeli kısım olan "sosyal güvenlik numarası ve banka bilgisi isteği" kararda rol oynamıyor; demo Faz 8 bulgusunu canlı gösteriyor.
  - Boş girdide uyarı veriyor, hata vermiyor.

### Günlük hayattan örnek

- **Demo:** Bir arabayı broşürden değil test sürüşünden tanırsın. Demo, modelin test sürüşü.
- **Gerekçe göstermek:** Bankanın kredi başvurunu reddettiğinde "puanın düşük" demesi yetmez; "son 6 ayda 3 geç ödeme" demesi gerekir. Demo da sadece "sahte" demiyor, nedenini gösteriyor.

### Hobilerden örnek

- **D&D:** Lonca katibinin masasına bir ilan bırakıyorsun. Katip ilanı okuyup "%73 tuzak" diyor ve şüphelendiği satırların altını kırmızı kalemle çiziyor. Ama masasında bir de not var: "Yeni nesil tuzakları tanımam, emin değilsen bir de bilgeye sor."
- **Oyun:** Antrenman modu (practice range). Gerçek maça çıkmadan önce silahın nasıl davrandığını denediğin yer; demo da modelin antrenman sahası.
- **Anime:** *Death Note*'ta L'nin ekranında şüphelinin olasılığı yüzde olarak yazar ("%5 Kira"). Bizim demo da aynısını yapıyor, üstüne nedenini gösteriyor.

---

## Faz 10: Rapor Taslağı

### Konu

**Akademik rapor yapısı:**
- **Özet:** Bütün çalışma bir paragrafta.
- **Giriş:** Problem, katkılar, hipotezler.
- **İlgili çalışmalar:** Başkaları ne yaptı, eksik ne?
- **Veri ve Yöntem:** Ne yaptık, nasıl?
- **Deneyler ve Sonuçlar:** Sayılar.
- **Hata analizi:** Model neden yanıldı?
- **Sınırlılıklar:** Neyi iddia edemeyiz?
- **Sonuç:** Kısa cevap ve gelecek çalışma.

**İki altın kural:**
1. Her sayının bir kaynağı olmalı. Raporda her sayının yanında hangi `results/` dosyasından geldiği yazıyor.
2. Hipotez kararı güven aralığına göre verilir: "destekleniyor", "kısmen destekleniyor" ya da "desteklenmiyor". Bir modelin sayısı biraz yüksek diye "daha iyi" denmez.

### Projemde ne oldu

Kaynak: `docs/report_draft.md` (İngilizce, 9 bölüm, 4 ana tablo, 12 kaynak, proposal'daki numaralarla)

| Hipotez | Karar | Dayanak |
|---|---|---|
| **H1:** Transformer'lar TF-IDF'ten iyi | **Desteklenmiyor** | DistilBERT − TF-IDF F1 farkı −0,005 [−0,065; 0,057]; hiçbir fark anlamlı değil |
| **H2:** Meta tek başına şaşırtıcı derecede güçlü | **Kısmen destekleniyor** | Meta rastgeleden 7 kat iyi (PR-AUC 0,322'ye karşı 0,045), ama metnin çok gerisinde (F1 farkı +0,360); üstelik alan etiketleri üzerinden metin modellerine de sızıyor |
| **H3a:** Bütün modeller stres setinde düşer | **Güçlü şekilde destekleniyor** | Recall 0,63–0,72 → 0,09–0,24; ROC-AUC 0,97 → 0,57–0,65 |
| **H3b:** Transformer'lar daha az düşer | **Kısmen destekleniyor** | DistilBERT recall'u +0,052 [0,006; 0,101] daha yüksek (anlamlı ama küçük); ROC-AUC'de fark yok |

**Raporda bilerek `[TODO]` bırakılan yerler:**
- Hocanın rapor şablonuna uyarlama.
- İnceleme cümlesi: 304 ilanın hepsini okursan "all reviewed", okuyamazsan "45'lik örneklem".
- RoBERTa'nın epoch değerleri: eğitim logundan alındı, sonuç dosyalarında yok.

**Rapor yazılırken eklenen yeni script:** `scripts/10_length_analysis.py`. Faz 5'teki uzunluk analizi o sırada geçici bir kodla yapılmıştı; rapordaki her sayının bir dosyadan gelmesi kuralı gereği script'e dönüştürüldü (`results/length_analysis.md`).

### Günlük hayattan örnek

- **Kaynak gösterme:** İyi bir gazete haberi "uzmanlar söylüyor" demez, hangi uzmanın hangi raporda ne dediğini yazar. Bizim raporda da her sayının yanında dosya adı var.
- **"Kısmen destekleniyor":** Doktorun "ilaç biraz işe yaradı ama asıl iyileşme dinlenmeden geldi" demesi gibi. Dürüst bir cevap, "evet" ya da "hayır" kadar değerlidir.

### Hobilerden örnek

- **D&D:** Kampanya sonunda Dungeon Master'ın tuttuğu oturum günlüğü (session log). Kim, hangi zar atışıyla, neyi başardı; hepsi kayıtlı. Oyuncu "ejderhayı ben tek vuruşta öldürdüm" derse günlüğe bakılır. Rapor, projenin oturum günlüğü.
- **Oyun:** Maç sonu istatistik ekranı. Sadece "kazandık" yazmaz, kimin ne kadar hasar verdiğini ve nerede hata yapıldığını da gösterir.
- **Anime:** *Steins;Gate*'te Okabe her dünya çizgisindeki değişikliği not eder; hangi deneyin neyi değiştirdiğini kanıtlamak için. Raporda da her deneyin sonucunu ayrı tutup karıştırmıyoruz.

---

## Sunum: Hocanın sorabileceği sorular

Her faz bitince yeni sorular eklenir. Cevaplar sayılara dayanıyor; sayıların kaynağı parantez içinde.

**S: Neden k-fold cross validation yapmadınız?**
C: İki sebep var. Birincisi süre: 5-fold, her transformer'ı 5 kez eğitmek demek, tek eğitim yaklaşık yarım saat sürüyor. İkincisi, k-fold'un cevapladığı soruyu ("bu skor şans mı?") başka yolla cevaplıyoruz: test setinden 1.000 kez yeniden örnekleyip **bootstrap güven aralığı** veriyoruz; iki modeli karşılaştırırken de aynı örnekler üzerinde **paired bootstrap** kullanıyoruz. k-fold, sonraki çalışma (future work) olarak yazılabilir.

**S: F1'iniz literatürdeki ~0,93'ten neden düşük?**
C: Çünkü sızıntıyı kapattık. Rastgele bölmede test sahte ilanlarının %37'sinin train'de %80'den fazla benzeyen bir kopyası var; bizim bölmemizde %0 (`results/split_report.md`). Aynı M1 modeli rastgele bölmede F1 0,808, bizim bölmemizde 0,761 alıyor. Daha güçlü kanıt rastgele bölmenin kendi içinde: train'de kopyası olan sahte ilanlarda recall 1,000 (F1 0,964), kopyası olmayanlarda recall 0,567 (F1 0,691) (`results/control_split.md`). İkinci sebep metrik farkı: bizim aynı tahminlerimizin weighted F1'i 0,980; her şeye "gerçek" diyen modelinki bile 0,933 (`results/metric_conventions.md`). Biz sadece sahte sınıfın F1'ini raporluyoruz.

**S: Kosinüs eşiğini neden 0,8 seçtiniz? Keyfi değil mi?**
C: 0,8; 0,85 ve 0,9'u denedik. 0,8 en sıkı korumayı veriyor ve en büyük grup yine de küçük kalıyor (221 ilan, verinin %1,4'ü), yani gruplar zincirlenip dev bir kümeye dönüşmüyor. Eşik seçilirken **etiket ve model skoru hiç kullanılmadı**, sadece metin benzerliğine bakıldı. Bu yüzden test setine göre ayar yapılmış sayılmaz.

**S: Benzerlik için TF-IDF'i bütün veriye fit ettiniz, bu sızıntı değil mi?**
C: Hayır. Bu TF-IDF sadece gruplamada kullanılıyor, modele girmiyor ve etiket görmüyor. Modellerin kendi TF-IDF'i (M1) sadece train'e fit ediliyor.

**S: Test setinde sadece 107 sahte ilan var, sonuçlar güvenilir mi?**
C: Tam da bu yüzden her skoru %95 güven aralığıyla veriyoruz. Aralıkları örtüşen iki model için "biri daha iyi" demiyoruz.

**S: Neden accuracy kullanmadınız?**
C: Her ilana "gerçek" diyen hiçbir işe yaramayan bir model %95,5 accuracy alır. Bu yüzden ana metrikler sahte sınıfın precision, recall, F1 değerleri ve PR-AUC.

**S: Eşiği neden test setinde değil de validation'da seçtiniz?**
C: Test setinde seçersek test setine göre ayar yapmış oluruz; skor iyimser çıkar ve "görülmemiş veri" iddiamız çöker. Eşik validation'da seçilip test'e **değiştirilmeden** uygulanıyor.

**S: Class weight mi, oversampling mi daha iyi?**
C: Validation'da F1 0,785'e karşı 0,792; fark çok küçük. Asıl büyük etki **eşik ayarından** geliyor: hiçbir önlem almayan model 0,5 eşiğinde sahte ilanların sadece %11'ini yakalıyor, eşik ayarlanınca %70'ini (`results/classical_val.md`). Testte paired bootstrap ile: oversample − class weight F1 farkı +0,003 [−0,036; 0,045], class weight − ağırlıksız +0,018 [−0,025; 0,057]; ikisi de **anlamlı değil**. Önlemsiz model 0,5 eşiğinde F1 0,274 alırken eşik ayarlanınca 0,745 (`results/imbalance_table.md`, `results/comparisons.md`).

**S: M2 hangi meta özelliklere bakıyor? "Kısayol" iddiasının kanıtı ne?**
C: Permutation importance'a göre en çok şirket profilinin boş olup olmamasına (val PR-AUC'u 0,19 düşürüyor) ve logoya (0,14) bakıyor. Sadece metaya bakan model, rastgeleden 7 kat iyi bir PR-AUC alıyor (0,335'e karşı 0,045). Bu bilgiyi bilen bir dolandırıcı sadece bu alanları doldurarak modeli atlatabilir.

**S: M2'de `description_len` var, bu metinden türetilmiş bir özellik değil mi?**
C: Evet; `description_len`, `requirements_empty` ve `benefits_empty` metin alanlarının **varlık/uzunluk** bilgisi, içerik bilgisi değil. Proposal'daki listeye ek olarak kullanıldılar ve raporda belirtiliyor. Permutation importance'a göre `description_len` M2'nin üçüncü önemli özelliği (0,05), ilk ikisinin çok gerisinde.

**S: Kullandığınız veri seti hangisi, kaynağı ne?**
C: EMSCAD (Employment Scam Aegean Dataset). Yunanistan'daki **University of the Aegean**'dan Vidros ve arkadaşları 2017'de yayınladı (proposal kaynak [1]). Kaggle'daki "Real / Fake Job Posting Prediction" (shivamb) aynı verinin dağıtımı (proposal kaynak [2]). Satır sayısı (17.880) ve sahte ilan sayısı (866) makaleyle birebir aynı. *Dikkat: "Aegean" = Ege, ama bu İzmir'deki Ege Üniversitesi değil; Yunanistan'daki Ege Üniversitesi (Πανεπιστήμιο Αιγαίου).*

**S: Modelleriniz arasında gerçekten fark var mı?**
C: M1 varyantları arasında F1 farkları istatistiksel olarak anlamlı değil (paired bootstrap, `results/comparisons.md`); bu yüzden "oversampling en iyisi" demiyoruz. Metin modeli ile sadece meta modeli arasındaki fark ise büyük ve anlamlı: F1 +0,36 [0,25; 0,46].

**S: Accuracy'niz %98, neden bunu ana sonuç yapmadınız?**
C: Hep "gerçek" diyen model %95,5 alıyor. Aradaki 2,5 puanlık fark, 107 sahte ilandan 73'ünü yakalamakla hiçbirini yakalamamak arasındaki farkı gizliyor.

**S: Transformer'lar neden TF-IDF'i geçemedi? Literatürde BERT hep daha iyi değil mi?**
C: Sızıntısız (grup duyarlı) bölmede DistilBERT − TF-IDF F1 farkı −0,005 [−0,065; 0,057]; anlamsız. 2014 tipi sahte ilanlar büyük ölçüde aynı kalıp ifadeleri kullanıyor ve bunları kelime sayımı zaten yakalıyor. Literatürdeki farkların bir kısmı rastgele bölmedeki kopya sızıntısından da gelebilir (Faz 4 kontrol deneyi). Transformer'ın bağlam avantajının asıl test edileceği yer, yeni tip dolandırıcılıkları içeren stres seti (Faz 7).

**S: 512 token sınırı yüzünden metni kesiyorsunuz, bu transformer'ı haksız yere dezavantajlı yapmıyor mu?**
C: Test ilanlarının %40'ı sınırı aşıyor. Ama ölçtük: transformer'lar uzun ilanlarda (>512 token) TF-IDF'ten **daha iyi** (F1 0,900–0,920'ye karşı 0,846); zorlandıkları yer kısa ilanlar (0,648–0,673'e karşı 0,708). Yani kesme, geride kalmalarının sebebi değil.

**S: Meta bilgisini eklemek (M4) işe yaradı mı?**
C: F1 +0,026 ve recall 0,664 → 0,720 (6 sahte ilan daha), ama paired bootstrap aralığı [−0,017; 0,071] sıfırı içeriyor; anlamlı değil. Meta gerçek bir sinyal (M2 rastgeleden 7 kat iyi) ama metnin üstüne küçük bir şey ekliyor.

**S: RoBERTa daha büyük model, neden DistilBERT'ten kötü?**
C: Bütün transformer'lar aynı sabit ayarlarla (3 epoch, lr 2e-5) eğitildi; hiperparametre araması yapmadık. RoBERTa'nın validation PR-AUC'u son epoch'ta hâlâ artıyordu (0,66 → 0,71 → 0,78) ve olasılıkları kötü kalibre (validation eşiği 0,031). Daha uzun eğitimle muhtemelen iyileşir; tek seed ve ayarsız eğitim raporda sınırlılık olarak yazılıyor. Amacımız en yüksek skoru kovalamak değil, aynı koşullarda karşılaştırma yapmak.

**S: Eğitim tekrarlanabilir mi?**
C: Seed 42 sabit, bölme `processed.csv`'de dosya olarak duruyor ve eğitim çevrimdışı çalışıyor (`HF_HUB_OFFLINE=1`, hub kernel'ları kapalı). GPU'daki bazı işlemler bit düzeyinde deterministik olmadığı için tekrar çalıştırınca sayılar virgülden sonra birkaç binde oynayabilir; sonuçları değiştirecek büyüklükte değil.

**S: Stres setini kendiniz ürettiniz. Bu adil bir test mi?**
C: Etiketli, güncel bir sahte ilan veri seti yok; proposal'daki plan da buydu. Adil olması için üç önlem aldık: (1) iki sınıf aynı model ve aynı şablonla yazıldı; (2) meta bilgileri kurayla dağıtıldı, iki sınıfta birebir aynı oranlar var (logo %50'ye %50); (3) kopya kontrolü yapıldı (EMSCAD'e en yüksek benzerlik 0,17). Sınırlılığı da açıkça yazıyoruz: tek bir yapay zekâ yazdığı için düşüşün bir kısmı üslup farkından gelebilir.

**S: İlanları nasıl gözden geçirdiniz?**
C: Her tipten rastgele 3 ilan (45 ilan) okundu, ikinci bir dil modeli ek kontrolcü olarak kullanıldı, 154 sahte ilanın tamamı "dolandırıcılık mekanizması metinde görünüyor mu?" diye tarandı. Etiketi metinle desteklenmeyen 2 ilan silindi. Kararların hepsi `data/stress_test/review_log.md`'de. Tahminler görüldükten sonra hiçbir ilan düzenlenmedi; sadece önceden belirlenmiş kuralla silindi.

**S: Stres setinde F1 0,16–0,38'e düşüyor. Bunu EMSCAD'deki 0,76 ile kıyaslayabilir miyiz?**
C: Hayır. Stres setinde sahte oranı %50, EMSCAD testinde %4,5; F1 ve precision bu orana bağlı. Bu yüzden orana bağlı olmayan recall, yanlış alarm oranı ve ROC-AUC'ye bakıyoruz. Recall 0,63–0,72'den 0,09–0,24'e, ROC-AUC 0,97'den 0,57–0,65'e iniyor.

**S: Belki eşik yanlış? Stres setinde eşiği yeniden ayarlasanız?**
C: Eşiği test verisinde ayarlamak hile olur. Ayrıca ROC-AUC eşikten bağımsız ve o da 0,57–0,65'e düşüyor. Yani model hangi eşikte olursa olsun yeni dolandırıcılıkları gerçek ilanlardan iyi ayıramıyor.

**S: M2 (sadece meta) stres setinde yazı-tura seviyesine düştü. Bu, metanın işe yaramadığını mı gösterir?**
C: Hayır. Stres setinde meta bilgisini bilerek sınıftan bağımsız dağıttık, yani M2'nin düşmesi tasarım gereği ve bir bulgu değil. Bu tasarımın amacı, diğer modellerin başarısının metadan değil metinden gelmesini sağlamaktı.

**S: Model hangi kelimelere bakarak "sahte" diyor? Mantıklı mı?**
C: Kısmen. En güçlü "sahte" kelimeleri iş tipleri (`assistant`, `data entry`, `receptionist`) ve kampanya kalıpları (`apply using below link`); gerçek dolandırıcılık mekanizmaları değil. Bugünün dolandırıcılık kelimeleri ya çok zayıf (`fee` +0,46) ya ters yönde (`passport` −0,16, `whatsapp` −0,05) ya da sözlükte hiç yok (`telegram`, `usdt`). Bu, modelin 2014'ün iş ilanı piyasasını ezberlediğini ve stres setinde neden çöktüğünü açıklıyor (`results/top_ngrams.md`).

**S: M1 "sadece metin" modeli ise, metayı nasıl kullanabiliyor?**
C: Metni birleştirirken alan etiketleri (`[COMPANY_PROFILE]` vb.) ekledik; tokenizer bunları kelime olarak görüyor. `company_profile` M1'in en güçlü ikinci "gerçek" sinyali (−2,49). Yani şirket tanıtımının dolu olup olmadığı metin üzerinden modele giriyor. Bunu gizlemiyoruz; metin ve meta karşılaştırmasını bu uyarıyla yorumluyoruz. Etiketsiz bir versiyonla tekrar eğitmek ileriki çalışma olarak raporda yazıyor.

**S: Hiçbir modelin yakalayamadığı ilanlar nasıl ilanlar?**
C: 107 sahte ilanın 27'si. Bunlar daha kısa (medyan 157 kelime, yakalananlarda 380) ve normal ilanlara benziyor; bazıları sıradan teknoloji ilanları gibi duruyor, yani EMSCAD'de etiket hatası da olabilir (`results/error_groups.md`, `results/error_samples.md`).

**S: Demo hangi modeli kullanıyor, açıklama nereden geliyor?**
C: Varsayılan M1 (TF-IDF + lojistik regresyon). Açıklama yaklaşık değil, kesin: her ifadenin katkısı = TF-IDF değeri × katsayı; bu katkıların toplamı modelin olasılığını birebir verir (`tests/test_explain.py`). M3 ve M4 de seçilebiliyor ama onlar için kelime düzeyinde gerekçe göstermiyoruz; transformer'lar için sadece 3 SHAP örneği var.

**S: Demodaki uyarı notu neden var?**
C: Çünkü stres testinde modeller modern dolandırıcılıkların sadece %9–24'ünü yakaladı. Kullanıcıya "düşük skor = güvenli" izlenimi vermek yanlış olurdu.

**S: Projenin tek cümlelik sonucu ne?**
C: Kopya sızıntısı olmayan adil bir testte transformer'lar klasik TF-IDF modelinden daha iyi değil. 2014 verisiyle eğitilen bütün modeller bugünün dolandırıcılıklarının %76–91'ini kaçırıyor, çünkü dolandırıcılığın nasıl yapıldığını değil, o yıllarda hangi iş ilanlarının sahte çıktığını öğrenmişler.

**S: Proposal'dan nerelerde saptınız?**
C: (1) Düz rastgele bölme yerine grup duyarlı bölme kullandık, çünkü EMSCAD'de sahte ilanların %44'ü yakın-kopya kampanyalarının parçası. Rastgele bölmeyi de kontrol deneyi olarak tuttuk. (2) Kopyalar silindiği için test setinde ~130 değil 107 sahte ilan var ve sınıf ağırlığı 4,4 değil 4,61. (3) Stres seti incelemesi 45 ilanlık örneklem ve bütün sahte ilanların taranmasıyla yapıldı. Her sapma raporda gerekçesiyle yazıyor.
