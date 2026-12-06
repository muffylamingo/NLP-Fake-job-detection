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
| 5 | Transformer'lar (M3, M4) | ⏳ |
| 6 | Modern stres seti üretimi | ⏳ |
| 7 | Stres testi değerlendirmesi | ⏳ |
| 8 | Açıklanabilirlik + hata analizi | ⏳ |
| 9 | Gradio demo | ⏳ |
| 10 | Rapor taslağı | ⏳ |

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
