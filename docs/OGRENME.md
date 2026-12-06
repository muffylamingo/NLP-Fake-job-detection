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
| 1 | Veri indirme + keşifsel analiz (EDA) | ⏳ |
| 2 | Ön işleme + train/val/test bölme | ⏳ |
| 3 | Klasik modeller (M1 ×3, M2) | ⏳ |
| 4 | Sonuç tablosu, güven aralıkları | ⏳ |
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
