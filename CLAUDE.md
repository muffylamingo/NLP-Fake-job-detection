# Proje: Sahte İş İlanı Tespiti (NLP dersi, tek kişilik)

Bir iş ilanının sahte olma olasılığını tahmin eden ve gerekçesini gösteren NLP sistemi.
Proposal: `docs/proposal.pdf`. Faz faz plan: `docs/UYGULAMA_REHBERI.md`.
Kullanıcıyla Türkçe konuş; kod, yorum satırları, figür etiketleri ve rapor metni İngilizce olsun.

## Ana fikir
- Veri: EMSCAD (Kaggle `shivamb/real-or-fake-fake-jobposting-prediction`), 17.880 ilan, %4,8 sahte, etiket `fraudulent`.
- Modeller: M1 TF-IDF + LogReg, M2 sadece meta (HistGradientBoosting), M3 DistilBERT/RoBERTa (metin), M4 DistilBERT (meta metne çevrilip başa eklenmiş, `text_meta`).
- Katkı: (1) metin vs. meta ablation, (2) modern sentetik stres testi (2012–2014 verisiyle eğitilen model bugünkü dolandırıcılıkları yakalıyor mu?), (3) bootstrap güven aralıklı değerlendirme, (4) açıklanabilir demo.

## Klasörler
```
data/raw/                 fake_job_postings.csv (git'e girmez)
data/processed/           processed.csv (git'e girmez)
data/stress_test/raw/     *.json sentetik ilan partileri (git'e GİRER)
data/stress_test/         stress_test.csv
src/preprocess.py         clean, build_text, meta_prefix, build_meta, TEXT_COLS, STRESS_COLS
src/metrics_utils.py      evaluate, best_threshold, bootstrap_ci, paired_bootstrap, save_preds
scripts/NN_*.py           her faz bir script, repo kökünden çalışır
tests/                    pytest
models/, checkpoints/     eğitilmiş modeller (git'e girmez)
results/                  preds_*.csv, stress_*.csv, tablolar (.csv + .md), figures/
app/app.py                Gradio demo
docs/                     proposal, rehber, rapor taslağı
```

## Veri sözleşmeleri (değiştirme)
- `data/processed/processed.csv` = ham sütunlar + `text` + `text_meta` + `group_id` + `split` + `split_random` (ikisi de ∈ {train, val, test}). `scripts/03_preprocess.py` BİR KEZ üretir: yer tutucular normalize, `text` üzerinden tam kopyalar silinmiş (15.874 satır, 713 sahte), yakın-kopya grupları (TF-IDF kosinüs > 0,8, connected components).
  - `split` = ANA bölme: grup duyarlı tabakalı 70/15/15 (StratifiedGroupKFold, seed 42). Test'te 107 sahte.
  - `split_random` = SADECE kontrol deneyi: klasik tabakalı rastgele 70/15/15. Rastgele bölmenin skoru ne kadar şişirdiğini ölçmek için.
- `results/preds_<run>.csv` = `job_id, split, y_true, prob`; sadece val + test satırları. `save_preds()` ile yazılır.
- `results/stress_<run>.csv` = aynı format, `split = "stress"`.
- Run isimleri: `m1_tfidf_lr_noweight`, `m1_tfidf_lr`, `m1_tfidf_lr_oversample`, `m2_meta`, `m3_distilbert`, `m3_roberta`, `m4_distilbert_meta`, `m3_distilbert_lora` (PEFT, `--lora`, r=8, lr 5e-4; model birleştirilmiş kaydedilir).
- 5-fold CV (ödev şartı, kural 1'in tek istisnası): `scripts/11_cv.py`, sadece ana train+val havuzu, grup duyarlı katmanlar `data/processed/cv/fold_<k>.csv`; tahminler `results/cv/`, özet `results/cv_results.md`. Ana test seti CV'de kullanılmaz.
- Kontrol deneyi: `m1_tfidf_lr_randomsplit` = `m1_tfidf_lr` ile birebir aynı ayarlar, `split_random` üzerinde. Tahminleri `results/control/preds_m1_tfidf_lr_randomsplit.csv`'ye yazılır (`save_preds(..., results_dir="results/control")`, `split` sütunu = `split_random` değeri); ana tabloya değil, ayrı kontrol satırı olarak raporlanır.
- Kaydedilen modeller: `models/m1_tfidf_lr.joblib`, `models/m2_meta.joblib` (= `(model, meta_columns)` tuple'ı), `models/<transformer_run>/`.

## Değişmez kurallar
1. Bölme asla yeniden yapılmaz. Her model `processed.csv`'deki `split` sütununu kullanır (`split_random` sadece kontrol deneyinde).
2. Vektörleştirici, oversampling ve benzeri her şey SADECE train'e fit edilir (sklearn/imblearn pipeline kullan).
3. Eşik validation'da `best_threshold()` ile seçilir, test'e aynen uygulanır. Test seti hiçbir ayar için kullanılmaz.
4. Ana metrikler: sahte sınıf precision/recall/F1 + PR-AUC. Accuracy sadece majority baseline'ın yanında gösterilir.
5. Seed her yerde 42.
6. `src/` içindeki fonksiyonların kopyasını yazma, import et. Davranışını değiştirmen gerekirse önce `tests/` içindeki testi güncelle.
7. Script'ler repo kökünden `python scripts/<ad>.py` ile çalışır. Başlarında `sys.path.insert(0, str(Path(__file__).resolve().parents[1]))` vardır.
8. Her fazın sonunda `pytest -q` geçmeli.
9. Uzun eğitimleri (transformer, birkaç dakikadan uzun her şey) kullanıcıya sormadan başlatma. Önce komutu ve tahmini süreyi söyle; önce `--smoke` ile dene.
10. Stres seti kuralları: iki sınıf da aynı modelle ve aynı prompt şablonuyla üretilir; kurgusal şirket isimleri kullanılır; iletişim bilgileri `[EMAIL]`, `[PHONE]`, `[URL]` olur; meta alanları sınıfla ilişkilendirilmez.
11. Sonuç tabloları hem `.csv` hem `.md` olarak `results/` altına yazılır. Sayılar rapora elle değil bu dosyalardan aktarılır.
12. Rapor metninde sayı uydurma. Eksik sonuç varsa `[TODO]` bırak.
13. Stres seti ~%50 sahte, EMSCAD test ~%4,8 sahte. F1 / precision / PR-AUC prevalansa bağlıdır; iki set arasında
    doğrudan kıyaslanamaz. H3 kararı öncelikle recall ve false-alarm rate (+ ROC-AUC) ile verilir; F1 düşüşü bu uyarıyla raporlanır.
14. Stres setinde meta sınıftan bağımsız üretildiği için M2'nin stres setindeki düşüşü tasarım gereğidir, bulgu olarak sunulmaz.
15. Her faz bitince `docs/OGRENME.md`'ye o fazın bölümü eklenir (kavram → projemde ne oldu → günlük hayat → D&D/oyun/anime örneği).

## Ortam
- Python sanal ortamı: `.venv`. PyTorch requirements.txt'de yok; CUDA'ya uygun sürüm pytorch.org'daki komutla ayrıca kurulur.
- Transformer eğitimi: NVIDIA GPU varsa yerelde `scripts/05_train_transformer.py`, yoksa Colab'da aynı script (rehber Faz 5).
- `scripts/05_train_transformer.py` hazır geldi ama henüz GPU'da çalıştırılmadı; ilk çalıştırmada API hatası çıkarsa script'i düzelt, veri sözleşmesine dokunma.

- Bu makine: RTX 4060 Laptop 8 GB, Python 3.13, torch 2.11+cu128 (requirements CPU torch çekerse `pip uninstall torch` + cu128 index ile yeniden kur) → transformer'lar yerelde varsayılan ayarlarla (rehber 5A).
- Teslim tarihi: 11 Aralık 2026.

## Durum (her faz bitince güncelle)
- [x] Faz 0: kurulum (venv, git, .gitignore, docs/OGRENME.md)
- [x] Faz 1: veri indirme + EDA (bulgu: #URL_/#EMAIL_/#PHONE_ hash parmak izleri; sahte ilanların %32si yakın-kopya kampanya)
- [x] Faz 2: ön işleme + split (grup duyarlı ana bölme + rastgele kontrol bölmesi; sızıntı %37 → %0)
- [x] Faz 3: klasik modeller (M1 ×3, M2 + kontrol m1_tfidf_lr_randomsplit; val sonuçları results/classical_val.md)
- [x] Faz 4: sonuç tablosu script'i (results_table, imbalance_table, metric_conventions, control_split, comparisons)
- [x] Faz 5: transformer (M3a, M4, M3b; hub kernels kapalı + HF_HUB_OFFLINE=1; test F1 0,74–0,78, M1 ile farklar anlamsız → H1 testte desteklenmiyor)
- [x] Faz 6: stres seti (306 yazıldı, meta kurayla `07a`, doğrulama `07b`; 45'lik örneklem incelemesi + 2 silme → 304; yazar 304 ilanın tamamını okuduğunu bildirdi (11 Ara), raporda 'all 304 reviewed')
- [x] Faz 7: stres testi (`08_eval_stress.py`; recall 0,63–0,72 → 0,09–0,24, ROC 0,97 → 0,57–0,65; H3 güçlü destek, 'transformer daha az düşer' zayıf)
- [x] Faz 8: açıklanabilirlik + hata analizi (`src/explain.py`, `09_explain.py`; M1 iş tiplerini öğrenmiş, mekanizma kelimelerini değil; `company_profile` alan etiketi meta sızdırıyor; özet `results/error_analysis.md`)
- [x] Faz 9: Gradio demo (`app/app.py`, M1 açıklamalı + M3/M4, örnekler ST-116/ST-002/ST-159, tarayıcıda test edildi; çalıştır: `python app/app.py`)
- [x] Faz 10+: ödev şartları için LoRA (`m3_distilbert_lora`), 5-fold CV (`11_cv.py`), ROC + karışıklık matrisi figürleri (`12_figures.py`); LaTeX rapor `docs/latex/main.tex` (Springer LNCS, hocanın şablon sırası)
- [x] Faz 10: rapor taslağı (`docs/report_draft.md`; H1 desteklenmiyor, H2 kısmen, H3a güçlü, H3b kısmen; [TODO]: hoca şablonu, inceleme cümlesi, RoBERTa epoch değerleri)
