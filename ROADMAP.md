# BİL458 Dönem Projesi — Yol Haritası

**Proje:** Uydu Görüntülerinde Alana Özgü Ön Eğitimin Etkisi: Uydu ve Web Verisiyle Ön Eğitimli DINOv3 Modellerinin EuroSAT Üzerinde Karşılaştırılması
**Ekip:** Furkan Başarır, Bora Ertek, Furkan Topçu
**Teslim:** 13 Aralık 2026 Pazar, **22.00** (Google Classroom) — hedef: 13 Aralık öğlen
**Teslim edilecekler:** (1) Rapor PDF, (2) Sunum PDF/PPTX (≤10 slayt), (3) Jupyter Notebook (.ipynb)
**Sunum:** 17 veya 24 Aralık (sıra 9 Aralık'ta kurayla belirlenir), 15 dk sunum + 5 dk soru-cevap

---

## Genel çalışma düzeni

- **GitHub:** Ana depo. Not verilene kadar **private**, ekip üyeleri collaborator.
- **Antigravity:** Kod yazdırma ajanı.
- **Kaggle:** Deneylerin çalıştırıldığı ortam (T4 GPU).
- **Teslim notebook'u kendi başına çalışmalı:** Hoca private repoya erişemez. Final .ipynb bütün kodu içermeli, GitHub'dan kod çekmemeli.

### Repo yapısı

```
bil458-eurosat-dinov3/
├── README.md
├── ROADMAP.md
├── PROTOCOL.md          ← sabitlenmiş deney kararları
├── requirements.txt
├── notebooks/
│   └── BIL458_Proje.ipynb   ← teslim edilecek tek notebook
├── splits/              ← bölme indeksleri (json)
├── results/             ← csv sonuçlar
├── figures/             ← grafikler
├── report/              ← rapor kaynakları
└── slides/              ← sunum
```

Büyük dosyalar (veri seti, öznitelik önbelleği, model ağırlıkları) GitHub'a girmez, Kaggle Dataset'lerinde tutulur.

---

## Faz 0 — Kurulum ve sabit kararlar (5 Aralık)

### Erişim ve araçlar
- [ ] Hugging Face'te iki DINOv3 modelinin lisansını kabul et, erişimi doğrula
  - `facebook/dinov3-vitl16-pretrain-sat493m`
  - `facebook/dinov3-vitl16-pretrain-lvd1689m`
- [ ] Hugging Face okuma token'ı oluştur
- [ ] Kaggle hesabını telefonla doğrula, notebook'ta internet erişimini aç
- [ ] Token'ı Kaggle → Add-ons → Secrets altına `HF_TOKEN` adıyla ekle (notebook'a asla yazma)
- [ ] GitHub'da private repoyu aç, `.gitignore` ekle (veri, önbellek, ağırlıklar, token)
- [ ] Antigravity'yi repoya bağla

### Deney protokolü (PROTOCOL.md) — kod yazmadan önce sabitlenecek
- [ ] Hipotezler: H₁ SAT > Web; H₂ fark az etikette büyür; H₃ çözünürlük ve bölme türünün etkisi
- [ ] Öznitelik tanımı: CLS veya CLS + patch-ortalaması birleşimi
- [ ] CLIP varyantı
- [ ] Seed listesi (tam veri ≥3, few-shot ≥5)
- [ ] C ve k arama aralıkları
- [ ] Çözünürlükler (64 / 128 / 224) ve büyütme yöntemi (bicubic)
- [ ] ResNet-18'in few-shot deneylerine dahil olup olmayacağı
- [ ] Few-shot'ta doğrulama setinin kullanımı
- [ ] Coğrafi bölme yöntemi
- [ ] Bootstrap tanımı (eşleştirilmiş, test görüntüleri üzerinde, örnekleme sayısı)

---

## Faz 1 — Veri (5–6 Aralık)

- [ ] EuroSAT RGB'yi indir, sınıf dağılımını ve örnek görüntüleri çıkar
- [ ] 13 bantlı GeoTIFF sürümünden koordinatları oku, RGB dosya adlarıyla eşleştir
- [ ] **Rastgele bölme:** sabit test seti (%15) + her seed için yeniden tabakalı eğitim/doğrulama ayrımı
- [ ] **Coğrafi bölme:** yakın kareleri aynı kümeye koyan bölge bazlı bölme
- [ ] Her seed ve etiket düzeyi (1 / 5 / 10 / 100 / tümü) için few-shot örnek seçimi
- [ ] Bütün bölmeleri `splits/` altına json olarak kaydet
- [ ] Sızıntı testleri:
  - [ ] Kümeler kesişmiyor
  - [ ] Test seti her seed'de aynı
  - [ ] Sınıf oranları korunuyor
  - [ ] Coğrafi bölmede bölgeler kümeler arasında paylaşılmıyor

---

## Faz 2 — Öznitelik çıkarımı (6 Aralık)

- [ ] DINOv3-SAT, DINOv3-Web ve CLIP'i yükle; her birini kendi normalizasyonuyla besle
- [ ] Hepsini fp32 hassasiyetinde çalıştır
- [ ] Kaydetmeden önce NaN/Inf kontrolü (`torch.isfinite(features).all()`)
- [ ] 3 model × 3 çözünürlük = 9 öznitelik matrisi
- [ ] Öznitelikleri Kaggle Dataset olarak kaydet
- [ ] Karmaşıklık tablosu için ölç: parametre sayısı, FLOP, görüntü başına çıkarım süresi, toplam süre
- [ ] Testler:
  - [ ] Öznitelik boyutu doğru
  - [ ] Aynı görüntü → aynı vektör (determinizm)

---

## Faz 3 — Baseline: ResNet-18 (6–7 Aralık)

- [ ] ImageNet ağırlıklı ResNet-18'i 10 sınıfa uyarla
- [ ] Tam ince ayar; model seçimi doğrulama kaybına göre, test setine dokunulmaz
- [ ] ≥3 seed (Faz 0'da karar verildiyse seçilen few-shot düzeylerinde de)
- [ ] Öğrenme eğrileri, eğitim süresi, parametre sayısı ve FLOP kaydı

---

## Faz 4 — Ana deneyler (7–8 Aralık)

- [ ] Linear probe: C doğrulama setinde seçilir, test setinde ölçülür
- [ ] kNN: k doğrulama setinde seçilir (1-shot'ta k=1)
- [ ] **Ana deney:** tam veri, 224 çözünürlük, 3 model × 2 sınıflandırıcı
- [ ] **Few-shot ablasyonu:** 1 / 5 / 10 / 100 / tümü, her biri ≥5 seed
- [ ] **Çözünürlük ablasyonu:** 64 / 128 / 224
- [ ] **Bölme ablasyonu:** rastgele ve coğrafi bölme
- [ ] Bütün sonuçlar `results/*.csv` dosyalarına (satır başına bir seed, model, koşul ve metrikler)

---

## Faz 5 — İstatistik ve analiz (8–9 Aralık)

- [ ] Her koşul için Accuracy ve Macro-F1, ortalama ± std
- [ ] SAT − Web farkı için eşleştirilmiş bootstrap %95 güven aralığı
- [ ] Grafikler:
  - [ ] Few-shot eğrisi (etiket sayısı → doğruluk, ± std bantlarıyla)
  - [ ] Çözünürlük grafiği
  - [ ] Rastgele ve coğrafi bölme karşılaştırması
  - [ ] Karışıklık matrisleri
  - [ ] t-SNE/UMAP (SAT ve Web yan yana)
  - [ ] Patch-PCA haritaları
  - [ ] ResNet-18 öğrenme eğrileri
- [ ] Başarısızlık analizi: en kötü 5 örnek, görseller ve olası nedenler

---

## Faz 6 — Notebook'u tamamlama (9–10 Aralık)

- [ ] Bütün kodu şablon sırasıyla tek notebook'ta topla: ortam → veri → ön işleme → baseline → yöntem → eğitim → değerlendirme → ablasyon → başarısızlık analizi → birim testleri → demo
- [ ] Ortama göre ayarlanabilir yollar; token kodda yok; önbellek varsa yeniden hesaplama atlanır
- [ ] Birim testleri hücresi
- [ ] Demo hücresi: tek görüntü → iki modelin tahmini + patch-PCA haritaları
- [ ] Kaggle **Save Version** ile temiz çalıştırma; çıktılı .ipynb'yi indir

> 9 Aralık: derste sunum sırası kurası

---

## Faz 7 — Rapor (10–11 Aralık)

8–15 sayfa (kapak ve kaynakça hariç), şablondaki başlık sırasıyla:

- [ ] **Kapak:** ekip tablosu + katkı yüzdeleri, teslim tarihi, notebook adı
- [ ] **Özet:** 200–250 kelime, ana sayısal bulguyla
- [ ] **Giriş (1–2 s.):** problem, literatür (≥3 kaynak, IEEE), araştırma sorusu, hipotezler, katkılar
- [ ] **Yöntem (2–4 s.):**
  - [ ] ViT ve self-attention denklemleri
  - [ ] Lojistik regresyon kaybı ve L2 düzenlileştirme
  - [ ] kNN ve kosinüs benzerliği
  - [ ] Bootstrap güven aralığı
  - [ ] Algoritma kutusu, akış diyagramı, Big-O (ViT için O(N²d), kNN için O(n·d))
- [ ] **Uygulama (2–4 s.):** veri seti ve lisans, bölmeler, hiperparametreler, donanım/yazılım sürümleri, kod yapısı
- [ ] **Deneysel Sonuçlar (1–3 s.):** tablolar ve grafikler, baseline, ablasyonlar, ortalama ± std
- [ ] **Tartışma (1–2 s.):** hipotezlere cevap, çözünürlük uyuşmazlığı yorumu, başarısızlık analizi
- [ ] **Test Süreçleri ve Etik (1 s.):** birim testleri, sızıntı önleme, lisanslar (EuroSAT, DINOv3), coğrafi yanlılık (yalnızca Avrupa)
- [ ] **Sonuç (0,5–1 s.)**
- [ ] **Kaynakça:** IEEE stili, her kaynak doğrulanmış
- [ ] **Ek A:** kritik kod parçaları
- [ ] **Yapay zekâ kullanım beyanı**

---

## Faz 8 — Sunum ve demo (12 Aralık)

- [ ] ≤10 slayt: problem → kavramlar (linear probe/kNN slaytı) → yöntem → deney düzeneği → ana sonuç → few-shot → ablasyonlar → analiz → sonuç → görev dağılımı
- [ ] Demo videosu (canlı demo için yedek)
- [ ] 15 dakikalık prova; her üye konuşur
- [ ] Olası soru-cevap listesi; her üye her kısmı cevaplayabilmeli

---

## Faz 9 — Teslim (13 Aralık, hedef öğlen)

- [ ] Yönergedeki kontrol listesinin 10 maddesini tek tek işaretle
- [ ] Rapordaki her sayıyı sonuç dosyalarıyla karşılaştır
- [ ] Notebook'u son kez Restart & Run All ile çalıştır
- [ ] Classroom'a üç dosyayı yükle (rapor PDF, sunum, .ipynb)
- [ ] Yüklenen dosyaları Classroom'dan indirip açılıyor mu kontrol et

**Teslimden sonra:** 17/24 Aralık sunumuna hazırlık; not verildikten sonra repoyu public yapmak (isteğe bağlı).

---

## Yönerge kontrol listesi (teslim öncesi)

- [ ] Rapor şablondaki başlık sırasına uygun ve 8–15 sayfa
- [ ] Girişte ≥3 bilimsel kaynak, IEEE stili
- [ ] Yöntem: matematiksel ifadeler, akış diyagramı/algoritma, karmaşıklık analizi
- [ ] Notebook Restart & Run All ile hatasız; sunumda demo gösterilebiliyor
- [ ] Eğitim/doğrulama/test kesin ayrık; veri sızıntısı yok (aynı sahne farklı kümelerde değil)
- [ ] Seed sabit ve raporda belirtildi; sonuçlar ≥3 koşunun ortalama ± std'si
- [ ] Baseline, ablasyon ve başarısızlık analizi var
- [ ] Tüm tablo ve şekiller numaralı ve metinde yorumlandı
- [ ] Sunum ≤10 slayt, 15 dakikaya sığıyor, görev dağılımını içeriyor
- [ ] Üç dosya 13 Aralık 22.00'den önce Classroom'a yüklendi

---

## Riskler ve yedek planlar

| Risk | Yedek plan |
|---|---|
| Hugging Face erişimi gecikirse | timm'deki DINOv3 kopyaları; o da yoksa erişim gelene kadar ResNet ve CLIP ile ilerlemek |
| Coğrafi bölme teknik olarak takılırsa | Rastgele bölmeyle devam, sızıntı riskini sınırlılıklarda açıkça yazmak |
| Kaggle GPU kuyruğu/kotası | Colab Pro |
| Zaman yetmezse (kesme sırası) | Önce 128 çözünürlük, sonra ResNet few-shot çıkarılır; ana deney ve few-shot ablasyonu kesinlikle kalır |
