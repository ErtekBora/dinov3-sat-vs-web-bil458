# Uydu Görüntülerinde Alana Özgü Ön Eğitimin Etkisi: Uydu ve Web Verisiyle Ön Eğitimli DINOv3 Modellerinin EuroSAT Üzerinde Karşılaştırılması

- **Ders:** BİL458 Bilgisayarlı Görme — Doç. Dr. Murat GEZER
- **Ekip:** Furkan Başarır, Bora Ertek, Furkan Topçu
- **Tek Doğruluk Kaynağı:** [`PROTOCOL.md`](PROTOCOL.md) (`v1.8`)
- **Teslim Defteri:** [`notebooks/BIL458_Proje.ipynb`](notebooks/BIL458_Proje.ipynb) (Jupytext kaynağı: [`notebooks/BIL458_Proje.py`](notebooks/BIL458_Proje.py))

---

## 1. Araştırma Sorusu ve Hipotezler

**Araştırma Sorusu:** Mimari (`ViT-L/16`), parametre sayısı (`303.129.600`), sınıflandırıcı, veri bölmesi, ön işleme adımları ve kayan nokta hassasiyeti (`fp32`) birebir sabit tutulduğunda, uydu görüntüleriyle ön eğitilmiş **DINOv3-SAT** (`SAT-493M`, `0,6 m/piksel`), web görüntüleriyle ön eğitilmiş ikizi **DINOv3-Web** (`LVD-1689M`) karşısında **EuroSAT** (`Sentinel-2`, `10 m/piksel`, 10 sınıf, 27.000 RGB görüntü) arazi örtüsü sınıflandırmasında ne ölçüde fark yaratır? Bu fark etiket miktarına, giriş çözünürlüğüne ve veri bölme stratejisine göre nasıl değişir?

| Kod | Hipotez | Test Koşulu (Birincil) |
|---|---|---|
| **H₁** | Tam veride DINOv3-SAT, DINOv3-Web'den daha yüksek test doğruluğu verir: `Acc(SAT) − Acc(Web) > 0` | **E1:** Rastgele bölme, `224×224`, tüm eğitim verisi (`18.900`), Linear Probe |
| **H₂** | SAT'ın avantajı etiket sayısı azaldıkça büyür: `[Acc(SAT) − Acc(Web)]_{K=1} − [Acc(SAT) − Acc(Web)]_{all} > 0` | **E2:** Rastgele bölme, `224×224`, Linear Probe |
| **H₃** | Coğrafi blok bölmesinde her modelin test doğruluğu rastgele bölmedekinden düşüktür: `Acc(random) − Acc(geo) > 0` | **E4:** `224×224`, tüm eğitim verisi, Linear Probe (`SAT`, `Web`, `CLIP`) |
| **Keşifsel** | Giriş çözünürlüğü (`64 / 128 / 224 px`) `SAT − Web` farkını nasıl etkiler? (`0,6 m` vs. `10 m` ölçek uyuşmazlığı) | **E3:** Rastgele bölme, `K ∈ {10, all}`, LP ve kNN |

---

## 2. Yöntem ve Deney Matrisi (`E1–E4`, Toplam 605 Koşu)

- **Modeller (`fp32`):**
  1. **DINOv3-SAT** (`facebook/dinov3-vitl16-pretrain-sat493m`): Dondurulmuş öznitelik, register token'ları (`R = 4`) hariç `concat(CLS, patch_mean)` → **2048 boyut**.
  2. **DINOv3-Web** (`facebook/dinov3-vitl16-pretrain-lvd1689m`): Dondurulmuş öznitelik, birebir aynı `concat(CLS, patch_mean)` → **2048 boyut**.
  3. **CLIP ViT-L/14** (`openai/clip-vit-large-patch14`): Metin-denetimli dondurulmuş referans kodlayıcı, `pooler_output` → **1024 boyut** (`224×224`).
  4. **ResNet-18** (`IMAGENET1K_V1`): Uçtan uca tam ince ayarlı temel çizgi (`Adam`, `lr = 1e-4`, `weight_decay = 1e-4`, uydu simetri veri artırması, 5 tohum `0..4`).
- **Sınıflandırıcılar (Dondurulmuş Öznitelikler, 10 Tohum `0..9`):**
  - **Linear Probe (LP):** Yalnızca eğitim kümesinden standartlaştırma (`ddof = 0`), tam-batch `L-BFGS` (`strong_wolfe`), `λ ∈ {10⁻⁶, …, 1}` doğrulama kümesinde seçilir (eşitlikte büyük `λ`).
  - **kNN:** L2-normalize öznitelikler üzerinde kosinüs benzerliği, `k ∈ {1, 3, 5, 10, 20, 50}` (`k ≤ K` kısıtıyla; eşit oyda en yakın komşu benzerliği, eşit doğrulukta küçük `k`).
- **İstatistik:** Hem tohum hem sonlu test kümesi belirsizliğini birleştiren `B = 10.000` tekrarlı (`seed = 12345`) **iki düzeyli eşleştirilmiş bootstrap** (%95 yüzdelik güven aralığı).

---

## 3. Ana Sonuçlar

> Aşağıdaki bütün tablolar [`results/`](results/) altındaki CSV çıktılarından üretilmiştir ve `python scripts/check_readme.py .` komutuyla otomatik doğrulanır.

### 3.1 Birincil Hipotez Karar Tablosu (`B = 10.000` Eşleştirilmiş Bootstrap)

<!-- TABLE:HYPOTHESIS_DECISIONS -->
| Hipotez | Koşul (`LP`, Test Doğruluğu) | Gözlenen Fark (yp) | %95 GA Alt (yp) | %95 GA Üst (yp) | Pozitif Tohum | Karar |
|---|---|---:|---:|---:|---:|---|
| `H1` | E1 (`random, 224, all`): `SAT − Web` | `-0.020` | `-0.459` | `+0.427` | `5/10` | `desteklenmiyor` |
| `H2` | E2 (`random, 224`): `Δ(K=1) − Δ(all)` | `-11.553` | `-16.146` | `-7.175` | `0/10` | `ters yönde anlamlı` |
| `H3-SAT` | E4 (`224, all, DINOv3-SAT`): `random − geo` | `+1.228` | `+0.399` | `+2.123` | `10/10` | `destekleniyor` |
| `H3-Web` | E4 (`224, all, DINOv3-Web`): `random − geo` | `+0.942` | `+0.183` | `+1.745` | `10/10` | `destekleniyor` |
| `H3-CLIP` | E4 (`224, all, CLIP ViT-L/14`): `random − geo` | `+1.739` | `+0.890` | `+2.636` | `10/10` | `destekleniyor` |
<!-- /TABLE:HYPOTHESIS_DECISIONS -->

### 3.2 E1 Ana Deney Özeti (`random`, `224×224`, Tüm Eğitim Verisi)

<!-- TABLE:E1_MAIN -->
| Model | Sınıflandırıcı | Koşu (`n`) | Test Doğruluğu (%) | Test Macro-F1 (%) |
|---|---|---:|---:|---:|
| `dinov3_sat` | `lp` | `10` | `97.89 ± 0.08` | `97.77 ± 0.09` |
| `dinov3_sat` | `knn` | `10` | `93.67 ± 0.17` | `93.15 ± 0.19` |
| `dinov3_web` | `lp` | `10` | `97.91 ± 0.13` | `97.81 ± 0.14` |
| `dinov3_web` | `knn` | `10` | `96.64 ± 0.18` | `96.48 ± 0.19` |
| `clip` | `lp` | `10` | `97.54 ± 0.13` | `97.45 ± 0.14` |
| `clip` | `knn` | `10` | `95.79 ± 0.16` | `95.64 ± 0.17` |
| `resnet18` | `finetune` | `5` | `98.32 ± 0.18` | `98.26 ± 0.19` |
<!-- /TABLE:E1_MAIN -->

### 3.3 E2 Etiket Verimliliği (Few-Shot, `random`, `224×224`, Test Doğruluğu %)

<!-- TABLE:E2_FEWSHOT_LP -->
| Etiket (`K`) | DINOv3-SAT (`lp`) | DINOv3-Web (`lp`) | CLIP ViT-L/14 (`lp`) | ResNet-18 (`finetune`) |
|---|---:|---:|---:|---:|
| `1` | `56.54 ± 4.32` | `68.12 ± 6.60` | `63.81 ± 7.39` | `57.10 ± 3.05` |
| `5` | `81.02 ± 1.65` | `89.37 ± 1.94` | `85.43 ± 2.40` | `80.83 ± 1.69` |
| `10` | `86.24 ± 1.27` | `92.31 ± 0.95` | `89.69 ± 1.03` | `87.61 ± 0.84` |
| `100` | `94.72 ± 0.35` | `96.28 ± 0.21` | `95.18 ± 0.35` | `96.28 ± 0.37` |
| `all` | `97.89 ± 0.08` | `97.91 ± 0.13` | `97.54 ± 0.13` | `98.32 ± 0.18` |
<!-- /TABLE:E2_FEWSHOT_LP -->

### 3.4 E3 Çözünürlük ve E4 Coğrafi Bölme Ablasyonları (Linear Probe, Test Doğruluğu %)

<!-- TABLE:E3_E4_ABLATION -->
| Bölme | Çözünürlük | Etiket (`K`) | DINOv3-SAT (`lp`) | DINOv3-Web (`lp`) | CLIP ViT-L/14 (`lp`) |
|---|---:|---|---:|---:|---:|
| `random` | `64` | `10` | `82.99 ± 1.07` | `83.32 ± 1.09` | `-` |
| `random` | `128` | `10` | `86.14 ± 1.28` | `91.62 ± 1.43` | `-` |
| `random` | `224` | `10` | `86.24 ± 1.27` | `92.31 ± 0.95` | `89.69 ± 1.03` |
| `random` | `64` | `all` | `96.53 ± 0.12` | `95.47 ± 0.17` | `-` |
| `random` | `128` | `all` | `97.68 ± 0.08` | `97.82 ± 0.10` | `-` |
| `random` | `224` | `all` | `97.89 ± 0.08` | `97.91 ± 0.13` | `97.54 ± 0.13` |
| `geo` | `224` | `10` | `85.77 ± 2.36` | `90.50 ± 1.43` | `85.90 ± 1.97` |
| `geo` | `224` | `all` | `96.66 ± 1.01` | `96.96 ± 0.74` | `95.80 ± 0.81` |
<!-- /TABLE:E3_E4_ABLATION -->

### 3.5 Betimsel Mekânsal Yakınlık Analizi (`seed 0`, Test → Eğitim+Doğrulama En Yakın Haversine Mesafesi)

<!-- TABLE:SPATIAL_PROXIMITY -->
| Bölme | Test Görüntüsü (`n`) | %25 Çeyreklik (km) | Medyan (km) | %75 Çeyreklik (km) | `< 1 km` Sayı | `< 1 km` Oran (%) |
|---|---:|---:|---:|---:|---:|---:|
| `random` | `4050` | `0.65` | `0.92` | `1.98` | `2216` | `54.72` |
| `geo` | `4061` | `6.20` | `11.86` | `17.57` | `58` | `1.43` |
<!-- /TABLE:SPATIAL_PROXIMITY -->

### 3.6 Model Karmaşıklığı ve T4 GPU Hız Ölçümleri

<!-- TABLE:COMPLEXITY -->
| Model | Çözünürlük | Toplam Parametre | Eğitilebilir Parametre | GFLOP / Görüntü | T4 Hızı (görüntü/sn) | 27k Çıkarım Süresi (sn) |
|---|---:|---:|---:|---:|---:|---:|
| `dinov3_sat` | `64` | `303129600` | `0` | `12.75` | `243.089` | `127.242` |
| `dinov3_sat` | `128` | `303129600` | `0` | `42.24` | `75.211` | `371.061` |
| `dinov3_sat` | `224` | `303129600` | `0` | `125.68` | `22.651` | `1247.042` |
| `dinov3_web` | `64` | `303129600` | `0` | `12.75` | `207.704` | `130.565` |
| `dinov3_web` | `128` | `303129600` | `0` | `42.24` | `75.381` | `365.121` |
| `dinov3_web` | `224` | `303129600` | `0` | `125.68` | `22.584` | `1238.437` |
| `clip` | `224` | `303179776` | `0` | `162.02` | `20.910` | `1345.349` |
| `resnet18` | `224` | `11181642` | `11181642` | `3.63` | `598.591` | `-` |
<!-- /TABLE:COMPLEXITY -->

---

## 4. Depo Yapısı

```text
dinov3-sat-vs-web-bil458/
├── PROTOCOL.md                     # Sabitlenmiş deney protokolü ve değişiklik günlüğü (v1.8)
├── ROADMAP.md                      # Dönem projesi faz yol haritası
├── README.md                       # Proje özeti, sonuçlar ve çalıştırma kılavuzu
├── requirements.txt                # Python bağımlılık alt sınırları
├── notebooks/
│   ├── BIL458_Proje.py             # Jupytext percent biçimli kaynak kod
│   └── BIL458_Proje.ipynb          # Teslim edilen tekil, kendi kendine yeten Jupyter Notebook
├── splits/                         # Kanonik indeks, WGS84 koordinatlar, rastgele/coğrafi/few-shot bölmeler
├── results/                        # 605 koşu metrikleri, bootstrap, hipotez kararları, demo LP ağırlıkları
├── figures/                        # Protokolde tanımlı tüm PNG değerlendirme, ablasyon ve hata görselleri
└── scripts/
    ├── compare_runs.py             # Temiz çalıştırma çıktıları ile mevcut çıktıları karşılaştırma aracı
    └── check_readme.py             # README.md tablolarını results/*.csv dosyalarına karşı doğrulama aracı
```

*Not:* Büyük ham arşivler (`data/`), piksel önbelleği (`cache/`) ve öznitelik matrisleri (`features/`) Git deposu dışında tutulur (`.gitignore`).

---

## 5. Nasıl Çalıştırılır?

### A) Kaggle Üzerinde Sıfırdan Temiz Çalıştırma (Teslim Koşusu)
1. Hugging Face hesabınızla `facebook/dinov3-vitl16-pretrain-sat493m` ve `facebook/dinov3-vitl16-pretrain-lvd1689m` model sayfalarındaki lisans koşullarını onaylayın ve okuma yetkili bir erişim anahtarı oluşturun.
2. [`notebooks/BIL458_Proje.ipynb`](notebooks/BIL458_Proje.ipynb) dosyasını Kaggle'a yükleyin; **Add-ons → Secrets** altına `HF_TOKEN` adıyla anahtarınızı ekleyin (anahtar koda kesinlikle yazılmaz).
3. Sağ panelden **`Accelerator = GPU T4`** ve **`Internet = On`** ayarlarını açın; hiçbir *Input* bağlamadan **`Save Version → Save & Run All`** başlatın (ölçülen süre: 4 sa 41 dk).
4. **Tekrar üretilebilirlik:** Bağımsız bir hesapta yapılan ikinci temiz çalıştırmada 605 koşunun test doğrulukları, bootstrap güven aralıkları ve 5/5 hipotez kararı önceki çıktılarla birebir aynı çıkmıştır (`python scripts/compare_runs.py <eski> <yeni>`; yalnızca süre ölçümleri farklıdır).

### B) Sunum Günü Canlı Demo Modu
1. Kaggle'da final sürümün çıktısını (ve öznitelik/önbellek girdisini) **Add Input** ile bağlayıp bir kez **`Run All`** çalıştırın (~1,5–2,7 dakikada tamamlanmış fazlar atlanır ve modeller demo önbelleğine yüklenir).
2. Yalnızca **Bölüm 10 (`10.2`)** hücresinde `run_demo(index=11229)` (uzlaşı), `run_demo(index=15583)` (`SAT` doğru / `Web` yanlış), `run_demo(index=22462)` (`Web` doğru / `SAT` yanlış) veya `run_demo(image_path="goruntu.png")` çağrılarını çalıştırın (`< 0,5 sn`).

### C) Yerel Ortam ve Doğrulama Araçları
```bash
pip install -r requirements.txt
jupytext --to ipynb notebooks/BIL458_Proje.py
python notebooks/BIL458_Proje.py
python scripts/check_readme.py .
python scripts/compare_runs.py . /yol/temiz_ciktilar
```

---

## 6. Lisanslar, Etik ve Protokol Referansı

- **EuroSAT Veri Kümesi:** Zenodo kaydı (`DOI: 10.5281/zenodo.7711810`) **MIT Lisansı** altında yayımlanmıştır; uydu görüntüleri **Copernicus Sentinel-2** verilerine dayandığından Avrupa Uzay Ajansı (ESA) / Copernicus açık veri kullanım koşulları geçerlidir. Veri kümesi yalnızca Avrupa coğrafyasını kapsadığından sonuçların farklı kıtalara doğrudan genellenmesi sınırlıdır ([`PROTOCOL.md` §13](PROTOCOL.md)).
- **DINOv3 Modelleri:** Meta tarafından **DINOv3 Lisansı** kapsamında erişim onayıyla sunulmaktadır; model ağırlıkları bu depoda paylaşılmaz.
- **CLIP ViT-L/14 ve ResNet-18:** OpenAI CLIP (**MIT Lisansı**) ve `torchvision` ImageNet-1K (**BSD-3-Clause**) açık ağırlıkları kullanılmıştır.
- Bütün metodolojik kararlar ve sürüm geçmişi (`v1.0` → `v1.8`) [`PROTOCOL.md`](PROTOCOL.md) belgesinin **Değişiklik Günlüğü** bölümünde kayıt altındadır.
