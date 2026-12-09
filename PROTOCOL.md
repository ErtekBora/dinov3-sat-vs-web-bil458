# Deney Protokolü

**Proje:** Uydu Görüntülerinde Alana Özgü Ön Eğitimin Etkisi: Uydu ve Web Verisiyle Ön Eğitimli DINOv3 Modellerinin EuroSAT Üzerinde Karşılaştırılması
**Ders:** BİL458 Bilgisayarlı Görme — Doç. Dr. Murat GEZER
**Ekip:** Furkan Başarır, Bora Ertek, Furkan Topçu
**Sürüm:** v1.8 (8 Aralık 2026)

> Bu belge, kod yazılmadan önce sabitlenen bütün deney kararlarını içerir ve kodun tek doğruluk kaynağıdır. Deneyler başladıktan sonra bir karar değişirse, değişiklik en alttaki **Değişiklik Günlüğü**ne tarihiyle ve gerekçesiyle yazılır. **Test sonuçlarına bakarak karar değiştirmek yasaktır.**

---

## 0. Kodlama kuralları (bu belgeyi uygulayan herkes ve kodlama ajanı için)

1. Bu belgedeki her sayı, aralık, sıra ve kural **birebir** uygulanır. Belgede tanımlı olmayan bir karar gerekirse kod yazılmaz; karar sorulur.
2. Bir adım yapılamıyorsa (dosya yok, erişim yok, sayı tutmuyor) **sessizce geçici çözüm üretilmez**: çalışma durur, sorun raporlanır.
3. Test seti yalnızca, hiperparametreler doğrulama setinde seçildikten sonra, **koşu başına tek bir kez** kullanılır.
4. Token, şifre ya da kişisel yol koda yazılmaz. Hugging Face token'ı Kaggle'da `UserSecretsClient().get_secret("HF_TOKEN")`, diğer ortamlarda `HF_TOKEN` ortam değişkeninden okunur.
5. Bütün yollar notebook'un başındaki tek bir yapılandırma hücresinde tanımlanır. Çalışma kökü: Kaggle algılanırsa `/kaggle/working`; değilse mevcut dizinden yukarı doğru `PROTOCOL.md` aranır, bulunursa onun klasörü (repo kökü), bulunamazsa mevcut çalışma dizini. Veri indirme `ALLOW_DOWNLOAD` bayrağıyla yönetilir: varsayılanı Kaggle'da `True`, diğer ortamlarda `False`; elle `True` yapılabilir. İndirme kapalıysa ve gerekli dosyalar yoksa, ilgili bölümler açık bir mesajla atlanır ve sentetik birim testleri yine çalışır.
6. Hesaplanmış her ara ürün (bölmeler, öznitelikler, tahminler) diske kaydedilir. Notebook, kayıtlı dosya varsa onu yükler, yoksa hesaplar.
7. Her sonuç satırı, onu üreten koşulu (model, çözünürlük, bölme, etiket düzeyi, sınıflandırıcı, seed, seçilen hiperparametre) eksiksiz taşır.

---

## 1. Araştırma sorusu

Mimari ve parametre sayısı birebir aynı tutulduğunda, uydu görüntüleriyle ön eğitilmiş DINOv3 (SAT-493M), web görüntüleriyle ön eğitilmiş ikizine (LVD-1689M) kıyasla EuroSAT arazi örtüsü sınıflandırmasında ne kadar üstünlük sağlar? Bu üstünlük etiket sayısına, giriş çözünürlüğüne ve veri bölme yöntemine göre nasıl değişir?

**Kontrollü değişken:** Yalnızca ön eğitim verisi. Mimari (ViT-L/16), parametre sayısı (~300M), sınıflandırıcı, veri bölmesi, ön işleme adımları ve hassasiyet (fp32) iki modelde aynıdır. Normalizasyon değerleri, her modelin kendi ön eğitim verisine ait olduğu için farklıdır (bkz. 4.2).

---

## 2. Hipotezler

| Kod | Hipotez | Test edildiği koşul |
|---|---|---|
| **H₁** | Tam veride DINOv3-SAT, DINOv3-Web'den daha yüksek test doğruluğu verir: Δ = Acc(SAT) − Acc(Web) > 0 | E1: rastgele bölme, 224 px, tüm eğitim verisi, **linear probe** (kNN ikincil olarak raporlanır) |
| **H₂** | SAT'ın avantajı etiket sayısı azaldıkça büyür: Δ(K=1) − Δ(tümü) > 0 | E2: rastgele bölme, 224 px, **linear probe** |
| **H₃** | Coğrafi bölmede her modelin test doğruluğu rastgele bölmedekinden düşüktür | E4: 224 px, tam veri, linear probe |

**Keşifsel soru (yönlü hipotez yok):** SAT'ın avantajı giriş çözünürlüğüne (64 / 128 / 224 px) göre nasıl değişir? Gerekçe: SAT-493M 0,6 m/piksel, EuroSAT 10 m/piksel çözünürlüktedir; bu ölçek farkının etkisinin yönü önceden bilinmiyor.

Hipotezlerin desteklenmemesi de geçerli bir sonuçtur ve raporda aynı ciddiyetle tartışılır. Birden fazla karşılaştırma yapıldığı için hipotez dışındaki bütün karşılaştırmalar **keşifsel** olarak etiketlenir.

---

## 3. Veri

### 3.1 Veri seti ve kaynak
- **Kaynak:** Zenodo, DOI 10.5281/zenodo.7711810 (sürüm v2).
  - `EuroSAT_RGB.zip` (~95 MB): 27.000 JPEG, 64×64, 3 kanal. **Bütün deneylerde kullanılan görüntüler.**
  - `EuroSAT_MS.zip` (~2,1 GB): 13 bantlı GeoTIFF'ler. **Yalnızca coğrafi koordinat okumak için kullanılır**, piksel içeriği kullanılmaz.
- **Uydu ve çözünürlük:** Sentinel-2, 10 m/piksel.
- **Lisans:** Zenodo kaydı MIT olarak listelenir; Copernicus Sentinel veri koşulları da geçerlidir. Notebook indirdiği kaydın lisans bilgisini raporlar.
- **Sınıflar ve etiketler (alfabetik, sabit):**

| Etiket | Sınıf | Beklenen görüntü sayısı |
|---|---|---|
| 0 | AnnualCrop | 3000 |
| 1 | Forest | 3000 |
| 2 | HerbaceousVegetation | 3000 |
| 3 | Highway | 2500 |
| 4 | Industrial | 2500 |
| 5 | Pasture | 2000 |
| 6 | PermanentCrop | 2500 |
| 7 | Residential | 3000 |
| 8 | River | 2500 |
| 9 | SeaLake | 3000 |
| | **Toplam** | **27000** |

Sayılar yüklemeden sonra doğrulanır; tutmazsa çalışma durur.

### 3.2 Kanonik sıra
Her görüntüye 0–26999 arası **genel bir indeks** verilir. Sıra: önce etiket (0→9), sonra dosya adındaki sayı (ör. `AnnualCrop_1.jpg`, `AnnualCrop_2.jpg`, …) **sayısal olarak** artan. Bütün bölmeler, öznitelik matrisleri ve tahminler bu indeksle saklanır. Dosya adı ↔ indeks tablosu `splits/index.csv` olarak kaydedilir. `train_test_split`'e indeksler bu kanonik sırada (0, 1, …, 26999) verilir. Bütün JSON dosyalarına yazılan indeks listeleri **artan sırada** (`np.sort`) saklanır.

**Görüntü önbelleği (uygulama ayrıntısı):** RGB görüntüleri zip açılmadan okunur ve kanonik sırayla tek bir uint8 dizi olarak `cache/eurosat_rgb_uint8.npy` (27000 × 64 × 64 × 3) dosyasına kaydedilir. Sonraki fazlar görüntüleri buradan okur. `cache/` git dışıdır.

### 3.3 Rastgele bölme (ana bölme)
1. **Test seti (sabit):**
   `train_test_split(all_idx, test_size=4050, stratify=y, random_state=42)` → 4.050 görüntü. **Bütün seed'lerde ve bütün deneylerde aynıdır.**
2. **Eğitim/doğrulama (seed başına):** Kalan 22.950 görüntüden
   `train_test_split(rest_idx, test_size=4050, stratify=y_rest, random_state=seed)` → 18.900 eğitim / 4.050 doğrulama.
3. Beklenen sınıf başına sayılar: test ve doğrulamada 3000'lik sınıflar için 450, 2500'lük sınıflar için 375, 2000'lik sınıf için 300. Bu sayılar testle doğrulanır.

### 3.4 Coğrafi bölme (yalnızca E4)
1. **Koordinatlar:** Her MS GeoTIFF'in **görüntü merkezi** `src.transform * (src.width / 2, src.height / 2)` ile (64×64 için piksel köşesi (32, 32), yani yamanın tam geometrik merkezi) dosyanın kendi koordinat sisteminde hesaplanır ve `pyproj.Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)` ile WGS84 boylam/enleme dönüştürülür. MS zip'i diske açılmaz; dosyalar `rasterio` `zip://` yoluyla, zip içi gerçek yollarla açılır.
2. **Eşleştirme:** RGB ve MS dosyaları **dosya adının uzantısız kısmıyla** eşleştirilir (`AnnualCrop_1.jpg` ↔ `AnnualCrop_1.tif`).
   - Eşleşen sayı raporlanır.
   - **Eşleşmeyen ya da koordinatı okunamayan görüntüler E4'ten çıkarılır** (diğer deneyler etkilenmez); sayıları raporlanır.
   - Eşleşmeyen oranı %1'i aşarsa çalışma durur ve karar sorulur.
3. **Bloklar:** Enlem ve boylam 0,5°'lik ızgaraya bölünür; blok kimliği `(floor(lat/0.5), floor(lon/0.5))`. Blok sayısı ve blok başına görüntü dağılımı raporlanır.
4. **Test seti (sabit):** Blok kimlikleri artan sırada (önce enlem, sonra boylam bloğu) sıralanır, `np.random.default_rng(42).permutation` ile karıştırılır. Bloklar bu sırayla test setine eklenir; toplam test görüntüsü **ilk kez E4 verisinin %15'ine ulaştığında veya geçtiğinde** durulur.
5. **Eğitim/doğrulama (seed başına):** Kalan blok kimlikleri yine artan sırada sıralanıp `np.random.default_rng(seed)` ile karıştırılır; aynı kuralla ~%15'lik (E4 verisine göre) doğrulama seti ayrılır, gerisi eğitimdir.
6. **Sınıf kapsama kuralı:**
   - Test setinde her sınıftan **≥ 50** görüntü ve test dışında kalan kısımda her sınıftan **≥ 150** görüntü (ileride ≥ 50 doğrulama + ≥ 100 eğitim için) bulunmalıdır.
   - Doğrulama setinde her sınıftan **≥ 50**, eğitim setinde her sınıftan **≥ 100** görüntü bulunmalıdır (K = 100 few-shot seçimi için).
   - Sağlanmazsa test için seed sırasıyla `42, 43, 44, …`; doğrulama için `seed, seed + 100, seed + 200, …` denenir (en fazla 50 deneme; sonra çalışma durur). Kullanılan nihai seed JSON'a `used_seed` olarak yazılır.
7. **Kural:** Bir blok yalnızca tek bir kümede bulunabilir (testle doğrulanır).
8. Her kümenin sınıf dağılımı tabloyla raporlanır.

> Rastgele ve coğrafi bölmenin test setleri farklı görüntülerden oluşur. H₃ karşılaştırması iki bölmenin kendi test setleri üzerinden yapılır; bu fark raporda açıkça belirtilir.

### 3.5 Few-shot örnek seçimi
- **Etiket düzeyleri:** sınıf başına K ∈ {1, 5, 10, 100} ve "tümü" (bütün eğitim seti).
- **İç içe seçim:** Her seed ve her sınıf için, o seed'in eğitim setindeki sınıf indeksleri **artan sıraya dizildikten sonra** `np.random.default_rng(seed)` ile **bir kez** karıştırılır (sınıflar 0→9 sırasıyla işlenir); K-shot seti her sınıfın **ilk K** elemanıdır. Böylece 1 ⊂ 5 ⊂ 10 ⊂ 100 olur ve düzeyler arası karşılaştırma örnek şansından daha az etkilenir.
- Doğrulama ve test setleri etiket düzeyinden bağımsızdır, değişmez.
- Seçilen indeksler `splits/` altına kaydedilir; bütün modeller **aynı** örneklerle değerlendirilir.

### 3.6 Seed'ler
| Kullanım | Seed'ler |
|---|---|
| Dondurulmuş öznitelik deneyleri (E1–E4: SAT, Web, CLIP) | `0, 1, 2, 3, 4, 5, 6, 7, 8, 9` (10 seed) |
| ResNet-18 baseline | `0, 1, 2, 3, 4` (5 seed) |
| Sabit test seti | `42` |
| Bootstrap | `12345` |
| t-SNE | `0` |

**Gerekçe:** Dondurulmuş özniteliklerle her koşu saniyeler sürer; 1-shot sonuçları örnek seçimine çok duyarlı olduğu için 10 seed kullanılır. ResNet-18 ince ayarı daha pahalı olduğu için 5 seed kullanılır. Her iki sayı da yönergedeki "≥ 3 tohum" şartını karşılar.

---

## 4. Modeller

| Model | Kimlik | Ön eğitim verisi | Kullanım |
|---|---|---|---|
| **DINOv3-SAT** | `facebook/dinov3-vitl16-pretrain-sat493m` | SAT-493M: 493M Maxar RGB görüntüsü, 0,6 m | Dondurulmuş öznitelik |
| **DINOv3-Web** | `facebook/dinov3-vitl16-pretrain-lvd1689m` | LVD-1689M: 1,69 milyar web görüntüsü | Dondurulmuş öznitelik |
| **CLIP ViT-L/14** | `openai/clip-vit-large-patch14` | İnternet görüntü–metin çiftleri | Dondurulmuş öznitelik (referans) |
| **ResNet-18** | `torchvision.models.resnet18(weights="IMAGENET1K_V1")` | ImageNet-1K | Tam ince ayar (baseline) |

- DINOv3 modelleri `transformers` (≥ 4.56; test edilen sürüm 5.26.0) ile `AutoModel.from_pretrained(..., dtype=torch.float32)` kullanılarak yüklenir (`torch_dtype` parametresi kullanımdan kalkmıştır).
- CLIP, `CLIPVisionModel.from_pretrained` ile yüklenir. Yükleme sırasında metin kodlayıcısına ait ağırlıkların "UNEXPECTED" olarak listelenmesi beklenen bir durumdur (yalnızca görüntü kodlayıcısı kullanılır).
- İki DINOv3 modelinin parametre sayısı çalışma zamanında yazdırılır ve **eşit olduğu assert ile doğrulanır**.
- **CLIP ViT-L/14 seçim gerekçesi:** DINOv3 ViT-L ile aynı boyut sınıfında (1024 boyutlu gizli katman), ama farklı bir ön eğitim yöntemi (metin denetimli) kullanıyor.

### 4.1 Öznitelik tanımı
- **DINOv3 (SAT ve Web):** `last_hidden_state` (son katman normalizasyonundan sonraki çıktı) kullanılır. Token sırası `[CLS, R adet register, patch'ler]`'dır; R = `model.config.num_register_tokens` (beklenen 4, çalışma zamanında okunur).
  - `cls = h[:, 0]`
  - `patch_mean = h[:, 1 + R:].mean(dim=1)`
  - **Öznitelik = concat(cls, patch_mean) → 2048 boyut.** Register token'ları kullanılmaz.
  - Patch sayısı (R×R çözünürlükte (R/16)²: 16, 64, 196) assert ile doğrulanır.
- **CLIP:** `CLIPVisionModel` çıktısındaki `pooler_output` (son katman normalizasyonundan sonraki CLS) → **1024 boyut**.
- **ResNet-18:** Öznitelik çıkarılmaz; uçtan uca ince ayar yapılır.
- Boyut farkı (2048 ve 1024) raporda belirtilir. Ana kıyas SAT ile Web arasındadır ve ikisi de aynı tanımı kullanır.

### 4.2 Ön işleme
1. 64×64 RGB görüntü, hedef çözünürlüğe R × R **PIL `Image.resize(..., Image.BICUBIC)`** ile büyütülür (uint8 üzerinde; sonuç otomatik olarak [0, 255] içinde kalır). R = 64 için yeniden boyutlandırma yapılmaz. PIL görüntüsü tensöre `np.array(img)` (kopya) ile çevrilir; `np.asarray` salt okunur dizi uyarısı verir.
2. Piksel değerleri 255'e bölünerek [0, 1] aralığına getirilir.
3. Model'e özgü normalizasyon uygulanır:

| Model | mean | std | Kaynak |
|---|---|---|---|
| DINOv3-SAT | (0.430, 0.411, 0.296) | (0.213, 0.156, 0.143) | Meta DINOv3 resmî deposu: SAT-493M modelleri için önerilen dönüşüm |
| DINOv3-Web | (0.485, 0.456, 0.406) | (0.229, 0.224, 0.225) | ImageNet değerleri (Meta DINOv3, web modelleri) |
| CLIP | (0.48145466, 0.4578275, 0.40821073) | (0.26862954, 0.26130258, 0.27577711) | OpenAI CLIP (processor değerleri, tam hassasiyet) |
| ResNet-18 | (0.485, 0.456, 0.406) | (0.229, 0.224, 0.225) | torchvision ImageNet |

   - Her modelin `AutoImageProcessor`'ındaki değerler de yazdırılır. **Web ve CLIP için tablodaki değerlerle eşleşmeleri assert edilir.** SAT için processor farklı bir değer veriyorsa tablodaki Meta değeri kullanılır ve fark kayda geçer.
4. Processor'ların yeniden boyutlandırma ve kırpma adımları **kullanılmaz**; ön işleme bu bölümdeki adımlarla elle yapılır.
5. Dondurulmuş öznitelik çıkarımında veri artırma yoktur.

### 4.3 Hassasiyet, determinizm ve sayısal kontrol
- Bütün modeller **fp32** ile, `model.eval()` ve `torch.inference_mode()` altında çalıştırılır.
- Öznitelik çıkarımında batch boyutu **64**, görüntü sırası kanonik indeks sırasıdır.
- Her öznitelik matrisi kaydedilmeden önce `torch.isfinite(features).all()` kontrolünden geçer; başarısızsa çalışma durur.
- Öznitelikler `features/{model}_{R}.npy` (float32, şekil 27000 × d) olarak kaydedilir.

---

## 5. Sınıflandırıcılar

### 5.1 Linear probe (çok sınıflı lojistik regresyon)
- **Standartlaştırma:** Her koşuda öznitelikler, **yalnızca o koşunun eğitim örneklerinden** hesaplanan ortalama ve standart sapmayla (`ddof = 0`, `StandardScaler` ile uyumlu) standartlaştırılır (`std = 0` olan boyutlarda `std = 1` alınır).
- **Amaç fonksiyonu:**
  L(W, b) = (1/n) Σᵢ CE(softmax(W·xᵢ + b), yᵢ) + (λ/2)·‖W‖²_F
  (bias düzenlileştirilmez.)
- **λ arama aralığı:** {10⁻⁶, 10⁻⁵, 10⁻⁴, 10⁻³, 10⁻², 10⁻¹, 1}.
- **Optimizasyon:** PyTorch, GPU, tam-batch `torch.optim.LBFGS` (`line_search_fn="strong_wolfe"`, `max_iter=1000`, `max_eval` belirtilmez — PyTorch varsayılanı `1250`, `tolerance_grad=1e-6`, `tolerance_change=1e-9`). **Her λ adayı için W ve b bağımsız olarak sıfırdan başlatılır** (önceki λ çözümünden devam / warm-start yapılmaz, deterministik).
- **Seçim:** Doğrulama doğruluğu en yüksek λ. Eşitlikte **büyük λ** (daha güçlü düzenlileştirme) seçilir.
- Seçilen λ ile model aynı eğitim setinde (zaten eğitilmiş olan) kullanılır ve test setinde **bir kez** ölçülür.
- **Yakınsama ve sayısal kontrol:** Kayıp, ağırlık ya da olasılıklarda `NaN/Inf` oluşursa çalışma derhal durur (§0 kural 2). Optimizer `tolerance_grad` veya `tolerance_change` kriteriyle durduysa (`n_iter < max_iter` ve `func_evals < max_eval`, `optimizer.state` üzerinden okunur) `converged = True`, aksi halde `converged = False` (uyarı basılır, çalışma devam eder; sonda yakınsamayan `(koşu, λ)` sayısı özetlenir). Her koşudaki 7 λ adayının tamamı için `results/lp_convergence.csv` (`run_id, lambda, val_acc, n_iter, func_evals, final_loss, converged, selected`) kaydedilir; `runs.csv` içindeki `converged` sütunu seçilen λ'nın değerini taşır.
- **Doğrulama testi:** Küçük bir alt kümede (ör. 2.000 örnek, λ = 10⁻³) PyTorch uygulamasının test doğruluğu, eşdeğer scikit-learn `LogisticRegression` (`C = 1/(λ·n)`, lbfgs) ile karşılaştırılır; fark ≤ 1 puan olmalıdır.

### 5.2 kNN
- **Benzerlik:** Kosinüs benzerliği. Öznitelikler L2-normalize edilir (standartlaştırma yapılmaz); benzerlik iç çarpımla hesaplanır (GPU).
- **Oylama:** Çoğunluk oyu. Eşitlikte, eşit oy alan sınıflar arasından **en yakın komşusu daha benzer olan** sınıf seçilir.
- **k arama aralığı:** {1, 3, 5, 10, 20, 50}, şu kısıtla: **few-shot'ta k ≤ K** (sınıf başına örnek sayısı); "tümü"nde bütün değerler. Böylece 1-shot'ta yalnızca k = 1, 5-shot'ta {1, 3, 5} denenir.
- **Seçim:** Doğrulama doğruluğu en yüksek k. Eşitlikte **küçük k** seçilir.

### 5.3 Az etikette doğrulama seti
Bütün etiket düzeylerinde λ ve k, **tam doğrulama setinde** (4.050 görüntü) seçilir. Gerçek bir az etiketli senaryoda bu kadar etiketli doğrulama verisi bulunmaz. Bu durum **sınırlılık** olarak raporlanır: few-shot sonuçları, hiperparametrelerin iyi seçildiği bir üst sınırı temsil eder. Aynı kural bütün modellere uygulandığı için karşılaştırma adildir.

---

## 6. Baseline: ResNet-18

| Ayar | Değer |
|---|---|
| Başlangıç | ImageNet-1K ağırlıkları; son katman `Linear(512, 10)` ile değiştirilir |
| Giriş | 224 × 224 (4.2'deki bicubic büyütme), ImageNet normalizasyonu |
| Optimizasyon | Adam, lr = 1e-4, weight decay = 1e-4, batch = 64 |
| Kayıp | Cross-entropy |
| Veri artırma (yalnızca eğitim) | Görüntü başına bağımsız: rastgele yatay çevirme (p = 0,5), rastgele dikey çevirme (p = 0,5), rastgele 0°/90°/180°/270° döndürme |
| Tam veri | 15 epoch (`drop_last=False`); 0. adımda doğrulama yok, yalnızca epoch `1..15` sonunda doğrulama kaybı; **en düşük doğrulama kaybındaki ağırlıklar** seçilir (eşitlikte erken epoch korunur: `val_loss < best_val_loss`) |
| Few-shot (K = 1, 5, 10, 100) | Sabit **500 optimizasyon adımı**; batch = min(64, eğitim örneği sayısı), epoch tarzı karıştırma (`drop_last=False`, geçiş bittikçe seed'li `torch.Generator` ile yeniden karıştırılır ve 500. adımda durulur); 0. adımda doğrulama yok, yalnızca adım `50, 100, …, 500`'de doğrulama kaybı ölçülür; en düşük doğrulama kaybındaki ağırlıklar seçilir (eşitlikte erken adım korunur) |
| Hassasiyet | fp32 (karma hassasiyet yok) |
| Seed'ler | 0–4 |

**Bellek ve ön işleme düzeni:** `cache/eurosat_rgb_uint8.npy` yüklendikten sonra 4.2'deki `resize_uint8_bicubic` ile `27000 × 224 × 224 × 3` boyutlu `uint8` dizi çalışma süresince bellekte (RAM) bir kez oluşturulur ve diske yazılmaz. Doğrulama ve test görüntüleri de `uint8` tutulur; `float32` (`[0, 1]`) dönüşümü ve ImageNet normalizasyonu batch başına GPU üzerinde uygulanır. Eğitim veri artırmasında yatay çevirme, dikey çevirme ve 90° katı döndürme kararları batch geneline tek seferde değil, **her görüntü için bağımsız** olarak koşunun seed'li CPU `torch.Generator` nesnesinden çekilir.

**Determinizm:** `os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"` ayarı Bölüm 0 yapılandırma hücresinde, PyTorch CUDA bağlamı başlatılmadan önce yapılır. Her koşudan önce Python/NumPy/PyTorch/CUDA seed'leri sabitlenir; `torch.backends.cudnn.deterministic = True`, `torch.backends.cudnn.benchmark = False`, `torch.use_deterministic_algorithms(True, warn_only=True)` etkinleştirilir; eğitim DataLoader'ı ve görüntü başına veri artırması seed'li CPU `torch.Generator` kullanır; `num_workers = 0`.

**Kaydedilenler:** epoch/adım bazında eğitim ve doğrulama kaybı ile doğruluğu (`results/resnet_history.csv`), seçilen epoch/adım, eğitim ve test çıkarım süresi (`results/runs.csv`), test olasılıkları (`results/predictions/{run_id}.npy`); model ağırlıkları diske kaydedilmez.

---

## 7. Deney matrisi

| Deney | Modeller | Çözünürlük | Bölme | Etiket (K) | Sınıflandırıcı | Seed |
|---|---|---|---|---|---|---|
| **E1 — Ana deney (H₁)** | SAT, Web, CLIP; ResNet-18 | 224 | Rastgele | Tümü | LP, kNN; ResNet: ince ayar | 0–9; ResNet 0–4 |
| **E2 — Few-shot (H₂)** | SAT, Web, CLIP; ResNet-18 | 224 | Rastgele | 1, 5, 10, 100, tümü | LP, kNN; ResNet: ince ayar | 0–9; ResNet 0–4 |
| **E3 — Çözünürlük (keşifsel)** | SAT, Web | 64, 128, 224 | Rastgele | 10, tümü | LP, kNN | 0–9 |
| **E4 — Bölme (H₃)** | SAT, Web, CLIP | 224 | Rastgele, coğrafi | 10, tümü | LP, kNN | 0–9 |

- E1, E2'nin "tümü" düzeyidir; aynı koşular tekrar çalıştırılmaz, sonuçlar paylaşılır. E3 ve E4'ün 224 px / rastgele bölme hücreleri de E2'den alınır.
- **Öznitelik çıkarımı:** SAT ve Web için 3 çözünürlük, CLIP için yalnızca 224 → **toplam 7 öznitelik matrisi** (her biri 27.000 görüntü). E4 yeni öznitelik gerektirmez.
- **CLIP neden çözünürlük deneyinde yok:** Patch boyutu 14'tür ve konum gömmeleri 224 px için eğitilmiştir; 64 ve 128, 14'ün katı değildir. Çözünürlük sorusu SAT ile Web arasındaki ölçek farkıyla ilgilidir.

---

## 8. Metrikler ve istatistik

### 8.1 Metrikler
- **Birincil:** Test doğruluğu (Accuracy), 4.050 test görüntüsü üzerinde.
- **İkincil:** Macro-F1 (`sklearn.metrics.f1_score(average="macro")`).
- **Ek:** Sınıf bazında recall ve karışıklık matrisi.
- Bütün metrikler seed'ler üzerinden **ortalama ± örneklem standart sapması (ddof = 1)** olarak raporlanır.

### 8.2 İki düzeyli eşleştirilmiş bootstrap
Belirsizliğin iki kaynağı vardır: seed (eğitim/doğrulama bölmesi ve few-shot örnek seçimi) ve sonlu test seti. İkisi birlikte şöyle hesaba katılır:

```
rng = np.random.default_rng(12345)
B = 10000
for b in range(B):
    S* = rng.choice(seeds, size=len(seeds), replace=True)      # seed'leri yeniden örnekle
    T* = rng.choice(test_idx, size=len(test_idx), replace=True) # test görüntülerini yeniden örnekle
    istatistik_b = mean over s in S* of  [ metrik_A(s, T*) − metrik_B(s, T*) ]
GA_%95 = percentile(istatistik, [2.5, 97.5])
```
- **Eşleştirme:** Aynı `S*` ve `T*`, karşılaştırılan iki koşul için birlikte kullanılır.
- **Karar:** %95 güven aralığı sıfırı içermiyorsa fark anlamlı kabul edilir. Ayrıca farkın kaç seed'de pozitif olduğu raporlanır.
- **Uygulama ayrıntısı (v1.7):**
  - **RNG kuralı (Seçenek C1) ve blok bazlı çekim sırası:** Her karşılaştırma kendi bağımsız `rng = np.random.default_rng(12345)` akışıyla başlar (tabloya keşifsel satır eklenmesi veya satır sırası diğer karşılaştırmaların güven aralıklarını etkilemez). `B = 10000` tekrar `1000`'lik bloklar halinde (`10` blok; genel `B` için blok boyutu `min(1000, kalan)`) işlenir. Her blokta sırasıyla `S_idx = rng.integers(0, S, size=(blok_B, S))`, hemen ardından `T_idx = rng.integers(0, N, size=(blok_B, N))` çekilir; `H₃` (`random − geo`) karşılaştırmalarında `T_idx_random`'dan hemen sonra bağımsız olarak `T_idx_geo = rng.integers(0, N_geo, size=(blok_B, N_geo))` çekilir. Bu çekim sırası yukarıdaki sözde koddaki "her `b`'de önce `S*`, sonra `T*`" sırasından teknik olarak farklıdır ancak istatistiksel olarak tam eşdeğerdir; doğrulama testindeki naif referans döngüsü de aynı blok çekim kuralıyla üretilen indeksleri kullanır.
  - **Vektörel hesaplama:** Döngü içinde dizi kopyalamak yerine `S_idx` ve `T_idx` satırlarından örneklem çokluk/ağırlık matrisleri (`np.bincount`) oluşturulur. `Accuracy` doğruluk gösterge matrisiyle BLAS matris çarpımı üzerinden hesaplanır. `Macro-F1` için her `(seed, sınıf)` çiftinde `2·TP + FP + FN = Pred + True` özdeşliği kullanılarak sınıf bazlı `True`, `Pred` ve `TP` gösterge matrisleri ağırlık matrisiyle çarpılır ve yalnızca o tekrarda aktif olan sınıflar (`Pred + True > 0`) üzerinden ortalanır (`sklearn.metrics.f1_score(average="macro")` ile birebir aynı sonuç).
  - **ResNet-18 kapsamı:** ResNet-18 (`5` seed, ince ayar) §13.6 uyarınca yalnızca betimsel referanstır; bootstrap ve hipotez testlerine dahil edilmez.

### 8.3 Hipotez testleri
- **H₁:** İstatistik = Acc(SAT) − Acc(Web); E1, LP. (kNN ve Macro-F1 için de raporlanır.)
- **H₂:** İstatistik = [Acc(SAT) − Acc(Web)]_{K=1} − [Acc(SAT) − Acc(Web)]_{tümü}; E2, LP. Her bootstrap adımında aynı `S*` ve `T*` iki etiket düzeyinde de kullanılır. Ayrıca bütün K düzeylerinde Δ ve güven aralığı raporlanır.
- **H₃:** Her model için Acc(rastgele) − Acc(coğrafi); E4, tam veri, LP. İki bölmenin test setleri farklı olduğu için `T*` her test seti için **bağımsız** örneklenir; `S*` ortaktır. Dağılım farkının etkisini görmek için Macro-F1 de raporlanır.
- Birincil hipotez testlerinin (`H₁`, `H₂`, `H₃-SAT`, `H₃-Web`, `H₃-CLIP`) karar özeti hem konsola yazdırılır hem `results/hypothesis_decisions.csv` dosyasına kaydedilir (`"destekleniyor"` / `"desteklenmiyor"` / `"ters yönde anlamlı"`). Kod hiçbir yerde beklenen yönü varsaymaz.

### 8.4 Betimsel ek analiz (hipotez kararını etkilemez)
`splits/geo_coords.csv` koordinatları kullanılarak rastgele bölme (`seed 0`) ve coğrafi bölme (`seed 0`) için her test görüntüsünün o bölmenin `eğitim ∪ doğrulama` kümesindeki en yakın görüntüye küresel büyük daire (Haversine, ortalama Dünya yarıçapı `R = 6371.0 km`) mesafesi hesaplanır (`matched == True` olan görüntüler üzerinde). Her iki bölme için `%25` çeyreklik, `medyan`, `%75` çeyreklik, `min`, `maks` ve kesin eşitsizlikle `< 1,0 km` (`mesafe_km < 1.0`) yakın komşu oranı `results/spatial_nearest_distance_summary.csv` tablosuna ve `figures/mekansal_yakinlik_dagilimi.png` (histogram + ECDF) görseline kaydedilir. Bu analiz `H₃` bulgusunun mekânsal sızıntı bağlamında yorumlanması içindir; hipotez kararını etkilemez.

---

## 9. Görsel ve niteliksel analiz

| Analiz | Tanım |
|---|---|
| Few-shot eğrisi | x: K (`1, 5, 10, 100` log eksende çizgiyle; `"Tümü"` dikey kesikli ayırıcının sağında bağımsız nokta + hata çubuğu), y: test doğruluğu (%); her model bir çizgi, ±1 std bandı; LP ve kNN ayrı paneller; her iki panelde ResNet-18 kesikli referans çizgisi |
| SAT − Web farkı | K'ya göre (`1, 5, 10, 100` log eksende çizgiyle; `"Tümü"` dikey kesikli ayırıcının sağında bağımsız nokta) Δ (%) ve %95 GA hata çubukları (LP ve kNN), `y = 0` çizgisiyle |
| Çözünürlük grafiği | x: çözünürlük (`64 / 128 / 224`), y: doğruluk (%); SAT ve Web; `2 × 2` panel (`LP / kNN` × `K = 10 / Tümü`) |
| Bölme karşılaştırması | Model başına rastgele ve coğrafi doğruluk (%), ±1 std (`LP` ve `kNN` panelleri, `K = Tümü, 224 px`) |
| Karışıklık matrisleri | E1, `SAT / Web / CLIP` (LP, 10 seed) ve `ResNet-18` (ince ayar, 5 seed); her seed için satır bazında normalize edilip seed'ler üzerinden aritmetik ortalaması alınır (%) |
| Öznitelik uzayı | t-SNE (`perplexity=30`, `init="pca"`, `random_state=0`), `224 px` L2-normalize öznitelikler, `splits/random_test.json` içinden sınıf başına kanonik sıradaki ilk 200 görüntü (`2.000` görüntü); SAT ve Web yan yana |
| Patch-PCA haritaları | `224 px`, `splits/random_test.json` içinden her sınıfın kanonik sıradaki ilk görüntüsü (`10` görüntü); görüntü başına ve model başına bağımsız `PCA(n_components=3, svd_solver="full")` (CLS ve register hariç `196 × 1024` patch token), ilk 3 bileşen o görüntünün 196 yaması içinde ayrı ayrı `[0, 1]` min–max ölçeklenerek `(14, 14, 3)` RGB (`interpolation="nearest"` ile çizim); her satırda Orijinal, SAT, Web |
| ResNet-18 öğrenme eğrileri | Epoch → eğitim ve doğrulama kaybı, 5 seed ortalaması ±1 std |
| Başarısızlık analizi | E1, LP, **seed 0**, DINOv3-SAT: yanlış sınıflandırılan test görüntüleri içinde **tahmin olasılığı en yüksek 5 görüntü** (eşitlikte küçük kanonik indeks); ayrıca `SAT yanlış / Web doğru` ve `SAT doğru / Web yanlış` sayıları ile her gruptan **yanılan modelin tahmin olasılığı en yüksek 3 örnek** (eşitlikte küçük kanonik indeks; 3'ten az varsa tümü) |
| Canlı sunum demosu (`run_demo`) | Yeni bir deney değildir: E1 (`random, 224 px, shots="all", seed=0`) koşularında `runs.csv`'de seçilmiş `λ` ile Faz 4'ün aynı standartlaştırma + L-BFGS fonksiyonlarıyla `dinov3_sat`, `dinov3_web`, `clip` LP başlıkları (`W, b, mean, std`) yeniden eğitilip `results/demo/lp_{model}_e1_s0.npz` olarak kaydedilir ve `test_acc` eşleşmesi (`tolerans = 1e-3`; `run_demo`'da aşılırsa uyarı basıp devam, Bölüm 9.2 testinde `assert`) kontrol edilir. Varsayılan girdi `splits/random_test.json` içinden `index = 11229` (`Highway_2230.jpg`; hazır alternatifler `15583`, `22462`) veya `DEMO_IMAGE_PATH` (64×64 değilse önce PIL `BICUBIC` ile `64×64` `uint8`, ardından `224×224` ön işleme). `2 × 3` panel: üstte `Görüntü | SAT Patch-PCA | Web Patch-PCA`, altta `SAT | Web | CLIP` ilk 3 sınıf olasılığı (`%`); `figures/demo_ornek.png` olarak kaydedilir. Test kümesi indeksiyle çağrıldığında ve `features/{model}_224.npy` mevcutsa, tek görüntüden (`batch = 1`) çıkarılan demo özniteliği Faz 2 matrisinin ilgili satırıyla kosinüs benzerliği ve maksimum mutlak farkla karşılaştırılır; batch boyutu farkından (`64 → 1`) kaynaklı küçük `fp32` farkları beklendiği için eşitlik değil `cos ≥ 0.9999` eşiği kullanılır, eşiğin altında açık uyarı basılır ve demo devam eder (`image_path` girdilerinde veya `features/` yoksa kontrol atlanır) |

**Görsel standartları (v1.7):** Bütün grafik başlıkları ve eksen etiketleri Türkçe yazılır. Doğruluk, fark ve normalize karışıklık matrisi değerleri grafiklerde **yüzde (`0–100` veya yüzde puan)** ölçeğinde çizilir ve eksen etiketinde `(%)` belirtilir; `results/*.csv` dosyaları `[0, 1]` oran ölçeğinde kalır. Bütün grafiklerde sabit model gösterim adları (`"DINOv3-SAT"`, `"DINOv3-Web"`, `"CLIP ViT-L/14"`, `"ResNet-18 (ince ayar)"`), renk körü dostu sabit Okabe–Ito paleti ve `ResNet-18 (ince ayar)` için kesikli çizgi (`"--"`) kullanılır.

---

## 10. Karmaşıklık ölçümleri

Her model ve çözünürlük için `results/complexity.csv`'ye, şu sütunlarla:
`model, resolution, total_params, trainable_params, flops_per_image, throughput_img_per_s, feature_extract_time_s, lp_train_time_s, lp_infer_time_s, knn_train_time_s, knn_infer_time_s`

- **`total_params`:** Omurganın toplam parametre sayısı (model boyutu). **`trainable_params`:** Deneyde güncellenen parametre sayısı (dondurulmuş modellerde 0; ResNet-18'de toplamla aynı).
- **`flops_per_image`:** `torch.utils.flop_counter.FlopCounterMode` ile, tek görüntülük ileri geçiş (öznitelik havuzlama dahil).
- **`throughput_img_per_s`:** **Yalnızca GPU ileri geçişi + havuzlama** (ön işlenmiş tensör üzerinde; CPU'daki yeniden boyutlandırma hariç). Kanonik sıradaki ilk 64 × 60 görüntü önceden ön işlenir; 10 batch ısıtma, ardından 50 batch, her ölçüm `torch.cuda.synchronize()` ile; asıl çıkarımdan **önce**, ayrı bir döngüde.
- **`feature_extract_time_s`:** 27.000 görüntünün **uçtan uca** çıkarım süresi (ön işleme dahil).
- **`lp_train_time_s`, `lp_infer_time_s`, `knn_train_time_s`, `knn_infer_time_s`:** E1 (`random`, `224 px`, `shots="all"`, `seed 0`) koşularından alınarak **yalnızca `224 px` dondurulmuş model satırlarına** (`dinov3_sat`, `dinov3_web`, `clip`) Faz 4'te doldurulur; `64`/`128 px` ve `resnet18` satırlarında boş (`NaN`) kalır. `train_time_s`, hiperparametre aramasının tamamını (LP: standartlaştırma + 7 λ adayının eğitimi ve doğrulama değerlendirmesi; kNN: L2 normalizasyon + aday k'ların doğrulama değerlendirmesi); `infer_time_s` ise seçilen en iyi hiperparametreyle test kümesinde tek çıkarımı ölçer (her ölçümden önce ve sonra `torch.cuda.synchronize`).

**Model kontrol kaydı:** Modeller ilk yüklendiğinde yapılan canlı kontrollerin sonuçları (iki DINOv3 modelinin parametre sayıları ve eşitliği, `num_register_tokens`, processor normalizasyon değerleri ve eşleşme sonucu, tek görüntü determinizm farkı) `results/model_checks.json` dosyasına yazılır. Sonraki çalıştırmalarda öznitelik matrisleri diskte olduğu için modeller yüklenmezse, birim testleri bu dosya üzerinden yapılır.

Teorik karmaşıklık (rapor için): ViT'te katman başına self-attention maliyeti O(N²·d), N = token sayısı (patch sayısı 64 px'te 16, 128 px'te 64, 224 px'te 196; artı CLS ve register'lar); kNN'de test görüntüsü başına O(n·d); LP'de L-BFGS iterasyonu başına O(n·d·C).

---

## 11. Testler

Notebook'un "Birim testleri" bölümünde, hepsi `assert` ile:
- [ ] Sınıf başına görüntü sayıları 3.1'deki tabloyla aynı
- [ ] Rastgele bölmede eğitim, doğrulama ve test kümeleri kesişmiyor; birleşimleri 27.000
- [ ] Test seti bütün seed'lerde aynı
- [ ] Sınıf başına test/doğrulama sayıları 3.3'teki değerlerle birebir aynı
- [ ] Coğrafi bölmede hiçbir blok iki kümede birden yok; her kümede her sınıftan ≥ 50 görüntü
- [ ] Few-shot setlerinde her sınıftan tam K örnek; hepsi o seed'in eğitim setinden; 1 ⊂ 5 ⊂ 10 ⊂ 100
- [ ] Öznitelik matrisleri 27.000 × 2048 (DINOv3) / 27.000 × 1024 (CLIP); NaN/Inf yok
- [ ] Aynı görüntü iki kez verildiğinde aynı öznitelik (tolerans 1e-5)
- [ ] İki DINOv3 modelinin parametre sayısı eşit
- [ ] Web ve CLIP normalizasyon değerleri processor ile eşleşiyor
- [ ] kNN (k = 1), bir eğitim noktası sorgulandığında kendi sınıfını veriyor
- [ ] PyTorch LP ile scikit-learn LP arasındaki doğruluk farkı ≤ 1 puan
- [ ] Bootstrap, iki özdeş tahmin dizisi için güven aralığını [0, 0] veriyor

---

## 12. Çıktı dosyaları

```
splits/
  manifest.json                     # protokol sürümü, zip md5'leri, sınıf sayıları, üretim tarihi, ortam
  index.csv                         # index, rel_path, filename, class_name, label
  random_test.json                  # {"test": [...]}
  random_seed{s}.json               # {"train": [...], "val": [...]}
  geo_coords.csv                    # index, filename, matched, lat, lon, block_lat, block_lon (27.000 satır; eşleşmeyende matched=False, koordinatlar NaN)
  geo_test.json                     # {"test": [...], "used_seed": 42, "excluded": [...]}  (excluded: E4'ten çıkarılan indeksler)
  geo_seed{s}.json                  # {"train": [...], "val": [...], "used_seed": s}
  fewshot_{random|geo}_seed{s}.json # {"1": [...], "5": [...], "10": [...], "100": [...]}  (anahtarlar metin)
cache/                              # .gitignore'da
  eurosat_rgb_uint8.npy
ciktilar.zip                        # yalnızca Kaggle'da üretilir: splits/, figures/, results/ (features/, cache/, data/ hariç); .gitignore'da
features/                           # .gitignore'da; Kaggle Dataset olarak saklanır
  {dinov3_sat|dinov3_web}_{64|128|224}.npy, clip_224.npy
results/
  environment.json                  # çalışma ortamı: Python/kütüphane sürümleri, CUDA sürümü, GPU adı, UTC tarih, protocol_version, is_kaggle
  runs.csv
  lp_convergence.csv                # run_id, lambda, val_acc, n_iter, func_evals, final_loss, converged, selected
  model_checks.json
  summary.csv                       # split, resolution, shots, model, classifier, n_runs, val_acc_mean, val_acc_std, test_acc_mean, test_acc_std, test_macro_f1_mean, test_macro_f1_std
  per_class_recall.csv              # model, classifier, n_seeds, label, class_name, n_test_class, recall_mean, recall_std
  bootstrap.csv                     # comparison_id, category, metric, split, resolution, shots, classifier, model_a, model_b, n_seeds, n_test_a, n_test_b, n_boot, rng_seed, observed_diff, ci_low, ci_high, ci_contains_zero, positive_seeds, decision
  hypothesis_decisions.csv          # hypothesis, comparison_id, condition, metric, n_seeds, n_test_a, n_test_b, observed_diff, ci_low, ci_high, ci_contains_zero, positive_seeds, decision
  spatial_nearest_distance_summary.csv # split, seed, n_test, n_trainval, min_km, p25_km, median_km, p75_km, mean_km, max_km, lt_1km_count, lt_1km_ratio
  failure_top5_sat.csv              # rank, index, filename, true_label, true_class, sat_pred_label, sat_pred_class, sat_pred_prob, sat_true_prob, web_pred_label, web_pred_class, web_pred_prob, web_correct
  failure_sat_vs_web.csv            # group, group_total_count, both_correct_count, both_wrong_count, rank_in_group, index, filename, true_label, true_class, sat_pred_label, sat_pred_class, sat_pred_prob, web_pred_label, web_pred_class, web_pred_prob
  complexity.csv
  resnet_history.csv
  demo/lp_{dinov3_sat|dinov3_web|clip}_e1_s0.npz # E1 seed 0 LP başlıkları (W, b, mean, std, lambda, test_acc; .gitignore'da !results/demo/*.npz istisnasıyla)
  predictions/{run_id}.npy          # LP ve ResNet: (N_test, 10) float32 olasılık; kNN: (N_test,) int64 sınıf tahmini (random N_test=4050, geo N_test=4061)
figures/
  ornek_goruntuler.png
  resnet_ogrenme_egrileri.png
  fewshot_egrisi.png
  sat_web_farki.png
  karisiklik_matrisleri.png
  tsne_oznitelik_uzayi.png
  patch_pca_haritalari.png
  cozunurluk_ablasyonu.png
  bolme_karsilastirmasi.png
  mekansal_yakinlik_dagilimi.png
  basarisizlik_sat_en_yuksek_guvenli_5.png
  basarisizlik_sat_web_karsilastirma.png
  demo_ornek.png
scripts/                            # notebook dışı bağımsız doğrulama araçları (Kaggle'da çalıştırılmaz)
  compare_runs.py                   # temiz çalıştırma çıktılarını önceki faz çıktılarıyla karşılaştırır
  check_readme.py                   # README.md içindeki sayısal tabloların results/*.csv ile eşleştiğini doğrular
```

**`runs.csv` sütunları ve kuralları:**
`run_id, experiment, split, model, resolution, shots, classifier, seed, hparam_name, hparam_value, n_train, feature_dim, val_acc, test_acc, test_macro_f1, train_time_s, infer_time_s, converged`

- **`run_id` biçimi:** `{model}_r{resolution}_{split}_k{shots}_{classifier}_s{seed}` (`model ∈ {dinov3_sat, dinov3_web, clip, resnet18}`, `split ∈ {random, geo}`, `shots ∈ {"1", "5", "10", "100", "all"}`, `classifier ∈ {lp, knn, finetune}`).
- **`experiment`:** Koşuyu ilk üreten deneyi gösterir (`random/224/all` → `"E1"`, `random/224/few-shot` → `"E2"`, `random/64-128` → `"E3"`, `geo` → `"E4"`). Paylaşılan koşular yeniden çalıştırılmaz; analizler satırları `experiment` etiketiyle değil koşul sütunlarıyla (`split`, `resolution`, `shots`, `model`, `classifier`) seçer.
- **Sütun değerleri:** ResNet-18'de `classifier = "finetune"`, `hparam_name ∈ {"best_epoch", "best_step"}`, `feature_dim = 512`, `converged = NaN`. Dondurulmuş özniteliklerde LP için `classifier = "lp"`, `hparam_name = "lambda"`, `converged ∈ {True, False}`; kNN için `classifier = "knn"`, `hparam_name = "k"`, `converged = NaN`; `feature_dim` DINOv3'te `2048`, CLIP'te `1024`.
- **Tahmin dosyaları (`predictions/{run_id}.npy`):** ResNet-18 ve LP koşularında `(N_test, 10)` `float32` softmax olasılık matrisi; kNN koşularında eşitlik kırma kuralı uygulanmış `(N_test,)` `int64` sınıf tahmin dizisi (`N_test`: rastgele bölmede `4050`, coğrafi bölmede `4061`).
- **Metrik ölçeği:** `val_acc`, `test_acc`, `test_macro_f1` değerleri `[0, 1]` aralığında oran olarak saklanır.
- **Atomik yazma sırası ve devam ettirme (resume):** Bütün yazımlar geçici dosyadan `os.replace` ile atomik yapılır; `runs.csv` satırı her zaman **en son** yazılır ve koşunun tamamlanma işaretidir. Faz 3'te koşu başına `(1) predictions → (2) resnet_history.csv → (3) runs.csv`; Faz 4'te koşu bitince `predictions/{run_id}.npy`, grup (`model × resolution × split × classifier`) sonunda ise `(1) lp_convergence.csv` (LP için, koşu başına 7 satır) → `(2) en son runs.csv` yazılır. Yeniden çalıştırmada doğrulama koşu bazında yapılır (LP için `lp_convergence.csv`'de 7 satır dahil); eksik veya tutarsız koşular diğer `run_id` kayıtlarına dokunulmadan yeniden çalıştırılır.
- **Konsol çıktı okunabilirliği ve doğrulama betikleri (v1.8):** Teslim edilecek `.ipynb` çıktılarının okunabilir kalması için uzun eğitim döngüleri, ilerleme çubukları ve `ciktilar.zip` içerik dökümü dosya çıktılarını ve hesaplamaları değiştirmeden özet satırlara indirilir. `scripts/compare_runs.py` (temiz çalıştırma vs. önceki faz çıktıları karşılaştırması) ve `scripts/check_readme.py` (`README.md` tabloları vs. `results/*.csv` eşleşmesi) notebook dışında çalışan depo doğrulama araçlarıdır.

---

## 13. Bilinen sınırlılıklar (rapora girecek)

1. Few-shot deneylerinde hiperparametreler tam doğrulama setinde seçilir (bkz. 5.3).
2. SAT-493M ile EuroSAT arasında ~17 katlık çözünürlük farkı vardır (0,6 m ve 10 m).
3. EuroSAT yalnızca Avrupa'yı kapsar; sonuçlar başka coğrafyalara genellenemeyebilir.
4. Rastgele ve coğrafi bölmenin test setleri farklıdır; coğrafi bölmede sınıf dağılımı tam dengelenemez.
5. 0,5°'lik bloklar sınır komşuluğunu tamamen ortadan kaldırmaz (blok kenarındaki kareler komşu blokta olabilir).
6. ResNet-18 ince ayarla, diğerleri dondurulmuş öznitelikle değerlendirilir; ResNet-18 bir referans noktasıdır, kontrollü kıyasın parçası değildir.
7. Yalnızca RGB bantları kullanılır.
8. Bootstrap güven aralıkları yalnızca seed ve test seti örneklemesinden kaynaklanan belirsizliği yansıtır.

---

## 14. Uygulamada doğrulanacaklar (kodun ilk çalıştırmasında)

- [ ] Zenodo'daki dosyalar ve md5 değerleri (indirme sonrası yazdırılır)
- [ ] Sınıf başına görüntü sayıları (3.1)
- [ ] RGB ↔ MS dosya adı eşleşmesi ve koordinatların okunabilmesi
- [x] İki DINOv3 modelinin erişimi, parametre sayısı ve `num_register_tokens` — 05.12.2026 Kaggle testi: ikisi de **303.129.600** parametre, `num_register_tokens = 4`, `hidden_size = 1024`, `patch_size = 16`
- [x] Processor normalizasyon değerleri (4.2) — SAT processor'ı Meta'nın SAT değerlerini, Web processor'ı ImageNet değerlerini veriyor; ikisi de protokolle aynı
- [x] Token şekilleri — 64 / 128 / 224 px'te sırasıyla 21 / 69 / 201 token (1 CLS + 4 register + 16 / 64 / 196 patch); fp32'de NaN yok, aynı girdi aynı çıktıyı veriyor
- [x] CLIP ViT-L/14 görüntü kodlayıcısı: 303.179.776 parametre, `pooler_output` 1024 boyut
- [ ] Coğrafi bloğun sayısı ve dağılımı

Herhangi biri beklenenden farklıysa çalışma durur ve sonuç bu belgenin Değişiklik Günlüğü'ne işlenmeden devam edilmez.

---

## Değişiklik Günlüğü

| Tarih | Sürüm | Değişiklik | Gerekçe |
|---|---|---|---|
| 05.12.2026 | v1.0 | İlk taslak | — |
| 05.12.2026 | v1.1 | Denetim sonrası düzeltmeler: SAT normalizasyonu Meta değerleriyle sabitlendi; kanonik indeks ve bölme fonksiyonları tanımlandı; dondurulmuş deneylerde 10 seed; iç içe few-shot seçimi; kNN'de k ≤ K; LP amaç fonksiyonu ve PyTorch uygulaması tanımlandı; iki düzeyli bootstrap; coğrafi bölmede eşleşme ve sınıf kapsama kuralları; determinizm ayarları; test listesi genişletildi | Kodun belirsizlik bırakmadan, tek bir doğru yorumla yazılabilmesi |
| 05.12.2026 | v1.2 | Kaggle erişim testi sonuçları işlendi (14. bölüm); CLIP normalizasyonu tam hassasiyetle yazıldı; `dtype` parametresi ve `np.array` kopyası notu eklendi | 05.12.2026 Kaggle T4 testi (transformers 5.26.0, torch 2.11.0+cu130) |
| 05.12.2026 | v1.3 | Uygulama planı soruları üzerine netleştirmeler (deney kararı değişmedi): çalışma kökü ve `ALLOW_DOWNLOAD` kuralı; GeoTIFF merkez tanımı; blok sıralaması; coğrafi bölmede ≥150 (test dışı) ve eğitimde ≥100 kuralı, en fazla 50 deneme; indekslerin artan sırada saklanması; JSON/CSV şemaları; görüntü önbelleği ve manifest dosyası | Kodlama ajanının Faz 1 planında sorduğu belirsizlikler |
| 05.12.2026 | v1.4 | Faz 2 plan soruları üzerine netleştirmeler (deney kararı değişmedi): `complexity.csv` sütun şeması (`total_params` / `trainable_params` ayrımı); çıkarım hızının yalnızca GPU ileri geçişi olarak, asıl çıkarımdan önce ayrı döngüde ölçülmesi; uçtan uca çıkarım süresinin ayrı sütun olması; `results/model_checks.json`; `ciktilar.zip` | Kodlama ajanının Faz 2 planında sorduğu belirsizlikler |
| 05.12.2026 | v1.5 | Faz 3 plan soruları üzerine netleştirmeler (deney kararı değişmedi): ResNet-18 epoch tarzı batch örnekleme (`drop_last=False`), görüntü başına bağımsız veri artırma, 0. adımda doğrulama olmaması ve eşitlikte erken adım/epoch seçimi, 224 px `uint8` RAM önbelleği ve GPU'da normalizasyon, `CUBLAS_WORKSPACE_CONFIG` konumu; `run_id` biçimi, `runs.csv` sütun kuralları (`experiment`, `hparam`, `feature_dim=512`, `converged=NaN`, oran ölçeği) ve atomik yazma/devam ettirme sırası | Kodlama ajanının Faz 3 planında sorduğu belirsizlikler |
| 06.12.2026 | v1.6 | Faz 4 plan soruları üzerine netleştirmeler (deney kararı değişmedi): LP standartlaştırmada `ddof=0`, her λ için sıfırdan başlatma, `max_eval` PyTorch varsayılanı, `converged` tanımı ve `lp_convergence.csv`; LP `(N_test, 10)` `float32` ve kNN `(N_test,)` `int64` tahmin biçimleri; E1–E4 `experiment` atama kuralı; `train_time_s`/`infer_time_s` kapsamı ve `complexity.csv` 224 px güncellemesi; grup bazlı atomik yazma sırası | Kodlama ajanının Faz 4 planında sorduğu belirsizlikler |
| 07.12.2026 | v1.7 | Faz 5 plan soruları üzerine netleştirmeler (deney kararı değişmedi): bootstrap'ta karşılaştırma başına `default_rng(12345)` ve `1000`'lik blok çekim sırası, vektörel `bincount`/Macro-F1 hesabı, ResNet-18'in bootstrap dışı betimsel referans kalması; karışıklık matrisi ortalama tanımı, görüntü/model başına bağımsız Patch-PCA (`nearest` çizim), başarısızlık 3+3 seçim kuralı, grafiklerde `%` ölçeği, sabit Okabe–Ito model renkleri ve `"Tümü"` ayırıcısı; betimsel Haversine mekânsal yakınlık analizi (`R = 6371.0 km`, `< 1 km`); yeni CSV şemaları ve figür adları | Kodlama ajanının Faz 5 planında sorduğu belirsizlikler |
| 08.12.2026 | v1.8 | Faz 6 plan soruları üzerine netleştirmeler (deney kararı değişmedi): E1 `seed 0` LP başlıklarının yeniden eğitilip `results/demo/lp_{model}_e1_s0.npz` olarak kaydedildiği `2×3` canlı demo (`DEFAULT_DEMO_INDEX = 11229`, `DEMO_LP_ACC_TOL = 1e-3`, `.gitignore`'da `!results/demo/*.npz` istisnası); `results/environment.json` ortam kaydı; dosya çıktılarını değiştirmeyen konsol çıktı kısaltmaları; notebook dışı `scripts/compare_runs.py` ve `scripts/check_readme.py` doğrulama araçları | Kodlama ajanının Faz 6 planında sorduğu belirsizlikler |
| 09.12.2026 | v1.8 (test düzeltmesi) | Sentetik birim testi Grup 26'da referans LP'nin `fit_or_load_demo_lp_head` ile aynı cihazda (CUDA varsa GPU) eğitilmesi; önceki hâlinde referans CPU'da, demo LP GPU'da eğitildiği için `atol=1e-5` eşiği aşılıyordu. Deney kodu, kararlar ve sonuçlar değişmedi; bağımsız ikinci Kaggle temiz çalıştırmasında 605 koşunun tamamı, bootstrap ve 5/5 hipotez kararı birebir aynı çıktı (`scripts/compare_runs.py`) | Kaggle temiz çalıştırmasında yalnızca bu testin CPU/GPU sayısal farkı nedeniyle durması |
