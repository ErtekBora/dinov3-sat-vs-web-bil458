# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Uydu Görüntülerinde Alana Özgü Ön Eğitimin Etkisi: Uydu ve Web Verisiyle Ön Eğitimli DINOv3 Modellerinin EuroSAT Üzerinde Karşılaştırılması
#
# - **Ders:** BİL458 Bilgisayarlı Görme — Doç. Dr. Murat GEZER
# - **Ekip:** Furkan Başarır, Bora Ertek, Furkan Topçu
# - **Protokol Sürümü:** `PROTOCOL.md` v1.3
#
# Bu çalışma defteri, deney protokolündeki kararları birebir uygulayacak biçimde tekil ve kendi kendine yeten bir yapıda hazırlanmıştır. Hesaplanan tüm ara ürünler (`splits/`, `cache/`, `features/`, `results/`, `figures/`) diske kaydedilir; kayıtlı dosya mevcutsa yeniden hesaplanmadan doğrudan yüklenir.

# %% [markdown]
# ## 0. Ortam ve tekrar üretilebilirlik
#
# Bu bölümde çalışma ortamı algılanır, Kaggle ortamında eksik olabilecek coğrafi veri paketleri (`rasterio`, `pyproj`) kurulur, kütüphane sürümleri raporlanır, rastgelelik tohumları ve tüm dosya yolları tek bir yapılandırma hücresinde tanımlanır.

# %%
# Kaggle ortamında varsayılan imajda bulunmayabilecek coğrafi paketlerin kurulumu
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

_IS_KAGGLE_ENV = ("KAGGLE_KERNEL_RUN_TYPE" in os.environ) or (
    sys.platform.startswith("linux") and Path("/kaggle/working").is_dir()
)

if _IS_KAGGLE_ENV:
    _eksik_paketler = [
        pkt for pkt in ("rasterio", "pyproj") if importlib.util.find_spec(pkt) is None
    ]
    if _eksik_paketler:
        print(f"Kaggle ortamında eksik paketler kuruluyor: {_eksik_paketler}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *_eksik_paketler])
        print("Paket kurulumu tamamlandı.")

# %%
# Temel kütüphaneler, sürüm raporu ve deterministik tohum yardımcı fonksiyonu
import hashlib
import io
import json
import math
import platform
import random
import zipfile
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import Any, Mapping, Sequence

# Deterministik CUDA algoritmaları için çalışma alanı ayarı (torch yüklenmeden önce tanımlanır)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import sklearn
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm


def _opsiyonel_surum(paket_adi: str) -> str:
    """Kuruluysa paketin sürüm metnini, değilse 'kurulu değil' bilgisini döndürür."""
    if importlib.util.find_spec(paket_adi) is None:
        return "kurulu değil"
    modul = importlib.import_module(paket_adi)
    return getattr(modul, "__version__", "bilinmiyor")


def get_environment_info() -> dict[str, Any]:
    """Çalışma ortamı ve kütüphane sürümlerini sözlük olarak toplar."""
    bilgi: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "pillow": Image.__version__,
        "matplotlib": plt.matplotlib.__version__,
        "requests": requests.__version__,
        "torch": _opsiyonel_surum("torch"),
        "torchvision": _opsiyonel_surum("torchvision"),
        "transformers": _opsiyonel_surum("transformers"),
        "rasterio": _opsiyonel_surum("rasterio"),
        "pyproj": _opsiyonel_surum("pyproj"),
        "cuda_available": False,
        "gpu_name": None,
    }
    if importlib.util.find_spec("torch") is not None:
        import torch

        bilgi["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            bilgi["gpu_name"] = torch.cuda.get_device_name(0)
    return bilgi


def set_global_seed(seed: int) -> None:
    """Python, NumPy ve (varsa) PyTorch/CUDA rastgelelik tohumlarını sabitler."""
    random.seed(seed)
    np.random.seed(seed)
    if importlib.util.find_spec("torch") is not None:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


ENV_INFO = get_environment_info()
set_global_seed(42)

print("=== Çalışma Ortamı ve Kütüphane Sürümleri ===")
for _anahtar, _deger in ENV_INFO.items():
    print(f"  {_anahtar:16s}: {_deger}")

# %%
# Tekil yapılandırma hücresi: çalışma kökü, tüm yollar ve protokol sabitleri (PROTOCOL.md 0.5 ve 3.1-3.6)


def resolve_root_dir(is_kaggle: bool) -> Path:
    """Kaggle'da /kaggle/working, diğer ortamlarda yukarı doğru PROTOCOL.md bulunan repo kökünü döndürür."""
    if is_kaggle:
        return Path("/kaggle/working")
    mevcut = Path.cwd().resolve()
    for aday in (mevcut, *mevcut.parents):
        if (aday / "PROTOCOL.md").is_file():
            return aday
    return mevcut


IS_KAGGLE: bool = _IS_KAGGLE_ENV
ROOT_DIR: Path = resolve_root_dir(IS_KAGGLE)

# Veri indirme bayrağı: Kaggle'da varsayılan True, diğer ortamlarda False; gerekirse elle True yapılabilir
ALLOW_DOWNLOAD: bool = IS_KAGGLE

# Klasör yolları
DATA_DIR: Path = ROOT_DIR / "data"
SPLITS_DIR: Path = ROOT_DIR / "splits"
CACHE_DIR: Path = ROOT_DIR / "cache"
FEATURES_DIR: Path = ROOT_DIR / "features"
RESULTS_DIR: Path = ROOT_DIR / "results"
FIGURES_DIR: Path = ROOT_DIR / "figures"

# Ham veri ve Faz 1 çıktı dosya yolları
RGB_ZIP_PATH: Path = DATA_DIR / "EuroSAT_RGB.zip"
MS_ZIP_PATH: Path = DATA_DIR / "EuroSAT_MS.zip"
MANIFEST_PATH: Path = SPLITS_DIR / "manifest.json"
INDEX_CSV_PATH: Path = SPLITS_DIR / "index.csv"
RGB_CACHE_PATH: Path = CACHE_DIR / "eurosat_rgb_uint8.npy"
RANDOM_TEST_PATH: Path = SPLITS_DIR / "random_test.json"
GEO_COORDS_CSV_PATH: Path = SPLITS_DIR / "geo_coords.csv"
GEO_TEST_PATH: Path = SPLITS_DIR / "geo_test.json"
SAMPLE_FIG_PATH: Path = FIGURES_DIR / "ornek_goruntuler.png"

# Protokol ve Zenodo kaynak sabitleri
PROTOCOL_VERSION: str = "v1.3"
ZENODO_RECORD_ID: str = "7711810"
ZENODO_DOI: str = "10.5281/zenodo.7711810"
ZENODO_API_URL: str = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"

EXPECTED_MD5: dict[str, str] = {
    "EuroSAT_RGB.zip": "f46e308c4d50d4bf32fedad2d3d62f3b",
    "EuroSAT_MS.zip": "091174add3c8e680a49244acf185b9f0",
}

# Sabit alfabetik sınıf listesi ve beklenen görüntü sayıları (PROTOCOL.md 3.1)
CLASS_NAMES: list[str] = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]
assert CLASS_NAMES == sorted(CLASS_NAMES), "CLASS_NAMES alfabetik sırada olmalıdır."

EXPECTED_CLASS_COUNTS: dict[str, int] = {
    "AnnualCrop": 3000,
    "Forest": 3000,
    "HerbaceousVegetation": 3000,
    "Highway": 2500,
    "Industrial": 2500,
    "Pasture": 2000,
    "PermanentCrop": 2500,
    "Residential": 3000,
    "River": 2500,
    "SeaLake": 3000,
}
TOTAL_IMAGES: int = sum(EXPECTED_CLASS_COUNTS.values())
IMAGE_SHAPE: tuple[int, int, int] = (64, 64, 3)

# Bölme, few-shot ve tohum sabitleri (PROTOCOL.md 3.3 - 3.6)
TEST_SEED: int = 42
FROZEN_SEEDS: list[int] = list(range(10))  # 0..9
RESNET_SEEDS: list[int] = list(range(5))   # 0..4
BOOTSTRAP_SEED: int = 12345
TSNE_SEED: int = 0

RANDOM_TEST_SIZE: int = 4050
RANDOM_VAL_SIZE: int = 4050
EXPECTED_TEST_VAL_CLASS_COUNTS: dict[str, int] = {
    sinif: adet * 15 // 100 for sinif, adet in EXPECTED_CLASS_COUNTS.items()
}

GEO_MAX_UNMATCHED_RATIO: float = 0.01
GEO_GRID_DEG: float = 0.5
GEO_TARGET_RATIO: float = 0.15
GEO_MIN_TEST_PER_CLASS: int = 50
GEO_MIN_REST_PER_CLASS: int = 150
GEO_MIN_VAL_PER_CLASS: int = 50
GEO_MIN_TRAIN_PER_CLASS: int = 100
GEO_VAL_SEED_STEP: int = 100
GEO_MAX_RETRIES: int = 50

FEWSHOT_SHOTS: list[int] = [1, 5, 10, 100]

print(f"IS_KAGGLE      : {IS_KAGGLE}")
print(f"ALLOW_DOWNLOAD : {ALLOW_DOWNLOAD}")
print(f"ROOT_DIR       : {ROOT_DIR}")
print(f"SPLITS_DIR     : {SPLITS_DIR}")

# %% [markdown]
# ## 1. Veri seti
#
# Bu bölümde `PROTOCOL.md` Bölüm 3.1–3.6 kapsamındaki adımlar uygulanır:
# 1. Zenodo (`DOI: 10.5281/zenodo.7711810`) kaydından lisans bilgisinin okunması, `EuroSAT_RGB.zip` ve `EuroSAT_MS.zip` dosyalarının indirilmesi ve MD5 doğrulaması.
# 2. Zip içi klasör yapısının varsayımsız tespiti, sınıf sayılarının doğrulanması, `0–26999` kanonik indeks tablosunun (`splits/index.csv`) ve sıkıştırılmamış uint8 görüntü önbelleğinin (`cache/eurosat_rgb_uint8.npy`) oluşturulması, sınıf başına ilk görüntülerle `figures/ornek_goruntuler.png` ızgarasının çizilmesi.
# 3. Sabit test setli (%15) ve 10 tohumlu tabakalı **rastgele bölme** (`splits/random_test.json`, `splits/random_seed{0..9}.json`).
# 4. `EuroSAT_MS.zip` diske açılmadan `rasterio` `zip://` yoluyla GeoTIFF başlıklarından WGS84 merkez koordinatlarının okunması (`splits/geo_coords.csv`) ve `0,5°` ızgara tabanlı **coğrafi bölme** (`splits/geo_test.json`, `splits/geo_seed{0..9}.json`).
# 5. Her iki bölme türü ve 10 tohum için iç içe (`1 ⊂ 5 ⊂ 10 ⊂ 100`) **few-shot örnek seçimi** (`splits/fewshot_{random|geo}_seed{0..9}.json`) ve özet `splits/manifest.json` kaydı.

# %%
# 1.1 Zenodo meta veri sorgusu, lisans bildirimi, önbellekli indirme ve MD5 doğrulaması


def compute_md5(file_path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Verilen dosyanın MD5 özetini bellek dostu bloklar halinde hesaplar."""
    md5_hasher = hashlib.md5()
    with file_path.open("rb") as f:
        while True:
            blok = f.read(chunk_size)
            if not blok:
                break
            md5_hasher.update(blok)
    return md5_hasher.hexdigest()


def download_file_stream(url: str, target_path: Path, expected_md5: str) -> str:
    """Dosyayı geçici .part uzantısıyla indirir, MD5 doğrulamasından geçerse hedef yola taşır."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    gecici_yol = target_path.with_suffix(target_path.suffix + ".part")

    with requests.get(url, stream=True, timeout=60) as yanit:
        yanit.raise_for_status()
        toplam_boyut = int(yanit.headers.get("content-length", 0))
        with gecici_yol.open("wb") as cikti, tqdm(
            total=toplam_boyut,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=f"İndiriliyor: {target_path.name}",
        ) as ilerleme:
            for parca in yanit.iter_content(chunk_size=1024 * 1024):
                if parca:
                    cikti.write(parca)
                    ilerleme.update(len(parca))

    hesaplanan_md5 = compute_md5(gecici_yol)
    if hesaplanan_md5 != expected_md5:
        gecici_yol.unlink(missing_ok=True)
        raise RuntimeError(
            f"{target_path.name} için MD5 uyuşmazlığı! "
            f"Beklenen: {expected_md5}, Hesaplanan: {hesaplanan_md5}"
        )
    gecici_yol.replace(target_path)
    return hesaplanan_md5


def fetch_zenodo_and_prepare_zips(
    api_url: str,
    expected_md5: Mapping[str, str],
    data_dir: Path,
    allow_download: bool,
) -> dict[str, Any]:
    """Zenodo kaydını doğrular, gerekiyorsa zip dosyalarını indirir ve MD5 özetlerini kontrol eder."""
    sonuc: dict[str, Any] = {
        "doi": ZENODO_DOI,
        "license_id": None,
        "title": None,
        "version": None,
        "verified_md5": {},
        "zips_available": False,
    }

    yerel_eksik = [ad for ad in expected_md5 if not (data_dir / ad).is_file()]

    if not yerel_eksik:
        print("Ham zip arşivleri diskte mevcut; MD5 özetleri doğrulanıyor...")
        for dosya_adi, beklenen in expected_md5.items():
            gercek = compute_md5(data_dir / dosya_adi)
            print(f"  {dosya_adi}: md5={gercek} (beklenen={beklenen})")
            if gercek != beklenen:
                raise RuntimeError(
                    f"Diskteki {dosya_adi} dosyasının MD5 değeri beklenenle uyuşmuyor! "
                    f"Beklenen: {beklenen}, Hesaplanan: {gercek}"
                )
            sonuc["verified_md5"][dosya_adi] = gercek
        sonuc["zips_available"] = True

    if allow_download:
        yanit = requests.get(api_url, timeout=30)
        yanit.raise_for_status()
        kayit = yanit.json()
        meta = kayit.get("metadata", {})
        lisans_bilgisi = meta.get("license", {})
        sonuc["license_id"] = lisans_bilgisi.get("id", "bilinmiyor")
        sonuc["title"] = meta.get("title", "EuroSAT")
        sonuc["version"] = meta.get("version", "bilinmiyor")

        print("=== Zenodo Kayıt ve Lisans Bilgisi ===")
        print(f"  Başlık  : {sonuc['title']}")
        print(f"  DOI     : {ZENODO_DOI} (Sürüm: {sonuc['version']})")
        print(
            f"  Lisans  : {sonuc['license_id']} "
            "(Ayrıca Copernicus Sentinel veri kullanım koşulları geçerlidir.)"
        )

        zenodo_dosyalari = {d["key"]: d for d in kayit.get("files", [])}
        for dosya_adi, beklenen in expected_md5.items():
            if dosya_adi not in zenodo_dosyalari:
                raise RuntimeError(f"Zenodo kaydında beklenen dosya bulunamadı: {dosya_adi}")
            zenodo_checksum = zenodo_dosyalari[dosya_adi].get("checksum", "")
            if zenodo_checksum.startswith("md5:"):
                zenodo_md5 = zenodo_checksum.split("md5:", 1)[1]
                if zenodo_md5 != beklenen:
                    raise RuntimeError(
                        f"Zenodo API MD5 değeri protokolle uyuşmuyor ({dosya_adi}): "
                        f"Zenodo={zenodo_md5}, Protokol={beklenen}"
                    )

            hedef_yol = data_dir / dosya_adi
            if not hedef_yol.is_file():
                indirme_url = zenodo_dosyalari[dosya_adi]["links"]["self"]
                gercek = download_file_stream(indirme_url, hedef_yol, beklenen)
                print(f"  İndirildi ve doğrulandı -> {dosya_adi}: md5={gercek}")
                sonuc["verified_md5"][dosya_adi] = gercek

        sonuc["zips_available"] = True
    elif yerel_eksik:
        if MANIFEST_PATH.is_file():
            kayitli_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            sonuc["license_id"] = kayitli_manifest.get("zenodo_license")
            print(
                f"ALLOW_DOWNLOAD=False; Zenodo lisans bilgisi manifest.json'dan okundu: "
                f"{sonuc['license_id']}"
            )
        else:
            print(
                "BİLGİ: ALLOW_DOWNLOAD=False ve ham zip dosyaları yerel diskte bulunmuyor.\n"
                "Veri indirme atlandı; kayıtlı splits/ dosyaları varsa yüklenecek, "
                "yoksa yalnızca sentetik birim testleri çalıştırılacaktır."
            )

    return sonuc


ZENODO_STATUS = fetch_zenodo_and_prepare_zips(
    api_url=ZENODO_API_URL,
    expected_md5=EXPECTED_MD5,
    data_dir=DATA_DIR,
    allow_download=ALLOW_DOWNLOAD,
)

# %%
# 1.2 Zip içi klasör yapısının varsayımsız tespiti, kanonik indeks (splits/index.csv) ve RGB uint8 önbelleği


def inspect_zip_images(
    zip_path: Path,
    valid_exts: tuple[str, ...],
    expected_classes: Sequence[str],
) -> list[str]:
    """Zip arşivini diske açmadan iç yapısını inceler, sınıf klasörlerini doğrular ve görüntü yollarını döndürür."""
    goruntu_yollari: list[str] = []
    diger_girdiler: list[str] = []
    kok_onekler: set[str] = set()
    bulunan_siniflar: set[str] = set()
    kucuk_uzantilar = tuple(u.lower() for u in valid_exts)

    with zipfile.ZipFile(zip_path, "r") as zf:
        for bilgi in zf.infolist():
            if bilgi.is_dir():
                continue
            ic_yol = bilgi.filename
            parcalar = PurePosixPath(ic_yol).parts
            uzanti = PurePosixPath(ic_yol).suffix.lower()

            if uzanti not in kucuk_uzantilar:
                diger_girdiler.append(ic_yol)
                continue

            if len(parcalar) < 2:
                raise RuntimeError(
                    f"{zip_path.name} içinde sınıf alt klasörü olmayan görüntü tespit edildi: {ic_yol}"
                )

            sinif_klasoru = parcalar[-2]
            kok_onek = "/".join(parcalar[:-2])
            bulunan_siniflar.add(sinif_klasoru)
            kok_onekler.add(kok_onek if kok_onek else "<arşiv_kökü>")
            goruntu_yollari.append(ic_yol)

    beklenen_kume = set(expected_classes)
    if bulunan_siniflar != beklenen_kume:
        eksik = sorted(beklenen_kume - bulunan_siniflar)
        fazla = sorted(bulunan_siniflar - beklenen_kume)
        raise AssertionError(
            f"{zip_path.name} içindeki sınıf klasörleri protokolle uyuşmuyor! "
            f"Eksik: {eksik}, Beklenmeyen: {fazla}"
        )

    print(f"=== {zip_path.name} İç Yapı Özeti ===")
    print(f"  Tespit edilen kök önek(ler) : {sorted(kok_onekler)}")
    print(f"  Sınıf alt klasörü sayısı    : {len(bulunan_siniflar)}")
    print(f"  Geçerli görüntü sayısı      : {len(goruntu_yollari)}")
    if diger_girdiler:
        print(
            f"  Görüntü dışı girdi sayısı   : {len(diger_girdiler)} "
            f"(ilk 5: {diger_girdiler[:5]})"
        )

    return goruntu_yollari


def build_canonical_index(
    rel_paths: Sequence[str],
    class_names: Sequence[str],
    expected_counts: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """
    Göreli görüntü yollarından kanonik sıralı (önce etiket 0->9, sonra dosya numarası artan)
    indeks tablosunu oluşturan saf fonksiyon (PROTOCOL.md 3.1 ve 3.2).
    """
    sinif_etiket_haritasi = {ad: idx for idx, ad in enumerate(class_names)}
    kayitlar: list[tuple[int, int, str, str, str]] = []
    gorulen_dosya_adlari: set[str] = set()

    for ham_yol in rel_paths:
        posix_yol = PurePosixPath(ham_yol)
        if len(posix_yol.parts) < 2:
            raise ValueError(f"Geçersiz göreli görüntü yolu (sınıf klasörü yok): {ham_yol}")

        dosya_adi = posix_yol.name
        govde = posix_yol.stem
        ust_klasor = posix_yol.parts[-2]

        if ust_klasor not in sinif_etiket_haritasi:
            raise ValueError(f"Tanımsız sınıf klasörü: '{ust_klasor}' ({ham_yol})")

        beklenen_onek = f"{ust_klasor}_"
        if not govde.startswith(beklenen_onek):
            raise ValueError(
                f"Dosya adı sınıf önekiyle başlamıyor: '{dosya_adi}' ('{beklenen_onek}<sayı>' bekleniyordu)"
            )

        sayi_metni = govde[len(beklenen_onek) :]
        if not sayi_metni.isdigit():
            raise ValueError(f"Dosya adındaki sıra numarası sayısal değil: '{dosya_adi}'")

        if dosya_adi in gorulen_dosya_adlari:
            raise ValueError(f"Tekrarlanan dosya adı tespit edildi: '{dosya_adi}'")
        gorulen_dosya_adlari.add(dosya_adi)

        etiket = sinif_etiket_haritasi[ust_klasor]
        dosya_no = int(sayi_metni)
        kayitlar.append((etiket, dosya_no, posix_yol.as_posix(), dosya_adi, ust_klasor))

    # Önce etiket (0->9), sonra dosya adındaki sayısal numara artan sırada sıralanır
    kayitlar.sort(key=lambda satir: (satir[0], satir[1]))

    df = pd.DataFrame(
        [
            {
                "index": kanonik_idx,
                "rel_path": rel_path,
                "filename": filename,
                "class_name": class_name,
                "label": label,
            }
            for kanonik_idx, (label, _dosya_no, rel_path, filename, class_name) in enumerate(kayitlar)
        ]
    )

    if expected_counts is not None:
        gercek_sayilar = df["class_name"].value_counts().to_dict()
        for sinif_adi in class_names:
            gercek_adet = int(gercek_sayilar.get(sinif_adi, 0))
            beklenen_adet = int(expected_counts[sinif_adi])
            assert gercek_adet == beklenen_adet, (
                f"{sinif_adi} görüntü sayısı uyuşmuyor: beklenen={beklenen_adet}, gerçek={gercek_adet}"
            )
        assert len(df) == sum(expected_counts.values()), "Toplam görüntü sayısı beklenenle uyuşmuyor."

    return df


def build_or_load_rgb_cache(
    rgb_zip_path: Path,
    index_df: pd.DataFrame,
    cache_path: Path,
) -> np.ndarray | None:
    """RGB görüntülerini zip açılmadan kanonik sırayla okuyup uint8 (27000x64x64x3) olarak önbelleğe alır."""
    if cache_path.is_file():
        arr = np.load(cache_path)
        assert arr.shape == (len(index_df), *IMAGE_SHAPE), f"Bozuk önbellek şekli: {arr.shape}"
        assert arr.dtype == np.uint8, f"Bozuk önbellek veri tipi: {arr.dtype}"
        print(f"RGB uint8 önbelleği diskten yüklendi: {cache_path} {arr.shape}")
        return arr

    if not rgb_zip_path.is_file():
        print("BİLGİ: RGB zip dosyası ve görüntü önbelleği diskte yok; uint8 önbellek adımı atlandı.")
        return None

    arr = np.empty((len(index_df), *IMAGE_SHAPE), dtype=np.uint8)
    with zipfile.ZipFile(rgb_zip_path, "r") as zf:
        for satir in tqdm(
            index_df.itertuples(index=False),
            total=len(index_df),
            desc="RGB görüntüleri kanonik sırayla önbelleğe yazılıyor",
        ):
            ham_bayt = zf.read(satir.rel_path)
            with Image.open(io.BytesIO(ham_bayt)) as img:
                rgb_img = img.convert("RGB")
                piksel = np.array(rgb_img, dtype=np.uint8)
            if piksel.shape != IMAGE_SHAPE:
                raise RuntimeError(
                    f"Beklenmeyen görüntü boyutu ({satir.rel_path}): {piksel.shape}, beklenen: {IMAGE_SHAPE}"
                )
            arr[int(satir.index)] = piksel

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    gecici_npy = cache_path.with_name(cache_path.stem + "_tmp.npy")
    np.save(gecici_npy, arr)
    gecici_npy.replace(cache_path)
    print(f"RGB uint8 önbelleği kaydedildi: {cache_path} {arr.shape}")
    return arr


INDEX_DF: pd.DataFrame | None = None
RGB_UINT8: np.ndarray | None = None

if INDEX_CSV_PATH.is_file():
    INDEX_DF = pd.read_csv(INDEX_CSV_PATH)
    print(f"Kanonik indeks tablosu diskten yüklendi: {INDEX_CSV_PATH} ({len(INDEX_DF)} satır)")
elif RGB_ZIP_PATH.is_file():
    _rgb_yollari = inspect_zip_images(
        zip_path=RGB_ZIP_PATH,
        valid_exts=(".jpg", ".jpeg"),
        expected_classes=CLASS_NAMES,
    )
    INDEX_DF = build_canonical_index(
        rel_paths=_rgb_yollari,
        class_names=CLASS_NAMES,
        expected_counts=EXPECTED_CLASS_COUNTS,
    )
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_DF.to_csv(INDEX_CSV_PATH, index=False)
    print(f"Kanonik indeks tablosu oluşturuldu ve kaydedildi: {INDEX_CSV_PATH}")
else:
    print("BİLGİ: index.csv ve EuroSAT_RGB.zip bulunamadı; kanonik indeks oluşturma atlandı.")

if INDEX_DF is not None:
    RGB_UINT8 = build_or_load_rgb_cache(
        rgb_zip_path=RGB_ZIP_PATH,
        index_df=INDEX_DF,
        cache_path=RGB_CACHE_PATH,
    )

# %%
# 1.3 Sınıf dağılımı özeti ve her sınıftan kanonik ilk görüntüyle örnek ızgara (figures/ornek_goruntuler.png)


def save_and_show_sample_grid(
    index_df: pd.DataFrame,
    rgb_uint8: np.ndarray,
    fig_path: Path,
) -> None:
    """10 sınıftan kanonik sıradaki ilk görüntüleri 2x5 ızgarada çizer ve PNG olarak kaydeder."""
    fig, eksenler = plt.subplots(2, 5, figsize=(15, 6.5))
    ilk_satirlar = index_df.sort_values("index").groupby("label", sort=True).first().reset_index()

    for eksen, satir in zip(eksenler.flat, ilk_satirlar.itertuples(index=False)):
        eksen.imshow(rgb_uint8[int(satir.index)])
        eksen.set_title(
            f"{satir.label}: {satir.class_name}\n({satir.filename}, idx={satir.index})",
            fontsize=9,
        )
        eksen.axis("off")

    fig.suptitle("EuroSAT RGB — Sınıf Başına Kanonik İlk Örnek Görüntüler (64×64)", fontsize=12)
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Örnek görüntüler ızgarası kaydedildi: {fig_path}")


if INDEX_DF is not None:
    _sinif_ozeti = (
        INDEX_DF.groupby(["label", "class_name"], as_index=False)
        .agg(
            goruntu_sayisi=("index", "count"),
            ilk_indeks=("index", "min"),
            son_indeks=("index", "max"),
        )
    )
    print("=== EuroSAT Kanonik Sınıf Dağılımı ===")
    print(_sinif_ozeti.to_string(index=False))

    if RGB_UINT8 is not None:
        save_and_show_sample_grid(INDEX_DF, RGB_UINT8, SAMPLE_FIG_PATH)

# %%
# 1.4 Rastgele bölme saf fonksiyonları ve splits/random_*.json üretimi (PROTOCOL.md 3.3)


def make_random_test_split(
    indices: np.ndarray,
    labels: np.ndarray,
    test_size: int = 4050,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Kanonik artan sıradaki indekslerden sabit tabakalı test kümesini ayırır (PROTOCOL.md 3.3.1).
    Döndürülen (rest_idx, test_idx) dizilerinin ikisi de artan sıradadır.
    """
    idx_arr = np.asarray(indices, dtype=np.int64)
    lbl_arr = np.asarray(labels, dtype=np.int64)
    assert idx_arr.ndim == 1 and lbl_arr.ndim == 1 and len(idx_arr) == len(lbl_arr)
    assert np.all(idx_arr[:-1] < idx_arr[1:]), "Girdi indeksleri kesin artan kanonik sırada olmalıdır."

    rest_idx, test_idx = train_test_split(
        idx_arr,
        test_size=test_size,
        stratify=lbl_arr,
        random_state=random_state,
    )
    return np.sort(rest_idx), np.sort(test_idx)


def make_random_train_val_split(
    rest_indices: np.ndarray,
    rest_labels: np.ndarray,
    val_size: int = 4050,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sabit test seti dışındaki kalan indekslerden tohum başına tabakalı eğitim/doğrulama
    kümelerini ayırır (PROTOCOL.md 3.3.2). Döndürülen (train_idx, val_idx) artan sıradadır.
    """
    rest_arr = np.asarray(rest_indices, dtype=np.int64)
    lbl_arr = np.asarray(rest_labels, dtype=np.int64)
    assert rest_arr.ndim == 1 and lbl_arr.ndim == 1 and len(rest_arr) == len(lbl_arr)
    assert np.all(rest_arr[:-1] < rest_arr[1:]), "Kalan indeksler kesin artan kanonik sırada olmalıdır."

    train_idx, val_idx = train_test_split(
        rest_arr,
        test_size=val_size,
        stratify=lbl_arr,
        random_state=seed,
    )
    return np.sort(train_idx), np.sort(val_idx)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Sözlüğü UTF-8 JSON olarak atomik biçimde kaydeder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    gecici = path.with_suffix(".json.tmp")
    gecici.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    gecici.replace(path)


RANDOM_TEST_IDX: np.ndarray | None = None
RANDOM_SPLITS: dict[int, dict[str, np.ndarray]] = {}

if INDEX_DF is not None:
    _all_idx = INDEX_DF["index"].to_numpy(dtype=np.int64)
    _all_labels = INDEX_DF["label"].to_numpy(dtype=np.int64)

    _tum_random_dosyalar_var = RANDOM_TEST_PATH.is_file() and all(
        (SPLITS_DIR / f"random_seed{s}.json").is_file() for s in FROZEN_SEEDS
    )

    if _tum_random_dosyalar_var:
        RANDOM_TEST_IDX = np.asarray(
            json.loads(RANDOM_TEST_PATH.read_text(encoding="utf-8"))["test"],
            dtype=np.int64,
        )
        for _s in FROZEN_SEEDS:
            _icerik = json.loads((SPLITS_DIR / f"random_seed{_s}.json").read_text(encoding="utf-8"))
            RANDOM_SPLITS[_s] = {
                "train": np.asarray(_icerik["train"], dtype=np.int64),
                "val": np.asarray(_icerik["val"], dtype=np.int64),
            }
        print(f"Rastgele bölme dosyaları diskten yüklendi ({len(FROZEN_SEEDS)} seed + sabit test).")
    else:
        _rest_idx, RANDOM_TEST_IDX = make_random_test_split(
            indices=_all_idx,
            labels=_all_labels,
            test_size=RANDOM_TEST_SIZE,
            random_state=TEST_SEED,
        )
        _write_json(RANDOM_TEST_PATH, {"test": RANDOM_TEST_IDX.tolist()})

        _rest_labels = _all_labels[_rest_idx]
        for _s in FROZEN_SEEDS:
            _tr_idx, _va_idx = make_random_train_val_split(
                rest_indices=_rest_idx,
                rest_labels=_rest_labels,
                val_size=RANDOM_VAL_SIZE,
                seed=_s,
            )
            RANDOM_SPLITS[_s] = {"train": _tr_idx, "val": _va_idx}
            _write_json(
                SPLITS_DIR / f"random_seed{_s}.json",
                {"train": _tr_idx.tolist(), "val": _va_idx.tolist()},
            )
        print(f"Rastgele bölme dosyaları üretildi ve kaydedildi: {SPLITS_DIR}")

    # Seed 0 için küme bazında sınıf dağılımı raporu
    _rnd_tablo = pd.DataFrame(
        {
            "Sınıf": CLASS_NAMES,
            "Eğitim (seed 0)": np.bincount(_all_labels[RANDOM_SPLITS[0]["train"]], minlength=10),
            "Doğrulama (seed 0)": np.bincount(_all_labels[RANDOM_SPLITS[0]["val"]], minlength=10),
            "Test (sabit)": np.bincount(_all_labels[RANDOM_TEST_IDX], minlength=10),
        }
    )
    print("\n=== Rastgele Bölme Sınıf Dağılımı ===")
    print(_rnd_tablo.to_string(index=False))

# %%
# 1.5 EuroSAT_MS.zip başlıklarından WGS84 merkez koordinatı okuma ve RGB-MS eşleştirme (PROTOCOL.md 3.4.1-3.4.3)


def assign_geo_blocks(
    lats: np.ndarray,
    lons: np.ndarray,
    grid_deg: float = 0.5,
) -> np.ndarray:
    """
    Enlem ve boylam dizilerini grid_deg (0,5 derece) ızgaraya bölerek
    (floor(lat / grid_deg), floor(lon / grid_deg)) tamsayı blok kimliklerini döndüren saf fonksiyon.
    """
    lat_arr = np.asarray(lats, dtype=np.float64)
    lon_arr = np.asarray(lons, dtype=np.float64)
    assert lat_arr.ndim == 1 and lon_arr.ndim == 1 and len(lat_arr) == len(lon_arr)
    assert grid_deg > 0.0, "Izgara boyutu pozitif olmalıdır."
    assert np.all(np.isfinite(lat_arr)) and np.all(np.isfinite(lon_arr)), "Koordinatlar sonlu olmalıdır."

    block_lat = np.floor(lat_arr / grid_deg).astype(np.int64)
    block_lon = np.floor(lon_arr / grid_deg).astype(np.int64)
    return np.column_stack([block_lat, block_lon])


def read_ms_zip_wgs84_coords(
    ms_zip_path: Path,
    ms_rel_paths: Sequence[str],
) -> tuple[dict[str, tuple[float, float]], dict[str, str]]:
    """
    EuroSAT_MS.zip dosyasını diske açmadan rasterio zip:// yoluyla her GeoTIFF'in yalnızca
    CRS ve affine transform başlığını okur; görüntü merkezini WGS84 (lat, lon) koordinatına çevirir.
    """
    import pyproj
    import rasterio

    posix_zip = ms_zip_path.resolve().as_posix()
    zip_uri_onek = f"zip://{posix_zip}" if posix_zip.startswith("/") else f"zip:///{posix_zip}"

    koordinatlar: dict[str, tuple[float, float]] = {}
    okuma_hatalari: dict[str, str] = {}
    crs_donusturuculer: dict[str, pyproj.Transformer] = {}

    # GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR' her dosyada tüm zip dizininin tekrar taranmasını önler
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        for ic_yol in tqdm(ms_rel_paths, desc="MS GeoTIFF başlıklarından koordinat okunuyor"):
            govde = PurePosixPath(ic_yol).stem
            if govde in koordinatlar or govde in okuma_hatalari:
                raise RuntimeError(f"EuroSAT_MS.zip içinde tekrarlanan dosya gövdesi: {govde}")

            vsi_uri = f"{zip_uri_onek}!{ic_yol.lstrip('/')}"
            try:
                with rasterio.open(vsi_uri) as src:
                    if src.crs is None:
                        raise ValueError("CRS başlık bilgisi boş")
                    # Görüntünün tam geometrik merkezi: piksel köşesi (width/2, height/2)
                    x_merkez, y_merkez = src.transform * (src.width / 2.0, src.height / 2.0)
                    crs_anahtar = src.crs.to_wkt()
                    if crs_anahtar not in crs_donusturuculer:
                        crs_donusturuculer[crs_anahtar] = pyproj.Transformer.from_crs(
                            src.crs, "EPSG:4326", always_xy=True
                        )
                    lon, lat = crs_donusturuculer[crs_anahtar].transform(x_merkez, y_merkez)
                    if not (
                        math.isfinite(lat)
                        and math.isfinite(lon)
                        and -90.0 <= lat <= 90.0
                        and -180.0 <= lon <= 180.0
                    ):
                        raise ValueError(f"Geçersiz WGS84 koordinatı: lat={lat}, lon={lon}")
                    koordinatlar[govde] = (float(lat), float(lon))
            except Exception as hata:  # Okunamayan tekil dosyalar kaydedilir ve %1 kuralıyla denetlenir
                okuma_hatalari[govde] = str(hata)

    return koordinatlar, okuma_hatalari


def match_rgb_ms_coords(
    indices: np.ndarray,
    filenames: Sequence[str],
    ms_coords: Mapping[str, tuple[float, float]],
    grid_deg: float = 0.5,
    max_unmatched_ratio: float = 0.01,
) -> pd.DataFrame:
    """
    Kanonik sıradaki RGB dosya adlarını uzantısız gövde (stem) üzerinden MS koordinatlarıyla
    eşleştiren saf fonksiyon (PROTOCOL.md 3.4.2-3.4.3). Eşleşmeyen oranı eşiği aşarsa çalışmayı durdurur.
    """
    idx_arr = np.asarray(indices, dtype=np.int64)
    assert len(idx_arr) == len(filenames), "indices ve filenames uzunlukları eşit olmalıdır."

    n = len(idx_arr)
    matched = np.zeros(n, dtype=bool)
    lats = np.full(n, np.nan, dtype=np.float64)
    lons = np.full(n, np.nan, dtype=np.float64)

    for i, dosya_adi in enumerate(filenames):
        govde = PurePosixPath(dosya_adi).stem
        if govde in ms_coords:
            lat, lon = ms_coords[govde]
            if math.isfinite(lat) and math.isfinite(lon):
                matched[i] = True
                lats[i] = float(lat)
                lons[i] = float(lon)

    eslesmeyen_sayisi = int(n - np.sum(matched))
    eslesmeyen_orani = eslesmeyen_sayisi / max(n, 1)
    if eslesmeyen_orani > max_unmatched_ratio:
        raise RuntimeError(
            f"RGB-MS eşleşmeyen/okunamayan görüntü oranı %1 sınırını aştı: "
            f"{eslesmeyen_sayisi}/{n} ({eslesmeyen_orani:.2%}). Çalışma durduruldu."
        )

    block_lat_col = pd.array([pd.NA] * n, dtype="Int64")
    block_lon_col = pd.array([pd.NA] * n, dtype="Int64")

    if np.any(matched):
        bloklar = assign_geo_blocks(lats[matched], lons[matched], grid_deg=grid_deg)
        eslesen_konumlar = np.flatnonzero(matched)
        block_lat_col[eslesen_konumlar] = bloklar[:, 0]
        block_lon_col[eslesen_konumlar] = bloklar[:, 1]

    return pd.DataFrame(
        {
            "index": idx_arr,
            "filename": list(filenames),
            "matched": matched,
            "lat": lats,
            "lon": lons,
            "block_lat": block_lat_col,
            "block_lon": block_lon_col,
        }
    )


GEO_COORDS_DF: pd.DataFrame | None = None

if GEO_COORDS_CSV_PATH.is_file():
    GEO_COORDS_DF = pd.read_csv(
        GEO_COORDS_CSV_PATH,
        dtype={
            "index": np.int64,
            "filename": str,
            "matched": bool,
            "lat": np.float64,
            "lon": np.float64,
            "block_lat": "Int64",
            "block_lon": "Int64",
        },
    )
    print(f"Coğrafi koordinat tablosu diskten yüklendi: {GEO_COORDS_CSV_PATH} ({len(GEO_COORDS_DF)} satır)")
elif INDEX_DF is not None and MS_ZIP_PATH.is_file():
    _ms_yollari = inspect_zip_images(
        zip_path=MS_ZIP_PATH,
        valid_exts=(".tif", ".tiff"),
        expected_classes=CLASS_NAMES,
    )
    _ms_koordinatlar, _ms_hatalar = read_ms_zip_wgs84_coords(MS_ZIP_PATH, _ms_yollari)
    if _ms_hatalar:
        print(f"  Koordinatı okunamayan MS dosya sayısı: {len(_ms_hatalar)}")

    GEO_COORDS_DF = match_rgb_ms_coords(
        indices=INDEX_DF["index"].to_numpy(dtype=np.int64),
        filenames=INDEX_DF["filename"].tolist(),
        ms_coords=_ms_koordinatlar,
        grid_deg=GEO_GRID_DEG,
        max_unmatched_ratio=GEO_MAX_UNMATCHED_RATIO,
    )
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    GEO_COORDS_DF.to_csv(GEO_COORDS_CSV_PATH, index=False)
    print(f"Coğrafi koordinat tablosu oluşturuldu ve kaydedildi: {GEO_COORDS_CSV_PATH}")
else:
    print("BİLGİ: geo_coords.csv ve EuroSAT_MS.zip bulunamadı; coğrafi koordinat okuma atlandı.")

if GEO_COORDS_DF is not None:
    _eslesen_adet = int(GEO_COORDS_DF["matched"].sum())
    _cikarilan_adet = int(len(GEO_COORDS_DF) - _eslesen_adet)
    print(
        f"RGB ↔ MS eşleşme özeti: eşleşen={_eslesen_adet}, "
        f"E4'ten çıkarılan={_cikarilan_adet} ({_cikarilan_adet / len(GEO_COORDS_DF):.4%})"
    )

# %%
# 1.6 Coğrafi bölme saf fonksiyonları ve splits/geo_*.json üretimi (PROTOCOL.md 3.4.4-3.4.8)


def _group_positions_by_sorted_blocks(
    blocks: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """
    (M, 2) boyutlu blok kimliklerini (block_lat, block_lon) artan sırayla tekilleştirir
    ve her bloğa düşen örnek konum dizilerini döndürür.
    """
    assert blocks.ndim == 2 and blocks.shape[1] == 2
    harita: dict[tuple[int, int], list[int]] = {}
    for konum, (b_lat, b_lon) in enumerate(blocks.tolist()):
        anahtar = (int(b_lat), int(b_lon))
        harita.setdefault(anahtar, []).append(konum)

    sirali_anahtarlar = sorted(harita.keys())
    sirali_blok_dizisi = np.asarray(sirali_anahtarlar, dtype=np.int64)
    konum_listeleri = [np.asarray(harita[k], dtype=np.int64) for k in sirali_anahtarlar]
    return sirali_blok_dizisi, konum_listeleri


def _select_blocks_until_quota(
    sorted_blocks: np.ndarray,
    block_positions: Sequence[np.ndarray],
    min_target_count: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sıralı blok kimliklerini default_rng(seed).permutation ile karıştırır ve seçilen toplam görüntü
    sayısı ilk kez min_target_count değerine ulaştığında veya geçtiğinde durur.
    Döndürülen: (secilen_konumlar, kalan_konumlar).
    """
    blok_haritasi = {
        (int(b_lat), int(b_lon)): pos
        for (b_lat, b_lon), pos in zip(sorted_blocks.tolist(), block_positions)
    }
    karisik_bloklar = np.random.default_rng(seed).permutation(sorted_blocks)

    secilen_parcalar: list[np.ndarray] = []
    kalan_parcalar: list[np.ndarray] = []
    birikimli_sayi = 0
    hedefe_ulasildi = False

    for b_lat, b_lon in karisik_bloklar.tolist():
        pos = blok_haritasi[(int(b_lat), int(b_lon))]
        if not hedefe_ulasildi:
            secilen_parcalar.append(pos)
            birikimli_sayi += len(pos)
            if birikimli_sayi >= min_target_count:
                hedefe_ulasildi = True
        else:
            kalan_parcalar.append(pos)

    secilen = (
        np.concatenate(secilen_parcalar) if secilen_parcalar else np.empty(0, dtype=np.int64)
    )
    kalan = np.concatenate(kalan_parcalar) if kalan_parcalar else np.empty(0, dtype=np.int64)
    return secilen, kalan


def make_geo_test_split(
    indices: np.ndarray,
    labels: np.ndarray,
    blocks: np.ndarray,
    target_ratio: float = 0.15,
    start_seed: int = 42,
    min_test_per_class: int = 50,
    min_rest_per_class: int = 150,
    n_classes: int = 10,
    max_retries: int = 50,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    0,5 derece bloklarla sabit coğrafi test kümesini ayırır (PROTOCOL.md 3.4.4 ve 3.4.6).
    Testte sınıf başına >= 50 ve kalan kısımda sınıf başına >= 150 şartı sağlanmazsa
    start_seed, start_seed+1, ... sırasıyla en fazla max_retries kez dener.
    Döndürülen: (rest_idx_sorted, test_idx_sorted, used_seed).
    """
    idx_arr = np.asarray(indices, dtype=np.int64)
    lbl_arr = np.asarray(labels, dtype=np.int64)
    blk_arr = np.asarray(blocks, dtype=np.int64)
    assert len(idx_arr) == len(lbl_arr) == len(blk_arr) and len(idx_arr) > 0
    assert np.all(idx_arr[:-1] < idx_arr[1:]), "E4 indeksleri artan kanonik sırada olmalıdır."

    sirali_bloklar, blok_konumlari = _group_positions_by_sorted_blocks(blk_arr)
    hedef_alt_sinir = math.ceil(round(target_ratio * len(idx_arr), 9))

    for deneme in range(max_retries):
        aday_seed = start_seed + deneme
        test_pos, rest_pos = _select_blocks_until_quota(
            sorted_blocks=sirali_bloklar,
            block_positions=blok_konumlari,
            min_target_count=hedef_alt_sinir,
            seed=aday_seed,
        )
        if len(test_pos) == 0 or len(rest_pos) == 0:
            continue

        test_dagilim = np.bincount(lbl_arr[test_pos], minlength=n_classes)
        rest_dagilim = np.bincount(lbl_arr[rest_pos], minlength=n_classes)
        if np.all(test_dagilim >= min_test_per_class) and np.all(rest_dagilim >= min_rest_per_class):
            return np.sort(idx_arr[rest_pos]), np.sort(idx_arr[test_pos]), aday_seed

    raise RuntimeError(
        f"Coğrafi test bölmesinde {max_retries} deneme sonunda ({start_seed}..{start_seed + max_retries - 1}) "
        f"sınıf kapsama kuralı (test>={min_test_per_class}, kalan>={min_rest_per_class}) sağlanamadı."
    )


def make_geo_train_val_split(
    rest_indices: np.ndarray,
    rest_labels: np.ndarray,
    rest_blocks: np.ndarray,
    total_e4_count: int,
    target_ratio: float = 0.15,
    seed: int = 0,
    seed_step: int = 100,
    min_val_per_class: int = 50,
    min_train_per_class: int = 100,
    n_classes: int = 10,
    max_retries: int = 50,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Kalan coğrafi bloklardan E4 toplamının %15'i hedefiyle doğrulama ve eğitim kümelerini ayırır
    (PROTOCOL.md 3.4.5 ve 3.4.6). Doğrulamada >= 50 ve eğitimde >= 100 şartı sağlanmazsa
    seed, seed+100, seed+200, ... sırasıyla en fazla max_retries kez dener.
    Döndürülen: (train_idx_sorted, val_idx_sorted, used_seed).
    """
    rest_arr = np.asarray(rest_indices, dtype=np.int64)
    lbl_arr = np.asarray(rest_labels, dtype=np.int64)
    blk_arr = np.asarray(rest_blocks, dtype=np.int64)
    assert len(rest_arr) == len(lbl_arr) == len(blk_arr) and len(rest_arr) > 0
    assert np.all(rest_arr[:-1] < rest_arr[1:]), "Kalan indeksler artan kanonik sırada olmalıdır."

    sirali_bloklar, blok_konumlari = _group_positions_by_sorted_blocks(blk_arr)
    hedef_alt_sinir = math.ceil(round(target_ratio * total_e4_count, 9))

    for deneme in range(max_retries):
        aday_seed = seed + deneme * seed_step
        val_pos, train_pos = _select_blocks_until_quota(
            sorted_blocks=sirali_bloklar,
            block_positions=blok_konumlari,
            min_target_count=hedef_alt_sinir,
            seed=aday_seed,
        )
        if len(val_pos) == 0 or len(train_pos) == 0:
            continue

        val_dagilim = np.bincount(lbl_arr[val_pos], minlength=n_classes)
        train_dagilim = np.bincount(lbl_arr[train_pos], minlength=n_classes)
        if np.all(val_dagilim >= min_val_per_class) and np.all(train_dagilim >= min_train_per_class):
            return np.sort(rest_arr[train_pos]), np.sort(rest_arr[val_pos]), aday_seed

    raise RuntimeError(
        f"Coğrafi eğitim/doğrulama bölmesinde seed={seed} için {max_retries} deneme sonunda "
        f"sınıf kapsama kuralı (val>={min_val_per_class}, train>={min_train_per_class}) sağlanamadı."
    )


GEO_TEST_INFO: dict[str, Any] | None = None
GEO_SPLITS: dict[int, dict[str, Any]] = {}

if INDEX_DF is not None and GEO_COORDS_DF is not None:
    _all_labels = INDEX_DF["label"].to_numpy(dtype=np.int64)
    _matched_mask = GEO_COORDS_DF["matched"].to_numpy(dtype=bool)
    _e4_idx = GEO_COORDS_DF.loc[_matched_mask, "index"].to_numpy(dtype=np.int64)
    _excluded_idx = GEO_COORDS_DF.loc[~_matched_mask, "index"].to_numpy(dtype=np.int64)
    _e4_blocks = np.column_stack(
        [
            GEO_COORDS_DF.loc[_matched_mask, "block_lat"].to_numpy(dtype=np.int64),
            GEO_COORDS_DF.loc[_matched_mask, "block_lon"].to_numpy(dtype=np.int64),
        ]
    )

    # Blok sayısı ve blok başına görüntü dağılımı raporu (PROTOCOL.md 3.4.3)
    _, _blok_konumlari = _group_positions_by_sorted_blocks(_e4_blocks)
    _blok_boyutlari = np.asarray([len(p) for p in _blok_konumlari], dtype=np.int64)
    print("=== Coğrafi Blok (0,5° × 0,5°) İstatistikleri ===")
    print(f"  Toplam benzersiz blok sayısı : {len(_blok_boyutlari)}")
    print(
        f"  Blok başına görüntü sayısı   : min={_blok_boyutlari.min()}, "
        f"Q1={np.percentile(_blok_boyutlari, 25):.1f}, "
        f"medyan={np.median(_blok_boyutlari):.1f}, "
        f"ortalama={_blok_boyutlari.mean():.1f}, "
        f"Q3={np.percentile(_blok_boyutlari, 75):.1f}, "
        f"maks={_blok_boyutlari.max()}"
    )

    _tum_geo_dosyalar_var = GEO_TEST_PATH.is_file() and all(
        (SPLITS_DIR / f"geo_seed{s}.json").is_file() for s in FROZEN_SEEDS
    )

    if _tum_geo_dosyalar_var:
        _geo_test_ham = json.loads(GEO_TEST_PATH.read_text(encoding="utf-8"))
        GEO_TEST_INFO = {
            "test": np.asarray(_geo_test_ham["test"], dtype=np.int64),
            "used_seed": int(_geo_test_ham["used_seed"]),
            "excluded": np.asarray(_geo_test_ham["excluded"], dtype=np.int64),
        }
        for _s in FROZEN_SEEDS:
            _icerik = json.loads((SPLITS_DIR / f"geo_seed{_s}.json").read_text(encoding="utf-8"))
            GEO_SPLITS[_s] = {
                "train": np.asarray(_icerik["train"], dtype=np.int64),
                "val": np.asarray(_icerik["val"], dtype=np.int64),
                "used_seed": int(_icerik["used_seed"]),
            }
        print(f"Coğrafi bölme dosyaları diskten yüklendi ({len(FROZEN_SEEDS)} seed + sabit test).")
    else:
        _geo_rest_idx, _geo_test_idx, _used_test_seed = make_geo_test_split(
            indices=_e4_idx,
            labels=_all_labels[_e4_idx],
            blocks=_e4_blocks,
            target_ratio=GEO_TARGET_RATIO,
            start_seed=TEST_SEED,
            min_test_per_class=GEO_MIN_TEST_PER_CLASS,
            min_rest_per_class=GEO_MIN_REST_PER_CLASS,
            n_classes=len(CLASS_NAMES),
            max_retries=GEO_MAX_RETRIES,
        )
        GEO_TEST_INFO = {
            "test": _geo_test_idx,
            "used_seed": _used_test_seed,
            "excluded": np.sort(_excluded_idx),
        }
        _write_json(
            GEO_TEST_PATH,
            {
                "test": _geo_test_idx.tolist(),
                "used_seed": int(_used_test_seed),
                "excluded": np.sort(_excluded_idx).tolist(),
            },
        )

        # Kalan indekslerin blok kimliklerini kanonik indeks üzerinden eşle
        _rest_blocks = np.column_stack(
            [
                GEO_COORDS_DF.loc[_geo_rest_idx, "block_lat"].to_numpy(dtype=np.int64),
                GEO_COORDS_DF.loc[_geo_rest_idx, "block_lon"].to_numpy(dtype=np.int64),
            ]
        )
        for _s in FROZEN_SEEDS:
            _g_tr, _g_va, _used_val_seed = make_geo_train_val_split(
                rest_indices=_geo_rest_idx,
                rest_labels=_all_labels[_geo_rest_idx],
                rest_blocks=_rest_blocks,
                total_e4_count=len(_e4_idx),
                target_ratio=GEO_TARGET_RATIO,
                seed=_s,
                seed_step=GEO_VAL_SEED_STEP,
                min_val_per_class=GEO_MIN_VAL_PER_CLASS,
                min_train_per_class=GEO_MIN_TRAIN_PER_CLASS,
                n_classes=len(CLASS_NAMES),
                max_retries=GEO_MAX_RETRIES,
            )
            GEO_SPLITS[_s] = {"train": _g_tr, "val": _g_va, "used_seed": _used_val_seed}
            _write_json(
                SPLITS_DIR / f"geo_seed{_s}.json",
                {
                    "train": _g_tr.tolist(),
                    "val": _g_va.tolist(),
                    "used_seed": int(_used_val_seed),
                },
            )
        print(f"Coğrafi bölme dosyaları üretildi ve kaydedildi: {SPLITS_DIR}")

    print(
        f"  Coğrafi test used_seed : {GEO_TEST_INFO['used_seed']} "
        f"(toplam test görüntüsü: {len(GEO_TEST_INFO['test'])})"
    )
    print(
        "  Coğrafi val used_seed  : "
        + ", ".join(f"s{_s}->{GEO_SPLITS[_s]['used_seed']}" for _s in FROZEN_SEEDS)
    )

    # Küme başına sınıf dağılım tablosu (PROTOCOL.md 3.4.8)
    _geo_tablo = pd.DataFrame(
        {
            "Sınıf": CLASS_NAMES,
            "Eğitim (seed 0)": np.bincount(_all_labels[GEO_SPLITS[0]["train"]], minlength=10),
            "Doğrulama (seed 0)": np.bincount(_all_labels[GEO_SPLITS[0]["val"]], minlength=10),
            "Test (sabit)": np.bincount(_all_labels[GEO_TEST_INFO["test"]], minlength=10),
        }
    )
    print("\n=== Coğrafi Bölme Sınıf Dağılımı (Seed 0 ve Sabit Test) ===")
    print(_geo_tablo.to_string(index=False))

# %%
# 1.7 İç içe few-shot örnek seçimi ve splits/manifest.json kaydı (PROTOCOL.md 3.5 ve 12)


def select_fewshot_indices(
    train_indices: np.ndarray,
    all_labels: np.ndarray,
    seed: int,
    shots: Sequence[int] = (1, 5, 10, 100),
    n_classes: int = 10,
) -> dict[str, np.ndarray]:
    """
    O tohumun eğitim kümesindeki her sınıfın indekslerini artan sıraya dizdikten sonra
    tek bir np.random.default_rng(seed) ile (sınıflar 0->9 sırasıyla) bir kez karıştırır;
    her K düzeyi için sınıf başına ilk K örneği seçip artan kanonik sırada döndürür (1 ⊂ 5 ⊂ 10 ⊂ 100).
    """
    train_sorted = np.sort(np.asarray(train_indices, dtype=np.int64))
    lbl_all = np.asarray(all_labels, dtype=np.int64)
    assert train_sorted.ndim == 1 and len(train_sorted) > 0
    assert np.all(train_sorted[:-1] < train_sorted[1:]), "Eğitim indeksleri tekil olmalıdır."

    sirali_shots = sorted(int(k) for k in shots)
    en_buyuk_k = max(sirali_shots)
    train_labels = lbl_all[train_sorted]

    rng = np.random.default_rng(seed)
    karisik_sinif_indeksleri: list[np.ndarray] = []

    for sinif in range(n_classes):
        sinif_idx = train_sorted[train_labels == sinif]
        if len(sinif_idx) < en_buyuk_k:
            raise ValueError(
                f"Sınıf {sinif} için eğitim kümesinde yeterli örnek yok: "
                f"mevcut={len(sinif_idx)}, gereken>={en_buyuk_k}"
            )
        karisik_sinif_indeksleri.append(rng.permutation(sinif_idx))

    sonuc: dict[str, np.ndarray] = {}
    for k in shots:
        secilen = np.concatenate([karisik_sinif_indeksleri[c][: int(k)] for c in range(n_classes)])
        sonuc[str(int(k))] = np.sort(secilen.astype(np.int64))
    return sonuc


FEWSHOT_RANDOM: dict[int, dict[str, np.ndarray]] = {}
FEWSHOT_GEO: dict[int, dict[str, np.ndarray]] = {}

if INDEX_DF is not None and RANDOM_SPLITS:
    _all_labels = INDEX_DF["label"].to_numpy(dtype=np.int64)
    for _s in FROZEN_SEEDS:
        _fs_rnd_yol = SPLITS_DIR / f"fewshot_random_seed{_s}.json"
        if _fs_rnd_yol.is_file():
            _ham = json.loads(_fs_rnd_yol.read_text(encoding="utf-8"))
            FEWSHOT_RANDOM[_s] = {k: np.asarray(v, dtype=np.int64) for k, v in _ham.items()}
        else:
            _secim = select_fewshot_indices(
                train_indices=RANDOM_SPLITS[_s]["train"],
                all_labels=_all_labels,
                seed=_s,
                shots=FEWSHOT_SHOTS,
                n_classes=len(CLASS_NAMES),
            )
            FEWSHOT_RANDOM[_s] = _secim
            _write_json(_fs_rnd_yol, {k: v.tolist() for k, v in _secim.items()})
    print(f"Rastgele bölme few-shot dosyaları hazır ({len(FEWSHOT_RANDOM)} seed).")

if INDEX_DF is not None and GEO_SPLITS:
    _all_labels = INDEX_DF["label"].to_numpy(dtype=np.int64)
    for _s in FROZEN_SEEDS:
        _fs_geo_yol = SPLITS_DIR / f"fewshot_geo_seed{_s}.json"
        if _fs_geo_yol.is_file():
            _ham = json.loads(_fs_geo_yol.read_text(encoding="utf-8"))
            FEWSHOT_GEO[_s] = {k: np.asarray(v, dtype=np.int64) for k, v in _ham.items()}
        else:
            _secim = select_fewshot_indices(
                train_indices=GEO_SPLITS[_s]["train"],
                all_labels=_all_labels,
                seed=_s,
                shots=FEWSHOT_SHOTS,
                n_classes=len(CLASS_NAMES),
            )
            FEWSHOT_GEO[_s] = _secim
            _write_json(_fs_geo_yol, {k: v.tolist() for k, v in _secim.items()})
    print(f"Coğrafi bölme few-shot dosyaları hazır ({len(FEWSHOT_GEO)} seed).")

# splits/manifest.json üretimi veya yüklenmesi
if (
    INDEX_DF is not None
    and RANDOM_TEST_IDX is not None
    and GEO_TEST_INFO is not None
    and FEWSHOT_RANDOM
    and FEWSHOT_GEO
):
    if not MANIFEST_PATH.is_file():
        _sinif_sayilari = {
            ad: int((INDEX_DF["class_name"] == ad).sum()) for ad in CLASS_NAMES
        }
        _manifest_icerik = {
            "protocol_version": PROTOCOL_VERSION,
            "zenodo_doi": ZENODO_DOI,
            "zenodo_license": ZENODO_STATUS.get("license_id") or "MIT (Zenodo kaydı)",
            "zip_md5": {
                "expected": EXPECTED_MD5,
                "verified_on_disk": ZENODO_STATUS.get("verified_md5", {}),
            },
            "total_images": int(len(INDEX_DF)),
            "class_counts": _sinif_sayilari,
            "geo_summary": {
                "grid_deg": GEO_GRID_DEG,
                "e4_included_count": int(len(INDEX_DF) - len(GEO_TEST_INFO["excluded"])),
                "e4_excluded_count": int(len(GEO_TEST_INFO["excluded"])),
                "geo_test_count": int(len(GEO_TEST_INFO["test"])),
                "geo_test_used_seed": int(GEO_TEST_INFO["used_seed"]),
                "geo_val_used_seeds": {
                    str(s): int(GEO_SPLITS[s]["used_seed"]) for s in FROZEN_SEEDS
                },
            },
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "environment": ENV_INFO,
        }
        _write_json(MANIFEST_PATH, _manifest_icerik)
        print(f"Manifest dosyası oluşturuldu: {MANIFEST_PATH}")
    else:
        print(f"Manifest dosyası mevcut: {MANIFEST_PATH}")

# %% [markdown]
# ## 2. Ön işleme

# %% [markdown]
# ## 3. Temel çizgi

# %% [markdown]
# ## 4. Önerilen yöntem

# %% [markdown]
# ## 5. Eğitim

# %% [markdown]
# ## 6. Değerlendirme

# %% [markdown]
# ## 7. Ablasyon

# %% [markdown]
# ## 8. Başarısızlık analizi

# %% [markdown]
# ## 9. Birim testleri
#
# Bu bölüm iki katmanlı doğrulama yapar:
# 1. **Sentetik veri birim testleri:** Dosya okuma yapmayan saf fonksiyonları (`build_canonical_index`, `make_random_test_split`, `make_random_train_val_split`, `assign_geo_blocks`, `match_rgb_ms_coords`, `make_geo_test_split`, `make_geo_train_val_split`, `select_fewshot_indices`) sentetik dizilerle her ortamda (yerel bilgisayar dahil) `assert` ile doğrular.
# 2. **Gerçek veri protokol testleri (`PROTOCOL.md` Bölüm 11):** `splits/` dosyaları mevcutsa protokoldeki 6 veri doğrulama maddesinin tamamını gerçek EuroSAT çıktıları üzerinde `assert` ile denetler.

# %%
# 9.1 Sentetik veri birim testleri (her ortamda veri indirmeden çalışır)


def run_synthetic_unit_tests() -> None:
    """Bütün saf veri, bölme, bloklama ve few-shot fonksiyonlarını sentetik verilerle test eder."""
    # 1) Kanonik indeks: sayısal sıralama ('2' < '10') ve sınıf sırası kontrolü
    sentetik_yollar = [
        "root/Forest/Forest_10.jpg",
        "root/AnnualCrop/AnnualCrop_10.jpg",
        "root/AnnualCrop/AnnualCrop_2.jpg",
        "root/Forest/Forest_1.jpg",
    ]
    df_idx = build_canonical_index(
        rel_paths=sentetik_yollar,
        class_names=["AnnualCrop", "Forest"],
        expected_counts={"AnnualCrop": 2, "Forest": 2},
    )
    assert df_idx["filename"].tolist() == [
        "AnnualCrop_2.jpg",
        "AnnualCrop_10.jpg",
        "Forest_1.jpg",
        "Forest_10.jpg",
    ], "Kanonik indeks sayısal dosya sırasını korumadı!"
    assert df_idx["index"].tolist() == [0, 1, 2, 3]

    # 2) Rastgele bölme: 27.000 elemanlı sentetik etiket dizisinde tam protokol sayıları (450/375/300)
    sentetik_etiketler = np.concatenate(
        [
            np.full(EXPECTED_CLASS_COUNTS[sinif], etiket, dtype=np.int64)
            for etiket, sinif in enumerate(CLASS_NAMES)
        ]
    )
    sentetik_indeksler = np.arange(TOTAL_IMAGES, dtype=np.int64)
    rest_a, test_a = make_random_test_split(sentetik_indeksler, sentetik_etiketler, 4050, 42)
    rest_b, test_b = make_random_test_split(sentetik_indeksler, sentetik_etiketler, 4050, 42)
    assert np.array_equal(test_a, test_b), "Sabit test seti deterministik değil!"
    assert np.all(np.diff(test_a) > 0) and np.all(np.diff(rest_a) > 0), "İndeksler artan sırada değil!"

    for s in (0, 1, 9):
        tr_s, va_s = make_random_train_val_split(rest_a, sentetik_etiketler[rest_a], 4050, seed=s)
        assert np.all(np.diff(tr_s) > 0) and np.all(np.diff(va_s) > 0)
        assert len(set(tr_s) & set(va_s)) == 0
        assert len(set(tr_s) & set(test_a)) == 0
        assert len(set(va_s) & set(test_a)) == 0
        assert len(set(tr_s) | set(va_s) | set(test_a)) == TOTAL_IMAGES

        beklenen_test_val = np.asarray(
            [EXPECTED_TEST_VAL_CLASS_COUNTS[c] for c in CLASS_NAMES], dtype=np.int64
        )
        assert np.array_equal(np.bincount(sentetik_etiketler[test_a], minlength=10), beklenen_test_val)
        assert np.array_equal(np.bincount(sentetik_etiketler[va_s], minlength=10), beklenen_test_val)

    # 3) Coğrafi blok atama: pozitif, negatif ve 0,5 derece sınır değerleri
    blok_test = assign_geo_blocks(
        lats=np.array([48.0, 48.49, 48.5, -0.1, -0.51]),
        lons=np.array([11.0, 11.99, -0.5, -0.5, -0.51]),
        grid_deg=0.5,
    )
    beklenen_blok = np.array([[96, 22], [96, 23], [97, -1], [-1, -1], [-2, -2]], dtype=np.int64)
    assert np.array_equal(blok_test, beklenen_blok), f"Blok hesabı hatalı: {blok_test}"

    # 4) RGB-MS eşleştirme ve %1 hata eşiği kontrolü
    eslesme_df = match_rgb_ms_coords(
        indices=np.array([0, 1, 2], dtype=np.int64),
        filenames=["AnnualCrop_1.jpg", "AnnualCrop_2.jpg", "AnnualCrop_3.jpg"],
        ms_coords={
            "AnnualCrop_1": (48.2, 11.6),
            "AnnualCrop_2": (48.2, 11.6),
            "AnnualCrop_3": (49.1, 8.4),
        },
        grid_deg=0.5,
        max_unmatched_ratio=0.01,
    )
    assert bool(eslesme_df["matched"].all())

    hata_yakalandi = False
    try:
        match_rgb_ms_coords(
            indices=np.array([0, 1], dtype=np.int64),
            filenames=["AnnualCrop_1.jpg", "AnnualCrop_2.jpg"],
            ms_coords={"AnnualCrop_1": (48.2, 11.6)},  # %50 eşleşmeme > %1
            max_unmatched_ratio=0.01,
        )
    except RuntimeError:
        hata_yakalandi = True
    assert hata_yakalandi, "%1 üstü eşleşmeme oranında RuntimeError fırlatılmadı!"

    # 5) Coğrafi bölme: blok ayrıklığı, sınıf kapsama ve yedek seed mekanizması
    # 40 blok x 10 sınıf x 8 görüntü = 3.200 sentetik görüntü (her blokta her sınıftan 8 görüntü)
    blok_listesi = []
    etiket_listesi = []
    for b_id in range(40):
        for c_id in range(10):
            for _ in range(8):
                blok_listesi.append([b_id // 8, b_id % 8])
                etiket_listesi.append(c_id)
    geo_lbl = np.asarray(etiket_listesi, dtype=np.int64)
    geo_blk = np.asarray(blok_listesi, dtype=np.int64)
    geo_idx = np.arange(len(geo_lbl), dtype=np.int64)

    # Not: %15 = 480 görüntü = 6 blok (6 * 8 = 48 örnek/sınıf); min_test=40, min_rest=150, min_train=100
    g_rest, g_test, u_tseed = make_geo_test_split(
        indices=geo_idx,
        labels=geo_lbl,
        blocks=geo_blk,
        target_ratio=0.15,
        start_seed=42,
        min_test_per_class=48,
        min_rest_per_class=150,
        n_classes=10,
        max_retries=50,
    )
    assert u_tseed == 42
    g_tr, g_va, u_vseed = make_geo_train_val_split(
        rest_indices=g_rest,
        rest_labels=geo_lbl[g_rest],
        rest_blocks=geo_blk[g_rest],
        total_e4_count=len(geo_idx),
        target_ratio=0.15,
        seed=0,
        seed_step=100,
        min_val_per_class=48,
        min_train_per_class=100,
        n_classes=10,
        max_retries=50,
    )
    assert u_vseed == 0
    tr_blok_kumesi = {tuple(r) for r in geo_blk[g_tr].tolist()}
    va_blok_kumesi = {tuple(r) for r in geo_blk[g_va].tolist()}
    te_blok_kumesi = {tuple(r) for r in geo_blk[g_test].tolist()}
    assert len(tr_blok_kumesi & va_blok_kumesi) == 0
    assert len(tr_blok_kumesi & te_blok_kumesi) == 0
    assert len(va_blok_kumesi & te_blok_kumesi) == 0

    # Yedek seed (retry) testi: sınıf 0 yalnızca tek bir özel blokta yoğunlaşsın; ilk seed'de düşmezse yeniden denesin
    dengesiz_bloklar = []
    dengesiz_etiketler = []
    # Blok (0, 0): sınıf 0'dan 90 örnek; Blok (0, 1): sınıf 0'dan 200 örnek
    for _ in range(90):
        dengesiz_bloklar.append([0, 0])
        dengesiz_etiketler.append(0)
    for _ in range(200):
        dengesiz_bloklar.append([0, 1])
        dengesiz_etiketler.append(0)
    # Diğer 18 blokta sınıf 1..9 dengeli (her blokta her sınıftan 25 örnek)
    for b_id in range(2, 20):
        for c_id in range(1, 10):
            for _ in range(25):
                dengesiz_bloklar.append([b_id // 5, b_id % 5 + 10])
                dengesiz_etiketler.append(c_id)
    d_lbl = np.asarray(dengesiz_etiketler, dtype=np.int64)
    d_blk = np.asarray(dengesiz_bloklar, dtype=np.int64)
    d_idx = np.arange(len(d_lbl), dtype=np.int64)
    d_rest, d_test, d_used = make_geo_test_split(
        indices=d_idx,
        labels=d_lbl,
        blocks=d_blk,
        target_ratio=0.15,
        start_seed=42,
        min_test_per_class=50,
        min_rest_per_class=150,
        n_classes=10,
        max_retries=50,
    )
    assert d_used > 42, f"Yedek tohum denemesi tetiklenmedi (d_used={d_used})"
    assert np.all(np.bincount(d_lbl[d_test], minlength=10) >= 50)
    assert np.all(np.bincount(d_lbl[d_rest], minlength=10) >= 150)

    # 50 deneme sonunda çözümsüz durumda RuntimeError kontrolü
    cozumsuz_hata = False
    try:
        make_geo_test_split(
            indices=d_idx,
            labels=d_lbl,
            blocks=d_blk,
            target_ratio=0.15,
            start_seed=42,
            min_test_per_class=500,  # Toplam sınıf 0 sayısından (290) büyük -> imkânsız
            min_rest_per_class=150,
            n_classes=10,
            max_retries=50,
        )
    except RuntimeError:
        cozumsuz_hata = True
    assert cozumsuz_hata, "50 başarısız coğrafi bölme denemesinde RuntimeError fırlatılmadı!"

    # 6) İç içe few-shot seçimi: tam K örnek, eğitim alt kümesi ve 1 ⊂ 5 ⊂ 10 ⊂ 100
    tr_s0, _ = make_random_train_val_split(rest_a, sentetik_etiketler[rest_a], 4050, seed=0)
    fs_a = select_fewshot_indices(tr_s0, sentetik_etiketler, seed=0, shots=[1, 5, 10, 100], n_classes=10)
    fs_b = select_fewshot_indices(tr_s0, sentetik_etiketler, seed=0, shots=[1, 5, 10, 100], n_classes=10)
    tr_kume = set(tr_s0.tolist())

    for k in (1, 5, 10, 100):
        secim = fs_a[str(k)]
        assert np.array_equal(secim, fs_b[str(k)]), "Few-shot seçimi deterministik değil!"
        assert np.all(np.diff(secim) > 0), "Few-shot indeksleri artan sırada değil!"
        assert len(secim) == 10 * k
        assert np.all(np.bincount(sentetik_etiketler[secim], minlength=10) == k)
        assert set(secim.tolist()).issubset(tr_kume)

    assert set(fs_a["1"].tolist()) < set(fs_a["5"].tolist())
    assert set(fs_a["5"].tolist()) < set(fs_a["10"].tolist())
    assert set(fs_a["10"].tolist()) < set(fs_a["100"].tolist())

    print("BAŞARILI: Tüm sentetik veri birim testleri (6/6 grup) hatasız geçti.")


run_synthetic_unit_tests()

# %%
# 9.2 Gerçek EuroSAT verisi ve splits/ çıktıları üzerinde protokol doğrulama testleri (PROTOCOL.md 11)


def run_real_data_unit_tests(
    index_df: pd.DataFrame,
    random_test_idx: np.ndarray,
    random_splits: Mapping[int, Mapping[str, np.ndarray]],
    geo_coords_df: pd.DataFrame,
    geo_test_info: Mapping[str, Any],
    geo_splits: Mapping[int, Mapping[str, Any]],
    fewshot_random: Mapping[int, Mapping[str, np.ndarray]],
    fewshot_geo: Mapping[int, Mapping[str, np.ndarray]],
) -> None:
    """PROTOCOL.md 11. bölümdeki veriyle ilgili 6 maddenin tamamını gerçek çıktılar üzerinde doğrular."""
    all_labels = index_df["label"].to_numpy(dtype=np.int64)

    # Madde 1: Sınıf başına görüntü sayıları 3.1'deki tabloyla aynı ve kanonik sıra 0..26999 tam
    assert len(index_df) == TOTAL_IMAGES, f"Toplam görüntü sayısı 27000 değil: {len(index_df)}"
    assert np.array_equal(index_df["index"].to_numpy(dtype=np.int64), np.arange(TOTAL_IMAGES))
    for etiket, sinif_adi in enumerate(CLASS_NAMES):
        alt_df = index_df[index_df["label"] == etiket]
        assert (alt_df["class_name"] == sinif_adi).all()
        assert len(alt_df) == EXPECTED_CLASS_COUNTS[sinif_adi], (
            f"{sinif_adi} sayısı hatalı: {len(alt_df)} != {EXPECTED_CLASS_COUNTS[sinif_adi]}"
        )

    # Madde 2 ve 3: Rastgele bölmede kümeler kesişmiyor, birleşimleri 27.000 ve test seti her seed'de aynı
    _, yeniden_test = make_random_test_split(
        index_df["index"].to_numpy(dtype=np.int64), all_labels, RANDOM_TEST_SIZE, TEST_SEED
    )
    assert np.array_equal(random_test_idx, yeniden_test), "Diskteki random_test.json yeniden hesaplamayla uyuşmuyor!"
    assert np.all(np.diff(random_test_idx) > 0)
    test_set = set(random_test_idx.tolist())
    assert len(test_set) == RANDOM_TEST_SIZE

    beklenen_tv_sayilari = np.asarray(
        [EXPECTED_TEST_VAL_CLASS_COUNTS[c] for c in CLASS_NAMES], dtype=np.int64
    )
    # Madde 4: Test seti sınıf başına sayılar 3.3 ile birebir aynı
    assert np.array_equal(np.bincount(all_labels[random_test_idx], minlength=10), beklenen_tv_sayilari)

    for s in FROZEN_SEEDS:
        tr = random_splits[s]["train"]
        va = random_splits[s]["val"]
        assert np.all(np.diff(tr) > 0) and np.all(np.diff(va) > 0)
        tr_set, va_set = set(tr.tolist()), set(va.tolist())
        assert len(tr_set & va_set) == 0, f"Seed {s}: train ve val kesişiyor!"
        assert len(tr_set & test_set) == 0, f"Seed {s}: train ve test kesişiyor!"
        assert len(va_set & test_set) == 0, f"Seed {s}: val ve test kesişiyor!"
        assert len(tr_set | va_set | test_set) == TOTAL_IMAGES, f"Seed {s}: birleşim 27.000 değil!"
        # Madde 4: Doğrulama seti sınıf başına sayılar 3.3 ile birebir aynı
        assert np.array_equal(np.bincount(all_labels[va], minlength=10), beklenen_tv_sayilari)

    # Madde 5: Coğrafi bölmede hiçbir blok iki kümede birden yok; her kümede her sınıftan >= 50 (train >= 100)
    geo_test_idx = geo_test_info["test"]
    geo_excl_idx = geo_test_info["excluded"]
    assert np.all(np.diff(geo_test_idx) > 0)
    if len(geo_excl_idx) > 0:
        assert np.all(np.diff(geo_excl_idx) > 0)

    e4_beklenen_set = set(geo_coords_df.loc[geo_coords_df["matched"], "index"].tolist())
    excl_set = set(geo_excl_idx.tolist())
    assert e4_beklenen_set | excl_set == set(range(TOTAL_IMAGES))
    assert len(e4_beklenen_set & excl_set) == 0

    def _blok_kumesi(idx_dizisi: np.ndarray) -> set[tuple[int, int]]:
        alt = geo_coords_df.iloc[idx_dizisi]
        assert bool(alt["matched"].all()), "Eşleşmeyen görüntü E4 kümesine sızmış!"
        return set(
            zip(
                alt["block_lat"].to_numpy(dtype=np.int64).tolist(),
                alt["block_lon"].to_numpy(dtype=np.int64).tolist(),
            )
        )

    geo_test_set = set(geo_test_idx.tolist())
    geo_test_bloklar = _blok_kumesi(geo_test_idx)
    assert np.all(np.bincount(all_labels[geo_test_idx], minlength=10) >= GEO_MIN_TEST_PER_CLASS)

    for s in FROZEN_SEEDS:
        g_tr = geo_splits[s]["train"]
        g_va = geo_splits[s]["val"]
        assert np.all(np.diff(g_tr) > 0) and np.all(np.diff(g_va) > 0)
        g_tr_set, g_va_set = set(g_tr.tolist()), set(g_va.tolist())
        assert len(g_tr_set & g_va_set) == 0
        assert len(g_tr_set & geo_test_set) == 0
        assert len(g_va_set & geo_test_set) == 0
        assert (g_tr_set | g_va_set | geo_test_set) == e4_beklenen_set

        g_tr_bloklar = _blok_kumesi(g_tr)
        g_va_bloklar = _blok_kumesi(g_va)
        assert len(g_tr_bloklar & g_va_bloklar) == 0, f"Geo seed {s}: train ve val ortak blok içeriyor!"
        assert len(g_tr_bloklar & geo_test_bloklar) == 0, f"Geo seed {s}: train ve test ortak blok içeriyor!"
        assert len(g_va_bloklar & geo_test_bloklar) == 0, f"Geo seed {s}: val ve test ortak blok içeriyor!"

        assert np.all(np.bincount(all_labels[g_va], minlength=10) >= GEO_MIN_VAL_PER_CLASS)
        assert np.all(np.bincount(all_labels[g_tr], minlength=10) >= GEO_MIN_TRAIN_PER_CLASS)

    # Madde 6: Few-shot setlerinde her sınıftan tam K örnek, eğitim alt kümesi ve 1 ⊂ 5 ⊂ 10 ⊂ 100
    for bolme_adi, fs_sozluk, ana_bolmeler in (
        ("random", fewshot_random, random_splits),
        ("geo", fewshot_geo, geo_splits),
    ):
        for s in FROZEN_SEEDS:
            egitim_seti = set(ana_bolmeler[s]["train"].tolist())
            fs_s = fs_sozluk[s]
            for k in FEWSHOT_SHOTS:
                secilen = fs_s[str(k)]
                assert np.all(np.diff(secilen) > 0), f"{bolme_adi} seed {s} K={k}: artan sırada değil!"
                assert len(secilen) == 10 * k
                assert np.all(np.bincount(all_labels[secilen], minlength=10) == k)
                assert set(secilen.tolist()).issubset(egitim_seti)
            assert set(fs_s["1"].tolist()) < set(fs_s["5"].tolist())
            assert set(fs_s["5"].tolist()) < set(fs_s["10"].tolist())
            assert set(fs_s["10"].tolist()) < set(fs_s["100"].tolist())

    print("BAŞARILI: Gerçek EuroSAT verisi üzerindeki tüm protokol testleri (6/6 madde) geçti.")


if (
    INDEX_DF is not None
    and RANDOM_TEST_IDX is not None
    and bool(RANDOM_SPLITS)
    and GEO_COORDS_DF is not None
    and GEO_TEST_INFO is not None
    and bool(GEO_SPLITS)
    and bool(FEWSHOT_RANDOM)
    and bool(FEWSHOT_GEO)
):
    run_real_data_unit_tests(
        index_df=INDEX_DF,
        random_test_idx=RANDOM_TEST_IDX,
        random_splits=RANDOM_SPLITS,
        geo_coords_df=GEO_COORDS_DF,
        geo_test_info=GEO_TEST_INFO,
        geo_splits=GEO_SPLITS,
        fewshot_random=FEWSHOT_RANDOM,
        fewshot_geo=FEWSHOT_GEO,
    )
else:
    print(
        "BİLGİ: Gerçek veri splits/ dosyaları henüz üretilmediği için (ALLOW_DOWNLOAD=False) "
        "yalnızca sentetik birim testleri çalıştırıldı. Kaggle çalıştırmasında gerçek veri testleri "
        "otomatik olarak devreye girecektir."
    )

# %% [markdown]
# ## 10. Demo
