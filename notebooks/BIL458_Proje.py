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
# - **Protokol Sürümü:** `PROTOCOL.md` v1.4
#
# Bu çalışma defteri, deney protokolündeki kararları birebir uygulayacak biçimde tekil ve kendi kendine yeten bir yapıda hazırlanmıştır. Hesaplanan tüm ara ürünler (`splits/`, `cache/`, `features/`, `results/`, `figures/`) diske kaydedilir; kayıtlı dosya mevcutsa yeniden hesaplanmadan doğrudan yüklenir.

# %% [markdown]
# ## 0. Ortam ve tekrar üretilebilirlik
#
# Bu bölümde çalışma ortamı algılanır, Kaggle ortamında coğrafi koordinat okuması gerekecekse eksik olabilecek paketler (`rasterio`, `pyproj`) kurulur, kütüphane sürümleri raporlanır, rastgelelik tohumları sabitlenir, önceki fazların çıktıları `/kaggle/input` altından `/kaggle/working` altına aktarılır ve tüm yollar tek bir yapılandırma hücresinde tanımlanır.

# %%
# Kaggle ortamında yalnızca coğrafi koordinat tablosu henüz yoksa rasterio/pyproj kurulumu yapılır
# Not: transformers ve torch paketleri güncellenmez veya yeniden kurulmaz.
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

_IS_KAGGLE_ENV = ("KAGGLE_KERNEL_RUN_TYPE" in os.environ) or (
    sys.platform.startswith("linux") and Path("/kaggle/working").is_dir()
)


def _geo_coords_mevcut_mu() -> bool:
    """geo_coords.csv dosyasının /kaggle/working veya /kaggle/input (<=4 seviye) altında varlığını denetler."""
    if Path("/kaggle/working/splits/geo_coords.csv").is_file():
        return True
    input_koku = Path("/kaggle/input")
    if not input_koku.is_dir():
        return False

    def _ara(dizin: Path, derinlik: int) -> bool:
        if derinlik > 4:
            return False
        try:
            altlar = sorted(dizin.iterdir(), key=lambda p: p.name)
        except PermissionError:
            return False
        for oge in altlar:
            if not oge.is_dir():
                continue
            if oge.name == "splits" and (oge / "geo_coords.csv").is_file():
                return True
            if derinlik < 4 and _ara(oge, derinlik + 1):
                return True
        return False

    return _ara(input_koku, 1)


if _IS_KAGGLE_ENV and not _geo_coords_mevcut_mu():
    _eksik_paketler = [
        pkt for pkt in ("rasterio", "pyproj") if importlib.util.find_spec(pkt) is None
    ]
    if _eksik_paketler:
        print(f"Kaggle ortamında eksik coğrafi paketler kuruluyor: {_eksik_paketler}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *_eksik_paketler])
        print("Paket kurulumu tamamlandı.")

# %%
# Temel kütüphaneler, sürüm raporu ve deterministik tohum yardımcı fonksiyonu
import gc
import hashlib
import io
import json
import math
import platform
import random
import shutil
import time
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
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.flop_counter import FlopCounterMode
from tqdm.auto import tqdm

# Pillow 10-13 uyumlu bicubic yeniden örnekleme sabiti
BICUBIC_RESAMPLE = getattr(Image, "Resampling", Image).BICUBIC


def _opsiyonel_surum(paket_adi: str) -> str:
    """Kuruluysa paketin sürüm metnini, değilse 'kurulu değil' bilgisini döndürür."""
    if importlib.util.find_spec(paket_adi) is None:
        return "kurulu değil"
    modul = importlib.import_module(paket_adi)
    return getattr(modul, "__version__", "bilinmiyor")


def get_environment_info() -> dict[str, Any]:
    """Çalışma ortamı ve kütüphane sürümlerini sözlük olarak toplar."""
    cuda_var = bool(torch.cuda.is_available())
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "pillow": Image.__version__,
        "matplotlib": plt.matplotlib.__version__,
        "requests": requests.__version__,
        "torch": torch.__version__,
        "torchvision": _opsiyonel_surum("torchvision"),
        "transformers": _opsiyonel_surum("transformers"),
        "rasterio": _opsiyonel_surum("rasterio"),
        "pyproj": _opsiyonel_surum("pyproj"),
        "cuda_available": cuda_var,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_var else None,
    }


def set_global_seed(seed: int) -> None:
    """Python, NumPy ve PyTorch/CUDA rastgelelik tohumlarını sabitler."""
    random.seed(seed)
    np.random.seed(seed)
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
# Tekil yapılandırma hücresi: çalışma kökü, fazlar arası girdi aktarımı, yollar ve protokol sabitleri


def resolve_root_dir(is_kaggle: bool) -> Path:
    """Kaggle'da /kaggle/working, diğer ortamlarda yukarı doğru PROTOCOL.md bulunan repo kökünü döndürür."""
    if is_kaggle:
        return Path("/kaggle/working")
    mevcut = Path.cwd().resolve()
    for aday in (mevcut, *mevcut.parents):
        if (aday / "PROTOCOL.md").is_file():
            return aday
    return mevcut


def sync_kaggle_inputs(
    input_root: Path,
    working_root: Path,
    target_dir_names: Sequence[str] = ("splits", "cache", "features", "results", "figures"),
    max_depth: int = 4,
) -> pd.DataFrame:
    """
    /kaggle/input altını en fazla max_depth seviye derinliğe kadar tarar; adı target_dir_names
    içinde olan klasörleri bulup içeriklerini /kaggle/working altındaki karşılıklarına kopyalar.
    Hedefte aynı adlı dosya varsa üzerine yazmaz; data/ klasörünü kesinlikle kopyalamaz.
    """
    hedef_adlar = set(target_dir_names)
    assert "data" not in hedef_adlar, "data/ klasörü kopyalama hedeflerine dahil edilemez."
    bulunan_klasorler: list[Path] = []

    if input_root.is_dir():
        def _tara(dizin: Path, derinlik: int) -> None:
            if derinlik > max_depth:
                return
            try:
                alt_ogeler = sorted(dizin.iterdir(), key=lambda p: p.name)
            except PermissionError:
                return
            for oge in alt_ogeler:
                if not oge.is_dir():
                    continue
                if oge.name in hedef_adlar:
                    bulunan_klasorler.append(oge)
                elif derinlik < max_depth:
                    _tara(oge, derinlik + 1)

        _tara(input_root, 1)

    satirlar: list[dict[str, Any]] = []
    for kaynak_klasor in bulunan_klasorler:
        hedef_klasor = working_root / kaynak_klasor.name
        kopyalanan = 0
        atlanan = 0
        kopyalanan_bayt = 0

        for kaynak_dosya in sorted(kaynak_klasor.rglob("*")):
            if not kaynak_dosya.is_file():
                continue
            goreli = kaynak_dosya.relative_to(kaynak_klasor)
            hedef_dosya = hedef_klasor / goreli
            if hedef_dosya.exists():
                atlanan += 1
                continue
            hedef_dosya.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(kaynak_dosya, hedef_dosya)
            kopyalanan += 1
            kopyalanan_bayt += kaynak_dosya.stat().st_size

        satirlar.append(
            {
                "kaynak": str(kaynak_klasor),
                "hedef": str(hedef_klasor),
                "kopyalanan_dosya": kopyalanan,
                "atlanan_dosya": atlanan,
                "kopyalanan_mb": round(kopyalanan_bayt / (1024 * 1024), 2),
            }
        )

    return pd.DataFrame(satirlar)


IS_KAGGLE: bool = _IS_KAGGLE_ENV
ROOT_DIR: Path = resolve_root_dir(IS_KAGGLE)
KAGGLE_INPUT_DIR: Path = Path("/kaggle/input")

# Veri indirme bayrağı: Kaggle'da varsayılan True, diğer ortamlarda False; gerekirse elle True yapılabilir
ALLOW_DOWNLOAD: bool = IS_KAGGLE

# Klasör yolları
DATA_DIR: Path = ROOT_DIR / "data"
SPLITS_DIR: Path = ROOT_DIR / "splits"
CACHE_DIR: Path = ROOT_DIR / "cache"
FEATURES_DIR: Path = ROOT_DIR / "features"
RESULTS_DIR: Path = ROOT_DIR / "results"
FIGURES_DIR: Path = ROOT_DIR / "figures"

# Ham veri, Faz 1 ve Faz 2 çıktı dosya yolları
RGB_ZIP_PATH: Path = DATA_DIR / "EuroSAT_RGB.zip"
MS_ZIP_PATH: Path = DATA_DIR / "EuroSAT_MS.zip"
MANIFEST_PATH: Path = SPLITS_DIR / "manifest.json"
INDEX_CSV_PATH: Path = SPLITS_DIR / "index.csv"
RGB_CACHE_PATH: Path = CACHE_DIR / "eurosat_rgb_uint8.npy"
RANDOM_TEST_PATH: Path = SPLITS_DIR / "random_test.json"
GEO_COORDS_CSV_PATH: Path = SPLITS_DIR / "geo_coords.csv"
GEO_TEST_PATH: Path = SPLITS_DIR / "geo_test.json"
SAMPLE_FIG_PATH: Path = FIGURES_DIR / "ornek_goruntuler.png"

COMPLEXITY_CSV_PATH: Path = RESULTS_DIR / "complexity.csv"
MODEL_CHECKS_JSON_PATH: Path = RESULTS_DIR / "model_checks.json"
OUTPUT_ZIP_PATH: Path = ROOT_DIR / "ciktilar.zip"

# Protokol ve Zenodo kaynak sabitleri
PROTOCOL_VERSION: str = "v1.4"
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

# Modele özgü sabit normalizasyon tablosu (PROTOCOL.md 4.2)
MODEL_NORMALIZATION: dict[str, dict[str, tuple[float, float, float]]] = {
    "dinov3_sat": {
        "mean": (0.430, 0.411, 0.296),
        "std": (0.213, 0.156, 0.143),
    },
    "dinov3_web": {
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
    },
    "clip": {
        "mean": (0.48145466, 0.4578275, 0.40821073),
        "std": (0.26862954, 0.26130258, 0.27577711),
    },
    "resnet18": {
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
    },
}

# Dondurulmuş görüntü kodlayıcıları ve 7 öznitelik matrisi tanımı (PROTOCOL.md 4 ve 7)
FROZEN_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "dinov3_sat": {
        "hf_id": "facebook/dinov3-vitl16-pretrain-sat493m",
        "arch": "dinov3",
        "resolutions": [64, 128, 224],
        "feature_dim": 2048,
        "patch_size": 16,
        "requires_token": True,
        "assert_processor_norm": False,
    },
    "dinov3_web": {
        "hf_id": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "arch": "dinov3",
        "resolutions": [64, 128, 224],
        "feature_dim": 2048,
        "patch_size": 16,
        "requires_token": True,
        "assert_processor_norm": True,
    },
    "clip": {
        "hf_id": "openai/clip-vit-large-patch14",
        "arch": "clip",
        "resolutions": [224],
        "feature_dim": 1024,
        "patch_size": 14,
        "requires_token": False,
        "assert_processor_norm": True,
    },
}

FEATURE_MATRIX_TASKS: list[dict[str, Any]] = [
    {
        "name": f"{model_key}_{res}",
        "model": model_key,
        "resolution": res,
        "feature_dim": int(spec["feature_dim"]),
        "path": FEATURES_DIR / f"{model_key}_{res}.npy",
    }
    for model_key, spec in FROZEN_MODEL_SPECS.items()
    for res in spec["resolutions"]
]

FEATURE_BATCH_SIZE: int = 64
THROUGHPUT_WARMUP_BATCHES: int = 10
THROUGHPUT_MEASURE_BATCHES: int = 50
THROUGHPUT_TOTAL_BATCHES: int = THROUGHPUT_WARMUP_BATCHES + THROUGHPUT_MEASURE_BATCHES

COMPLEXITY_COLUMNS: list[str] = [
    "model",
    "resolution",
    "total_params",
    "trainable_params",
    "flops_per_image",
    "throughput_img_per_s",
    "feature_extract_time_s",
    "lp_train_time_s",
    "lp_infer_time_s",
    "knn_train_time_s",
    "knn_infer_time_s",
]

print(f"IS_KAGGLE      : {IS_KAGGLE}")
print(f"ALLOW_DOWNLOAD : {ALLOW_DOWNLOAD}")
print(f"ROOT_DIR       : {ROOT_DIR}")
print(f"SPLITS_DIR     : {SPLITS_DIR}")
print(f"FEATURES_DIR   : {FEATURES_DIR}")

if IS_KAGGLE:
    _aktarim_df = sync_kaggle_inputs(KAGGLE_INPUT_DIR, ROOT_DIR)
    print("\n=== Kaggle Girdi Aktarım Özeti (/kaggle/input -> /kaggle/working) ===")
    if len(_aktarim_df) > 0:
        print(_aktarim_df.to_string(index=False))
    else:
        print("  /kaggle/input altında aktarılacak klasör (splits/cache/features/results/figures) bulunamadı.")

# %% [markdown]
# ## 1. Veri seti
#
# Bu bölümde `PROTOCOL.md` Bölüm 3.1–3.6 kapsamındaki adımlar uygulanır:
# 1. Faz 1 çıktılarının tamamı (`splits/` ve `cache/eurosat_rgb_uint8.npy`) mevcutsa zip indirme ve MD5 adımları tamamen atlanarak lisans bilgisi `splits/manifest.json` dosyasından okunur; eksik varsa Zenodo (`DOI: 10.5281/zenodo.7711810`) kaydından indirilip MD5 doğrulaması yapılır.
# 2. Zip içi klasör yapısının varsayımsız tespiti, sınıf sayılarının doğrulanması, `0–26999` kanonik indeks tablosunun (`splits/index.csv`) ve sıkıştırılmamış uint8 görüntü önbelleğinin (`cache/eurosat_rgb_uint8.npy`) oluşturulması, sınıf başına ilk görüntülerle `figures/ornek_goruntuler.png` ızgarasının çizilmesi.
# 3. Sabit test setli (%15) ve 10 tohumlu tabakalı **rastgele bölme** (`splits/random_test.json`, `splits/random_seed{0..9}.json`).
# 4. `EuroSAT_MS.zip` diske açılmadan `rasterio` `zip://` yoluyla GeoTIFF başlıklarından WGS84 merkez koordinatlarının okunması (`splits/geo_coords.csv`) ve `0,5°` ızgara tabanlı **coğrafi bölme** (`splits/geo_test.json`, `splits/geo_seed{0..9}.json`).
# 5. Her iki bölme türü ve 10 tohum için iç içe (`1 ⊂ 5 ⊂ 10 ⊂ 100`) **few-shot örnek seçimi** (`splits/fewshot_{random|geo}_seed{0..9}.json`) ve özet `splits/manifest.json` kaydı.

# %%
# 1.1 Faz 1 çıktı bütünlüğü kontrolü, Zenodo meta veri sorgusu ve önbellekli zip hazırlama


def are_phase1_outputs_complete(
    splits_dir: Path,
    rgb_cache_path: Path,
    seeds: Sequence[int],
) -> tuple[bool, bool]:
    """
    Faz 1'in splits/ altındaki tüm dosyalarının ve RGB uint8 önbelleğinin eksiksiz olup olmadığını
    kontrol eder. Döndürülen: (tum_splits_mevcut, rgb_cache_mevcut).
    """
    zorunlu_split_dosyalari = [
        splits_dir / "manifest.json",
        splits_dir / "index.csv",
        splits_dir / "geo_coords.csv",
        splits_dir / "random_test.json",
        splits_dir / "geo_test.json",
    ]
    for s in seeds:
        zorunlu_split_dosyalari.extend(
            [
                splits_dir / f"random_seed{s}.json",
                splits_dir / f"geo_seed{s}.json",
                splits_dir / f"fewshot_random_seed{s}.json",
                splits_dir / f"fewshot_geo_seed{s}.json",
            ]
        )
    splits_tamam = all(p.is_file() for p in zorunlu_split_dosyalari)
    rgb_tamam = rgb_cache_path.is_file()
    return splits_tamam, rgb_tamam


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
    splits_dir: Path,
    rgb_cache_path: Path,
    seeds: Sequence[int],
    allow_download: bool,
) -> dict[str, Any]:
    """
    Faz 1'in bütün çıktıları mevcutsa indirme ve MD5 adımlarını tamamen atlayıp manifest.json'dan
    lisans bilgisini okur; eksik çıktı varsa yalnızca ihtiyaç duyulan zip dosyalarını indirip doğrular.
    """
    sonuc: dict[str, Any] = {
        "doi": ZENODO_DOI,
        "license_id": None,
        "title": None,
        "version": None,
        "verified_md5": {},
        "zips_available": False,
    }

    splits_tamam, rgb_cache_tamam = are_phase1_outputs_complete(splits_dir, rgb_cache_path, seeds)

    # Faz 1'in bütün çıktıları diskte mevcutsa zip indirme ve MD5 hesaplama tamamen atlanır
    if splits_tamam and rgb_cache_tamam:
        kayitli_manifest = json.loads((splits_dir / "manifest.json").read_text(encoding="utf-8"))
        sonuc["license_id"] = kayitli_manifest.get("zenodo_license", "mit-license")
        sonuc["verified_md5"] = kayitli_manifest.get("zip_md5", {}).get("verified_on_disk", {})
        print("=== Faz 1 Veri Önbelleği Tam ===")
        print("  splits/ (45 dosya) ve cache/eurosat_rgb_uint8.npy mevcut; zip indirme ve MD5 adımı atlandı.")
        print(
            f"  Lisans (manifest.json): {sonuc['license_id']} "
            "(Copernicus Sentinel veri kullanım koşulları geçerlidir.)"
        )
        return sonuc

    # Hangi zip dosyalarına gerçekten ihtiyaç duyulduğunu belirle
    gereken_zipler: list[str] = []
    if not rgb_cache_tamam or not (splits_dir / "index.csv").is_file():
        gereken_zipler.append("EuroSAT_RGB.zip")
    if not splits_tamam and not (splits_dir / "geo_coords.csv").is_file():
        gereken_zipler.append("EuroSAT_MS.zip")

    # Diskte zaten bulunan gereken zip dosyalarının MD5 doğrulaması
    eksik_zipler: list[str] = []
    for dosya_adi in gereken_zipler:
        dosya_yolu = data_dir / dosya_adi
        beklenen = expected_md5[dosya_adi]
        if dosya_yolu.is_file():
            gercek = compute_md5(dosya_yolu)
            print(f"  Diskteki {dosya_adi} doğrulandı: md5={gercek}")
            if gercek != beklenen:
                raise RuntimeError(
                    f"Diskteki {dosya_adi} MD5 uyuşmazlığı! Beklenen: {beklenen}, Hesaplanan: {gercek}"
                )
            sonuc["verified_md5"][dosya_adi] = gercek
        else:
            eksik_zipler.append(dosya_adi)

    if not eksik_zipler:
        if (splits_dir / "manifest.json").is_file():
            kayitli_manifest = json.loads((splits_dir / "manifest.json").read_text(encoding="utf-8"))
            sonuc["license_id"] = kayitli_manifest.get("zenodo_license", "mit-license")
            print(f"  Lisans (manifest.json): {sonuc['license_id']}")
        sonuc["zips_available"] = True
        return sonuc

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
        for dosya_adi in eksik_zipler:
            beklenen = expected_md5[dosya_adi]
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
            indirme_url = zenodo_dosyalari[dosya_adi]["links"]["self"]
            gercek = download_file_stream(indirme_url, hedef_yol, beklenen)
            print(f"  İndirildi ve doğrulandı -> {dosya_adi}: md5={gercek}")
            sonuc["verified_md5"][dosya_adi] = gercek

        sonuc["zips_available"] = True
    else:
        if (splits_dir / "manifest.json").is_file():
            kayitli_manifest = json.loads((splits_dir / "manifest.json").read_text(encoding="utf-8"))
            sonuc["license_id"] = kayitli_manifest.get("zenodo_license")
            print(
                f"ALLOW_DOWNLOAD=False; Zenodo lisans bilgisi manifest.json'dan okundu: "
                f"{sonuc['license_id']} (eksik önbellek için indirme yapılmadı: {eksik_zipler})"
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
    splits_dir=SPLITS_DIR,
    rgb_cache_path=RGB_CACHE_PATH,
    seeds=FROZEN_SEEDS,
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
    """
    10 sınıftan kanonik sıradaki ilk görüntüleri satırlar arası yeterli dikey boşlukla
    2x5 ızgarada çizer ve PNG olarak kaydeder (RGB önbelleği mevcutsa üzerine yazar).
    """
    fig, eksenler = plt.subplots(2, 5, figsize=(15, 7.8))
    ilk_satirlar = index_df.sort_values("index").groupby("label", sort=True).first().reset_index()

    for eksen, satir in zip(eksenler.flat, ilk_satirlar.itertuples(index=False)):
        eksen.imshow(rgb_uint8[int(satir.index)])
        eksen.set_title(
            f"{satir.label}: {satir.class_name}\n({satir.filename}, idx={satir.index})",
            fontsize=9,
            pad=8,
        )
        eksen.axis("off")

    fig.suptitle(
        "EuroSAT RGB — Sınıf Başına Kanonik İlk Örnek Görüntüler (64×64)",
        fontsize=13,
        y=0.98,
    )
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.03, top=0.87, wspace=0.12, hspace=0.38)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Örnek görüntüler ızgarası çizildi ve kaydedildi: {fig_path}")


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
    elif SAMPLE_FIG_PATH.is_file():
        print(f"BİLGİ: RGB önbelleği bellekte yok; mevcut görsel korundu: {SAMPLE_FIG_PATH}")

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
#
# `PROTOCOL.md` Bölüm 4.2 uyarınca bütün modeller için ön işleme adımları `AutoImageProcessor` yeniden boyutlandırma/kırpma boru hattı kullanılmadan elle uygulanır:
# 1. `64×64` `uint8` RGB görüntüler, hedef çözünürlük `R = 64` ise yeniden boyutlandırılmaz; `R ∈ {128, 224}` ise PIL `Image.resize((R, R), BICUBIC)` ile `uint8` uzayında büyütülür ve `np.array(..., copy=True)` ile kopyalanır (değerler otomatik olarak `[0, 255]` aralığında kalır).
# 2. Piksel değerleri `255.0`'a bölünerek `[0, 1]` aralığında `float32` tensöre dönüştürülür.
# 3. Modele özgü `mean` ve `std` değerleriyle kanal bazında standartlaştırılır; dondurulmuş öznitelik çıkarımında veri artırma uygulanmaz.

# %%
# 2.1 Yeniden boyutlandırma ve modele özgü normalizasyon saf fonksiyonları (PROTOCOL.md 4.2)


def resize_uint8_bicubic(images_uint8: np.ndarray, resolution: int) -> np.ndarray:
    """
    (B, 64, 64, 3) şeklindeki uint8 RGB görüntü dizisini hedef R x R çözünürlüğe getirir.
    R == 64 ise yeniden boyutlandırma yapılmaz ve kopya döndürülür; R != 64 ise PIL BICUBIC kullanılır.
    """
    assert isinstance(images_uint8, np.ndarray), "Girdi bir NumPy dizisi olmalıdır."
    assert images_uint8.dtype == np.uint8, f"Girdi uint8 olmalıdır, alınan: {images_uint8.dtype}"
    assert images_uint8.ndim == 4 and images_uint8.shape[1:] == IMAGE_SHAPE, (
        f"Beklenen girdi şekli (B, 64, 64, 3), alınan: {images_uint8.shape}"
    )
    assert resolution > 0, "Hedef çözünürlük pozitif olmalıdır."

    if resolution == IMAGE_SHAPE[0]:
        return np.array(images_uint8, dtype=np.uint8, copy=True)

    cikti = np.empty((len(images_uint8), resolution, resolution, 3), dtype=np.uint8)
    for i in range(len(images_uint8)):
        pil_goruntu = Image.fromarray(images_uint8[i], mode="RGB")
        buyutulmus = pil_goruntu.resize((resolution, resolution), resample=BICUBIC_RESAMPLE)
        cikti[i] = np.array(buyutulmus, dtype=np.uint8, copy=True)
    return cikti


def preprocess_rgb_batch(
    images_uint8: np.ndarray,
    resolution: int,
    mean: Sequence[float],
    std: Sequence[float],
) -> torch.Tensor:
    """
    (B, 64, 64, 3) uint8 görüntü yığınını (B, 3, R, R) şekilli fp32 normalize tensöre dönüştürür.
    """
    assert len(mean) == 3 and len(std) == 3, "mean ve std 3 kanallı olmalıdır."
    yeniden_boyutlu = resize_uint8_bicubic(images_uint8, resolution=resolution)
    # np.array kopyası üzerinden yazılabilir tensör oluşturulur ve [0, 1] aralığına ölçeklenir
    x = torch.from_numpy(yeniden_boyutlu).permute(0, 3, 1, 2).to(dtype=torch.float32) / 255.0
    mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    return (x - mean_t) / std_t


_norm_tablo_df = pd.DataFrame(
    [
        {
            "Model": m_anahtar,
            "Mean (R, G, B)": norm["mean"],
            "Std (R, G, B)": norm["std"],
        }
        for m_anahtar, norm in MODEL_NORMALIZATION.items()
    ]
)
print("=== Sabit Model Normalizasyon Tablosu (PROTOCOL.md 4.2) ===")
print(_norm_tablo_df.to_string(index=False))

# %% [markdown]
# ## 3. Temel çizgi

# %% [markdown]
# ## 4. Önerilen yöntem
#
# Bu bölümde dondurulmuş görüntü kodlayıcılarıyla (`fp32`, `model.eval()`, `torch.inference_mode()`) kanonik sırada (`batch = 64`) öznitelik çıkarımı ve `PROTOCOL.md` Bölüm 10 kapsamındaki karmaşıklık ölçümleri gerçekleştirilir:
# - **DINOv3-SAT (`facebook/dinov3-vitl16-pretrain-sat493m`)** ve **DINOv3-Web (`facebook/dinov3-vitl16-pretrain-lvd1689m`):** `last_hidden_state` çıktısında `[CLS, R adet register, patch'ler]` diziliminden register token'ları atılarak `concat(CLS, patch_mean)` ile **2048 boyutlu** öznitelik vektörü üretilir (`64`, `128`, `224` px).
# - **CLIP ViT-L/14 (`openai/clip-vit-large-patch14`):** `CLIPVisionModel` çıktısındaki `pooler_output` ile **1024 boyutlu** öznitelik vektörü üretilir (`224` px).
# - Yedi öznitelik matrisinin tamamı `features/` altında mevcutsa modeller belleğe hiç yüklenmez.

# %%
# 4.1 Token okuma, DINOv3/CLIP öznitelik havuzlama ve model doğrulama fonksiyonları (PROTOCOL.md 0.4, 4.1-4.3)


def get_hf_token(is_kaggle: bool) -> str | None:
    """
    Hugging Face erişim anahtarını Kaggle Secrets veya HF_TOKEN ortam değişkeninden okur.
    Anahtar değeri hiçbir koşulda ekrana veya dosyalara yazdırılmaz.
    """
    if is_kaggle:
        try:
            from kaggle_secrets import UserSecretsClient

            gizli_deger = UserSecretsClient().get_secret("HF_TOKEN")
            if gizli_deger and gizli_deger.strip():
                return gizli_deger.strip()
        except Exception:
            pass
    ortam_degeri = os.environ.get("HF_TOKEN", "").strip()
    return ortam_degeri if ortam_degeri else None


def pool_dinov3_tokens(
    last_hidden_state: torch.Tensor,
    num_register_tokens: int,
    expected_patches: int,
) -> torch.Tensor:
    """
    DINOv3 son katman çıktısından [CLS, R register, N patch] ayrımını doğrular;
    register token'larını dışlayarak concat(CLS, mean(patches)) -> (B, 2048) üretir (PROTOCOL.md 4.1).
    """
    assert last_hidden_state.ndim == 3, f"3B tensör bekleniyordu, alınan: {last_hidden_state.shape}"
    assert num_register_tokens >= 0, "Register token sayısı negatif olamaz."
    beklenen_toplam_token = 1 + num_register_tokens + expected_patches
    assert last_hidden_state.shape[1] == beklenen_toplam_token, (
        f"DINOv3 token sayısı uyuşmazlığı: alınan={last_hidden_state.shape[1]}, "
        f"beklenen={beklenen_toplam_token} (1 CLS + {num_register_tokens} register + {expected_patches} patch)"
    )

    cls_token = last_hidden_state[:, 0, :]
    patch_tokens = last_hidden_state[:, 1 + num_register_tokens :, :]
    assert patch_tokens.shape[1] == expected_patches
    patch_mean = patch_tokens.mean(dim=1)
    birlesik = torch.cat([cls_token, patch_mean], dim=-1)
    assert birlesik.shape == (last_hidden_state.shape[0], 2 * last_hidden_state.shape[2])
    return birlesik


def forward_vision_features(
    model: torch.nn.Module,
    pixel_values: torch.Tensor,
    arch: str,
    num_register_tokens: int,
    resolution: int,
    patch_size: int,
) -> torch.Tensor:
    """Model çıktısından protokole uygun fp32 öznitelik tensörünü (DINOv3: 2048, CLIP: 1024) döndürür."""
    beklenen_yama_sayisi = (resolution // patch_size) ** 2
    ciktilar = model(pixel_values=pixel_values)

    if arch == "dinov3":
        oznitelik = pool_dinov3_tokens(
            last_hidden_state=ciktilar.last_hidden_state,
            num_register_tokens=num_register_tokens,
            expected_patches=beklenen_yama_sayisi,
        )
        assert oznitelik.shape == (pixel_values.shape[0], 2048)
        return oznitelik

    if arch == "clip":
        assert ciktilar.last_hidden_state.shape[1] == 1 + beklenen_yama_sayisi, (
            f"CLIP token sayısı uyuşmazlığı: {ciktilar.last_hidden_state.shape[1]} != {1 + beklenen_yama_sayisi}"
        )
        oznitelik = ciktilar.pooler_output
        assert oznitelik.shape == (pixel_values.shape[0], 1024)
        return oznitelik

    raise ValueError(f"Bilinmeyen mimari türü: {arch}")


def load_and_verify_vision_backbone(
    model_key: str,
    spec: Mapping[str, Any],
    rgb_sample_uint8: np.ndarray,
    device: torch.device,
    hf_token: str | None,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """
    Görüntü kodlayıcısını ve processor bilgisini yükler; normalizasyon eşleşmesini, parametre
    sayılarını, num_register_tokens değerini ve tek görüntü determinizmini (<= 1e-5) doğrular.
    """
    from transformers import AutoImageProcessor, AutoModel, CLIPVisionModel

    hf_id = str(spec["hf_id"])
    arch = str(spec["arch"])
    patch_size = int(spec["patch_size"])

    if spec.get("requires_token", False) and not hf_token:
        raise RuntimeError(
            f"'{model_key}' ({hf_id}) erişimi için HF_TOKEN gerekli ancak tanımlı değil. "
            "Kaggle Secrets veya HF_TOKEN ortam değişkenini kontrol edin."
        )

    processor = AutoImageProcessor.from_pretrained(hf_id, token=hf_token)
    proc_mean = [float(x) for x in processor.image_mean]
    proc_std = [float(x) for x in processor.image_std]
    tablo_mean = list(MODEL_NORMALIZATION[model_key]["mean"])
    tablo_std = list(MODEL_NORMALIZATION[model_key]["std"])

    norm_eslesiyor = bool(
        np.allclose(proc_mean, tablo_mean, atol=1e-6)
        and np.allclose(proc_std, tablo_std, atol=1e-6)
    )
    print(f"\n=== Model Yükleme ve Doğrulama: {model_key} ({hf_id}) ===")
    print(f"  Processor mean / std : {proc_mean} / {proc_std}")
    print(f"  Protokol  mean / std : {tablo_mean} / {tablo_std} (eşleşme={norm_eslesiyor})")

    if spec.get("assert_processor_norm", False):
        assert norm_eslesiyor, (
            f"{model_key} için AutoImageProcessor normalizasyonu protokol tablosuyla eşleşmiyor! "
            f"Processor=({proc_mean}, {proc_std}), Protokol=({tablo_mean}, {tablo_std})"
        )
    elif not norm_eslesiyor:
        print(
            "  NOT: SAT processor değerleri farklı; protokol Kural 4.2 gereği Meta SAT tablo değerleri kullanılıyor."
        )

    if arch == "dinov3":
        model = AutoModel.from_pretrained(hf_id, dtype=torch.float32, token=hf_token)
        num_reg = int(getattr(model.config, "num_register_tokens", 0))
    elif arch == "clip":
        model = CLIPVisionModel.from_pretrained(hf_id, dtype=torch.float32, token=hf_token)
        num_reg = 0
    else:
        raise ValueError(f"Desteklenmeyen mimari: {arch}")

    model.requires_grad_(False)
    model.to(device)
    model.eval()

    assert all(p.dtype == torch.float32 for p in model.parameters()), (
        f"{model_key} ağırlıkları tam fp32 değil!"
    )

    total_params = int(sum(p.numel() for p in model.parameters()))
    trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    assert trainable_params == 0, "Dondurulmuş modelde trainable_params 0 olmalıdır."

    # Tek görüntü determinizm kontrolü: aynı girdi iki kez verildiğinde fark <= 1e-5 (PROTOCOL.md 11)
    tek_girdi = preprocess_rgb_batch(
        rgb_sample_uint8[:1],
        resolution=224,
        mean=MODEL_NORMALIZATION[model_key]["mean"],
        std=MODEL_NORMALIZATION[model_key]["std"],
    ).to(device)

    with torch.inference_mode():
        cikti_1 = forward_vision_features(model, tek_girdi, arch, num_reg, 224, patch_size)
        cikti_2 = forward_vision_features(model, tek_girdi, arch, num_reg, 224, patch_size)

    assert bool(torch.isfinite(cikti_1).all() and torch.isfinite(cikti_2).all()), (
        f"{model_key} tek görüntü kontrolünde NaN/Inf üretti!"
    )
    maks_fark = float((cikti_1 - cikti_2).abs().max().item())
    assert maks_fark <= 1e-5, (
        f"{model_key} determinizm testi başarısız: maks fark={maks_fark:.3e} > 1e-5"
    )

    print(
        f"  total_params={total_params:,}, trainable_params={trainable_params}, "
        f"num_register_tokens={num_reg}, determinizm_maks_fark={maks_fark:.3e}"
    )

    kontrol_kaydi: dict[str, Any] = {
        "hf_id": hf_id,
        "arch": arch,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "num_register_tokens": num_reg,
        "processor_mean": proc_mean,
        "processor_std": proc_std,
        "protocol_mean": tablo_mean,
        "protocol_std": tablo_std,
        "processor_matches_protocol": norm_eslesiyor,
        "single_image_max_abs_diff": maks_fark,
    }
    return model, kontrol_kaydi

# %%
# 4.2 Karmaşıklık ölçümü, 7 öznitelik matrisinin çıkarımı ve önbellek yönetimi (PROTOCOL.md 4.3, 7, 10, 12)


def validate_saved_feature_matrix(
    matrix_path: Path,
    expected_rows: int,
    expected_dim: int,
) -> tuple[int, int]:
    """Diskteki .npy öznitelik matrisinin şeklini, veri tipini (float32) ve NaN/Inf içermediğini doğrular."""
    arr = np.load(matrix_path, mmap_mode="r")
    try:
        assert arr.shape == (expected_rows, expected_dim), (
            f"{matrix_path.name} şekil hatası: alınan={arr.shape}, beklenen={(expected_rows, expected_dim)}"
        )
        assert arr.dtype == np.float32, f"{matrix_path.name} veri tipi float32 değil: {arr.dtype}"
        # Bellek dostu bloklarla sonluluk kontrolü
        for bas in range(0, expected_rows, 4096):
            dilim = np.asarray(arr[bas : bas + 4096])
            if not bool(np.isfinite(dilim).all()):
                raise RuntimeError(f"{matrix_path.name} içinde NaN veya Inf tespit edildi!")
        return int(arr.shape[0]), int(arr.shape[1])
    finally:
        if getattr(arr, "_mmap", None) is not None:
            arr._mmap.close()


def measure_flops_and_gpu_throughput(
    model: torch.nn.Module,
    model_key: str,
    spec: Mapping[str, Any],
    num_register_tokens: int,
    resolution: int,
    rgb_uint8: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
    warmup_batches: int = 10,
    measure_batches: int = 50,
) -> tuple[int, float]:
    """
    PROTOCOL.md Bölüm 10 (v1.4) uyarınca:
    1. FlopCounterMode ile tek görüntülük ileri geçiş + havuzlama FLOP değerini ölçer.
    2. Kanonik sıradaki ilk 64x60 görüntüyü önceden ön işler; asıl çıkarımdan önce ayrı bir döngüde
       10 batch ısıtma + 50 batch ölçüm ile (her ölçümde torch.cuda.synchronize() kullanarak)
       yalnızca GPU ileri geçiş + havuzlama hızını (görüntü/sn) hesaplar.
    """
    arch = str(spec["arch"])
    patch_size = int(spec["patch_size"])
    mean = MODEL_NORMALIZATION[model_key]["mean"]
    std = MODEL_NORMALIZATION[model_key]["std"]

    # 1) Görüntü başına FLOP ölçümü (FlopCounterMode torch.no_grad ile çalıştırılır)
    tek_ornek = preprocess_rgb_batch(rgb_uint8[:1], resolution, mean, std).to(device)
    with torch.no_grad(), FlopCounterMode(display=False) as flop_sayaci:
        _ = forward_vision_features(model, tek_ornek, arch, num_register_tokens, resolution, patch_size)
    flops_per_image = int(flop_sayaci.get_total_flops())
    assert flops_per_image > 0, f"{model_key} ({resolution}px) FLOP değeri 0 döndü!"
    del tek_ornek

    # 2) Kanonik sıradaki ilk 64 x 60 = 3.840 görüntünün CPU'da önceden ön işlenmesi
    toplam_batch = warmup_batches + measure_batches
    gerekli_goruntu = batch_size * toplam_batch
    assert len(rgb_uint8) >= gerekli_goruntu, "Hız ölçümü için yeterli görüntü yok."

    on_islenmis_batchler: list[torch.Tensor] = [
        preprocess_rgb_batch(
            rgb_uint8[b * batch_size : (b + 1) * batch_size],
            resolution=resolution,
            mean=mean,
            std=std,
        )
        for b in range(toplam_batch)
    ]

    toplam_gpu_suresi = 0.0
    with torch.inference_mode():
        # Isıtma adımları (10 batch)
        for b in range(warmup_batches):
            x_gpu = on_islenmis_batchler[b].to(device)
            _ = forward_vision_features(model, x_gpu, arch, num_register_tokens, resolution, patch_size)
            del x_gpu
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        # Ölçüm adımları (50 batch; yalnızca GPU ileri geçiş + havuzlama süresi toplanır)
        for b in range(warmup_batches, toplam_batch):
            x_gpu = on_islenmis_batchler[b].to(device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = forward_vision_features(model, x_gpu, arch, num_register_tokens, resolution, patch_size)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            toplam_gpu_suresi += time.perf_counter() - t0
            del x_gpu

    del on_islenmis_batchler
    gc.collect()

    olculen_goruntu_sayisi = measure_batches * batch_size
    throughput = float(olculen_goruntu_sayisi / max(toplam_gpu_suresi, 1e-12))
    return flops_per_image, throughput


def extract_full_feature_matrix(
    model: torch.nn.Module,
    model_key: str,
    spec: Mapping[str, Any],
    num_register_tokens: int,
    resolution: int,
    rgb_uint8: np.ndarray,
    out_path: Path,
    device: torch.device,
    batch_size: int = 64,
) -> float:
    """
    27.000 görüntünün tamamını kanonik sırada (batch=64, fp32, ön işleme dahil uçtan uca)
    işleyerek öznitelik matrisini çıkarır, isfinite kontrolünden geçirir ve atomik olarak kaydeder.
    Döndürülen: uçtan uca çıkarım süresi (saniye).
    """
    arch = str(spec["arch"])
    patch_size = int(spec["patch_size"])
    feat_dim = int(spec["feature_dim"])
    mean = MODEL_NORMALIZATION[model_key]["mean"]
    std = MODEL_NORMALIZATION[model_key]["std"]
    n_goruntu = len(rgb_uint8)

    oznitelik_matrisi = np.empty((n_goruntu, feat_dim), dtype=np.float32)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    baslangic = time.perf_counter()

    with torch.inference_mode():
        for bas in tqdm(
            range(0, n_goruntu, batch_size),
            desc=f"Öznitelik çıkarılıyor: {model_key}_{resolution}",
        ):
            bitis = min(bas + batch_size, n_goruntu)
            batch_uint8 = rgb_uint8[bas:bitis]
            x_gpu = preprocess_rgb_batch(batch_uint8, resolution, mean, std).to(device)
            feat_gpu = forward_vision_features(
                model=model,
                pixel_values=x_gpu,
                arch=arch,
                num_register_tokens=num_register_tokens,
                resolution=resolution,
                patch_size=patch_size,
            )
            if not bool(torch.isfinite(feat_gpu).all()):
                raise RuntimeError(
                    f"{model_key}_{resolution} çıkarımında [{bas}:{bitis}] aralığında NaN/Inf tespit edildi!"
                )
            oznitelik_matrisi[bas:bitis] = feat_gpu.cpu().numpy().astype(np.float32, copy=False)
            del x_gpu, feat_gpu

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    uc_uca_sure = float(time.perf_counter() - baslangic)

    # Kaydetmeden önce tam matris üzerinde son kontrol (PROTOCOL.md 4.3)
    if not bool(np.isfinite(oznitelik_matrisi).all()):
        raise RuntimeError(f"{model_key}_{resolution} tam matris kontrolünde NaN/Inf tespit edildi!")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    gecici_yol = out_path.with_name(out_path.stem + "_tmp.npy")
    np.save(gecici_yol, oznitelik_matrisi)
    gecici_yol.replace(out_path)

    boyut_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"  Kaydedildi: {out_path.name} | şekil={oznitelik_matrisi.shape} | "
        f"boyut={boyut_mb:.1f} MB | uçtan uca süre={uc_uca_sure:.1f} sn"
    )
    del oznitelik_matrisi
    gc.collect()
    return uc_uca_sure


def run_feature_extraction_pipeline(
    rgb_uint8: np.ndarray | None,
    features_dir: Path,
    complexity_csv_path: Path,
    model_checks_path: Path,
    is_kaggle: bool,
) -> tuple[bool, pd.DataFrame | None, dict[str, Any] | None]:
    """
    7 öznitelik matrisini, complexity.csv tablosunu ve model_checks.json kaydını yönetir.
    Her model için matrisler, complexity satırları ve model_checks kaydı tamsa model yüklenmez.
    """
    beklenen_satir_sayisi = int(len(rgb_uint8)) if rgb_uint8 is not None else TOTAL_IMAGES

    mevcut_comp_satirlari: dict[tuple[str, int], dict[str, Any]] = {}
    if complexity_csv_path.is_file():
        eski_df = pd.read_csv(complexity_csv_path)
        for satir in eski_df.to_dict(orient="records"):
            mevcut_comp_satirlari[(str(satir["model"]), int(satir["resolution"]))] = satir

    model_checks: dict[str, Any] = (
        json.loads(model_checks_path.read_text(encoding="utf-8"))
        if model_checks_path.is_file()
        else {"protocol_version": PROTOCOL_VERSION, "models": {}}
    )

    tum_matrisler_diskte = all(
        (features_dir / f"{gorev['name']}.npy").is_file() for gorev in FEATURE_MATRIX_TASKS
    )
    tum_olcumler_diskte = all(
        (gorev["model"], int(gorev["resolution"])) in mevcut_comp_satirlari
        for gorev in FEATURE_MATRIX_TASKS
    )
    tum_kontroller_diskte = all(
        m_adi in model_checks.get("models", {}) for m_adi in FROZEN_MODEL_SPECS
    )

    if tum_matrisler_diskte and (tum_olcumler_diskte and tum_kontroller_diskte or not torch.cuda.is_available()):
        print("=== 7 Öznitelik Matrisinin Tamamı Diskte Mevcut (Modeller Yüklenmedi) ===")
        for gorev in FEATURE_MATRIX_TASKS:
            matris_yolu = features_dir / f"{gorev['name']}.npy"
            satir_sayisi, sutun_sayisi = validate_saved_feature_matrix(
                matrix_path=matris_yolu,
                expected_rows=beklenen_satir_sayisi,
                expected_dim=int(gorev["feature_dim"]),
            )
            print(f"  Doğrulandı: {matris_yolu.name:22s} -> ({satir_sayisi}, {sutun_sayisi}) float32")

        comp_df = pd.read_csv(complexity_csv_path) if complexity_csv_path.is_file() else None
        checks = model_checks if model_checks_path.is_file() else None
        return True, comp_df, checks

    if not torch.cuda.is_available():
        eksik_adlar = [
            g["name"]
            for g in FEATURE_MATRIX_TASKS
            if not (features_dir / f"{g['name']}.npy").is_file()
        ]
        print(
            "BİLGİ: GPU (CUDA) algılanmadı ve öznitelik matrisleri yerel diskte bulunmuyor "
            f"({len(eksik_adlar)}/7 eksik).\n"
            "Model yükleme, öznitelik çıkarımı ve T4 karmaşıklık ölçümü atlandı; "
            "sentetik birim testleri çalıştırılacaktır."
        )
        return False, None, None

    if rgb_uint8 is None:
        raise RuntimeError(
            "Öznitelik çıkarımı için RGB uint8 önbelleği (cache/eurosat_rgb_uint8.npy) gerekli ancak yüklenemedi!"
        )

    device = torch.device("cuda")
    hf_token = get_hf_token(is_kaggle=is_kaggle)
    gorev_anahtar_sirasi = [(g["model"], int(g["resolution"])) for g in FEATURE_MATRIX_TASKS]
    gorev_anahtar_kumesi = set(gorev_anahtar_sirasi)

    for model_key, spec in FROZEN_MODEL_SPECS.items():
        cozunurlukler = [int(r) for r in spec["resolutions"]]
        eksik_matris_var = any(
            not (features_dir / f"{model_key}_{r}.npy").is_file() for r in cozunurlukler
        )
        eksik_olcum_var = any(
            (model_key, r) not in mevcut_comp_satirlari for r in cozunurlukler
        )
        eksik_kontrol_var = model_key not in model_checks.get("models", {})

        if not (eksik_matris_var or eksik_olcum_var or eksik_kontrol_var):
            for r in cozunurlukler:
                validate_saved_feature_matrix(
                    features_dir / f"{model_key}_{r}.npy",
                    beklenen_satir_sayisi,
                    int(spec["feature_dim"]),
                )
            print(f"BİLGİ: {model_key} matrisleri ve ölçümleri diskte tam; model yüklenmedi.")
            continue

        model, kontrol_kaydi = load_and_verify_vision_backbone(
            model_key=model_key,
            spec=spec,
            rgb_sample_uint8=rgb_uint8[:1],
            device=device,
            hf_token=hf_token,
        )
        model_checks.setdefault("models", {})[model_key] = kontrol_kaydi
        _write_json(model_checks_path, model_checks)

        num_reg = int(kontrol_kaydi["num_register_tokens"])
        total_params = int(kontrol_kaydi["total_params"])
        trainable_params = int(kontrol_kaydi["trainable_params"])

        for res in cozunurlukler:
            matris_yolu = features_dir / f"{model_key}_{res}.npy"
            matris_vardi = matris_yolu.is_file()
            olcum_gerekli = (model_key, res) not in mevcut_comp_satirlari

            flops_degeri: int | None = None
            throughput_degeri: float | None = None
            uc_uca_sure: float | None = None

            # Hız ve FLOP ölçümü yalnızca bu çiftin satırı complexity.csv'de yoksa yapılır (PROTOCOL.md 10 v1.4)
            if olcum_gerekli:
                flops_degeri, throughput_degeri = measure_flops_and_gpu_throughput(
                    model=model,
                    model_key=model_key,
                    spec=spec,
                    num_register_tokens=num_reg,
                    resolution=res,
                    rgb_uint8=rgb_uint8,
                    device=device,
                    batch_size=FEATURE_BATCH_SIZE,
                    warmup_batches=THROUGHPUT_WARMUP_BATCHES,
                    measure_batches=THROUGHPUT_MEASURE_BATCHES,
                )
                print(
                    f"  Karmaşıklık ({model_key} @ {res}px): "
                    f"FLOP/gör={flops_degeri:,} | GPU hızı={throughput_degeri:.1f} gör/sn"
                )

            if matris_vardi:
                validate_saved_feature_matrix(matris_yolu, beklenen_satir_sayisi, int(spec["feature_dim"]))
                print(f"  Mevcut matris doğrulandı (yeniden çıkarılmadı): {matris_yolu.name}")
            else:
                uc_uca_sure = extract_full_feature_matrix(
                    model=model,
                    model_key=model_key,
                    spec=spec,
                    num_register_tokens=num_reg,
                    resolution=res,
                    rgb_uint8=rgb_uint8,
                    out_path=matris_yolu,
                    device=device,
                    batch_size=FEATURE_BATCH_SIZE,
                )

            if olcum_gerekli and flops_degeri is not None and throughput_degeri is not None:
                mevcut_comp_satirlari[(model_key, res)] = {
                    "model": model_key,
                    "resolution": res,
                    "total_params": total_params,
                    "trainable_params": trainable_params,
                    "flops_per_image": flops_degeri,
                    "throughput_img_per_s": round(throughput_degeri, 3),
                    "feature_extract_time_s": (
                        round(uc_uca_sure, 3) if uc_uca_sure is not None else np.nan
                    ),
                    "lp_train_time_s": np.nan,
                    "lp_infer_time_s": np.nan,
                    "knn_train_time_s": np.nan,
                    "knn_infer_time_s": np.nan,
                }
                sirali_satirlar = [
                    mevcut_comp_satirlari[anahtar]
                    for anahtar in gorev_anahtar_sirasi
                    if anahtar in mevcut_comp_satirlari
                ] + [
                    satir
                    for anahtar, satir in mevcut_comp_satirlari.items()
                    if anahtar not in gorev_anahtar_kumesi
                ]
                ara_df = pd.DataFrame(sirali_satirlar, columns=COMPLEXITY_COLUMNS)
                complexity_csv_path.parent.mkdir(parents=True, exist_ok=True)
                ara_df.to_csv(complexity_csv_path, index=False)

        # Bir model tamamlandığında GPU belleği derhal boşaltılır
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # İki DINOv3 modelinin parametre sayısı eşitliği doğrulaması (PROTOCOL.md 4 ve 11)
    if "dinov3_sat" in model_checks["models"] and "dinov3_web" in model_checks["models"]:
        sat_p = int(model_checks["models"]["dinov3_sat"]["total_params"])
        web_p = int(model_checks["models"]["dinov3_web"]["total_params"])
        assert sat_p == web_p, (
            f"DINOv3-SAT ({sat_p}) ve DINOv3-Web ({web_p}) parametre sayıları eşit değil!"
        )
        model_checks["dinov3_params_equal"] = True
        model_checks["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        _write_json(model_checks_path, model_checks)

    comp_df = pd.read_csv(complexity_csv_path) if complexity_csv_path.is_file() else None
    return True, comp_df, model_checks


FEATURES_READY, COMPLEXITY_DF, MODEL_CHECKS = run_feature_extraction_pipeline(
    rgb_uint8=RGB_UINT8,
    features_dir=FEATURES_DIR,
    complexity_csv_path=COMPLEXITY_CSV_PATH,
    model_checks_path=MODEL_CHECKS_JSON_PATH,
    is_kaggle=IS_KAGGLE,
)

if COMPLEXITY_DF is not None:
    print("\n=== Karmaşıklık Ölçümleri Özeti (results/complexity.csv) ===")
    print(COMPLEXITY_DF.to_string(index=False))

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
# Bu bölüm üç katmanlı doğrulama yapar:
# 1. **Sentetik birim testleri:** Dosya veya GPU gerektirmeyen saf veri, bölme, coğrafi bloklama, few-shot, ön işleme (`resize_uint8_bicubic`, `preprocess_rgb_batch`) ve DINOv3 token havuzlama (`pool_dinov3_tokens`) fonksiyonlarını her ortamda `assert` ile doğrular.
# 2. **Gerçek veri protokol testleri (`PROTOCOL.md` Bölüm 11, madde 1–6):** `splits/` dosyaları mevcutsa veri ve bölme kurallarını gerçek çıktılar üzerinde denetler.
# 3. **Öznitelik ve model protokol testleri (`PROTOCOL.md` Bölüm 11, madde 7–10):** 7 öznitelik matrisi ve `results/model_checks.json` mevcutsa matris şekillerini, sonluluğu (`NaN/Inf` yokluğu), tek görüntü determinizmini (`≤ 1e-5`), DINOv3 parametre eşitliğini ve Web/CLIP processor normalizasyon eşleşmesini `assert` ile doğrular.

# %%
# 9.1 Sentetik veri ve ön işleme birim testleri (GPU ve ham veri olmadan her ortamda çalışır)


def run_synthetic_unit_tests() -> None:
    """Saf veri, bölme, bloklama, few-shot, ön işleme ve token havuzlama fonksiyonlarını test eder."""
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

    dengesiz_bloklar = []
    dengesiz_etiketler = []
    for _ in range(90):
        dengesiz_bloklar.append([0, 0])
        dengesiz_etiketler.append(0)
    for _ in range(200):
        dengesiz_bloklar.append([0, 1])
        dengesiz_etiketler.append(0)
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

    cozumsuz_hata = False
    try:
        make_geo_test_split(
            indices=d_idx,
            labels=d_lbl,
            blocks=d_blk,
            target_ratio=0.15,
            start_seed=42,
            min_test_per_class=500,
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

    # 7) Ön işleme testleri (PROTOCOL.md 4.2): R=64 kopyası, BICUBIC [0,255] aralığı ve normalizasyon formülü
    rng_img = np.random.default_rng(7)
    sentetik_rgb = rng_img.integers(0, 256, size=(3, 64, 64, 3), dtype=np.uint8)

    r64 = resize_uint8_bicubic(sentetik_rgb, resolution=64)
    assert r64.shape == (3, 64, 64, 3) and r64.dtype == np.uint8
    assert np.array_equal(r64, sentetik_rgb), "R=64'te piksel değerleri değişmemelidir!"
    assert not np.shares_memory(r64, sentetik_rgb), "R=64 çıktısı bağımsız bir np.array kopyası olmalıdır!"

    for hedef_r in (128, 224):
        buyuk = resize_uint8_bicubic(sentetik_rgb, resolution=hedef_r)
        assert buyuk.shape == (3, hedef_r, hedef_r, 3) and buyuk.dtype == np.uint8
        assert int(buyuk.min()) >= 0 and int(buyuk.max()) <= 255

    # Sabit değerli görüntü üzerinde normalizasyon formülü kontrolü: ((piksel / 255) - mean) / std
    sabit_rgb = np.zeros((1, 64, 64, 3), dtype=np.uint8)
    sabit_rgb[..., 0] = 255
    sabit_rgb[..., 1] = 0
    sabit_rgb[..., 2] = 128
    sat_mean = MODEL_NORMALIZATION["dinov3_sat"]["mean"]
    sat_std = MODEL_NORMALIZATION["dinov3_sat"]["std"]
    norm_tensor = preprocess_rgb_batch(sabit_rgb, resolution=64, mean=sat_mean, std=sat_std)
    assert norm_tensor.shape == (1, 3, 64, 64) and norm_tensor.dtype == torch.float32
    assert bool(torch.isfinite(norm_tensor).all())
    for kanal_i, piksel_degeri in enumerate((255.0, 0.0, 128.0)):
        beklenen_kanal = ((piksel_degeri / 255.0) - sat_mean[kanal_i]) / sat_std[kanal_i]
        assert torch.allclose(
            norm_tensor[0, kanal_i],
            torch.full((64, 64), beklenen_kanal, dtype=torch.float32),
            atol=1e-6,
        ), f"Kanal {kanal_i} normalizasyon formülü hatalı!"

    # 8) DINOv3 token havuzlama (PROTOCOL.md 4.1) ve FlopCounterMode kontrolü
    sahte_gizli = torch.zeros((2, 1 + 4 + 16, 1024), dtype=torch.float32)
    sahte_gizli[:, 0, :] = 2.0        # CLS token
    sahte_gizli[:, 1:5, :] = 99999.0  # Register token'ları (havuzlamaya kesinlikle katılmamalı)
    sahte_gizli[:, 5:, :] = 4.0       # 16 adet patch token
    havuzlanmis = pool_dinov3_tokens(sahte_gizli, num_register_tokens=4, expected_patches=16)
    assert havuzlanmis.shape == (2, 2048) and havuzlanmis.dtype == torch.float32
    assert torch.allclose(havuzlanmis[:, :1024], torch.full((2, 1024), 2.0))
    assert torch.allclose(havuzlanmis[:, 1024:], torch.full((2, 1024), 4.0))

    token_hatasi = False
    try:
        pool_dinov3_tokens(sahte_gizli, num_register_tokens=4, expected_patches=64)
    except AssertionError:
        token_hatasi = True
    assert token_hatasi, "Yanlış patch sayısında AssertionError fırlatılmadı!"

    kucuk_katman = torch.nn.Linear(16, 8, bias=False)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        _ = kucuk_katman(torch.ones((1, 16), dtype=torch.float32))
    assert fc.get_total_flops() == 2 * 16 * 8, "FlopCounterMode beklenen FLOP değerini vermedi!"

    # 9) run_feature_extraction_pipeline yarıda kalan koşu kurtarma ve önbellek kontrol akışı testi (GPU gerektirmez)
    import contextlib
    import io as _io
    import tempfile
    from unittest.mock import patch

    yuklenen_modeller: list[str] = []
    olculen_ciftler: list[tuple[str, int]] = []
    cikarilan_ciftler: list[tuple[str, int]] = []

    def _sahte_model_yukle(
        model_key: str,
        spec: Mapping[str, Any],
        rgb_sample_uint8: np.ndarray,
        device: torch.device,
        hf_token: str | None,
    ) -> tuple[torch.nn.Module, dict[str, Any]]:
        yuklenen_modeller.append(model_key)
        param_sayisi = 303_129_600 if spec["arch"] == "dinov3" else 303_179_776
        return torch.nn.Identity(), {
            "hf_id": str(spec["hf_id"]),
            "arch": str(spec["arch"]),
            "total_params": param_sayisi,
            "trainable_params": 0,
            "num_register_tokens": 4 if spec["arch"] == "dinov3" else 0,
            "processor_mean": list(MODEL_NORMALIZATION[model_key]["mean"]),
            "processor_std": list(MODEL_NORMALIZATION[model_key]["std"]),
            "protocol_mean": list(MODEL_NORMALIZATION[model_key]["mean"]),
            "protocol_std": list(MODEL_NORMALIZATION[model_key]["std"]),
            "processor_matches_protocol": True,
            "single_image_max_abs_diff": 0.0,
        }

    def _sahte_olcum(
        model: torch.nn.Module,
        model_key: str,
        spec: Mapping[str, Any],
        num_register_tokens: int,
        resolution: int,
        rgb_uint8: np.ndarray,
        device: torch.device,
        batch_size: int = 64,
        warmup_batches: int = 10,
        measure_batches: int = 50,
    ) -> tuple[int, float]:
        olculen_ciftler.append((model_key, int(resolution)))
        return 1_000_000 * int(resolution), 250.0

    def _sahte_cikarim(
        model: torch.nn.Module,
        model_key: str,
        spec: Mapping[str, Any],
        num_register_tokens: int,
        resolution: int,
        rgb_uint8: np.ndarray,
        out_path: Path,
        device: torch.device,
        batch_size: int = 64,
    ) -> float:
        cikarilan_ciftler.append((model_key, int(resolution)))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sahte_matris = np.zeros((len(rgb_uint8), int(spec["feature_dim"])), dtype=np.float32)
        np.save(out_path, sahte_matris)
        return 12.5

    with tempfile.TemporaryDirectory() as gecici_dizin_str:
        gecici_dizin = Path(gecici_dizin_str)
        sahte_feat_dir = gecici_dizin / "features"
        sahte_comp_csv = gecici_dizin / "results" / "complexity.csv"
        sahte_checks_json = gecici_dizin / "results" / "model_checks.json"
        sahte_rgb_yigin = np.zeros((8, 64, 64, 3), dtype=np.uint8)

        with (
            patch.dict(
                globals(),
                {
                    "load_and_verify_vision_backbone": _sahte_model_yukle,
                    "measure_flops_and_gpu_throughput": _sahte_olcum,
                    "extract_full_feature_matrix": _sahte_cikarim,
                },
            ),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "empty_cache", return_value=None),
            contextlib.redirect_stdout(_io.StringIO()),
        ):
            # (1) İlk çalıştırma: 3 model yüklenir, 7 ölçüm ve 7 çıkarım yapılır, complexity.csv 7 satır olur
            hazir_1, comp_1, _ = run_feature_extraction_pipeline(
                rgb_uint8=sahte_rgb_yigin,
                features_dir=sahte_feat_dir,
                complexity_csv_path=sahte_comp_csv,
                model_checks_path=sahte_checks_json,
                is_kaggle=False,
            )
            assert hazir_1 is True and comp_1 is not None and len(comp_1) == 7
            assert yuklenen_modeller == ["dinov3_sat", "dinov3_web", "clip"]
            assert len(olculen_ciftler) == 7 and len(cikarilan_ciftler) == 7

            # (2) Tek bir matris (clip_224.npy) ve complexity.csv'deki satırı silinip yeniden çalıştırılır
            yuklenen_modeller.clear()
            olculen_ciftler.clear()
            cikarilan_ciftler.clear()
            (sahte_feat_dir / "clip_224.npy").unlink()
            eksik_comp = comp_1[~((comp_1["model"] == "clip") & (comp_1["resolution"] == 224))]
            assert len(eksik_comp) == 6
            eksik_comp.to_csv(sahte_comp_csv, index=False)

            hazir_2, comp_2, _ = run_feature_extraction_pipeline(
                rgb_uint8=sahte_rgb_yigin,
                features_dir=sahte_feat_dir,
                complexity_csv_path=sahte_comp_csv,
                model_checks_path=sahte_checks_json,
                is_kaggle=False,
            )
            assert hazir_2 is True and comp_2 is not None and len(comp_2) == 7, (
                f"Yeniden çalıştırma sonrası complexity.csv 7 satır olmalıydı, alınan: {len(comp_2) if comp_2 is not None else None}"
            )
            assert yuklenen_modeller == ["clip"], f"Yalnızca clip yüklenmeliydi: {yuklenen_modeller}"
            assert olculen_ciftler == [("clip", 224)], f"Yalnızca (clip, 224) ölçülmeliydi: {olculen_ciftler}"
            assert cikarilan_ciftler == [("clip", 224)], f"Yalnızca (clip, 224) çıkarılmalıydı: {cikarilan_ciftler}"

            # (3) Bütün çıktılar diskte tamken hiçbir model yüklenmez, ölçüm/çıkarım yapılmaz
            yuklenen_modeller.clear()
            olculen_ciftler.clear()
            cikarilan_ciftler.clear()
            hazir_3, comp_3, _ = run_feature_extraction_pipeline(
                rgb_uint8=sahte_rgb_yigin,
                features_dir=sahte_feat_dir,
                complexity_csv_path=sahte_comp_csv,
                model_checks_path=sahte_checks_json,
                is_kaggle=False,
            )
            assert hazir_3 is True and comp_3 is not None and len(comp_3) == 7
            assert yuklenen_modeller == [] and olculen_ciftler == [] and cikarilan_ciftler == []

    print("BAŞARILI: Tüm sentetik birim testleri (9/9 grup: veri + ön işleme + havuzlama + önbellek akışı) hatasız geçti.")


run_synthetic_unit_tests()

# %%
# 9.2 Gerçek EuroSAT bölme ve öznitelik protokol doğrulama testleri (PROTOCOL.md 11)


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

    print("BAŞARILI: Gerçek EuroSAT bölme protokol testleri (6/6 madde) geçti.")


def run_feature_unit_tests(
    features_dir: Path,
    model_checks: Mapping[str, Any] | None,
) -> None:
    """
    PROTOCOL.md 11. bölümdeki öznitelik ve model doğrulama maddelerini (7-10)
    7 adet .npy matrisi ve results/model_checks.json üzerinden assert ile denetler.
    """
    # Madde 7: Öznitelik matrisleri 27.000 x 2048 (DINOv3) / 27.000 x 1024 (CLIP); NaN/Inf yok
    for gorev in FEATURE_MATRIX_TASKS:
        matris_yolu = features_dir / f"{gorev['name']}.npy"
        assert matris_yolu.is_file(), f"Öznitelik matrisi eksik: {matris_yolu}"
        satir, sutun = validate_saved_feature_matrix(
            matrix_path=matris_yolu,
            expected_rows=TOTAL_IMAGES,
            expected_dim=int(gorev["feature_dim"]),
        )
        assert (satir, sutun) == (TOTAL_IMAGES, int(gorev["feature_dim"]))

    assert model_checks is not None and "models" in model_checks, (
        "Öznitelik matrisleri mevcut ancak results/model_checks.json bulunamadı!"
    )
    kayitli_modeller = model_checks["models"]
    for m_adi in ("dinov3_sat", "dinov3_web", "clip"):
        assert m_adi in kayitli_modeller, f"model_checks.json içinde '{m_adi}' kaydı eksik!"

    # Madde 8: Aynı görüntü iki kez verildiğinde aynı öznitelik (tolerans 1e-5)
    for m_adi in ("dinov3_sat", "dinov3_web", "clip"):
        fark = float(kayitli_modeller[m_adi]["single_image_max_abs_diff"])
        assert fark <= 1e-5, f"{m_adi} tek görüntü determinizm farkı toleransı aşıyor: {fark}"

    # Madde 9: İki DINOv3 modelinin parametre sayısı eşit
    sat_param = int(kayitli_modeller["dinov3_sat"]["total_params"])
    web_param = int(kayitli_modeller["dinov3_web"]["total_params"])
    assert sat_param > 0 and sat_param == web_param, (
        f"DINOv3 parametre sayıları eşit değil: SAT={sat_param}, Web={web_param}"
    )

    # Madde 10: Web ve CLIP normalizasyon değerleri processor ile eşleşiyor
    for m_adi in ("dinov3_web", "clip"):
        m_kayit = kayitli_modeller[m_adi]
        assert bool(m_kayit["processor_matches_protocol"]) is True, (
            f"{m_adi} processor normalizasyon eşleşme bayrağı False!"
        )
        assert np.allclose(
            m_kayit["processor_mean"], MODEL_NORMALIZATION[m_adi]["mean"], atol=1e-6
        ), f"{m_adi} processor mean protokolle eşleşmiyor!"
        assert np.allclose(
            m_kayit["processor_std"], MODEL_NORMALIZATION[m_adi]["std"], atol=1e-6
        ), f"{m_adi} processor std protokolle eşleşmiyor!"

    print("BAŞARILI: Gerçek öznitelik matrisleri ve model protokol testleri (4/4 madde) geçti.")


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
    print("BİLGİ: splits/ dosyaları henüz üretilmediği için gerçek veri bölme testleri atlandı.")

if all(g["path"].is_file() for g in FEATURE_MATRIX_TASKS):
    _yuklu_kontroller = MODEL_CHECKS
    if _yuklu_kontroller is None and MODEL_CHECKS_JSON_PATH.is_file():
        _yuklu_kontroller = json.loads(MODEL_CHECKS_JSON_PATH.read_text(encoding="utf-8"))
    run_feature_unit_tests(features_dir=FEATURES_DIR, model_checks=_yuklu_kontroller)
else:
    print(
        "BİLGİ: Öznitelik matrisleri (features/*.npy) yerel diskte bulunmadığı için "
        "gerçek öznitelik protokol testleri atlandı; Kaggle koşusunda otomatik çalışacaktır."
    )

# %% [markdown]
# ## 10. Demo

# %% [markdown]
# ## Çıktı paketi
#
# Kaggle ortamında çalışıldığında `splits/`, `figures/` ve `results/` klasörlerini (`splits/manifest.json` dahil; `PROTOCOL.md`, `features/`, `cache/` ve `data/` hariç) tek bir `/kaggle/working/ciktilar.zip` arşivinde toplar.

# %%
# Kaggle çıktılarının tekil küçük zip arşivinde paketlenmesi (PROTOCOL.md 12 v1.4)


def build_kaggle_output_zip(
    root_dir: Path,
    zip_path: Path,
    include_dirs: Sequence[str] = ("splits", "figures", "results"),
) -> pd.DataFrame:
    """
    Belirtilen klasörlerdeki dosyaları (features/, cache/, data/ ve PROTOCOL.md hariç)
    zip_path arşivine yazar ve içerik tablosunu döndürür.
    """
    yasak_klasorler = {"features", "cache", "data"}
    assert yasak_klasorler.isdisjoint(set(include_dirs)), "Yasaklı klasör zip listesine eklendi!"

    kayitlar: list[dict[str, Any]] = []
    gecici_zip = zip_path.with_suffix(".zip.tmp")

    with zipfile.ZipFile(gecici_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for klasor_adi in include_dirs:
            klasor_yolu = root_dir / klasor_adi
            if not klasor_yolu.is_dir():
                continue
            for dosya in sorted(klasor_yolu.rglob("*")):
                if not dosya.is_file() or dosya.name.endswith(".tmp"):
                    continue
                arsiv_ici_yol = dosya.relative_to(root_dir).as_posix()
                zf.write(dosya, arcname=arsiv_ici_yol)
                bilgi = zf.getinfo(arsiv_ici_yol)
                kayitlar.append(
                    {
                        "dosya": arsiv_ici_yol,
                        "ham_kb": round(bilgi.file_size / 1024, 2),
                        "sikistirilmis_kb": round(bilgi.compress_size / 1024, 2),
                    }
                )

    gecici_zip.replace(zip_path)
    return pd.DataFrame(kayitlar)


if IS_KAGGLE:
    _zip_icerik_df = build_kaggle_output_zip(ROOT_DIR, OUTPUT_ZIP_PATH)
    _toplam_zip_mb = OUTPUT_ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"=== Çıktı Paketi Oluşturuldu: {OUTPUT_ZIP_PATH} ({_toplam_zip_mb:.2f} MB) ===")
    if len(_zip_icerik_df) > 0:
        print(_zip_icerik_df.to_string(index=False))
    else:
        print("  Uyarı: Arşive eklenecek dosya bulunamadı.")
else:
    print("BİLGİ: IS_KAGGLE=False olduğu için ciktilar.zip üretimi atlandı.")
