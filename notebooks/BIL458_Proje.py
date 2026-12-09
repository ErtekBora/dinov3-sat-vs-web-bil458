# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Uydu Görüntülerinde Alana Özgü Ön Eğitimin Etkisi: Uydu ve Web Verisiyle Ön Eğitimli DINOv3 Modellerinin EuroSAT Üzerinde Karşılaştırılması
#
# - **Ders:** BİL458 Bilgisayarlı Görme — Doç. Dr. Murat GEZER
# - **Ekip:** Furkan Başarır (23120205018), Bora Ertek (23120205040), Furkan Topçu (24120205080)
# - **Protokol Sürümü:** `PROTOCOL.md` v1.8
#
# Bu çalışma defteri, deney protokolündeki bütün kararları dış kod bağımlılığı olmaksızın tek başına uygulayan uçtan uca teslim defteridir. Hesaplanan tüm ara ürünler (`splits/`, `cache/`, `features/`, `results/`, `figures/`) atomik olarak diske kaydedilir; kayıtlı ve doğrulanmış dosya mevcutsa yeniden hesaplanmadan doğrudan yüklenir.

# %% [markdown]
# ## Nasıl Çalıştırılır?
#
# 1. **Kaggle Sıfırdan Temiz Çalıştırma (Teslim Koşusu):** Hiçbir girdi veri kümesi (*Input*) bağlamadan sağ panelden **`Accelerator = GPU T4`** ve **`Internet = On`** seçilir; **Add-ons → Secrets** altında `HF_TOKEN` anahtarının etkin olduğu ve Hugging Face hesabında `facebook/dinov3-vitl16-pretrain-sat493m` ile `facebook/dinov3-vitl16-pretrain-lvd1689m` modellerinin lisans onayının verildiği doğrulanır. **`Save Version → Save & Run All`** başlatıldığında Zenodo indirme ve bölmeler (~10–17 dk), 7 öznitelik matrisinin çıkarımı (~95 dk), ResNet-18 25 tam ince ayar koşusu (~150 dk), dondurulmuş öznitelikler üzerinde 580 LP/kNN koşusu (~33 dk), bootstrap/görseller/testler/demo (~8 dk) sırasıyla toplam **~4,8–5,2 saatte** tamamlanır ve çıktılar `/kaggle/working/ciktilar.zip` arşivinde paketlenir.
# 2. **Sunum Günü Modu (Canlı Demo):** Final sürümün çıktısı (ve varsa öznitelik/önbellek veri kümesi) **Add Input** ile oturuma bağlanıp bir kez **`Run All`** çalıştırılır (`sync_kaggle_inputs` tüm hazır dosyaları `/kaggle/working` altına kopyalar; Faz 1–5 yeniden eğitim yapmadan ~1,5–2,7 dakikada atlanır ve modeller demo önbelleğine hazırlanır). Ardından yalnızca **Bölüm 10 (`10.2`)** hücresindeki `run_demo(index=...)` veya `run_demo(image_path="...")` çağrısı farklı test indeksleriyle (`11229`, `15583`, `22462`) saniyeler içinde (`< 0,5 sn`) canlı olarak tekrar çalıştırılır.
# 3. **Yerel Ortam Davranışı:** Yerel bilgisayarda varsayılan `ALLOW_DOWNLOAD = False` olduğundan otomatik büyük veri indirmesi yapılmaz; GPU, görüntü önbelleği veya `HF_TOKEN` yoksa yalnızca ilgili ağır adımlar açık `BİLGİ:` mesajıyla atlanır, buna karşılık mevcut `results/` doğrulamaları ve **30 grupluk sentetik birim testleri** CPU üzerinde eksiksiz çalışır.
# 4. **Önbellek ve Devam Ettirilebilirlik (Resume):** Tüm CSV, JSON, `.npy`/`.npz` ve PNG yazımları geçici dosya + `os.replace` ile atomik yapılır; yarıda kalan bir oturumun çıktısı bir sonraki koşuya girdi olarak bağlandığında tamamlanmış koşular ve görseller atlanarak yalnızca eksik adımdan devam edilir.

# %% [markdown]
# ## 0. Ortam ve tekrar üretilebilirlik
#
# Bu bölümde çalışma ortamı (`Kaggle` veya yerel depo kökü) otomatik algılanır, yalnızca coğrafi koordinat okuması gerekecekse eksik olabilecek `rasterio`/`pyproj` paketleri kurulur ve donanım/yazılım sürümleri `results/environment.json` dosyasına kaydedilir (`PROTOCOL.md` Bölüm 0.5 ve 12). Tekrar üretilebilirliği güvence altına almak amacıyla Python, NumPy ve PyTorch/CUDA rastgelelik tohumları sabitlenir ve deterministik cuBLAS çalışma alanı (`CUBLAS_WORKSPACE_CONFIG=":4096:8"`) PyTorch CUDA bağlamı başlatılmadan önce tanımlanır (`PROTOCOL.md` Bölüm 3.6 ve 6). Kaggle oturumlarında `/kaggle/input` altındaki önceki faz çıktıları üzerine yazmadan `/kaggle/working` dizinine aktarılır. Ayrıca deney protokolündeki bütün dosya yolları, model normalizasyon katsayıları, hiperparametre ızgaraları ve sabit Okabe–Ito görsel paleti tek bir yapılandırma hücresinde toplanır.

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
import copy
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

# Deterministik CUDA algoritmaları için çalışma alanı ayarı (torch yüklenmeden ve yapılandırma hücresinde tanımlanır)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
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
    """Çalışma ortamı, kütüphane sürümleri ve CUDA/GPU donanım bilgisini sözlük olarak toplar."""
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
        "cuda_version": torch.version.cuda,
        "gpu_count": int(torch.cuda.device_count()) if cuda_var else 0,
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

print("=== Çalışma Ortamı ve Kütüphane Sürümleri ===")
for _anahtar, _deger in ENV_INFO.items():
    print(f"  {_anahtar:16s}: {_deger}")

# %%
# Tekil yapılandırma hücresi: çalışma kökü, fazlar arası girdi aktarımı, yollar ve protokol sabitleri
# PyTorch CUDA bağlamı başlatılmadan önce cuBLAS deterministik çalışma alanı sabitlenir (PROTOCOL.md 6 v1.5)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
set_global_seed(42)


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
RUNS_CSV_PATH: Path = RESULTS_DIR / "runs.csv"
LP_CONVERGENCE_CSV_PATH: Path = RESULTS_DIR / "lp_convergence.csv"
RESNET_HISTORY_CSV_PATH: Path = RESULTS_DIR / "resnet_history.csv"
PREDICTIONS_DIR: Path = RESULTS_DIR / "predictions"
RESNET_CURVE_FIG_PATH: Path = FIGURES_DIR / "resnet_ogrenme_egrileri.png"

# Faz 5 değerlendirme, ablasyon ve başarısızlık analizi çıktı dosya yolları (PROTOCOL.md 8, 9, 12 v1.7)
SUMMARY_CSV_PATH: Path = RESULTS_DIR / "summary.csv"
PER_CLASS_RECALL_CSV_PATH: Path = RESULTS_DIR / "per_class_recall.csv"
BOOTSTRAP_CSV_PATH: Path = RESULTS_DIR / "bootstrap.csv"
HYPOTHESIS_DECISIONS_CSV_PATH: Path = RESULTS_DIR / "hypothesis_decisions.csv"
SPATIAL_DIST_CSV_PATH: Path = RESULTS_DIR / "spatial_nearest_distance_summary.csv"
FAILURE_TOP5_CSV_PATH: Path = RESULTS_DIR / "failure_top5_sat.csv"
FAILURE_COMPARE_CSV_PATH: Path = RESULTS_DIR / "failure_sat_vs_web.csv"

FEWSHOT_FIG_PATH: Path = FIGURES_DIR / "fewshot_egrisi.png"
SAT_WEB_DELTA_FIG_PATH: Path = FIGURES_DIR / "sat_web_farki.png"
CONFUSION_FIG_PATH: Path = FIGURES_DIR / "karisiklik_matrisleri.png"
TSNE_FIG_PATH: Path = FIGURES_DIR / "tsne_oznitelik_uzayi.png"
PATCH_PCA_FIG_PATH: Path = FIGURES_DIR / "patch_pca_haritalari.png"
RESOLUTION_FIG_PATH: Path = FIGURES_DIR / "cozunurluk_ablasyonu.png"
SPLIT_COMP_FIG_PATH: Path = FIGURES_DIR / "bolme_karsilastirmasi.png"
SPATIAL_DIST_FIG_PATH: Path = FIGURES_DIR / "mekansal_yakinlik_dagilimi.png"
FAILURE_TOP5_FIG_PATH: Path = FIGURES_DIR / "basarisizlik_sat_en_yuksek_guvenli_5.png"
FAILURE_COMPARE_FIG_PATH: Path = FIGURES_DIR / "basarisizlik_sat_web_karsilastirma.png"

# Faz 6 ortam kaydı ve canlı sunum demosu yolları / sabitleri (PROTOCOL.md 9, 12 v1.8)
ENVIRONMENT_JSON_PATH: Path = RESULTS_DIR / "environment.json"
DEMO_DIR: Path = RESULTS_DIR / "demo"
DEMO_FIG_PATH: Path = FIGURES_DIR / "demo_ornek.png"
DEFAULT_DEMO_INDEX: int = 11229  # Highway_2230.jpg (random_test içinde; alternatifler: 15583, 22462)
DEMO_ALT_INDICES: tuple[int, int] = (15583, 22462)
DEMO_IMAGE_PATH: str | Path | None = None
DEMO_LP_ACC_TOL: float = 1e-3
DEMO_FEATURE_COS_TOL: float = 0.9999  # demo öznitelik ↔ Faz 2 matris satırı kosinüs eşiği
DEMO_MODELS: tuple[str, str, str] = ("dinov3_sat", "dinov3_web", "clip")

OUTPUT_ZIP_PATH: Path = ROOT_DIR / "ciktilar.zip"

# Protokol ve Zenodo kaynak sabitleri
PROTOCOL_VERSION: str = "v1.8"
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

# Faz 3 (ResNet-18 baseline) ve ortak runs.csv sabitleri (PROTOCOL.md 6 ve 12 v1.5)
RESNET_MODEL_KEY: str = "resnet18"
RESNET_RESOLUTION: int = 224
RESNET_FEATURE_DIM: int = 512
RESNET_EXPECTED_PARAMS: int = 11_181_642
RESNET_LR: float = 1e-4
RESNET_WEIGHT_DECAY: float = 1e-4
RESNET_BATCH_SIZE: int = 64
RESNET_FULL_EPOCHS: int = 15
RESNET_FEWSHOT_STEPS: int = 500
RESNET_EVAL_EVERY_STEPS: int = 50
RESNET_SHOT_LEVELS: list[str] = ["all", "1", "5", "10", "100"]

RUNS_COLUMNS: list[str] = [
    "run_id",
    "experiment",
    "split",
    "model",
    "resolution",
    "shots",
    "classifier",
    "seed",
    "hparam_name",
    "hparam_value",
    "n_train",
    "feature_dim",
    "val_acc",
    "test_acc",
    "test_macro_f1",
    "train_time_s",
    "infer_time_s",
    "converged",
]

RESNET_HISTORY_COLUMNS: list[str] = [
    "run_id",
    "shots",
    "seed",
    "unit",
    "step_or_epoch",
    "train_loss",
    "train_acc",
    "val_loss",
    "val_acc",
    "is_best",
]

# Faz 4 (Linear Probe ve kNN) sabitleri (PROTOCOL.md 5, 7, 10, 12 v1.6)
LP_LAMBDA_GRID: list[float] = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
LP_MAX_ITER: int = 1000
LP_TOLERANCE_GRAD: float = 1e-6
LP_TOLERANCE_CHANGE: float = 1e-9
KNN_K_GRID: list[int] = [1, 3, 5, 10, 20, 50]
EXPECTED_FROZEN_RUN_COUNT: int = 580

LP_CONVERGENCE_COLUMNS: list[str] = [
    "run_id",
    "lambda",
    "val_acc",
    "n_iter",
    "func_evals",
    "final_loss",
    "converged",
    "selected",
]

# Faz 5 (İstatistik, hipotez testleri, görseller ve başarısızlık analizi) sabitleri (PROTOCOL.md 8, 9, 12 v1.7)
BOOTSTRAP_B: int = 10_000
BOOTSTRAP_BLOCK_SIZE: int = 1_000
TSNE_PERPLEXITY: int = 30
TSNE_SAMPLES_PER_CLASS: int = 200
PATCH_PCA_COMPONENTS: int = 3
PATCH_PCA_GRID_SIZE: int = 14  # 224 / 16
EARTH_RADIUS_KM: float = 6371.0
SPATIAL_NEAR_THRESHOLD_KM: float = 1.0

EXPECTED_TOTAL_RUN_COUNT: int = EXPECTED_FROZEN_RUN_COUNT + len(RESNET_SEEDS) * len(RESNET_SHOT_LEVELS)
EXPECTED_SUMMARY_ROW_COUNT: int = 63
EXPECTED_BOOTSTRAP_ROW_COUNT: int = 68

# Sabit Türkçe model adları ve renk körü dostu Okabe–Ito görsel paleti / çizgi stilleri (PROTOCOL.md 9 v1.7)
MODEL_DISPLAY_NAMES: dict[str, str] = {
    "dinov3_sat": "DINOv3-SAT",
    "dinov3_web": "DINOv3-Web",
    "clip": "CLIP ViT-L/14",
    "resnet18": "ResNet-18 (ince ayar)",
}

MODEL_COLORS: dict[str, str] = {
    "dinov3_sat": "#0072B2",  # Okabe-Ito Mavi
    "dinov3_web": "#D55E00",  # Okabe-Ito Vermilion (Kırmızımsı Turuncu)
    "clip": "#009E73",        # Okabe-Ito Mavimsi Yeşil
    "resnet18": "#CC79A7",    # Okabe-Ito Kırmızımsı Mor
}

MODEL_LINESTYLES: dict[str, str] = {
    "dinov3_sat": "-",
    "dinov3_web": "-",
    "clip": "-",
    "resnet18": "--",
}

MODEL_MARKERS: dict[str, str] = {
    "dinov3_sat": "o",
    "dinov3_web": "s",
    "clip": "^",
    "resnet18": "D",
}

SUMMARY_COLUMNS: list[str] = [
    "split",
    "resolution",
    "shots",
    "model",
    "classifier",
    "n_runs",
    "val_acc_mean",
    "val_acc_std",
    "test_acc_mean",
    "test_acc_std",
    "test_macro_f1_mean",
    "test_macro_f1_std",
]

PER_CLASS_RECALL_COLUMNS: list[str] = [
    "model",
    "classifier",
    "n_seeds",
    "label",
    "class_name",
    "n_test_class",
    "recall_mean",
    "recall_std",
]

BOOTSTRAP_COLUMNS: list[str] = [
    "comparison_id",
    "category",
    "metric",
    "split",
    "resolution",
    "shots",
    "classifier",
    "model_a",
    "model_b",
    "n_seeds",
    "n_test_a",
    "n_test_b",
    "n_boot",
    "rng_seed",
    "observed_diff",
    "ci_low",
    "ci_high",
    "ci_contains_zero",
    "positive_seeds",
    "decision",
]

HYPOTHESIS_DECISIONS_COLUMNS: list[str] = [
    "hypothesis",
    "comparison_id",
    "condition",
    "metric",
    "n_seeds",
    "n_test_a",
    "n_test_b",
    "observed_diff",
    "ci_low",
    "ci_high",
    "ci_contains_zero",
    "positive_seeds",
    "decision",
]

SPATIAL_DIST_COLUMNS: list[str] = [
    "split",
    "seed",
    "n_test",
    "n_trainval",
    "min_km",
    "p25_km",
    "median_km",
    "p75_km",
    "mean_km",
    "max_km",
    "lt_1km_count",
    "lt_1km_ratio",
]

FAILURE_TOP5_COLUMNS: list[str] = [
    "rank",
    "index",
    "filename",
    "true_label",
    "true_class",
    "sat_pred_label",
    "sat_pred_class",
    "sat_pred_prob",
    "sat_true_prob",
    "web_pred_label",
    "web_pred_class",
    "web_pred_prob",
    "web_correct",
]

FAILURE_COMPARE_COLUMNS: list[str] = [
    "group",
    "group_total_count",
    "both_correct_count",
    "both_wrong_count",
    "rank_in_group",
    "index",
    "filename",
    "true_label",
    "true_class",
    "sat_pred_label",
    "sat_pred_class",
    "sat_pred_prob",
    "web_pred_label",
    "web_pred_class",
    "web_pred_prob",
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


def save_environment_record(
    env_info: Mapping[str, Any],
    out_path: Path,
    protocol_version: str = PROTOCOL_VERSION,
    is_kaggle: bool = IS_KAGGLE,
) -> dict[str, Any]:
    """
    Raporun donanım ve yazılım bölümü için Python/kütüphane sürümlerini, CUDA/GPU bilgisini,
    UTC çalıştırma tarihini, protokol sürümünü ve ortam bayrağını atomik JSON olarak kaydeder.
    """
    kayit: dict[str, Any] = {
        "protocol_version": str(protocol_version),
        "is_kaggle": bool(is_kaggle),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        **dict(env_info),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gecici = out_path.with_suffix(".json.tmp")
    gecici.write_text(json.dumps(kayit, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(gecici, out_path)
    return kayit


if IS_KAGGLE or not ENVIRONMENT_JSON_PATH.is_file():
    _ORTAM_KAYDI = save_environment_record(ENV_INFO, ENVIRONMENT_JSON_PATH)
    print(f"Ortam kaydı yazıldı: {ENVIRONMENT_JSON_PATH}")
else:
    print(f"Ortam kaydı mevcut: {ENVIRONMENT_JSON_PATH}")

# %% [markdown]
# ## 1. Veri seti
#
# Bu bölümde EuroSAT veri kümesi Zenodo kaydından (`DOI: 10.5281/zenodo.7711810`) indirilip MD5 özetleriyle doğrulanır ve bütün deneylerin ortak referansı olan `0–26999` kanonik görüntü indeksi (`splits/index.csv`) ile sıkıştırılmamış `uint8` RGB önbelleği (`cache/eurosat_rgb_uint8.npy`) oluşturulur (`PROTOCOL.md` Bölüm 3.1–3.2). Ana deneyler (**E1–E3**) için `%15` sabit tabakalı test kümesi ve 10 tohumlu eğitim/doğrulama ayrımı üretilir (`PROTOCOL.md` Bölüm 3.3). Coğrafi genelleme deneyi (**E4 / H₃**) için 13 bantlı GeoTIFF başlıklarından piksel verisi okunmadan yalnızca WGS84 merkez koordinatları çıkarılır ve komşu yamalar arasındaki mekânsal sızıntıyı azaltmak üzere `0,5° × 0,5°` blok tabanlı bölmeler oluşturulur (`PROTOCOL.md` Bölüm 3.4). Son adımda etiket verimliliği analizinde (**E2 / H₂**) örneklem şansını kontrol altında tutmak için `1 ⊂ 5 ⊂ 10 ⊂ 100` iç içe (nested) few-shot alt kümeleri seçilerek `splits/` altına kaydedilir (`PROTOCOL.md` Bölüm 3.5).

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
            mininterval=10.0,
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
            mininterval=10.0,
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
        for ic_yol in tqdm(
            ms_rel_paths,
            desc="MS GeoTIFF başlıklarından koordinat okunuyor",
            mininterval=10.0,
        ):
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
# Modeller arasındaki karşılaştırmanın yalnızca ön eğitim verisini yansıtması için `AutoImageProcessor` içindeki varsayılan merkez kırpma ve yeniden boyutlandırma adımları devre dışı bırakılarak tüm modellere ortak, kontrollü bir ön işleme hattı uygulanır (`PROTOCOL.md` Bölüm 1 ve 4.2). `64×64` `uint8` EuroSAT görüntüleri `R = 64` çözünürlüğünde olduğu gibi korunur; `R ∈ {128, 224}` hedeflerinde PIL `Image.resize((R, R), Image.BICUBIC)` ile `uint8` uzayında büyütülüp `[0, 1]` `float32` aralığına ölçeklenir. Ardından her görüntü yalnızca ilgili modelin kendi ön eğitim dağılımına ait `(mean, std)` katsayılarıyla kanal bazında normalize edilir; dondurulmuş öznitelik çıkarımında veri artırma uygulanmaz. Canlı demoda kullanıcı tarafından dışarıdan verilen keyfi boyutlu görüntüler de aynı hattın girişine girmeden önce `64×64` `uint8` EuroSAT biçimine getirilir (`PROTOCOL.md` Bölüm 9 v1.8).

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


def prepare_demo_rgb64_uint8(
    index: int | None = None,
    image_path: str | Path | None = None,
    rgb_uint8: np.ndarray | None = None,
    index_df: pd.DataFrame | None = None,
    random_test_idx: np.ndarray | None = None,
    default_index: int = DEFAULT_DEMO_INDEX,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """
    Canlı demo için tekil girdi görüntüsünü (64, 64, 3) uint8 EuroSAT biçimine hazırlar (PROTOCOL.md 9 v1.8):
    - image_path verilmişse: RGB olarak okur; boyutu 64x64 değilse önce PIL BICUBIC ile 64x64'e dönüştürür.
    - image_path None ise : random_test kümesindeki kanonik indeksi doğrular ve rgb_uint8 önbelleğinden alır.
    """
    if image_path is not None:
        yol = Path(image_path)
        if not yol.is_file():
            raise FileNotFoundError(f"Demo görüntü dosyası bulunamadı: {yol}")
        with Image.open(yol) as ham_img:
            rgb_img = ham_img.convert("RGB")
            orijinal_boyut = rgb_img.size  # (genişlik, yükseklik)
            if rgb_img.size != (IMAGE_SHAPE[1], IMAGE_SHAPE[0]):
                rgb_img = rgb_img.resize((IMAGE_SHAPE[1], IMAGE_SHAPE[0]), resample=BICUBIC_RESAMPLE)
            arr64 = np.array(rgb_img, dtype=np.uint8, copy=True)
        assert arr64.shape == IMAGE_SHAPE and arr64.dtype == np.uint8
        return arr64, {
            "source": "custom_file",
            "index": None,
            "filename": yol.name,
            "original_size": orijinal_boyut,
            "true_label": None,
            "true_class": None,
        }

    secili_idx = int(default_index if index is None else index)
    if random_test_idx is not None:
        test_kumesi = set(np.asarray(random_test_idx, dtype=np.int64).tolist())
        assert secili_idx in test_kumesi, (
            f"Demo indeksi ({secili_idx}) splits/random_test.json içinde yer almalıdır!"
        )

    dosya_adi = f"index_{secili_idx}"
    gercek_etiket: int | None = None
    gercek_sinif: str | None = None
    if index_df is not None:
        assert 0 <= secili_idx < len(index_df), f"Geçersiz kanonik indeks: {secili_idx}"
        satir = index_df.iloc[secili_idx]
        dosya_adi = str(satir["filename"])
        gercek_etiket = int(satir["label"])
        gercek_sinif = str(satir["class_name"])

    meta = {
        "source": "random_test",
        "index": secili_idx,
        "filename": dosya_adi,
        "original_size": (IMAGE_SHAPE[1], IMAGE_SHAPE[0]),
        "true_label": gercek_etiket,
        "true_class": gercek_sinif,
    }
    if rgb_uint8 is None:
        return None, meta
    arr64 = np.array(rgb_uint8[secili_idx], dtype=np.uint8, copy=True)
    assert arr64.shape == IMAGE_SHAPE and arr64.dtype == np.uint8
    return arr64, meta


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
#
# Bu bölümde dondurulmuş büyük görsel temsillerin sağladığı kazanımı uçtan uca eğitilen klasik bir evrişimli ağla kıyaslayabilmek için **ImageNet-1K ön eğitimli ResNet-18 tam ince ayar (fine-tuning)** temel çizgi modeli tanımlanır (`PROTOCOL.md` Bölüm 6 ve 13.6). Uydu görüntülerinin yönelim simetrisine uygun biçimde her eğitim görüntüsü için bağımsız yatay/dikey çevirme ve `0°/90°/180°/270°` döndürme uygulayan deterministik veri artırma hattı kurulur. Tam veride 15 epoch, few-shot düzeylerinde (`K ∈ {1, 5, 10, 100}`) sabit 500 optimizasyon adımı boyunca yalnızca doğrulama kaybını izleyen ve en düşük doğrulama kaybındaki ağırlıkları seçip test kümesini tek sefer değerlendiren eğitim fonksiyonları burada tanımlanır (`PROTOCOL.md` Bölüm 0.3 ve 6). Şablon düzenini korumak amacıyla bu hücreler yalnızca tanım içerir; 25 koşunun çalıştırılması Bölüm 5'te gerçekleştirilir.

# %%
# 3.1 ResNet-18 model, veri kümesi ve görüntü başına bağımsız veri artırma tanımları (PROTOCOL.md 6)


def make_run_id(
    model: str,
    resolution: int,
    split: str,
    shots: str,
    classifier: str,
    seed: int,
) -> str:
    """
    Faz 3 ve Faz 4 genelinde çakışmasız tekil koşu kimliği üretir:
    {model}_r{resolution}_{split}_k{shots}_{classifier}_s{seed}
    """
    gecerli_modeller = {"dinov3_sat", "dinov3_web", "clip", "resnet18"}
    gecerli_bolmeler = {"random", "geo"}
    gecerli_etiketler = {"1", "5", "10", "100", "all"}
    gecerli_siniflandiricilar = {"lp", "knn", "finetune"}

    shots_str = str(shots)
    assert model in gecerli_modeller, f"Geçersiz model adı: {model}"
    assert split in gecerli_bolmeler, f"Geçersiz bölme adı: {split}"
    assert shots_str in gecerli_etiketler, f"Geçersiz etiket düzeyi (shots): {shots_str}"
    assert classifier in gecerli_siniflandiricilar, f"Geçersiz sınıflandırıcı adı: {classifier}"
    return f"{model}_r{int(resolution)}_{split}_k{shots_str}_{classifier}_s{int(seed)}"


def set_strict_run_seed(seed: int) -> tuple[torch.Generator, torch.Generator]:
    """
    Koşu öncesi Python, NumPy, PyTorch ve CUDA tohumlarını ile deterministik cuDNN/algoritma
    bayraklarını sabitler; DataLoader karıştırması ve görüntü başına veri artırma için
    koşuya özgü tohumlanmış CPU torch.Generator nesnelerini döndürür.
    """
    seed_int = int(seed)
    random.seed(seed_int)
    np.random.seed(seed_int)
    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    loader_gen = torch.Generator(device="cpu")
    loader_gen.manual_seed(seed_int)

    aug_gen = torch.Generator(device="cpu")
    aug_gen.manual_seed(seed_int + 1_000_003)
    return loader_gen, aug_gen


def normalize_uint8_on_device(
    batch_uint8: torch.Tensor,
    mean: Sequence[float],
    std: Sequence[float],
    device: torch.device,
) -> torch.Tensor:
    """
    (B, R, R, 3) şekilli uint8 tensörü hedef cihaza taşıyıp cihaz üzerinde fp32 [0, 1]
    ölçeklemesi ve kanal bazlı normalizasyon uygular -> (B, 3, R, R) float32.
    """
    assert batch_uint8.dtype == torch.uint8 and batch_uint8.ndim == 4 and batch_uint8.shape[-1] == 3, (
        f"Beklenen (B, R, R, 3) uint8 tensör, alınan: {batch_uint8.shape} ({batch_uint8.dtype})"
    )
    x = batch_uint8.to(device=device, non_blocking=False).permute(0, 3, 1, 2).to(dtype=torch.float32)
    x = x / 255.0
    mean_t = torch.tensor(mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    return (x - mean_t) / std_t


def augment_satellite_batch(
    x: torch.Tensor,
    generator: torch.Generator,
) -> torch.Tensor:
    """
    (B, C, H, W) eğitim yığınına GÖRÜNTÜ BAŞINA BAĞIMSIZ veri artırma uygular (PROTOCOL.md 6 v1.5):
    - Yatay çevirme (p = 0,5)
    - Dikey çevirme (p = 0,5)
    - 0 / 90 / 180 / 270 derece döndürme (her biri p = 0,25)
    Tüm rastgele kararlar koşunun tohumlu CPU torch.Generator nesnesinden görüntü başına ayrı çekilir.
    """
    assert x.ndim == 4 and x.shape[2] == x.shape[3], (
        f"Kare (B, C, H, W) tensör bekleniyordu, alınan: {x.shape}"
    )
    bsz = x.shape[0]
    if bsz == 0:
        return x.clone()

    hflip_cpu = torch.rand(bsz, generator=generator, device="cpu") < 0.5
    vflip_cpu = torch.rand(bsz, generator=generator, device="cpu") < 0.5
    rot_k_cpu = torch.randint(0, 4, (bsz,), generator=generator, device="cpu")

    h_mask = hflip_cpu.to(device=x.device).view(bsz, 1, 1, 1)
    v_mask = vflip_cpu.to(device=x.device).view(bsz, 1, 1, 1)
    rot_k_dev = rot_k_cpu.to(device=x.device).view(bsz, 1, 1, 1)

    cikti = torch.where(h_mask, torch.flip(x, dims=[3]), x)
    baz_cevrilmis = torch.where(v_mask, torch.flip(cikti, dims=[2]), cikti)
    cikti = baz_cevrilmis
    for k_degeri in (1, 2, 3):
        cikti = torch.where(
            rot_k_dev == k_degeri,
            torch.rot90(baz_cevrilmis, k=k_degeri, dims=[2, 3]),
            cikti,
        )
    return cikti.contiguous()


class Uint8IndexDataset(Dataset):
    """Bellekteki uint8 görüntü dizisinden alt küme indeksleriyle (görüntü, etiket) döndüren veri kümesi."""

    def __init__(
        self,
        images_uint8: np.ndarray,
        all_labels: np.ndarray,
        subset_indices: np.ndarray,
    ) -> None:
        assert images_uint8.dtype == np.uint8 and images_uint8.ndim == 4
        self.images_uint8 = images_uint8
        self.all_labels = np.asarray(all_labels, dtype=np.int64)
        self.subset_indices = np.asarray(subset_indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.subset_indices))

    def __getitem__(self, item: int) -> tuple[torch.Tensor, int]:
        kanonik_idx = int(self.subset_indices[item])
        goruntu_t = torch.from_numpy(self.images_uint8[kanonik_idx])
        etiket = int(self.all_labels[kanonik_idx])
        return goruntu_t, etiket


def create_resnet18_classifier(
    num_classes: int = 10,
    pretrained: bool = True,
) -> nn.Module:
    """
    torchvision ResNet-18 modelini oluşturur (pretrained=True ise IMAGENET1K_V1 ağırlıklarıyla),
    son katmanı Linear(512, num_classes) ile değiştirir ve tüm parametreleri fp32 öğrenilebilir yapar.
    """
    from torchvision.models import ResNet18_Weights, resnet18

    agirliklar = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=agirliklar)
    in_features = int(model.fc.in_features)
    assert in_features == RESNET_FEATURE_DIM, f"Beklenen fc giriş boyutu 512, alınan: {in_features}"
    model.fc = nn.Linear(in_features, num_classes)
    model = model.to(dtype=torch.float32)
    model.requires_grad_(True)

    toplam_p = int(sum(p.numel() for p in model.parameters()))
    egitilebilir_p = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    assert toplam_p == egitilebilir_p, "ResNet-18 tam ince ayarda trainable_params == total_params olmalıdır!"
    if num_classes == 10:
        assert toplam_p == RESNET_EXPECTED_PARAMS, (
            f"ResNet-18 parametre sayısı {RESNET_EXPECTED_PARAMS} olmalıydı, alınan: {toplam_p}"
        )
    return model


def get_resnet_train_indices(
    shots: str,
    seed: int,
    random_splits: Mapping[int, Mapping[str, np.ndarray]],
    fewshot_random: Mapping[int, Mapping[str, np.ndarray]],
) -> np.ndarray:
    """Rastgele bölmede ilgili tohum ve etiket düzeyi ('all' veya '1','5','10','100') eğitim indekslerini döndürür."""
    shots_str = str(shots)
    if shots_str == "all":
        return np.asarray(random_splits[int(seed)]["train"], dtype=np.int64)
    if shots_str in {"1", "5", "10", "100"}:
        return np.asarray(fewshot_random[int(seed)][shots_str], dtype=np.int64)
    raise ValueError(f"Geçersiz etiket düzeyi: {shots_str}")

# %%
# 3.2 ResNet-18 eğitim, değerlendirme, koşu bazlı devam ettirme (resume) ve görselleştirme fonksiyonları


def evaluate_resnet_classifier(
    model: nn.Module,
    images_uint8: np.ndarray,
    all_labels: np.ndarray,
    eval_indices: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
    return_probs_and_f1: bool = False,
) -> dict[str, Any]:
    """
    Modeli eval() ve inference_mode() altında verilen indeks kümesi üzerinde değerlendirir.
    Görüntüler uint8 dizisinden batch başına alınıp hedef cihazda normalize edilir.
    """
    idx_arr = np.asarray(eval_indices, dtype=np.int64)
    lbl_all = np.asarray(all_labels, dtype=np.int64)
    n_ornek = len(idx_arr)
    assert n_ornek > 0, "Değerlendirme kümesi boş olamaz."

    mean = MODEL_NORMALIZATION[RESNET_MODEL_KEY]["mean"]
    std = MODEL_NORMALIZATION[RESNET_MODEL_KEY]["std"]
    criterion_sum = nn.CrossEntropyLoss(reduction="sum")

    was_training = model.training
    model.eval()

    toplam_kayip = 0.0
    dogru_sayisi = 0
    olasilik_parcalari: list[np.ndarray] = []
    tahmin_parcalari: list[np.ndarray] = []

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    with torch.inference_mode():
        for bas in range(0, n_ornek, batch_size):
            bitis = min(bas + batch_size, n_ornek)
            dilim_idx = idx_arr[bas:bitis]
            batch_u8 = torch.from_numpy(images_uint8[dilim_idx])
            x_dev = normalize_uint8_on_device(batch_u8, mean, std, device)
            y_dev = torch.as_tensor(lbl_all[dilim_idx], dtype=torch.long, device=device)

            logits = model(x_dev)
            kayip = criterion_sum(logits, y_dev)
            if not bool(torch.isfinite(kayip)):
                raise RuntimeError("ResNet-18 değerlendirme sırasında NaN/Inf kayıp üretti!")

            toplam_kayip += float(kayip.item())
            preds = logits.argmax(dim=1)
            dogru_sayisi += int((preds == y_dev).sum().item())

            if return_probs_and_f1:
                probs = torch.softmax(logits, dim=-1)
                olasilik_parcalari.append(probs.cpu().numpy().astype(np.float32, copy=False))
                tahmin_parcalari.append(preds.cpu().numpy().astype(np.int64, copy=False))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    infer_time_s = float(time.perf_counter() - t0)

    if was_training:
        model.train()

    sonuc: dict[str, Any] = {
        "loss": float(toplam_kayip / n_ornek),
        "acc": float(dogru_sayisi / n_ornek),
        "infer_time_s": infer_time_s,
    }
    if return_probs_and_f1:
        probs_all = np.concatenate(olasilik_parcalari, axis=0).astype(np.float32, copy=False)
        preds_all = np.concatenate(tahmin_parcalari, axis=0)
        y_gercek = lbl_all[idx_arr]
        sonuc["probs"] = probs_all
        sonuc["macro_f1"] = float(f1_score(y_gercek, preds_all, average="macro"))
    return sonuc


def train_resnet18_single_run(
    shots: str,
    seed: int,
    images_224_uint8: np.ndarray,
    all_labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    device: torch.device,
    pretrained: bool = True,
    num_classes: int = 10,
    lr: float = RESNET_LR,
    weight_decay: float = RESNET_WEIGHT_DECAY,
    batch_size: int = RESNET_BATCH_SIZE,
    full_epochs: int = RESNET_FULL_EPOCHS,
    fewshot_steps: int = RESNET_FEWSHOT_STEPS,
    eval_every_steps: int = RESNET_EVAL_EVERY_STEPS,
) -> tuple[dict[str, Any], pd.DataFrame, np.ndarray]:
    """
    Tek bir (shots, seed) koşusu için ResNet-18 tam ince ayar eğitimini çalıştırır (PROTOCOL.md 6 v1.5):
    - 0. adımda doğrulama yapılmaz; yalnızca epoch 1..15 (tam veri) veya adım 50..500 (few-shot) noktalarında ölçülür.
    - En düşük doğrulama kaybındaki ağırlıklar bellekte tutulur (eşitlikte erken olan korunur: val_loss < best_val_loss).
    - Test kümesi yalnızca en sonda, seçilen en iyi ağırlıklarla tek bir kez değerlendirilir.
    """
    shots_str = str(shots)
    seed_int = int(seed)
    run_id = make_run_id(
        model=RESNET_MODEL_KEY,
        resolution=RESNET_RESOLUTION,
        split="random",
        shots=shots_str,
        classifier="finetune",
        seed=seed_int,
    )

    loader_gen, aug_gen = set_strict_run_seed(seed_int)
    model = create_resnet18_classifier(num_classes=num_classes, pretrained=pretrained).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    mean = MODEL_NORMALIZATION[RESNET_MODEL_KEY]["mean"]
    std = MODEL_NORMALIZATION[RESNET_MODEL_KEY]["std"]

    n_train = int(len(train_idx))
    etkin_batch = int(batch_size) if shots_str == "all" else int(min(batch_size, n_train))
    train_ds = Uint8IndexDataset(images_224_uint8, all_labels, train_idx)
    train_loader = DataLoader(
        train_ds,
        batch_size=etkin_batch,
        shuffle=True,
        drop_last=False,
        num_workers=0,
        generator=loader_gen,
    )

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_step_or_epoch = -1
    best_state_cpu: dict[str, torch.Tensor] | None = None
    gecmis_satirlari: list[dict[str, Any]] = []

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_egitim_bas = time.perf_counter()

    if shots_str == "all":
        for epoch in range(1, int(full_epochs) + 1):
            model.train()
            kayip_toplam = 0.0
            dogru_toplam = 0
            ornek_toplam = 0

            for batch_u8, batch_y in train_loader:
                x_dev = normalize_uint8_on_device(batch_u8, mean, std, device)
                x_dev = augment_satellite_batch(x_dev, aug_gen)
                y_dev = batch_y.to(device=device, dtype=torch.long)

                optimizer.zero_grad(set_to_none=True)
                logits = model(x_dev)
                loss = criterion(logits, y_dev)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(f"{run_id} epoch {epoch} sırasında NaN/Inf eğitim kaybı!")
                loss.backward()
                optimizer.step()

                bsz_mevcut = int(y_dev.shape[0])
                kayip_toplam += float(loss.item()) * bsz_mevcut
                dogru_toplam += int((logits.argmax(dim=1) == y_dev).sum().item())
                ornek_toplam += bsz_mevcut

            train_loss = kayip_toplam / max(ornek_toplam, 1)
            train_acc = dogru_toplam / max(ornek_toplam, 1)
            val_sonuc = evaluate_resnet_classifier(
                model=model,
                images_uint8=images_224_uint8,
                all_labels=all_labels,
                eval_indices=val_idx,
                device=device,
                batch_size=batch_size,
                return_probs_and_f1=False,
            )

            if val_sonuc["loss"] < best_val_loss:
                best_val_loss = float(val_sonuc["loss"])
                best_val_acc = float(val_sonuc["acc"])
                best_step_or_epoch = int(epoch)
                best_state_cpu = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }

            gecmis_satirlari.append(
                {
                    "run_id": run_id,
                    "shots": shots_str,
                    "seed": seed_int,
                    "unit": "epoch",
                    "step_or_epoch": int(epoch),
                    "train_loss": float(train_loss),
                    "train_acc": float(train_acc),
                    "val_loss": float(val_sonuc["loss"]),
                    "val_acc": float(val_sonuc["acc"]),
                    "is_best": False,
                }
            )
    else:
        adim = 0
        pencere_kayip = 0.0
        pencere_dogru = 0
        pencere_ornek = 0
        model.train()

        while adim < int(fewshot_steps):
            for batch_u8, batch_y in train_loader:
                adim += 1
                x_dev = normalize_uint8_on_device(batch_u8, mean, std, device)
                x_dev = augment_satellite_batch(x_dev, aug_gen)
                y_dev = batch_y.to(device=device, dtype=torch.long)

                optimizer.zero_grad(set_to_none=True)
                logits = model(x_dev)
                loss = criterion(logits, y_dev)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(f"{run_id} adım {adim} sırasında NaN/Inf eğitim kaybı!")
                loss.backward()
                optimizer.step()

                bsz_mevcut = int(y_dev.shape[0])
                pencere_kayip += float(loss.item()) * bsz_mevcut
                pencere_dogru += int((logits.argmax(dim=1) == y_dev).sum().item())
                pencere_ornek += bsz_mevcut

                if adim % int(eval_every_steps) == 0 or adim == int(fewshot_steps):
                    train_loss = pencere_kayip / max(pencere_ornek, 1)
                    train_acc = pencere_dogru / max(pencere_ornek, 1)
                    pencere_kayip = 0.0
                    pencere_dogru = 0
                    pencere_ornek = 0

                    val_sonuc = evaluate_resnet_classifier(
                        model=model,
                        images_uint8=images_224_uint8,
                        all_labels=all_labels,
                        eval_indices=val_idx,
                        device=device,
                        batch_size=batch_size,
                        return_probs_and_f1=False,
                    )
                    model.train()

                    if val_sonuc["loss"] < best_val_loss:
                        best_val_loss = float(val_sonuc["loss"])
                        best_val_acc = float(val_sonuc["acc"])
                        best_step_or_epoch = int(adim)
                        best_state_cpu = {
                            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                        }

                    gecmis_satirlari.append(
                        {
                            "run_id": run_id,
                            "shots": shots_str,
                            "seed": seed_int,
                            "unit": "step",
                            "step_or_epoch": int(adim),
                            "train_loss": float(train_loss),
                            "train_acc": float(train_acc),
                            "val_loss": float(val_sonuc["loss"]),
                            "val_acc": float(val_sonuc["acc"]),
                            "is_best": False,
                        }
                    )

                if adim >= int(fewshot_steps):
                    break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_time_s = float(time.perf_counter() - t_egitim_bas)

    assert best_state_cpu is not None and best_step_or_epoch > 0, (
        f"{run_id} için geçerli en iyi ağırlık seçilemedi!"
    )
    for satir in gecmis_satirlari:
        satir["is_best"] = bool(satir["step_or_epoch"] == best_step_or_epoch)

    # Test kümesi koşu başına YALNIZCA BİR KEZ, seçilen en iyi ağırlıklarla değerlendirilir
    model.load_state_dict(best_state_cpu)
    test_sonuc = evaluate_resnet_classifier(
        model=model,
        images_uint8=images_224_uint8,
        all_labels=all_labels,
        eval_indices=test_idx,
        device=device,
        batch_size=batch_size,
        return_probs_and_f1=True,
    )
    test_probs = test_sonuc["probs"]

    del model, optimizer, best_state_cpu
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    run_row: dict[str, Any] = {
        "run_id": run_id,
        "experiment": "E1" if shots_str == "all" else "E2",
        "split": "random",
        "model": RESNET_MODEL_KEY,
        "resolution": RESNET_RESOLUTION,
        "shots": shots_str,
        "classifier": "finetune",
        "seed": seed_int,
        "hparam_name": "best_epoch" if shots_str == "all" else "best_step",
        "hparam_value": int(best_step_or_epoch),
        "n_train": n_train,
        "feature_dim": RESNET_FEATURE_DIM,
        "val_acc": float(best_val_acc),
        "test_acc": float(test_sonuc["acc"]),
        "test_macro_f1": float(test_sonuc["macro_f1"]),
        "train_time_s": round(train_time_s, 4),
        "infer_time_s": round(float(test_sonuc["infer_time_s"]), 4),
        "converged": np.nan,
    }
    history_df = pd.DataFrame(gecmis_satirlari, columns=RESNET_HISTORY_COLUMNS)
    return run_row, history_df, test_probs


def validate_prediction_probs_file(
    pred_path: Path,
    expected_rows: int = RANDOM_TEST_SIZE,
    num_classes: int = 10,
) -> bool:
    """Tahmin olasılık dosyasının (N_test, C) float32, sonlu ve satır toplamlarının ~1 olduğunu denetler."""
    if not pred_path.is_file():
        return False
    try:
        arr = np.load(pred_path)
    except Exception:
        return False
    if arr.shape != (expected_rows, num_classes) or arr.dtype != np.float32:
        return False
    if not bool(np.isfinite(arr).all()):
        return False
    if not bool(np.all(arr >= -1e-5) and np.all(arr <= 1.0 + 1e-5)):
        return False
    return bool(np.allclose(arr.sum(axis=1), 1.0, atol=1e-3))


def is_resnet_run_complete(
    run_id: str,
    expected_hist_len: int,
    runs_csv_path: Path,
    hist_csv_path: Path,
    pred_dir: Path,
    expected_test_rows: int = RANDOM_TEST_SIZE,
    num_classes: int = 10,
) -> bool:
    """
    Bir ResNet-18 koşusunun eksiksiz tamamlanıp tamamlanmadığını koşu bazında denetler:
    (1) runs.csv içinde tekil ve geçerli satır,
    (2) resnet_history.csv içinde beklenen sayıda (tam veri: 15, few-shot: 10) geçerli satır,
    (3) predictions/{run_id}.npy dosyasının şekil, sonluluk ve olasılık toplamı doğruluğu.
    """
    if not (runs_csv_path.is_file() and hist_csv_path.is_file()):
        return False
    if not validate_prediction_probs_file(
        pred_dir / f"{run_id}.npy",
        expected_rows=expected_test_rows,
        num_classes=num_classes,
    ):
        return False

    try:
        runs_df = pd.read_csv(runs_csv_path, dtype={"run_id": str, "shots": str})
        hist_df = pd.read_csv(hist_csv_path, dtype={"run_id": str, "shots": str})
    except Exception:
        return False

    r_alt = runs_df[runs_df["run_id"] == run_id]
    if len(r_alt) != 1:
        return False
    zorunlu_metrikler = r_alt[["val_acc", "test_acc", "test_macro_f1"]].to_numpy(dtype=np.float64)
    if not bool(np.isfinite(zorunlu_metrikler).all()):
        return False

    h_alt = hist_df[hist_df["run_id"] == run_id]
    if len(h_alt) != int(expected_hist_len):
        return False
    h_degerler = h_alt[["train_loss", "val_loss"]].to_numpy(dtype=np.float64)
    return bool(np.isfinite(h_degerler).all())


def clean_partial_resnet_run(
    run_id: str,
    runs_csv_path: Path,
    hist_csv_path: Path,
) -> None:
    """
    Yarım kalmış bir koşu yeniden başlatılmadan önce runs.csv ve resnet_history.csv içinden
    YALNIZCA ilgili run_id satırlarını atomik olarak temizler; diğer run_id kayıtlarına dokunmaz.
    """
    if hist_csv_path.is_file():
        hist_df = pd.read_csv(hist_csv_path, dtype={"run_id": str, "shots": str})
        if (hist_df["run_id"] == run_id).any():
            temiz_hist = hist_df[hist_df["run_id"] != run_id]
            gecici_h = hist_csv_path.with_suffix(".csv.tmp")
            temiz_hist.to_csv(gecici_h, index=False)
            os.replace(gecici_h, hist_csv_path)

    if runs_csv_path.is_file():
        runs_df = pd.read_csv(runs_csv_path, dtype={"run_id": str, "shots": str})
        if (runs_df["run_id"] == run_id).any():
            temiz_runs = runs_df[runs_df["run_id"] != run_id]
            gecici_r = runs_csv_path.with_suffix(".csv.tmp")
            temiz_runs.to_csv(gecici_r, index=False)
            os.replace(gecici_r, runs_csv_path)


def save_resnet_run_outputs(
    run_row: Mapping[str, Any],
    run_hist_df: pd.DataFrame,
    test_probs: np.ndarray,
    runs_csv_path: Path,
    hist_csv_path: Path,
    pred_dir: Path,
) -> None:
    """
    Koşu çıktılarını PROTOCOL.md 12 (v1.5) atomik yazma sırasıyla kaydeder:
    1) predictions/{run_id}.npy
    2) resnet_history.csv
    3) EN SON runs.csv satırı (koşunun tamamlanma işaretidir).
    Başka hiçbir run_id satırına dokunmaz.
    """
    run_id = str(run_row["run_id"])
    probs_f32 = np.asarray(test_probs, dtype=np.float32)
    assert bool(np.isfinite(probs_f32).all()), f"{run_id} test olasılıklarında NaN/Inf var!"
    assert bool(np.allclose(probs_f32.sum(axis=1), 1.0, atol=1e-3)), (
        f"{run_id} test olasılık satır toplamları 1 değil!"
    )

    # 1) Önce test olasılıkları (.npy) atomik olarak taşınır
    pred_dir.mkdir(parents=True, exist_ok=True)
    hedef_pred = pred_dir / f"{run_id}.npy"
    gecici_pred = pred_dir / f"{run_id}_tmp.npy"
    np.save(gecici_pred, probs_f32)
    os.replace(gecici_pred, hedef_pred)

    # 2) Sonra resnet_history.csv güncellenir (yalnızca aynı run_id varsa yenilenir)
    hist_csv_path.parent.mkdir(parents=True, exist_ok=True)
    yeni_hist = run_hist_df[RESNET_HISTORY_COLUMNS].copy()
    if hist_csv_path.is_file():
        mevcut_hist = pd.read_csv(hist_csv_path, dtype={"run_id": str, "shots": str})
        mevcut_hist = mevcut_hist[mevcut_hist["run_id"] != run_id]
        birlesik_hist = pd.concat([mevcut_hist, yeni_hist], ignore_index=True)
    else:
        birlesik_hist = yeni_hist
    gecici_hist = hist_csv_path.with_suffix(".csv.tmp")
    birlesik_hist.to_csv(gecici_hist, index=False)
    os.replace(gecici_hist, hist_csv_path)

    # 3) EN SON runs.csv satırı atomik olarak yazılır (tamamlanma işareti)
    runs_csv_path.parent.mkdir(parents=True, exist_ok=True)
    yeni_satir_df = pd.DataFrame([dict(run_row)], columns=RUNS_COLUMNS)
    if runs_csv_path.is_file():
        mevcut_runs = pd.read_csv(runs_csv_path, dtype={"run_id": str, "shots": str})
        mevcut_runs = mevcut_runs[mevcut_runs["run_id"] != run_id]
        birlesik_runs = pd.concat([mevcut_runs, yeni_satir_df], ignore_index=True)
    else:
        birlesik_runs = yeni_satir_df
    gecici_runs = runs_csv_path.with_suffix(".csv.tmp")
    birlesik_runs.to_csv(gecici_runs, index=False)
    os.replace(gecici_runs, runs_csv_path)


def measure_resnet18_complexity(
    rgb_uint8: np.ndarray,
    complexity_csv_path: Path,
    device: torch.device,
    batch_size: int = FEATURE_BATCH_SIZE,
    warmup_batches: int = THROUGHPUT_WARMUP_BATCHES,
    measure_batches: int = THROUGHPUT_MEASURE_BATCHES,
) -> pd.DataFrame:
    """
    results/complexity.csv içinde ('resnet18', 224) satırı yoksa Faz 2 ile birebir aynı
    yöntemle (eval modunda tek ileri geçiş FLOP + 10 ısınma / 50 ölçüm batch'i GPU throughput)
    ölçer ve Faz 2 satırlarını koruyarak tabloya ekler (PROTOCOL.md 10).
    """
    mevcut_satirlar: list[dict[str, Any]] = []
    if complexity_csv_path.is_file():
        mevcut_df = pd.read_csv(complexity_csv_path)
        if (
            (mevcut_df["model"].astype(str) == RESNET_MODEL_KEY)
            & (mevcut_df["resolution"].astype(int) == RESNET_RESOLUTION)
        ).any():
            print("BİLGİ: complexity.csv içinde resnet18 (224px) satırı zaten mevcut; yeniden ölçülmedi.")
            return mevcut_df
        mevcut_satirlar = mevcut_df.to_dict(orient="records")

    model = create_resnet18_classifier(num_classes=len(CLASS_NAMES), pretrained=False).to(device)
    model.eval()

    total_params = int(sum(p.numel() for p in model.parameters()))
    trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    assert total_params == trainable_params == RESNET_EXPECTED_PARAMS

    mean = MODEL_NORMALIZATION[RESNET_MODEL_KEY]["mean"]
    std = MODEL_NORMALIZATION[RESNET_MODEL_KEY]["std"]

    # Tek görüntülük ileri geçiş FLOP ölçümü
    tek_ornek = preprocess_rgb_batch(rgb_uint8[:1], RESNET_RESOLUTION, mean, std).to(device)
    with torch.no_grad(), FlopCounterMode(display=False) as flop_sayaci:
        _ = model(tek_ornek)
    flops_per_image = int(flop_sayaci.get_total_flops())
    assert flops_per_image > 0, "ResNet-18 FLOP ölçümü 0 döndü!"
    del tek_ornek

    # İlk 64 x 60 görüntünün önceden ön işlenmesi ve 10 ısınma + 50 ölçüm batch'i GPU hızı
    toplam_batch = warmup_batches + measure_batches
    on_islenmis_batchler: list[torch.Tensor] = [
        preprocess_rgb_batch(
            rgb_uint8[b * batch_size : (b + 1) * batch_size],
            resolution=RESNET_RESOLUTION,
            mean=mean,
            std=std,
        )
        for b in range(toplam_batch)
    ]

    toplam_gpu_suresi = 0.0
    with torch.inference_mode():
        for b in range(warmup_batches):
            x_gpu = on_islenmis_batchler[b].to(device)
            _ = model(x_gpu)
            del x_gpu
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        for b in range(warmup_batches, toplam_batch):
            x_gpu = on_islenmis_batchler[b].to(device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = model(x_gpu)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            toplam_gpu_suresi += time.perf_counter() - t0
            del x_gpu

    del on_islenmis_batchler, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    throughput = float((measure_batches * batch_size) / max(toplam_gpu_suresi, 1e-12))
    yeni_satir: dict[str, Any] = {
        "model": RESNET_MODEL_KEY,
        "resolution": RESNET_RESOLUTION,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "flops_per_image": flops_per_image,
        "throughput_img_per_s": round(throughput, 3),
        "feature_extract_time_s": np.nan,
        "lp_train_time_s": np.nan,
        "lp_infer_time_s": np.nan,
        "knn_train_time_s": np.nan,
        "knn_infer_time_s": np.nan,
    }
    guncel_df = pd.DataFrame([*mevcut_satirlar, yeni_satir], columns=COMPLEXITY_COLUMNS)
    complexity_csv_path.parent.mkdir(parents=True, exist_ok=True)
    gecici_csv = complexity_csv_path.with_suffix(".csv.tmp")
    guncel_df.to_csv(gecici_csv, index=False)
    os.replace(gecici_csv, complexity_csv_path)
    print(
        f"ResNet-18 karmaşıklık ölçümü eklendi: params={total_params:,} | "
        f"FLOP/gör={flops_per_image:,} | GPU hızı={throughput:.1f} gör/sn"
    )
    return guncel_df


def plot_resnet_learning_curves(
    history_df: pd.DataFrame,
    fig_path: Path,
    expected_seeds: Sequence[int] = RESNET_SEEDS,
    expected_epochs: int = RESNET_FULL_EPOCHS,
) -> bool:
    """
    Tam veri (shots == 'all') ResNet-18 koşularının epoch bazlı eğitim ve doğrulama kaybını
    5 tohum ortalaması ± 1 örneklem standart sapması (ddof=1) bandıyla tek panelde çizer (PROTOCOL.md 9).
    """
    tam_df = history_df[
        (history_df["shots"].astype(str) == "all") & (history_df["unit"].astype(str) == "epoch")
    ].copy()
    if len(tam_df) < len(expected_seeds) * int(expected_epochs):
        return False

    ozet = (
        tam_df.groupby("step_or_epoch", as_index=False)
        .agg(
            train_mean=("train_loss", "mean"),
            train_std=("train_loss", lambda s: float(np.std(s, ddof=1)) if len(s) > 1 else 0.0),
            val_mean=("val_loss", "mean"),
            val_std=("val_loss", lambda s: float(np.std(s, ddof=1)) if len(s) > 1 else 0.0),
        )
        .sort_values("step_or_epoch")
    )

    epochs = ozet["step_or_epoch"].to_numpy(dtype=np.int64)
    tr_m = ozet["train_mean"].to_numpy(dtype=np.float64)
    tr_s = ozet["train_std"].to_numpy(dtype=np.float64)
    va_m = ozet["val_mean"].to_numpy(dtype=np.float64)
    va_s = ozet["val_std"].to_numpy(dtype=np.float64)

    fig, eksen = plt.subplots(figsize=(8.5, 5.2))
    eksen.plot(epochs, tr_m, marker="o", linewidth=2.0, label="Eğitim Kaybı (5 tohum ort.)")
    eksen.fill_between(epochs, tr_m - tr_s, tr_m + tr_s, alpha=0.20, label="Eğitim ±1 std")

    eksen.plot(epochs, va_m, marker="s", linewidth=2.0, label="Doğrulama Kaybı (5 tohum ort.)")
    eksen.fill_between(epochs, va_m - va_s, va_m + va_s, alpha=0.20, label="Doğrulama ±1 std")

    eksen.set_title("ResNet-18 Öğrenme Eğrileri (Tam Veri, 224×224, 5 Tohum Ort. ± 1 Std)", fontsize=11)
    eksen.set_xlabel("Epoch")
    eksen.set_ylabel("Çapraz Entropi Kaybı (Cross-Entropy Loss)")
    eksen.set_xticks(epochs)
    eksen.grid(True, linestyle="--", alpha=0.4)
    eksen.legend(loc="upper right")
    fig.tight_layout()

    fig_path.parent.mkdir(parents=True, exist_ok=True)
    gecici_png = fig_path.with_name(fig_path.stem + "_tmp.png")
    fig.savefig(gecici_png, dpi=150, bbox_inches="tight")
    os.replace(gecici_png, fig_path)
    plt.show()
    plt.close(fig)
    print(f"ResNet-18 öğrenme eğrileri kaydedildi: {fig_path}")
    return True


def build_resnet_run_specs(
    seeds: Sequence[int] = RESNET_SEEDS,
    shot_levels: Sequence[str] = RESNET_SHOT_LEVELS,
    full_epochs: int = RESNET_FULL_EPOCHS,
    fewshot_steps: int = RESNET_FEWSHOT_STEPS,
    eval_every_steps: int = RESNET_EVAL_EVERY_STEPS,
) -> list[dict[str, Any]]:
    """ResNet-18 baseline için çalıştırılacak tüm (shots, seed) koşu tanımlarını sırayla oluşturur."""
    gorevler: list[dict[str, Any]] = []
    for shots in shot_levels:
        shots_str = str(shots)
        beklenen_gecmis = (
            int(full_epochs)
            if shots_str == "all"
            else int(fewshot_steps) // int(eval_every_steps)
        )
        for s in seeds:
            gorevler.append(
                {
                    "run_id": make_run_id(
                        model=RESNET_MODEL_KEY,
                        resolution=RESNET_RESOLUTION,
                        split="random",
                        shots=shots_str,
                        classifier="finetune",
                        seed=int(s),
                    ),
                    "shots": shots_str,
                    "seed": int(s),
                    "expected_hist_len": beklenen_gecmis,
                }
            )
    return gorevler


def prepare_uint8_224_ram_cache(
    rgb_64_uint8: np.ndarray,
    chunk_size: int = 1024,
) -> np.ndarray:
    """
    Faz 2'deki resize_uint8_bicubic fonksiyonunu kullanarak 27000x64x64x3 uint8 dizisinden
    yalnızca RAM'de tutulan 27000x224x224x3 uint8 dizisini (~3,79 GiB) oluşturur; diske yazmaz.
    """
    n_toplam = int(len(rgb_64_uint8))
    arr_224 = np.empty((n_toplam, RESNET_RESOLUTION, RESNET_RESOLUTION, 3), dtype=np.uint8)
    for bas in tqdm(
        range(0, n_toplam, chunk_size),
        desc="ResNet-18 için 224x224 uint8 RAM önbelleği hazırlanıyor",
    ):
        bitis = min(bas + chunk_size, n_toplam)
        arr_224[bas:bitis] = resize_uint8_bicubic(
            rgb_64_uint8[bas:bitis],
            resolution=RESNET_RESOLUTION,
        )
    return arr_224


def run_resnet18_baseline_suite(
    rgb_uint8: np.ndarray | None,
    index_df: pd.DataFrame | None,
    random_test_idx: np.ndarray | None,
    random_splits: Mapping[int, Mapping[str, np.ndarray]],
    fewshot_random: Mapping[int, Mapping[str, np.ndarray]],
    runs_csv_path: Path,
    hist_csv_path: Path,
    pred_dir: Path,
    complexity_csv_path: Path,
    curve_fig_path: Path,
    run_specs: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[bool, pd.DataFrame | None, pd.DataFrame | None]:
    """
    ResNet-18 25 koşuluk temel çizgi deneyini koşu bazlı devam ettirme (resume) desteğiyle yürütür:
    - Tamamlanmış koşular atlanır; yarım kalmış koşuların kalıntıları temizlenip baştan çalıştırılır.
    - Bütün koşular diskte tamsa GPU veya RAM önbelleği gerektirmeden sonuçları yükler.
    """
    gorevler = list(run_specs) if run_specs is not None else build_resnet_run_specs()
    test_satir_sayisi = int(len(random_test_idx)) if random_test_idx is not None else RANDOM_TEST_SIZE

    eksik_gorevler = [
        g
        for g in gorevler
        if not is_resnet_run_complete(
            run_id=str(g["run_id"]),
            expected_hist_len=int(g["expected_hist_len"]),
            runs_csv_path=runs_csv_path,
            hist_csv_path=hist_csv_path,
            pred_dir=pred_dir,
            expected_test_rows=test_satir_sayisi,
            num_classes=len(CLASS_NAMES),
        )
    ]

    if not eksik_gorevler:
        print(f"=== ResNet-18 Baseline Tamamlanmış ({len(gorevler)}/{len(gorevler)} koşu diskte mevcut) ===")
        runs_df = pd.read_csv(runs_csv_path, dtype={"run_id": str, "shots": str})
        hist_df = pd.read_csv(hist_csv_path, dtype={"run_id": str, "shots": str})
        if not curve_fig_path.is_file():
            plot_resnet_learning_curves(hist_df, curve_fig_path)
        return True, runs_df, hist_df

    if not torch.cuda.is_available():
        print(
            f"BİLGİ: GPU (CUDA) algılanmadı ve ResNet-18 koşuları yerel diskte tamamlanmamış "
            f"({len(eksik_gorevler)}/{len(gorevler)} eksik).\n"
            "ResNet-18 ince ayar eğitimi ve karmaşıklık ölçümü atlandı; sentetik birim testleri çalıştırılacaktır."
        )
        mevcut_runs = (
            pd.read_csv(runs_csv_path, dtype={"run_id": str, "shots": str})
            if runs_csv_path.is_file()
            else None
        )
        mevcut_hist = (
            pd.read_csv(hist_csv_path, dtype={"run_id": str, "shots": str})
            if hist_csv_path.is_file()
            else None
        )
        return False, mevcut_runs, mevcut_hist

    if (
        rgb_uint8 is None
        or index_df is None
        or random_test_idx is None
        or not random_splits
        or not fewshot_random
    ):
        raise RuntimeError(
            "ResNet-18 eğitimi için RGB uint8 önbelleği ve splits/ dosyaları eksiksiz yüklü olmalıdır!"
        )

    device = torch.device("cuda")
    all_labels = index_df["label"].to_numpy(dtype=np.int64)

    # 1) complexity.csv içinde resnet18 satırı yoksa Faz 2 satırlarını koruyarak ekle
    measure_resnet18_complexity(
        rgb_uint8=rgb_uint8,
        complexity_csv_path=complexity_csv_path,
        device=device,
    )

    # 2) 27000 x 224 x 224 x 3 uint8 RAM önbelleğini bir kez hazırla (~3,79 GiB)
    images_224_uint8 = prepare_uint8_224_ram_cache(rgb_uint8)

    try:
        tamamlanan_sayac = len(gorevler) - len(eksik_gorevler)
        print(
            f"\n=== ResNet-18 Baseline Başlatılıyor: {tamamlanan_sayac} tamamlanmış, "
            f"{len(eksik_gorevler)} çalıştırılacak ==="
        )

        shots_log: dict[str, list[dict[str, Any]]] = {}
        shots_atlanan: dict[str, int] = {}

        for gorev in gorevler:
            run_id = str(gorev["run_id"])
            shots_str = str(gorev["shots"])
            seed_int = int(gorev["seed"])
            beklenen_uzunluk = int(gorev["expected_hist_len"])

            if is_resnet_run_complete(
                run_id=run_id,
                expected_hist_len=beklenen_uzunluk,
                runs_csv_path=runs_csv_path,
                hist_csv_path=hist_csv_path,
                pred_dir=pred_dir,
                expected_test_rows=len(random_test_idx),
                num_classes=len(CLASS_NAMES),
            ):
                shots_atlanan[shots_str] = shots_atlanan.get(shots_str, 0) + 1
                continue

            # Yarım kalmış olası kalıntıları yalnızca bu run_id için temizle
            clean_partial_resnet_run(
                run_id=run_id,
                runs_csv_path=runs_csv_path,
                hist_csv_path=hist_csv_path,
            )

            egitim_idx = get_resnet_train_indices(
                shots=shots_str,
                seed=seed_int,
                random_splits=random_splits,
                fewshot_random=fewshot_random,
            )
            dogrulama_idx = np.asarray(random_splits[seed_int]["val"], dtype=np.int64)

            run_row, run_hist_df, test_probs = train_resnet18_single_run(
                shots=shots_str,
                seed=seed_int,
                images_224_uint8=images_224_uint8,
                all_labels=all_labels,
                train_idx=egitim_idx,
                val_idx=dogrulama_idx,
                test_idx=random_test_idx,
                device=device,
                pretrained=True,
                num_classes=len(CLASS_NAMES),
            )
            save_resnet_run_outputs(
                run_row=run_row,
                run_hist_df=run_hist_df,
                test_probs=test_probs,
                runs_csv_path=runs_csv_path,
                hist_csv_path=hist_csv_path,
                pred_dir=pred_dir,
            )
            shots_log.setdefault(shots_str, []).append(run_row)
            if len(shots_log[shots_str]) + shots_atlanan.get(shots_str, 0) == len(RESNET_SEEDS):
                grup_satirlar = shots_log[shots_str]
                ort_acc = float(np.mean([r["test_acc"] for r in grup_satirlar]))
                top_sn = float(np.sum([r["train_time_s"] for r in grup_satirlar]))
                print(
                    f"  ResNet-18 K={shots_str:3s}: {len(grup_satirlar)} yeni koşu tamamlandı "
                    f"(atlanan={shots_atlanan.get(shots_str, 0)}) | ort. test_acc={ort_acc:.4f} | toplam süre={top_sn:.1f} sn"
                )
    finally:
        del images_224_uint8
        gc.collect()

    runs_df = pd.read_csv(runs_csv_path, dtype={"run_id": str, "shots": str})
    hist_df = pd.read_csv(hist_csv_path, dtype={"run_id": str, "shots": str})
    plot_resnet_learning_curves(hist_df, curve_fig_path)
    return True, runs_df, hist_df

# %% [markdown]
# ## 4. Önerilen yöntem
#
# Araştırma sorusundaki tek kontrollü değişken olan **ön eğitim verisi alanını** izole etmek için mimarisi ve parametre sayısı birebir aynı iki dondurulmuş ViT-L/16 omurgası — uydu görüntüsüyle ön eğitimli **DINOv3-SAT (`SAT-493M`)** ve web görüntüsüyle ön eğitimli **DINOv3-Web (`LVD-1689M`)** — ile metin-denetimli referans modeli **CLIP ViT-L/14** `fp32` hassasiyetinde değerlendirilir (`PROTOCOL.md` Bölüm 1 ve 4). DINOv3 modellerinde register token'ları dışlanarak `concat(CLS, patch_mean)` ile **2048 boyutlu** (`64`, `128`, `224 px`), CLIP modelinde `pooler_output` ile **1024 boyutlu** (`224 px`) toplam **7 öznitelik matrisi** çıkarılır ve `FlopCounterMode` / GPU ileri geçiş hızı ölçümleri kaydedilir (`PROTOCOL.md` Bölüm 4.1–4.3 ve 10). Çıkarılan dondurulmuş temsiller üzerinde yalnızca eğitim kümesinden standartlaştırılan tam-batch **L-BFGS Linear Probe (LP)** ve L2-normalize **kosinüs kNN** sınıflandırıcıları tanımlanır (`PROTOCOL.md` Bölüm 5.1–5.3). Yedi öznitelik matrisinin tamamı `features/` altında mevcutsa ağır omurga modelleri yeniden yüklenmez.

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
            mininterval=10.0,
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

# %%
# 4.3 Dondurulmuş öznitelikler üzerinde Linear Probe (L-BFGS) ve kNN sınıflandırıcı tanımları (PROTOCOL.md 5.1-5.3)


def standardize_from_train(
    x_train: torch.Tensor,
    x_val: torch.Tensor,
    x_test: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """
    Öznitelikleri YALNIZCA eğitim örneklerinden hesaplanan ortalama ve standart sapmayla
    (ddof=0, StandardScaler uyumlu; std=0 olan boyutlarda std=1) standartlaştırır (PROTOCOL.md 5.1).
    """
    assert x_train.ndim == 2 and x_val.ndim == 2 and x_train.shape[1] == x_val.shape[1]
    assert x_train.dtype == torch.float32 and x_val.dtype == torch.float32

    mean = x_train.mean(dim=0, keepdim=True)
    std = x_train.std(dim=0, correction=0, keepdim=True)
    std_safe = torch.where(std == 0.0, torch.ones_like(std), std)

    x_train_std = (x_train - mean) / std_safe
    x_val_std = (x_val - mean) / std_safe
    x_test_std = ((x_test - mean) / std_safe) if x_test is not None else None

    if not bool(torch.isfinite(x_train_std).all() and torch.isfinite(x_val_std).all()):
        raise RuntimeError("Standartlaştırma sonrasında eğitim/doğrulama özniteliklerinde NaN/Inf oluştu!")
    if x_test_std is not None and not bool(torch.isfinite(x_test_std).all()):
        raise RuntimeError("Standartlaştırma sonrasında test özniteliklerinde NaN/Inf oluştu!")

    return x_train_std, x_val_std, x_test_std, mean, std_safe


def fit_linear_probe_lbfgs(
    x_train_std: torch.Tensor,
    y_train: torch.Tensor,
    reg_lambda: float,
    num_classes: int = 10,
    max_iter: int = LP_MAX_ITER,
    tolerance_grad: float = LP_TOLERANCE_GRAD,
    tolerance_change: float = LP_TOLERANCE_CHANGE,
) -> dict[str, Any]:
    """
    Tek bir lambda adayı için W ve b'yi SIFIRDAN başlatarak (warm-start yok) tam-batch PyTorch
    L-BFGS (strong_wolfe, max_iter=1000, varsayılan max_eval=1250) ile çok sınıflı lojistik
    regresyon eğitir: L(W, b) = CE_mean(X W^T + b, y) + (lambda / 2) * ||W||_F^2 (bias düzenlileştirilmez).
    """
    n_ornek, d_boyut = int(x_train_std.shape[0]), int(x_train_std.shape[1])
    assert n_ornek > 0 and d_boyut > 0
    lam_f = float(reg_lambda)
    assert lam_f > 0.0, f"Düzenlileştirme katsayısı pozitif olmalıdır: {lam_f}"

    # Her lambda adayı bağımsız olarak sıfırdan başlatılır (deterministik, warm-start yok)
    W = torch.zeros((num_classes, d_boyut), dtype=torch.float32, device=x_train_std.device, requires_grad=True)
    b = torch.zeros((num_classes,), dtype=torch.float32, device=x_train_std.device, requires_grad=True)

    # max_eval belirtilmez -> PyTorch varsayılanı (int(max_iter * 1.25) = 1250) kullanılır
    optimizer = torch.optim.LBFGS(
        [W, b],
        lr=1.0,
        max_iter=int(max_iter),
        tolerance_grad=float(tolerance_grad),
        tolerance_change=float(tolerance_change),
        line_search_fn="strong_wolfe",
    )

    def _closure() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        logits = x_train_std @ W.t() + b
        ce_loss = F.cross_entropy(logits, y_train, reduction="mean")
        reg_term = 0.5 * lam_f * torch.sum(W * W)
        toplam_kayip = ce_loss + reg_term
        if bool(torch.isfinite(toplam_kayip)):
            toplam_kayip.backward()
        return toplam_kayip

    with torch.enable_grad():
        optimizer.step(_closure)

    with torch.no_grad():
        if not bool(torch.isfinite(W).all() and torch.isfinite(b).all()):
            raise RuntimeError(f"LP L-BFGS (lambda={lam_f:g}) NaN veya Inf ağırlık üretti!")
        son_logits = x_train_std @ W.t() + b
        son_kayip_t = F.cross_entropy(son_logits, y_train, reduction="mean") + 0.5 * lam_f * torch.sum(W * W)
        if not bool(torch.isfinite(son_kayip_t)):
            raise RuntimeError(f"LP L-BFGS (lambda={lam_f:g}) NaN veya Inf son kayıp üretti!")
        final_loss = float(son_kayip_t.item())

    opt_durum = optimizer.state[W]
    n_iter = int(opt_durum.get("n_iter", 0))
    func_evals = int(opt_durum.get("func_evals", 0))
    max_eval_siniri = int(optimizer.param_groups[0]["max_eval"])
    converged = bool(n_iter < int(max_iter) and func_evals < max_eval_siniri)

    return {
        "W": W.detach().clone(),
        "b": b.detach().clone(),
        "n_iter": n_iter,
        "func_evals": func_evals,
        "final_loss": final_loss,
        "converged": converged,
    }


def select_best_lambda_candidate(
    candidate_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """
    Aday lambda sonuçları arasından doğrulama doğruluğu (val_correct / val_acc) en yüksek olanı seçer;
    eşitlikte DAHA BÜYÜK lambda seçilir (PROTOCOL.md 5.1).
    """
    assert len(candidate_records) > 0, "Lambda aday listesi boş olamaz."
    # Önce val_acc (veya val_correct), eşitlikte lambda büyük olan maksimumdur
    return dict(
        max(
            candidate_records,
            key=lambda kayit: (
                int(kayit["val_correct"]) if "val_correct" in kayit else float(kayit["val_acc"]),
                float(kayit["lambda"]),
            ),
        )
    )


def run_linear_probe_search(
    run_id: str,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    lambdas: Sequence[float] = LP_LAMBDA_GRID,
    num_classes: int = 10,
    max_iter: int = LP_MAX_ITER,
) -> dict[str, Any]:
    """
    Yalnızca eğitim verisiyle standartlaştırma yapar, 7 lambda adayını sıfırdan eğitip tam doğrulama
    kümesinde değerlendirir, eşitlikte büyük lambda kuralıyla en iyisini seçer ve test kümesinde
    YALNIZCA BİR KEZ değerlendirir (PROTOCOL.md 0.3, 5.1, 5.3, 10 v1.6).
    """
    device = x_train.device
    sirali_lambdalar = sorted(float(lam) for lam in lambdas)
    n_val = int(len(y_val))
    n_test = int(len(y_test))
    assert n_val > 0 and n_test > 0

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_egitim_bas = time.perf_counter()

    x_train_std, x_val_std, _, mean, std_safe = standardize_from_train(x_train, x_val, None)

    adaylar: list[dict[str, Any]] = []
    for lam in sirali_lambdalar:
        fit_sonuc = fit_linear_probe_lbfgs(
            x_train_std=x_train_std,
            y_train=y_train,
            reg_lambda=lam,
            num_classes=num_classes,
            max_iter=max_iter,
        )
        with torch.no_grad():
            val_logits = x_val_std @ fit_sonuc["W"].t() + fit_sonuc["b"]
            if not bool(torch.isfinite(val_logits).all()):
                raise RuntimeError(f"{run_id} (lambda={lam:g}) doğrulama logitlerinde NaN/Inf!")
            val_dogru = int((val_logits.argmax(dim=1) == y_val).sum().item())
            val_acc = float(val_dogru / n_val)

        if not fit_sonuc["converged"]:
            print(
                f"  UYARI: LP L-BFGS yakınsama sınırına ulaştı -> {run_id} | "
                f"lambda={lam:g} | n_iter={fit_sonuc['n_iter']} | func_evals={fit_sonuc['func_evals']}"
            )

        adaylar.append(
            {
                "lambda": lam,
                "val_correct": val_dogru,
                "val_acc": val_acc,
                "W": fit_sonuc["W"],
                "b": fit_sonuc["b"],
                "n_iter": int(fit_sonuc["n_iter"]),
                "func_evals": int(fit_sonuc["func_evals"]),
                "final_loss": float(fit_sonuc["final_loss"]),
                "converged": bool(fit_sonuc["converged"]),
            }
        )

    en_iyi = select_best_lambda_candidate(adaylar)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_time_s = float(time.perf_counter() - t_egitim_bas)

    # Test kümesi YALNIZCA BİR KEZ, seçilen en iyi lambda ağırlıklarıyla değerlendirilir
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_test_bas = time.perf_counter()

    with torch.no_grad():
        x_test_std = (x_test - mean) / std_safe
        if not bool(torch.isfinite(x_test_std).all()):
            raise RuntimeError(f"{run_id} standartlaştırılmış test özniteliklerinde NaN/Inf!")
        test_logits = x_test_std @ en_iyi["W"].t() + en_iyi["b"]
        test_probs_t = torch.softmax(test_logits, dim=-1)
        if not bool(torch.isfinite(test_probs_t).all()):
            raise RuntimeError(f"{run_id} test olasılıklarında NaN/Inf!")
        test_preds_t = test_probs_t.argmax(dim=1)
        test_dogru = int((test_preds_t == y_test).sum().item())

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    infer_time_s = float(time.perf_counter() - t_test_bas)

    test_probs_np = test_probs_t.cpu().numpy().astype(np.float32, copy=False)
    test_preds_np = test_preds_t.cpu().numpy()
    y_test_np = y_test.cpu().numpy()
    test_acc = float(test_dogru / n_test)
    test_macro_f1 = float(f1_score(y_test_np, test_preds_np, average="macro"))

    secilen_lam = float(en_iyi["lambda"])
    yakinsama_satirlari = [
        {
            "run_id": run_id,
            "lambda": float(a["lambda"]),
            "val_acc": float(a["val_acc"]),
            "n_iter": int(a["n_iter"]),
            "func_evals": int(a["func_evals"]),
            "final_loss": float(a["final_loss"]),
            "converged": bool(a["converged"]),
            "selected": bool(float(a["lambda"]) == secilen_lam),
        }
        for a in adaylar
    ]

    return {
        "best_lambda": secilen_lam,
        "val_acc": float(en_iyi["val_acc"]),
        "test_acc": test_acc,
        "test_macro_f1": test_macro_f1,
        "test_probs": test_probs_np,
        "train_time_s": train_time_s,
        "infer_time_s": infer_time_s,
        "converged": bool(en_iyi["converged"]),
        "convergence_rows": yakinsama_satirlari,
    }


def get_allowed_knn_ks(
    shots: str,
    k_grid: Sequence[int] = KNN_K_GRID,
) -> list[int]:
    """Few-shot düzeylerinde k <= K kısıtını, 'all' düzeyinde tüm k değerlerini döndürür (PROTOCOL.md 5.2)."""
    sirali_k = sorted(int(k) for k in k_grid)
    shots_str = str(shots)
    if shots_str == "all":
        return sirali_k
    ust_sinir = int(shots_str)
    izinli = [k for k in sirali_k if k <= ust_sinir]
    assert len(izinli) > 0, f"shots={shots_str} için geçerli k adayı kalmadı!"
    return izinli


def knn_cosine_vote_predict(
    sim_matrix: torch.Tensor,
    y_train: torch.Tensor,
    k: int,
    num_classes: int = 10,
) -> torch.Tensor:
    """
    Kosinüs benzerlik matrisi (M, N_train) üzerinden en yakın k komşuyla çoğunluk oyu uygular;
    eşit oy alan sınıflar arasından EN YAKIN KOMŞUSU DAHA BENZER olan sınıfı seçer (PROTOCOL.md 5.2).
    """
    k_int = int(k)
    assert sim_matrix.ndim == 2 and y_train.ndim == 1 and sim_matrix.shape[1] == len(y_train)
    assert 1 <= k_int <= len(y_train), f"Geçersiz k={k_int} (n_train={len(y_train)})"

    if k_int == 1:
        return y_train[sim_matrix.argmax(dim=1)].to(dtype=torch.int64)

    top_sim, top_idx = torch.topk(sim_matrix, k=k_int, dim=1, largest=True, sorted=True)
    top_etiketler = y_train[top_idx]  # (M, k)

    sinif_araligi = torch.arange(num_classes, device=sim_matrix.device).view(1, 1, num_classes)
    sinif_maskesi = top_etiketler.unsqueeze(-1) == sinif_araligi  # (M, k, C)
    oy_sayilari = sinif_maskesi.sum(dim=1)  # (M, C), int64

    taban_deger = torch.full((1, 1, 1), -2.0, dtype=top_sim.dtype, device=sim_matrix.device)
    en_yakin_benzerlik = torch.where(sinif_maskesi, top_sim.unsqueeze(-1), taban_deger).max(dim=1).values

    # Tamsayı oy sayısı baskındır; [-1, 1] benzerliği (0, 1) aralığına ölçeklenerek eşitliği kayıpsız kırar
    birlesik_skor = oy_sayilari.to(dtype=torch.float64) + (
        en_yakin_benzerlik.to(dtype=torch.float64) + 2.0
    ) * 0.25
    return birlesik_skor.argmax(dim=1).to(dtype=torch.int64)


def select_best_k_candidate(
    candidate_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """
    Aday k sonuçları arasından doğrulama doğruluğu en yüksek olanı seçer;
    eşitlikte DAHA KÜÇÜK k seçilir (PROTOCOL.md 5.2).
    """
    assert len(candidate_records) > 0, "k aday listesi boş olamaz."
    return dict(
        max(
            candidate_records,
            key=lambda kayit: (
                int(kayit["val_correct"]) if "val_correct" in kayit else float(kayit["val_acc"]),
                -int(kayit["k"]),
            ),
        )
    )


def run_knn_search(
    run_id: str,
    shots: str,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    k_grid: Sequence[int] = KNN_K_GRID,
    num_classes: int = 10,
) -> dict[str, Any]:
    """
    Öznitelikleri L2-normalize eder (standartlaştırma yapılmaz), izinli k adaylarını tam doğrulama
    kümesinde değerlendirir, eşitlikte küçük k kuralıyla en iyi k'yı seçer ve test kümesinde
    YALNIZCA BİR KEZ değerlendirir (PROTOCOL.md 0.3, 5.2, 5.3, 10 v1.6).
    """
    device = x_train.device
    aday_klar = get_allowed_knn_ks(shots=shots, k_grid=k_grid)
    n_val = int(len(y_val))
    n_test = int(len(y_test))
    assert n_val > 0 and n_test > 0

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_egitim_bas = time.perf_counter()

    with torch.no_grad():
        x_train_norm = F.normalize(x_train, p=2.0, dim=1, eps=1e-12)
        x_val_norm = F.normalize(x_val, p=2.0, dim=1, eps=1e-12)
        sim_val = x_val_norm @ x_train_norm.t()
        if not bool(torch.isfinite(sim_val).all()):
            raise RuntimeError(f"{run_id} kNN doğrulama benzerlik matrisinde NaN/Inf!")

        adaylar: list[dict[str, Any]] = []
        for k_degeri in aday_klar:
            val_preds = knn_cosine_vote_predict(sim_val, y_train, k=k_degeri, num_classes=num_classes)
            val_dogru = int((val_preds == y_val).sum().item())
            adaylar.append(
                {
                    "k": int(k_degeri),
                    "val_correct": val_dogru,
                    "val_acc": float(val_dogru / n_val),
                }
            )

        en_iyi = select_best_k_candidate(adaylar)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_time_s = float(time.perf_counter() - t_egitim_bas)

    secilen_k = int(en_iyi["k"])

    # Test kümesi YALNIZCA BİR KEZ, seçilen k ile değerlendirilir
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_test_bas = time.perf_counter()

    with torch.no_grad():
        x_test_norm = F.normalize(x_test, p=2.0, dim=1, eps=1e-12)
        sim_test = x_test_norm @ x_train_norm.t()
        if not bool(torch.isfinite(sim_test).all()):
            raise RuntimeError(f"{run_id} kNN test benzerlik matrisinde NaN/Inf!")
        test_preds_t = knn_cosine_vote_predict(sim_test, y_train, k=secilen_k, num_classes=num_classes)
        test_dogru = int((test_preds_t == y_test).sum().item())

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    infer_time_s = float(time.perf_counter() - t_test_bas)

    test_preds_np = test_preds_t.cpu().numpy().astype(np.int64, copy=False)
    y_test_np = y_test.cpu().numpy()
    test_acc = float(test_dogru / n_test)
    test_macro_f1 = float(f1_score(y_test_np, test_preds_np, average="macro"))

    return {
        "best_k": secilen_k,
        "val_acc": float(en_iyi["val_acc"]),
        "test_acc": test_acc,
        "test_macro_f1": test_macro_f1,
        "test_preds": test_preds_np,
        "train_time_s": train_time_s,
        "infer_time_s": infer_time_s,
    }

# %%
# 4.4 E1–E4 580 koşu matrisi, grup bazlı atomik devam ettirme (resume) ve complexity.csv güncelleme tanımları


def validate_knn_predictions_file(
    pred_path: Path,
    expected_rows: int,
    num_classes: int = 10,
) -> bool:
    """kNN tahmin dosyasının (N_test,) tamsayı dtype ve 0..num_classes-1 aralığında olduğunu denetler."""
    if not pred_path.is_file():
        return False
    try:
        arr = np.load(pred_path)
    except Exception:
        return False
    if arr.ndim != 1 or arr.shape != (int(expected_rows),):
        return False
    if not np.issubdtype(arr.dtype, np.integer):
        return False
    if len(arr) == 0:
        return False
    return bool(int(arr.min()) >= 0 and int(arr.max()) < int(num_classes))


def get_split_and_fewshot_indices(
    split: str,
    shots: str,
    seed: int,
    random_test_idx: np.ndarray,
    random_splits: Mapping[int, Mapping[str, np.ndarray]],
    geo_test_info: Mapping[str, Any],
    geo_splits: Mapping[int, Mapping[str, Any]],
    fewshot_random: Mapping[int, Mapping[str, np.ndarray]],
    fewshot_geo: Mapping[int, Mapping[str, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Verilen (split, shots, seed) koşulu için (train_idx, val_idx, test_idx) dizilerini döndürür.
    Coğrafi bölmede 'excluded' indekslerin hiçbir kümede yer almadığını doğrular.
    """
    shots_str = str(shots)
    seed_int = int(seed)

    if split == "random":
        test_idx = np.asarray(random_test_idx, dtype=np.int64)
        val_idx = np.asarray(random_splits[seed_int]["val"], dtype=np.int64)
        if shots_str == "all":
            train_idx = np.asarray(random_splits[seed_int]["train"], dtype=np.int64)
        else:
            train_idx = np.asarray(fewshot_random[seed_int][shots_str], dtype=np.int64)
        return train_idx, val_idx, test_idx

    if split == "geo":
        test_idx = np.asarray(geo_test_info["test"], dtype=np.int64)
        excluded_idx = np.asarray(geo_test_info.get("excluded", []), dtype=np.int64)
        val_idx = np.asarray(geo_splits[seed_int]["val"], dtype=np.int64)
        if shots_str == "all":
            train_idx = np.asarray(geo_splits[seed_int]["train"], dtype=np.int64)
        else:
            train_idx = np.asarray(fewshot_geo[seed_int][shots_str], dtype=np.int64)

        if len(excluded_idx) > 0:
            yasak_kume = set(excluded_idx.tolist())
            assert yasak_kume.isdisjoint(train_idx.tolist()), "E4 excluded indeks train kümesine sızdı!"
            assert yasak_kume.isdisjoint(val_idx.tolist()), "E4 excluded indeks val kümesine sızdı!"
            assert yasak_kume.isdisjoint(test_idx.tolist()), "E4 excluded indeks test kümesine sızdı!"
        return train_idx, val_idx, test_idx

    raise ValueError(f"Geçersiz bölme türü: {split}")


def build_frozen_experiment_specs(
    seeds: Sequence[int] = FROZEN_SEEDS,
) -> list[dict[str, Any]]:
    """
    PROTOCOL.md Bölüm 7 ve 12 (v1.6) uyarınca E1–E4 dondurulmuş öznitelik deneylerinin
    580 benzersiz koşu tanımını her öznitelik matrisi yalnızca bir kez okunacak sırada üretir.
    """
    gorevler: list[dict[str, Any]] = []

    def _ekle(
        experiment: str,
        model: str,
        resolution: int,
        split: str,
        shots_list: Sequence[str],
    ) -> None:
        feat_dim = int(FROZEN_MODEL_SPECS[model]["feature_dim"])
        for classifier in ("lp", "knn"):
            for shots in shots_list:
                shots_str = str(shots)
                etkin_exp = (
                    "E1"
                    if (experiment == "E1_E2" and shots_str == "all")
                    else ("E2" if experiment == "E1_E2" else experiment)
                )
                for s in seeds:
                    seed_int = int(s)
                    gorevler.append(
                        {
                            "run_id": make_run_id(
                                model=model,
                                resolution=resolution,
                                split=split,
                                shots=shots_str,
                                classifier=classifier,
                                seed=seed_int,
                            ),
                            "experiment": etkin_exp,
                            "model": model,
                            "resolution": int(resolution),
                            "split": split,
                            "shots": shots_str,
                            "classifier": classifier,
                            "seed": seed_int,
                            "feature_dim": feat_dim,
                        }
                    )

    # 224 px matrisleri: önce E1+E2 (random), hemen ardından E4 (geo) -> matris başına tek okuma
    for m_224 in ("dinov3_sat", "dinov3_web", "clip"):
        _ekle("E1_E2", m_224, 224, "random", ["all", "1", "5", "10", "100"])
        _ekle("E4", m_224, 224, "geo", ["all", "10"])

    # 64 ve 128 px matrisleri: E3 ek hücreleri (random, all ve 10)
    for m_coz in ("dinov3_sat", "dinov3_web"):
        for coz in (64, 128):
            _ekle("E3", m_coz, coz, "random", ["all", "10"])

    return gorevler


def _load_runs_and_lp_conv_state(
    runs_csv_path: Path,
    lp_conv_csv_path: Path,
    expected_lambda_count: int = len(LP_LAMBDA_GRID),
) -> tuple[dict[str, dict[str, Any]], set[str]]:
    """
    Mevcut runs.csv satırlarını ve lp_convergence.csv içinde tam 7 geçerli satırı bulunan
    LP run_id kümesini belleğe okur.
    """
    runs_haritasi: dict[str, dict[str, Any]] = {}
    if runs_csv_path.is_file():
        r_df = pd.read_csv(runs_csv_path, dtype={"run_id": str, "shots": str})
        # Aynı run_id birden fazla kez görünüyorsa bozuk kabul edilir ve haritaya alınmaz
        tekrar_sayilari = r_df["run_id"].value_counts()
        for satir in r_df.to_dict(orient="records"):
            rid = str(satir["run_id"])
            if int(tekrar_sayilari.get(rid, 0)) == 1:
                runs_haritasi[rid] = satir

    gecerli_lp_conv_seti: set[str] = set()
    if lp_conv_csv_path.is_file():
        c_df = pd.read_csv(lp_conv_csv_path, dtype={"run_id": str})
        if len(c_df) > 0:
            for rid, alt_df in c_df.groupby("run_id"):
                if len(alt_df) != int(expected_lambda_count):
                    continue
                sayisal = alt_df[["lambda", "val_acc", "n_iter", "func_evals", "final_loss"]].to_numpy(
                    dtype=np.float64
                )
                secilen_adet = int(alt_df["selected"].astype(bool).sum())
                if bool(np.isfinite(sayisal).all()) and secilen_adet == 1:
                    gecerli_lp_conv_seti.add(str(rid))

    return runs_haritasi, gecerli_lp_conv_seti


def is_frozen_run_complete(
    spec: Mapping[str, Any],
    expected_n_test: int,
    runs_map: Mapping[str, Mapping[str, Any]],
    valid_lp_conv_ids: set[str],
    pred_dir: Path,
    num_classes: int = 10,
) -> bool:
    """
    Tek bir dondurulmuş öznitelik koşusunun tamamlanmış olup olmadığını denetler:
    - runs.csv satırı var ve metrikleri sonlu,
    - LP ise converged dolu, lp_convergence.csv içinde 7 geçerli satırı var ve (N_test, 10) float32 olasılık dosyası geçerli,
    - kNN ise (N_test,) int64 tahmin dosyası geçerli.
    """
    rid = str(spec["run_id"])
    siniflandirici = str(spec["classifier"])
    if rid not in runs_map:
        return False

    satir = runs_map[rid]
    try:
        metrikler = np.array(
            [float(satir["val_acc"]), float(satir["test_acc"]), float(satir["test_macro_f1"])],
            dtype=np.float64,
        )
    except Exception:
        return False
    if not bool(np.isfinite(metrikler).all()):
        return False

    pred_yolu = pred_dir / f"{rid}.npy"
    if siniflandirici == "lp":
        if pd.isna(satir.get("converged")):
            return False
        if rid not in valid_lp_conv_ids:
            return False
        return validate_prediction_probs_file(
            pred_path=pred_yolu,
            expected_rows=int(expected_n_test),
            num_classes=num_classes,
        )

    if siniflandirici == "knn":
        return validate_knn_predictions_file(
            pred_path=pred_yolu,
            expected_rows=int(expected_n_test),
            num_classes=num_classes,
        )

    return False


def save_single_prediction_atomic(pred_array: np.ndarray, pred_path: Path) -> None:
    """Tek bir koşunun tahmin dizisini geçici dosyaya yazıp os.replace ile atomik taşır."""
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    gecici = pred_path.with_name(pred_path.stem + "_tmp.npy")
    np.save(gecici, pred_array)
    os.replace(gecici, pred_path)


def flush_frozen_group_outputs(
    new_run_rows: Sequence[Mapping[str, Any]],
    new_lp_conv_rows: Sequence[Mapping[str, Any]],
    runs_csv_path: Path,
    lp_conv_csv_path: Path,
) -> pd.DataFrame:
    """
    Bir (model, resolution, split, classifier) grubunun tamamlanan koşularını PROTOCOL.md 12 (v1.6)
    sırasıyla atomik olarak diske yazar:
    1) (LP ise) önce results/lp_convergence.csv güncellenir,
    2) EN SON results/runs.csv güncellenir (Faz 3 ResNet-18 satırları ve diğer tüm run_id'ler korunur).
    """
    assert len(new_run_rows) > 0
    guncellenen_idler = {str(r["run_id"]) for r in new_run_rows}

    if len(new_lp_conv_rows) > 0:
        lp_conv_csv_path.parent.mkdir(parents=True, exist_ok=True)
        yeni_conv_df = pd.DataFrame(list(new_lp_conv_rows), columns=LP_CONVERGENCE_COLUMNS)
        if lp_conv_csv_path.is_file():
            eski_conv_df = pd.read_csv(lp_conv_csv_path, dtype={"run_id": str})
            korunan_conv_df = eski_conv_df[~eski_conv_df["run_id"].isin(guncellenen_idler)]
            birlesik_conv_df = pd.concat([korunan_conv_df, yeni_conv_df], ignore_index=True)
        else:
            birlesik_conv_df = yeni_conv_df
        gecici_conv = lp_conv_csv_path.with_suffix(".csv.tmp")
        birlesik_conv_df.to_csv(gecici_conv, index=False)
        os.replace(gecici_conv, lp_conv_csv_path)

    runs_csv_path.parent.mkdir(parents=True, exist_ok=True)
    yeni_runs_df = pd.DataFrame([dict(r) for r in new_run_rows], columns=RUNS_COLUMNS)
    if runs_csv_path.is_file():
        eski_runs_df = pd.read_csv(runs_csv_path, dtype={"run_id": str, "shots": str})
        korunan_runs_df = eski_runs_df[~eski_runs_df["run_id"].isin(guncellenen_idler)]
        birlesik_runs_df = pd.concat([korunan_runs_df, yeni_runs_df], ignore_index=True)
    else:
        birlesik_runs_df = yeni_runs_df
    gecici_runs = runs_csv_path.with_suffix(".csv.tmp")
    birlesik_runs_df.to_csv(gecici_runs, index=False)
    os.replace(gecici_runs, runs_csv_path)
    return birlesik_runs_df


def update_complexity_with_e1_times(
    runs_df: pd.DataFrame,
    complexity_csv_path: Path,
) -> pd.DataFrame | None:
    """
    E1 (random, 224 px, shots='all', seed=0) LP ve kNN sürelerini complexity.csv içindeki
    YALNIZCA 224 px dondurulmuş model satırlarına (dinov3_sat, dinov3_web, clip) yazar;
    64/128 px satırları ve resnet18 satırı korunur (PROTOCOL.md 10 v1.6).
    """
    if not complexity_csv_path.is_file():
        return None

    comp_df = pd.read_csv(complexity_csv_path)
    degisiklik_yapildi = False

    for model_key in ("dinov3_sat", "dinov3_web", "clip"):
        satir_mask = (comp_df["model"].astype(str) == model_key) & (
            comp_df["resolution"].astype(int) == 224
        )
        if not bool(satir_mask.any()):
            continue

        lp_rid = make_run_id(model_key, 224, "random", "all", "lp", 0)
        knn_rid = make_run_id(model_key, 224, "random", "all", "knn", 0)

        lp_satir = runs_df[runs_df["run_id"] == lp_rid]
        knn_satir = runs_df[runs_df["run_id"] == knn_rid]

        if len(lp_satir) == 1:
            comp_df.loc[satir_mask, "lp_train_time_s"] = round(float(lp_satir.iloc[0]["train_time_s"]), 4)
            comp_df.loc[satir_mask, "lp_infer_time_s"] = round(float(lp_satir.iloc[0]["infer_time_s"]), 4)
            degisiklik_yapildi = True
        if len(knn_satir) == 1:
            comp_df.loc[satir_mask, "knn_train_time_s"] = round(float(knn_satir.iloc[0]["train_time_s"]), 4)
            comp_df.loc[satir_mask, "knn_infer_time_s"] = round(float(knn_satir.iloc[0]["infer_time_s"]), 4)
            degisiklik_yapildi = True

    if degisiklik_yapildi:
        gecici = complexity_csv_path.with_suffix(".csv.tmp")
        comp_df.to_csv(gecici, index=False)
        os.replace(gecici, complexity_csv_path)

    return comp_df


def run_frozen_experiments_suite(
    features_dir: Path,
    index_df: pd.DataFrame | None,
    random_test_idx: np.ndarray | None,
    random_splits: Mapping[int, Mapping[str, np.ndarray]],
    geo_test_info: Mapping[str, Any] | None,
    geo_splits: Mapping[int, Mapping[str, Any]],
    fewshot_random: Mapping[int, Mapping[str, np.ndarray]],
    fewshot_geo: Mapping[int, Mapping[str, np.ndarray]],
    runs_csv_path: Path,
    lp_conv_csv_path: Path,
    pred_dir: Path,
    complexity_csv_path: Path,
    experiment_specs: Sequence[Mapping[str, Any]] | None = None,
    expected_feature_rows: int = TOTAL_IMAGES,
) -> tuple[bool, pd.DataFrame | None, pd.DataFrame | None]:
    """
    Faz 4'ün 580 dondurulmuş öznitelik koşusunu (LP ve kNN; E1–E4) grup bazlı atomik resume
    mimarisiyle çalıştırır:
    - Çalıştırmadan önce girdi öznitelik matrislerinin şekil ve sonluluğunu doğrular.
    - Tamamlanmış koşuları atlar; eksik/yarım koşuları çalıştırır.
    - Sonunda complexity.csv E1 seed 0 sürelerini günceller ve yakınsama/doğruluk özetini yazdırır.
    """
    gorevler = (
        [dict(g) for g in experiment_specs]
        if experiment_specs is not None
        else build_frozen_experiment_specs()
    )
    n_random_test = int(len(random_test_idx)) if random_test_idx is not None else RANDOM_TEST_SIZE
    n_geo_test = int(len(geo_test_info["test"])) if geo_test_info is not None else 4061

    runs_map, valid_lp_conv_ids = _load_runs_and_lp_conv_state(runs_csv_path, lp_conv_csv_path)

    eksik_gorevler = [
        g
        for g in gorevler
        if not is_frozen_run_complete(
            spec=g,
            expected_n_test=(n_random_test if g["split"] == "random" else n_geo_test),
            runs_map=runs_map,
            valid_lp_conv_ids=valid_lp_conv_ids,
            pred_dir=pred_dir,
            num_classes=len(CLASS_NAMES),
        )
    ]

    if not eksik_gorevler:
        print(f"=== Faz 4 Dondurulmuş Öznitelik Deneyleri Tamamlanmış ({len(gorevler)}/{len(gorevler)} koşu diskte mevcut) ===")
        runs_df = pd.read_csv(runs_csv_path, dtype={"run_id": str, "shots": str})
        lp_conv_df = pd.read_csv(lp_conv_csv_path, dtype={"run_id": str}) if lp_conv_csv_path.is_file() else None
        update_complexity_with_e1_times(runs_df, complexity_csv_path)
        return True, runs_df, lp_conv_df

    gerekli_matris_ciftleri = sorted({(str(g["model"]), int(g["resolution"])) for g in eksik_gorevler})
    eksik_matrisler = [
        f"{m}_{r}.npy"
        for m, r in gerekli_matris_ciftleri
        if not (features_dir / f"{m}_{r}.npy").is_file()
    ]

    if not torch.cuda.is_available() or len(eksik_matrisler) > 0:
        sebep = []
        if not torch.cuda.is_available():
            sebep.append("GPU (CUDA) algılanmadı")
        if len(eksik_matrisler) > 0:
            sebep.append(f"öznitelik matrisleri eksik ({len(eksik_matrisler)} dosya)")
        print(
            f"BİLGİ: {' ve '.join(sebep)}; Faz 4 dondurulmuş öznitelik koşuları "
            f"({len(eksik_gorevler)}/{len(gorevler)} eksik) atlandı."
        )
        mevcut_runs = (
            pd.read_csv(runs_csv_path, dtype={"run_id": str, "shots": str})
            if runs_csv_path.is_file()
            else None
        )
        mevcut_conv = (
            pd.read_csv(lp_conv_csv_path, dtype={"run_id": str})
            if lp_conv_csv_path.is_file()
            else None
        )
        return False, mevcut_runs, mevcut_conv

    if (
        index_df is None
        or random_test_idx is None
        or not random_splits
        or geo_test_info is None
        or not geo_splits
        or not fewshot_random
        or not fewshot_geo
    ):
        raise RuntimeError("Faz 4 için splits/ dosyalarının tamamı yüklü olmalıdır!")

    # Girdi öznitelik matrislerinin şekil ve NaN/Inf kontrolü (Faz 2 doğrulayıcısıyla)
    print("=== Faz 4 Öncesi Öznitelik Matrisleri Doğrulanıyor ===")
    for m_adi, coz in gerekli_matris_ciftleri:
        m_yolu = features_dir / f"{m_adi}_{coz}.npy"
        beklenen_d = int(FROZEN_MODEL_SPECS[m_adi]["feature_dim"])
        validate_saved_feature_matrix(
            matrix_path=m_yolu,
            expected_rows=expected_feature_rows,
            expected_dim=beklenen_d,
        )
    print(f"  Doğrulandı: {len(gerekli_matris_ciftleri)} öznitelik matrisi sonlu ve geçerli.")

    device = torch.device("cuda")
    all_labels_np = index_df["label"].to_numpy(dtype=np.int64, copy=True)
    all_labels_gpu = torch.as_tensor(all_labels_np, dtype=torch.long, device=device)

    # Görevleri matris (model, resolution) ve alt grup (split, classifier) bazında grupla
    matris_sirasi: list[tuple[str, int]] = []
    matris_gruplari: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for g in gorevler:
        anahtar = (str(g["model"]), int(g["resolution"]))
        if anahtar not in matris_gruplari:
            matris_sirasi.append(anahtar)
            matris_gruplari[anahtar] = []
        matris_gruplari[anahtar].append(g)

    print(
        f"\n=== Faz 4 Başlatılıyor: {len(gorevler) - len(eksik_gorevler)} tamamlanmış, "
        f"{len(eksik_gorevler)} çalıştırılacak ==="
    )

    for m_adi, coz in matris_sirasi:
        m_gorevleri = matris_gruplari[(m_adi, coz)]
        m_eksikler = [
            g
            for g in m_gorevleri
            if not is_frozen_run_complete(
                spec=g,
                expected_n_test=(n_random_test if g["split"] == "random" else n_geo_test),
                runs_map=runs_map,
                valid_lp_conv_ids=valid_lp_conv_ids,
                pred_dir=pred_dir,
                num_classes=len(CLASS_NAMES),
            )
        ]
        if not m_eksikler:
            print(f"  Atlandı (tüm koşular tam): {m_adi}_{coz} ({len(m_gorevleri)} koşu)")
            continue

        # Matrisi bir kez GPU belleğine yükle (~110-221 MB)
        ham_matris = np.load(features_dir / f"{m_adi}_{coz}.npy")
        feat_gpu = torch.as_tensor(ham_matris, dtype=torch.float32, device=device)
        del ham_matris

        try:
            # (split, classifier) bazında alt gruplar (grup başına 20 veya 50 koşu)
            alt_grup_sirasi: list[tuple[str, str]] = []
            alt_gruplar: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for g in m_gorevleri:
                alt_k = (str(g["split"]), str(g["classifier"]))
                if alt_k not in alt_gruplar:
                    alt_grup_sirasi.append(alt_k)
                    alt_gruplar[alt_k] = []
                alt_gruplar[alt_k].append(g)

            t_matris_bas = time.perf_counter()
            matris_yeni_satirlar: list[dict[str, Any]] = []

            for bolme_adi, sinif_adi in alt_grup_sirasi:
                grup_gorevleri = alt_gruplar[(bolme_adi, sinif_adi)]
                beklenen_nt = n_random_test if bolme_adi == "random" else n_geo_test
                grup_eksik = [
                    g
                    for g in grup_gorevleri
                    if not is_frozen_run_complete(
                        spec=g,
                        expected_n_test=beklenen_nt,
                        runs_map=runs_map,
                        valid_lp_conv_ids=valid_lp_conv_ids,
                        pred_dir=pred_dir,
                        num_classes=len(CLASS_NAMES),
                    )
                ]
                if not grup_eksik:
                    continue

                yeni_run_satirlari: list[dict[str, Any]] = []
                yeni_conv_satirlari: list[dict[str, Any]] = []

                for g in tqdm(
                    grup_eksik,
                    desc=f"Faz 4: {m_adi}_{coz} | {bolme_adi} | {sinif_adi}",
                    leave=False,
                    mininterval=5.0,
                ):
                    rid = str(g["run_id"])
                    shots_str = str(g["shots"])
                    seed_int = int(g["seed"])
                    feat_dim = int(g["feature_dim"])

                    tr_idx, va_idx, te_idx = get_split_and_fewshot_indices(
                        split=bolme_adi,
                        shots=shots_str,
                        seed=seed_int,
                        random_test_idx=random_test_idx,
                        random_splits=random_splits,
                        geo_test_info=geo_test_info,
                        geo_splits=geo_splits,
                        fewshot_random=fewshot_random,
                        fewshot_geo=fewshot_geo,
                    )
                    tr_t = torch.tensor(tr_idx, dtype=torch.long, device=device)
                    va_t = torch.tensor(va_idx, dtype=torch.long, device=device)
                    te_t = torch.tensor(te_idx, dtype=torch.long, device=device)

                    x_tr, y_tr = feat_gpu[tr_t], all_labels_gpu[tr_t]
                    x_va, y_va = feat_gpu[va_t], all_labels_gpu[va_t]
                    x_te, y_te = feat_gpu[te_t], all_labels_gpu[te_t]

                    if sinif_adi == "lp":
                        lp_sonuc = run_linear_probe_search(
                            run_id=rid,
                            x_train=x_tr,
                            y_train=y_tr,
                            x_val=x_va,
                            y_val=y_va,
                            x_test=x_te,
                            y_test=y_te,
                            lambdas=LP_LAMBDA_GRID,
                            num_classes=len(CLASS_NAMES),
                            max_iter=LP_MAX_ITER,
                        )
                        # 1) Önce koşunun tahmin dosyası atomik olarak yazılır
                        save_single_prediction_atomic(lp_sonuc["test_probs"], pred_dir / f"{rid}.npy")
                        yeni_conv_satirlari.extend(lp_sonuc["convergence_rows"])
                        yeni_run_satirlari.append(
                            {
                                "run_id": rid,
                                "experiment": str(g["experiment"]),
                                "split": bolme_adi,
                                "model": m_adi,
                                "resolution": int(coz),
                                "shots": shots_str,
                                "classifier": "lp",
                                "seed": seed_int,
                                "hparam_name": "lambda",
                                "hparam_value": float(lp_sonuc["best_lambda"]),
                                "n_train": int(len(tr_idx)),
                                "feature_dim": feat_dim,
                                "val_acc": float(lp_sonuc["val_acc"]),
                                "test_acc": float(lp_sonuc["test_acc"]),
                                "test_macro_f1": float(lp_sonuc["test_macro_f1"]),
                                "train_time_s": round(float(lp_sonuc["train_time_s"]), 4),
                                "infer_time_s": round(float(lp_sonuc["infer_time_s"]), 4),
                                "converged": bool(lp_sonuc["converged"]),
                            }
                        )
                    else:
                        knn_sonuc = run_knn_search(
                            run_id=rid,
                            shots=shots_str,
                            x_train=x_tr,
                            y_train=y_tr,
                            x_val=x_va,
                            y_val=y_va,
                            x_test=x_te,
                            y_test=y_te,
                            k_grid=KNN_K_GRID,
                            num_classes=len(CLASS_NAMES),
                        )
                        save_single_prediction_atomic(knn_sonuc["test_preds"], pred_dir / f"{rid}.npy")
                        yeni_run_satirlari.append(
                            {
                                "run_id": rid,
                                "experiment": str(g["experiment"]),
                                "split": bolme_adi,
                                "model": m_adi,
                                "resolution": int(coz),
                                "shots": shots_str,
                                "classifier": "knn",
                                "seed": seed_int,
                                "hparam_name": "k",
                                "hparam_value": int(knn_sonuc["best_k"]),
                                "n_train": int(len(tr_idx)),
                                "feature_dim": feat_dim,
                                "val_acc": float(knn_sonuc["val_acc"]),
                                "test_acc": float(knn_sonuc["test_acc"]),
                                "test_macro_f1": float(knn_sonuc["test_macro_f1"]),
                                "train_time_s": round(float(knn_sonuc["train_time_s"]), 4),
                                "infer_time_s": round(float(knn_sonuc["infer_time_s"]), 4),
                                "converged": np.nan,
                            }
                        )

                # Grup sonunda önce lp_convergence.csv, EN SON runs.csv atomik olarak yazılır
                flush_frozen_group_outputs(
                    new_run_rows=yeni_run_satirlari,
                    new_lp_conv_rows=yeni_conv_satirlari,
                    runs_csv_path=runs_csv_path,
                    lp_conv_csv_path=lp_conv_csv_path,
                )
                for r_satir in yeni_run_satirlari:
                    runs_map[str(r_satir["run_id"])] = r_satir
                    if sinif_adi == "lp":
                        valid_lp_conv_ids.add(str(r_satir["run_id"]))
                matris_yeni_satirlar.extend(yeni_run_satirlari)

            if matris_yeni_satirlar:
                matris_sn = time.perf_counter() - t_matris_bas
                ort_acc_m = float(np.mean([r["test_acc"] for r in matris_yeni_satirlar]))
                print(
                    f"  Matris tamamlandı: {m_adi}_{coz:3d} | {len(matris_yeni_satirlar):3d} koşu | "
                    f"ort. test_acc={ort_acc_m:.4f} | süre={matris_sn:.1f} sn"
                )
        finally:
            del feat_gpu
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    runs_df = pd.read_csv(runs_csv_path, dtype={"run_id": str, "shots": str})
    lp_conv_df = pd.read_csv(lp_conv_csv_path, dtype={"run_id": str}) if lp_conv_csv_path.is_file() else None
    update_complexity_with_e1_times(runs_df, complexity_csv_path)
    return True, runs_df, lp_conv_df


def fit_or_load_demo_lp_head(
    model_key: str,
    demo_dir: Path,
    features_dir: Path | None = None,
    runs_df: pd.DataFrame | None = None,
    index_df: pd.DataFrame | None = None,
    random_splits: Mapping[int, Mapping[str, np.ndarray]] | None = None,
    random_test_idx: np.ndarray | None = None,
    acc_tol: float = DEMO_LP_ACC_TOL,
    warn_on_mismatch: bool = True,
    num_classes: int = 10,
) -> dict[str, Any] | None:
    """
    Canlı sunum demosu için E1 (random, 224 px, shots='all', seed=0) LP başlığını hazırlar (PROTOCOL.md 9, 12 v1.8):
    1) results/demo/lp_{model_key}_e1_s0.npz mevcutsa features/ gerektirmeden doğrudan yükler.
    2) Yoksa ve features/{model_key}_224.npy mevcutsa runs.csv'de seçilmiş lambda ile Faz 4'ün
       standardize_from_train + fit_linear_probe_lbfgs fonksiyonlarıyla yeniden eğitir ve kaydeder.
    3) İkisi de yoksa hata vermeden açık BİLGİ mesajı için None döndürür.
    """
    npz_path = demo_dir / f"lp_{model_key}_e1_s0.npz"
    beklenen_d = int(FROZEN_MODEL_SPECS[model_key]["feature_dim"])

    if npz_path.is_file():
        with np.load(npz_path) as arsiv:
            w_arr = np.array(arsiv["W"], dtype=np.float32, copy=True)
            b_arr = np.array(arsiv["b"], dtype=np.float32, copy=True)
            mean_arr = np.array(arsiv["mean"], dtype=np.float32, copy=True)
            std_arr = np.array(arsiv["std"], dtype=np.float32, copy=True)
            secilen_lam = float(arsiv["selected_lambda"])
            kayitli_acc = float(arsiv["recorded_test_acc"])
            yeniden_acc = float(arsiv["recomputed_test_acc"])
        assert w_arr.shape == (num_classes, beklenen_d) and b_arr.shape == (num_classes,)
        assert mean_arr.shape == (beklenen_d,) and std_arr.shape == (beklenen_d,)
        assert bool(
            np.isfinite(w_arr).all()
            and np.isfinite(b_arr).all()
            and np.isfinite(mean_arr).all()
            and np.isfinite(std_arr).all()
        )
        fark = abs(yeniden_acc - kayitli_acc)
        if warn_on_mismatch and fark > float(acc_tol):
            print(
                f"  UYARI ({model_key} demo LP): yeniden hesaplanan test_acc ({yeniden_acc:.6f}) ile "
                f"runs.csv test_acc ({kayitli_acc:.6f}) farkı ({fark:.6f}) > {acc_tol}!"
            )
        return {
            "model": model_key,
            "W": w_arr,
            "b": b_arr,
            "mean": mean_arr,
            "std": std_arr,
            "selected_lambda": secilen_lam,
            "recorded_test_acc": kayitli_acc,
            "recomputed_test_acc": yeniden_acc,
            "loaded_from_disk": True,
        }

    matris_yolu = features_dir / f"{model_key}_224.npy" if features_dir is not None else None
    if (
        matris_yolu is None
        or not matris_yolu.is_file()
        or runs_df is None
        or index_df is None
        or not random_splits
        or random_test_idx is None
    ):
        return None

    hedef_rid = make_run_id(model_key, 224, "random", "all", "lp", 0)
    eslesen = runs_df[runs_df["run_id"].astype(str) == hedef_rid]
    if len(eslesen) != 1:
        raise RuntimeError(f"runs.csv içinde demo için beklenen E1 koşusu bulunamadı: {hedef_rid}")
    kayit = eslesen.iloc[0]
    secilen_lam = float(kayit["hparam_value"])
    kayitli_acc = float(kayit["test_acc"])

    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ham_mat = np.load(matris_yolu)
    assert ham_mat.shape[1] == beklenen_d
    all_labels_np = index_df["label"].to_numpy(dtype=np.int64, copy=True)

    tr_idx = np.asarray(random_splits[0]["train"], dtype=np.int64)
    te_idx = np.asarray(random_test_idx, dtype=np.int64)

    x_tr = torch.tensor(ham_mat[tr_idx], dtype=torch.float32, device=cihaz)
    y_tr = torch.tensor(all_labels_np[tr_idx], dtype=torch.long, device=cihaz)
    x_te = torch.tensor(ham_mat[te_idx], dtype=torch.float32, device=cihaz)
    y_te_np = all_labels_np[te_idx]
    del ham_mat

    # Faz 4'teki standardize_from_train ile birebir aynı eğitim kümesi istatistikleri (ddof=0, std=0 -> 1)
    x_tr_std, _, x_te_std, egitim_ort, guvenli_std = standardize_from_train(x_tr, x_tr[:1], x_te)
    assert x_te_std is not None

    lp_cikti = fit_linear_probe_lbfgs(
        x_train_std=x_tr_std,
        y_train=y_tr,
        reg_lambda=secilen_lam,
        num_classes=num_classes,
        max_iter=LP_MAX_ITER,
    )
    w_t = lp_cikti["W"]
    b_t = lp_cikti["b"]
    with torch.no_grad():
        te_logits = x_te_std @ w_t.t() + b_t
        te_tahmin = te_logits.argmax(dim=1).cpu().numpy()
    yeniden_acc = float(np.mean(te_tahmin == y_te_np))
    fark = abs(yeniden_acc - kayitli_acc)
    if warn_on_mismatch and fark > float(acc_tol):
        print(
            f"  UYARI ({model_key} demo LP): yeniden hesaplanan test_acc ({yeniden_acc:.6f}) ile "
            f"runs.csv test_acc ({kayitli_acc:.6f}) farkı ({fark:.6f}) > {acc_tol}!"
        )

    w_np = w_t.detach().cpu().numpy().astype(np.float32)
    b_np = b_t.detach().cpu().numpy().astype(np.float32)
    mean_np = egitim_ort.squeeze(0).detach().cpu().numpy().astype(np.float32)
    std_np = guvenli_std.squeeze(0).detach().cpu().numpy().astype(np.float32)

    demo_dir.mkdir(parents=True, exist_ok=True)
    gecici_npz = npz_path.with_name(npz_path.name + ".tmp")
    with gecici_npz.open("wb") as f_out:
        np.savez(
            f_out,
            W=w_np,
            b=b_np,
            mean=mean_np,
            std=std_np,
            selected_lambda=np.float64(secilen_lam),
            recorded_test_acc=np.float64(kayitli_acc),
            recomputed_test_acc=np.float64(yeniden_acc),
        )
    os.replace(gecici_npz, npz_path)

    return {
        "model": model_key,
        "W": w_np,
        "b": b_np,
        "mean": mean_np,
        "std": std_np,
        "selected_lambda": secilen_lam,
        "recorded_test_acc": kayitli_acc,
        "recomputed_test_acc": yeniden_acc,
        "loaded_from_disk": False,
    }


def predict_demo_lp_probs(feature_1d: np.ndarray, head_dict: Mapping[str, Any]) -> np.ndarray:
    """Tek bir görüntünün (D,) öznitelik vektöründen E1 LP softmax sınıf olasılıklarını (C,) float32 hesaplar."""
    x = np.asarray(feature_1d, dtype=np.float64).ravel()
    mean = np.asarray(head_dict["mean"], dtype=np.float64).ravel()
    std = np.asarray(head_dict["std"], dtype=np.float64).ravel()
    w_mat = np.asarray(head_dict["W"], dtype=np.float64)
    b_vec = np.asarray(head_dict["b"], dtype=np.float64).ravel()
    assert x.shape == mean.shape == std.shape and w_mat.shape[1] == len(x)

    x_std = (x - mean) / std
    logits = w_mat @ x_std + b_vec
    logits = logits - float(np.max(logits))
    exp_l = np.exp(logits)
    probs = exp_l / float(np.sum(exp_l))
    return probs.astype(np.float32)


def check_demo_feature_consistency(
    feature_1d: np.ndarray,
    model_key: str,
    index: int,
    features_dir: Path | None,
    cos_tol: float = DEMO_FEATURE_COS_TOL,
    verbose: bool = True,
) -> dict[str, Any] | None:
    """
    Demo hattında tek görüntüden (batch=1) çıkarılan öznitelik vektörünü Faz 2'nin kaydettiği
    features/{model}_224.npy matrisinin ilgili satırıyla karşılaştırır (PROTOCOL.md 9 v1.8).
    Batch boyutu farkından (64 -> 1) kaynaklı küçük fp32 farkları beklendiği için eşitlik değil
    kosinüs benzerliği eşiği kullanılır: cos < cos_tol ise UYARI basılır, demo durdurulmaz.
    Matris diskte yoksa kontrol atlanır ve None döndürülür.
    """
    if features_dir is None:
        return None
    matris_yolu = Path(features_dir) / f"{model_key}_224.npy"
    if not matris_yolu.is_file():
        return None

    arr = np.load(matris_yolu, mmap_mode="r")
    try:
        assert 0 <= int(index) < arr.shape[0], f"Geçersiz kanonik indeks: {index}"
        kayitli = np.array(arr[int(index)], dtype=np.float64, copy=True)
    finally:
        if getattr(arr, "_mmap", None) is not None:
            arr._mmap.close()

    demo_vec = np.asarray(feature_1d, dtype=np.float64).ravel()
    assert demo_vec.shape == kayitli.shape, (
        f"{model_key} demo öznitelik boyutu ({demo_vec.shape}) Faz 2 matrisiyle ({kayitli.shape}) uyuşmuyor!"
    )
    norm_carpim = float(np.linalg.norm(demo_vec) * np.linalg.norm(kayitli))
    cos_benzerlik = float(np.dot(demo_vec, kayitli) / norm_carpim) if norm_carpim > 0.0 else 0.0
    maks_fark = float(np.max(np.abs(demo_vec - kayitli)))
    tutarli = bool(cos_benzerlik >= float(cos_tol))

    if verbose:
        etiket = MODEL_DISPLAY_NAMES.get(model_key, model_key)
        if tutarli:
            print(
                f"  {etiket}: Demo özniteliği Faz 2 ile tutarlı "
                f"(cos={cos_benzerlik:.6f}, maks |Δ|={maks_fark:.3e})"
            )
        else:
            print(
                f"  UYARI ({etiket}): Demo özniteliği Faz 2 matrisindeki satırla tutarsız! "
                f"cos={cos_benzerlik:.6f} < {cos_tol} (maks |Δ|={maks_fark:.3e}); "
                f"ön işleme/model sürümü farkı olabilir. Demo devam ediyor."
            )
    return {
        "model": model_key,
        "index": int(index),
        "cosine": cos_benzerlik,
        "max_abs_diff": maks_fark,
        "consistent": tutarli,
    }

# %% [markdown]
# ## 5. Eğitim
#
# Bu bölümde protokolün deney matrisindeki (**E1–E4**, `PROTOCOL.md` Bölüm 7) toplam **605 benzersiz koşu** paylaşılan koşullar tekrar çalıştırılmadan yürütülür. İlk hücrede (**Faz 3**) ResNet-18 temel çizgi modelinin 25 ince ayar koşusu (`K ∈ {1, 5, 10, 100, all}` × `seed 0..4`, `224 px`, rastgele bölme), karmaşıklık kaydı ve öğrenme eğrisi üretilir (`PROTOCOL.md` Bölüm 6, 9 ve 10). İkinci hücrede (**Faz 4**) yedi öznitelik matrisi üzerinden 580 dondurulmuş sınıflandırıcı koşusu (`LP` ve `kNN` × `seed 0..9`) çalıştırılır ve `224 px` E1 `seed 0` eğitim/çıkarım süreleri `results/complexity.csv` tablosuna işlenir (`PROTOCOL.md` Bölüm 5, 10 ve 12). Her iki aşamada da `runs.csv` en son yazıldığı için yarıda kalan bir çalışma yalnızca eksik koşuları tamamlar.

# %%
# 5.1 ResNet-18 baseline 25 koşunun çalıştırılması, karmaşıklık kaydı ve öğrenme eğrileri (PROTOCOL.md 6, 9, 10, 12)

RESNET_READY, ALL_RUNS_DF, RESNET_HISTORY_DF = run_resnet18_baseline_suite(
    rgb_uint8=RGB_UINT8,
    index_df=INDEX_DF,
    random_test_idx=RANDOM_TEST_IDX,
    random_splits=RANDOM_SPLITS,
    fewshot_random=FEWSHOT_RANDOM,
    runs_csv_path=RUNS_CSV_PATH,
    hist_csv_path=RESNET_HISTORY_CSV_PATH,
    pred_dir=PREDICTIONS_DIR,
    complexity_csv_path=COMPLEXITY_CSV_PATH,
    curve_fig_path=RESNET_CURVE_FIG_PATH,
)

if ALL_RUNS_DF is not None:
    _rn_df = ALL_RUNS_DF[ALL_RUNS_DF["model"] == RESNET_MODEL_KEY].copy()
    if len(_rn_df) > 0:
        _rn_ozet = (
            _rn_df.groupby("shots", as_index=False)
            .agg(
                kosu_sayisi=("seed", "count"),
                test_acc_ort=("test_acc", "mean"),
                test_acc_std=(
                    "test_acc",
                    lambda s: float(np.std(s, ddof=1)) if len(s) > 1 else 0.0,
                ),
                macro_f1_ort=("test_macro_f1", "mean"),
                macro_f1_std=(
                    "test_macro_f1",
                    lambda s: float(np.std(s, ddof=1)) if len(s) > 1 else 0.0,
                ),
                ort_egitim_sn=("train_time_s", "mean"),
            )
        )
        print("\n=== ResNet-18 Baseline Özet Tablosu (Rastgele Bölme, 224 px) ===")
        print(_rn_ozet.to_string(index=False))

# %%
# 5.2 Faz 4 — Dondurulmuş öznitelikler üzerinde E1–E4 (LP ve kNN, 580 koşu) çalıştırılması (PROTOCOL.md 5, 7, 10, 12)

FROZEN_EXP_READY, ALL_RUNS_DF, LP_CONVERGENCE_DF = run_frozen_experiments_suite(
    features_dir=FEATURES_DIR,
    index_df=INDEX_DF,
    random_test_idx=RANDOM_TEST_IDX,
    random_splits=RANDOM_SPLITS,
    geo_test_info=GEO_TEST_INFO,
    geo_splits=GEO_SPLITS,
    fewshot_random=FEWSHOT_RANDOM,
    fewshot_geo=FEWSHOT_GEO,
    runs_csv_path=RUNS_CSV_PATH,
    lp_conv_csv_path=LP_CONVERGENCE_CSV_PATH,
    pred_dir=PREDICTIONS_DIR,
    complexity_csv_path=COMPLEXITY_CSV_PATH,
)

if LP_CONVERGENCE_DF is not None and len(LP_CONVERGENCE_DF) > 0:
    _yakinsamayan_toplam = int((~LP_CONVERGENCE_DF["converged"].astype(bool)).sum())
    _yakinsamayan_secilen = int(
        (
            LP_CONVERGENCE_DF["selected"].astype(bool)
            & (~LP_CONVERGENCE_DF["converged"].astype(bool))
        ).sum()
    )
    print(
        f"\n=== LP Yakınsama Özeti (results/lp_convergence.csv) ===\n"
        f"  Toplam (koşu, lambda) satırı : {len(LP_CONVERGENCE_DF)}\n"
        f"  Yakınsamayan (koşu, lambda)  : {_yakinsamayan_toplam}\n"
        f"  Seçilen lambda'sı yakınsamayan koşu sayısı: {_yakinsamayan_secilen}"
    )

if ALL_RUNS_DF is not None:
    _dondurulmus_df = ALL_RUNS_DF[ALL_RUNS_DF["model"] != RESNET_MODEL_KEY].copy()
    if len(_dondurulmus_df) > 0:
        _faz4_kompakt = (
            _dondurulmus_df.groupby(["experiment", "classifier"], as_index=False)
            .agg(
                kosu_sayisi=("run_id", "count"),
                kosul_sayisi=("shots", lambda s: int(len(s) // 10)),
                min_test_acc=("test_acc", "min"),
                ort_test_acc=("test_acc", "mean"),
                maks_test_acc=("test_acc", "max"),
            )
            .sort_values(["experiment", "classifier"], kind="mergesort")
        )
        print(
            f"\n=== Faz 4 Dondurulmuş Öznitelik Koşuları Kompakt Özeti "
            f"(Toplam {len(_dondurulmus_df)} koşu; tam koşul tablosu: results/summary.csv) ==="
        )
        print(_faz4_kompakt.to_string(index=False))

if FROZEN_EXP_READY and COMPLEXITY_CSV_PATH.is_file():
    print("\n=== Güncellenmiş Karmaşıklık Tablosu (results/complexity.csv) ===")
    print(pd.read_csv(COMPLEXITY_CSV_PATH).to_string(index=False))

# %% [markdown]
# ## 6. Değerlendirme
#
# Bu bölümde mevcut `605` koşunun sonuçları hiçbir modeli yeniden eğitmeden istatistiksel ve görsel olarak değerlendirilir (`PROTOCOL.md` Bölüm 8 ve 9, `v1.8`). Önce `experiment` etiketine bakılmaksızın koşul sütunlarına (`split, resolution, shots, model, classifier`) göre `results/summary.csv` (`63` koşul, `ddof = 1`) ve E1 sınıf bazlı recall tablosu `results/per_class_recall.csv` üretilir (`PROTOCOL.md` Bölüm 8.1 ve 12). Ardından hem tohum hem sonlu test kümesi belirsizliğini hesaba katan `B = 10.000` tekrarlı **iki düzeyli eşleştirilmiş bootstrap** ile birincil hipotezler (`H₁, H₂, H₃`) ve keşifsel karşılaştırmalar test edilerek `results/bootstrap.csv` ve `results/hypothesis_decisions.csv` kaydedilir (`PROTOCOL.md` Bölüm 8.2–8.3). Son olarak few-shot eğrisi, `SAT − Web` fark grafiği, normalize karışıklık matrisleri, L2-normalize test özniteliklerinde t-SNE ve 10 sınıf temsilcisinde DINOv3 Patch-PCA haritaları çizilir ve veriden okunan **Ana Bulgular Özeti** raporlanır.

# %%
# 6.1 Özet tablolar, tahmin yükleme ve vektörel iki düzeyli eşleştirilmiş bootstrap tanımları (PROTOCOL.md 8.1-8.3, 12 v1.7)


def _atomic_write_csv(df: pd.DataFrame, csv_path: Path) -> None:
    """Veri çerçevesini geçici dosya üzerinden atomik olarak diske yazar."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    gecici = csv_path.with_name(csv_path.name + ".tmp")
    df.to_csv(gecici, index=False)
    os.replace(gecici, csv_path)


def _is_valid_png(fig_path: Path) -> bool:
    """PNG görsel dosyasının diskte mevcut, boş olmayan ve geçerli başlığa sahip olduğunu denetler."""
    if not fig_path.is_file():
        return False
    try:
        if fig_path.stat().st_size < 1024:
            return False
        with Image.open(fig_path) as img:
            img.verify()
        return True
    except Exception:
        return False


def _atomic_save_figure(fig: plt.Figure, fig_path: Path, dpi: int = 150) -> None:
    """Matplotlib figürünü geçici PNG üzerinden atomik olarak kaydeder, etkileşimli ortamda gösterir ve kapatır."""
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    gecici_png = fig_path.with_name(fig_path.stem + "_tmp.png")
    fig.savefig(gecici_png, dpi=dpi, bbox_inches="tight")
    os.replace(gecici_png, fig_path)
    if "agg" not in str(plt.get_backend()).lower():
        plt.show()
    plt.close(fig)


def check_all_phase5_run_inputs_ready(
    runs_csv_path: Path,
    pred_dir: Path,
    n_random_test: int = RANDOM_TEST_SIZE,
    n_geo_test: int = 4061,
) -> tuple[bool, pd.DataFrame | None]:
    """
    Faz 3 (25 koşu) ve Faz 4 (580 koşu) olmak üzere toplam 605 koşunun runs.csv ve
    predictions/*.npy dosyalarının eksiksiz ve geçerli olduğunu kontrol eder.
    """
    if not runs_csv_path.is_file() or not pred_dir.is_dir():
        return False, None
    runs_df = pd.read_csv(runs_csv_path, dtype={"run_id": str, "shots": str})
    if len(runs_df) != EXPECTED_TOTAL_RUN_COUNT:
        return False, runs_df
    if runs_df["run_id"].nunique() != EXPECTED_TOTAL_RUN_COUNT:
        return False, runs_df

    for satir in runs_df.to_dict(orient="records"):
        rid = str(satir["run_id"])
        bolme = str(satir["split"])
        siniflandirici = str(satir["classifier"])
        beklenen_n = int(n_random_test if bolme == "random" else n_geo_test)
        tahmin_yolu = pred_dir / f"{rid}.npy"
        if siniflandirici in ("lp", "finetune"):
            if not validate_prediction_probs_file(
                tahmin_yolu, expected_rows=beklenen_n, num_classes=len(CLASS_NAMES)
            ):
                return False, runs_df
        elif siniflandirici == "knn":
            if not validate_knn_predictions_file(
                tahmin_yolu, expected_rows=beklenen_n, num_classes=len(CLASS_NAMES)
            ):
                return False, runs_df
        else:
            return False, runs_df
    return True, runs_df


def load_run_class_predictions(
    run_id: str,
    classifier: str,
    pred_dir: Path,
    expected_n_test: int,
    num_classes: int = 10,
) -> np.ndarray:
    """
    Tek bir koşunun test sınıf tahminlerini (N_test,) int64 olarak yükler:
    - LP ve ResNet-18 ('finetune'): (N_test, C) float32 olasılık matrisinden argmax(axis=1)
    - kNN: (N_test,) int64 sınıf tahmin dizisi
    """
    pred_path = pred_dir / f"{run_id}.npy"
    if classifier in ("lp", "finetune"):
        assert validate_prediction_probs_file(
            pred_path, expected_rows=expected_n_test, num_classes=num_classes
        ), f"Geçersiz olasılık tahmin dosyası: {pred_path}"
        olasiliklar = np.load(pred_path)
        return np.argmax(olasiliklar, axis=1).astype(np.int64)
    if classifier == "knn":
        assert validate_knn_predictions_file(
            pred_path, expected_rows=expected_n_test, num_classes=num_classes
        ), f"Geçersiz kNN tahmin dosyası: {pred_path}"
        return np.load(pred_path).astype(np.int64, copy=True)
    raise ValueError(f"Bilinmeyen sınıflandırıcı türü: {classifier}")


def load_condition_seed_predictions(
    model: str,
    resolution: int,
    split: str,
    shots: str,
    classifier: str,
    seeds: Sequence[int],
    pred_dir: Path,
    expected_n_test: int,
    num_classes: int = 10,
) -> np.ndarray:
    """Verilen koşul için seed sırasıyla (len(seeds), N_test) int64 sınıf tahmin matrisini döndürür."""
    satirlar: list[np.ndarray] = []
    for s in seeds:
        rid = make_run_id(
            model=model,
            resolution=int(resolution),
            split=split,
            shots=str(shots),
            classifier=classifier,
            seed=int(s),
        )
        satirlar.append(
            load_run_class_predictions(
                run_id=rid,
                classifier=classifier,
                pred_dir=pred_dir,
                expected_n_test=expected_n_test,
                num_classes=num_classes,
            )
        )
    return np.stack(satirlar, axis=0)


def build_condition_summary_table(runs_df: pd.DataFrame) -> pd.DataFrame:
    """
    runs.csv tablosunu experiment etiketine bakmaksızın (split, resolution, shots, model, classifier)
    koşul sütunlarına göre gruplar ve örneklem standart sapmasıyla (ddof=1) summary.csv üretir (PROTOCOL.md 8.1, 12).
    """
    calisma_df = runs_df.copy()
    calisma_df["shots"] = calisma_df["shots"].astype(str)
    calisma_df["resolution"] = calisma_df["resolution"].astype(int)

    def _orneklem_std(seri: pd.Series) -> float:
        degerler = seri.to_numpy(dtype=np.float64)
        return float(np.std(degerler, ddof=1)) if len(degerler) > 1 else 0.0

    ozet = calisma_df.groupby(
        ["split", "resolution", "shots", "model", "classifier"],
        as_index=False,
    ).agg(
        n_runs=("seed", "count"),
        val_acc_mean=("val_acc", "mean"),
        val_acc_std=("val_acc", _orneklem_std),
        test_acc_mean=("test_acc", "mean"),
        test_acc_std=("test_acc", _orneklem_std),
        test_macro_f1_mean=("test_macro_f1", "mean"),
        test_macro_f1_std=("test_macro_f1", _orneklem_std),
    )

    bolme_sira = {"random": 0, "geo": 1}
    shots_sira = {"1": 0, "5": 1, "10": 2, "100": 3, "all": 4}
    model_sira = {"dinov3_sat": 0, "dinov3_web": 1, "clip": 2, "resnet18": 3}
    sinif_sira = {"lp": 0, "knn": 1, "finetune": 2}

    ozet["_b_o"] = ozet["split"].map(bolme_sira).fillna(99)
    ozet["_s_o"] = ozet["shots"].map(shots_sira).fillna(99)
    ozet["_m_o"] = ozet["model"].map(model_sira).fillna(99)
    ozet["_c_o"] = ozet["classifier"].map(sinif_sira).fillna(99)

    ozet = (
        ozet.sort_values(
            ["_b_o", "resolution", "_s_o", "_m_o", "_c_o"],
            kind="mergesort",
        )
        .drop(columns=["_b_o", "_s_o", "_m_o", "_c_o"])
        .reset_index(drop=True)
    )
    return ozet[SUMMARY_COLUMNS]


def build_e1_per_class_recall_table(
    index_df: pd.DataFrame,
    random_test_idx: np.ndarray,
    pred_dir: Path,
    class_names: Sequence[str] = CLASS_NAMES,
) -> pd.DataFrame:
    """
    E1 (split='random', resolution=224, shots='all') koşulunda SAT, Web, CLIP (LP, 10 seed)
    ve ResNet-18 (finetune, 5 seed) için sınıf bazında recall ortalama ± std (ddof=1) hesaplar.
    """
    all_labels = index_df["label"].to_numpy(dtype=np.int64, copy=True)
    test_idx = np.asarray(random_test_idx, dtype=np.int64)
    y_test = all_labels[test_idx]
    n_test = len(y_test)
    num_classes = len(class_names)

    model_listesi: list[tuple[str, str, Sequence[int]]] = [
        ("dinov3_sat", "lp", FROZEN_SEEDS),
        ("dinov3_web", "lp", FROZEN_SEEDS),
        ("clip", "lp", FROZEN_SEEDS),
        ("resnet18", "finetune", RESNET_SEEDS),
    ]

    satirlar: list[dict[str, Any]] = []
    for m_adi, sinif_adi, tohumlar in model_listesi:
        tahminler = load_condition_seed_predictions(
            model=m_adi,
            resolution=224,
            split="random",
            shots="all",
            classifier=sinif_adi,
            seeds=tohumlar,
            pred_dir=pred_dir,
            expected_n_test=n_test,
            num_classes=num_classes,
        )
        for etiket_no, sinif_ismi in enumerate(class_names):
            maske = y_test == etiket_no
            n_sinif = int(maske.sum())
            assert n_sinif > 0, f"Test kümesinde sınıf {sinif_ismi} örneği yok!"
            seed_recall = (tahminler[:, maske] == etiket_no).mean(axis=1).astype(np.float64)
            satirlar.append(
                {
                    "model": m_adi,
                    "classifier": sinif_adi,
                    "n_seeds": int(len(tohumlar)),
                    "label": int(etiket_no),
                    "class_name": str(sinif_ismi),
                    "n_test_class": n_sinif,
                    "recall_mean": float(np.mean(seed_recall)),
                    "recall_std": float(np.std(seed_recall, ddof=1)) if len(seed_recall) > 1 else 0.0,
                }
            )
    return pd.DataFrame(satirlar, columns=PER_CLASS_RECALL_COLUMNS)


def _iter_bootstrap_index_blocks(
    n_seeds: int,
    n_test_a: int,
    n_test_b: int,
    independent_tests: bool,
    n_boot: int = BOOTSTRAP_B,
    rng_seed: int = BOOTSTRAP_SEED,
    block_size: int = BOOTSTRAP_BLOCK_SIZE,
):
    """
    PROTOCOL.md Bölüm 8.2 (v1.7) blok bazlı çekim sırası:
    Her karşılaştırma kendi np.random.default_rng(rng_seed) akışıyla başlar; B tekrar block_size'lık
    bloklar halinde işlenir ve her blokta sırasıyla S*, T*_a (ve H3'te bağımsız T*_b) çekilir.
    """
    assert n_seeds > 0 and n_test_a > 0 and n_test_b > 0 and n_boot > 0 and block_size > 0
    rng = np.random.default_rng(int(rng_seed))
    for b_bas in range(0, int(n_boot), int(block_size)):
        blok_b = min(int(block_size), int(n_boot) - b_bas)
        s_idx = rng.integers(0, int(n_seeds), size=(blok_b, int(n_seeds)))
        t_idx_a = rng.integers(0, int(n_test_a), size=(blok_b, int(n_test_a)))
        t_idx_b = (
            rng.integers(0, int(n_test_b), size=(blok_b, int(n_test_b)))
            if independent_tests
            else None
        )
        yield b_bas, blok_b, s_idx, t_idx_a, t_idx_b


def _rows_to_bincount_matrix(idx_2d: np.ndarray, domain_size: int) -> np.ndarray:
    """(blok_B, K) tamsayı indeks dizisini kopyasız 2B bincount ile (blok_B, domain_size) float64 ağırlık matrisine dönüştürür."""
    blok_b = int(idx_2d.shape[0])
    kaydirma = np.arange(blok_b, dtype=np.int64)[:, None] * int(domain_size)
    duz_sayim = np.bincount(
        (idx_2d.astype(np.int64, copy=False) + kaydirma).ravel(),
        minlength=blok_b * int(domain_size),
    )
    return duz_sayim.reshape(blok_b, int(domain_size)).astype(np.float64)


def _build_f1_indicator_matrices(
    preds: np.ndarray,
    y_true: np.ndarray,
    num_classes: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Macro-F1 vektörel hesabı için:
    - i_true: (C, N) float64, gerçek sınıf göstergesi
    - i_pred: (S*C, N) float64, tahmin sınıf göstergesi
    - i_tp  : (S*C, N) float64, doğru pozitif (pred == c ve true == c) göstergesi
    """
    s_sayisi, n_test = preds.shape
    siniflar = np.arange(num_classes, dtype=np.int64)
    true_3d = y_true[None, None, :] == siniflar[None, :, None]      # (1, C, N)
    pred_3d = preds[:, None, :] == siniflar[None, :, None]          # (S, C, N)
    tp_3d = pred_3d & true_3d                                       # (S, C, N)

    i_true = true_3d[0].astype(np.float64)
    i_pred = pred_3d.reshape(s_sayisi * num_classes, n_test).astype(np.float64)
    i_tp = tp_3d.reshape(s_sayisi * num_classes, n_test).astype(np.float64)
    return i_true, i_pred, i_tp


def _vectorized_macro_f1_block(
    i_pred: np.ndarray,
    i_tp: np.ndarray,
    true_counts: np.ndarray,
    w_t: np.ndarray,
    n_seeds: int,
    num_classes: int,
) -> np.ndarray:
    """
    Ağırlık matrisi w_t (blok_B, N) üzerinden tüm seed ve tekrarlar için (S, blok_B) Macro-F1 döndürür.
    Aktif sınıflar (Pred + True > 0) üzerinden ortalama alarak sklearn f1_score(average='macro') ile birebir eşleşir.
    """
    blok_b = int(w_t.shape[0])
    w_t_T = w_t.T  # (N, blok_B)
    pred_counts = (i_pred @ w_t_T).reshape(n_seeds, num_classes, blok_b)
    tp_counts = (i_tp @ w_t_T).reshape(n_seeds, num_classes, blok_b)
    payda = pred_counts + true_counts[None, :, :]
    aktif = payda > 0.0
    guvenli_payda = np.where(aktif, payda, 1.0)
    f1_scb = np.where(aktif, (2.0 * tp_counts) / guvenli_payda, 0.0)
    aktif_sinif_sayisi = np.maximum(aktif.sum(axis=1), 1)
    return f1_scb.sum(axis=1) / aktif_sinif_sayisi


def _compute_per_seed_metric(
    preds: np.ndarray,
    y_true: np.ndarray,
    metric: str,
) -> np.ndarray:
    """Orijinal test kümesi üzerinde her seed için metrik dizisini (S,) float64 olarak hesaplar."""
    if metric == "test_acc":
        return (preds == y_true[None, :]).mean(axis=1).astype(np.float64)
    if metric == "test_macro_f1":
        return np.array(
            [float(f1_score(y_true, preds[s], average="macro")) for s in range(preds.shape[0])],
            dtype=np.float64,
        )
    raise ValueError(f"Desteklenmeyen metrik: {metric}")


def _classify_hypothesis_decision(
    ci_low: float,
    ci_high: float,
    is_hypothesis: bool,
) -> str:
    """
    Hipotez satırlarında %95 GA'ya göre tarafsız karar etiketini döndürür; keşifsel satırlarda boş metin ('') döner.
    H1, H2 ve H3 protokolde istatistik > 0 yönünde tanımlanmıştır (PROTOCOL.md 2, 8.3).
    """
    if not is_hypothesis:
        return ""
    if float(ci_low) > 0.0:
        return "destekleniyor"
    if float(ci_high) < 0.0:
        return "ters yönde anlamlı"
    return "desteklenmiyor"


def paired_two_level_bootstrap_vectorized(
    mode: str,
    metric: str,
    preds_a: np.ndarray,
    y_true_a: np.ndarray,
    preds_b: np.ndarray,
    y_true_b: np.ndarray | None = None,
    preds_a_ref: np.ndarray | None = None,
    preds_b_ref: np.ndarray | None = None,
    num_classes: int = 10,
    n_boot: int = BOOTSTRAP_B,
    rng_seed: int = BOOTSTRAP_SEED,
    block_size: int = BOOTSTRAP_BLOCK_SIZE,
    return_distribution: bool = False,
) -> dict[str, Any]:
    """
    İki düzeyli eşleştirilmiş bootstrap'ın bincount + BLAS matris çarpımı tabanlı vektörel uygulaması (PROTOCOL.md 8.2 v1.7).
    Desteklenen modlar:
      - 'pair_same_test'         : metrik_A(s, T*) - metrik_B(s, T*) (ortak test kümesi)
      - 'diff_of_diffs_same_test': [metrik_A - metrik_B](s, T*) - [metrik_A_ref - metrik_B_ref](s, T*) (H2)
      - 'pair_independent_tests' : metrik_A(s, T*_a) - metrik_B(s, T*_b) (H3, ortak S*, bağımsız T*)
    """
    pa = np.asarray(preds_a, dtype=np.int64)
    pb = np.asarray(preds_b, dtype=np.int64)
    ya = np.asarray(y_true_a, dtype=np.int64)
    assert pa.ndim == 2 and pb.ndim == 2 and ya.ndim == 1
    n_seeds, n_test_a = pa.shape
    assert pb.shape[0] == n_seeds and len(ya) == n_test_a

    bagimsiz_test = mode == "pair_independent_tests"
    if bagimsiz_test:
        assert y_true_b is not None, "pair_independent_tests modunda y_true_b zorunludur."
        yb = np.asarray(y_true_b, dtype=np.int64)
        n_test_b = int(pb.shape[1])
        assert len(yb) == n_test_b
    else:
        yb = ya
        n_test_b = n_test_a
        assert pb.shape[1] == n_test_a

    if mode == "diff_of_diffs_same_test":
        assert preds_a_ref is not None and preds_b_ref is not None
        pa_ref = np.asarray(preds_a_ref, dtype=np.int64)
        pb_ref = np.asarray(preds_b_ref, dtype=np.int64)
        assert pa_ref.shape == (n_seeds, n_test_a) and pb_ref.shape == (n_seeds, n_test_a)
    else:
        pa_ref = None
        pb_ref = None

    # Gözlenen seed bazlı farklar (orijinal tam test kümeleri üzerinde)
    if mode == "pair_same_test":
        seed_farklari = _compute_per_seed_metric(pa, ya, metric) - _compute_per_seed_metric(pb, ya, metric)
    elif mode == "diff_of_diffs_same_test":
        assert pa_ref is not None and pb_ref is not None
        fark_1 = _compute_per_seed_metric(pa, ya, metric) - _compute_per_seed_metric(pb, ya, metric)
        fark_ref = _compute_per_seed_metric(pa_ref, ya, metric) - _compute_per_seed_metric(pb_ref, ya, metric)
        seed_farklari = fark_1 - fark_ref
    elif mode == "pair_independent_tests":
        seed_farklari = _compute_per_seed_metric(pa, ya, metric) - _compute_per_seed_metric(pb, yb, metric)
    else:
        raise ValueError(f"Geçersiz bootstrap modu: {mode}")

    gozlenen_fark = float(np.mean(seed_farklari))
    pozitif_seed = int(np.sum(seed_farklari > 0.0))

    # Ön hesaplanmış gösterge matrisleri
    if metric == "test_acc":
        dogru_a = (pa == ya[None, :]).astype(np.float64)
        dogru_b = (pb == yb[None, :]).astype(np.float64)
        if mode == "pair_same_test":
            fark_gosterge = dogru_a - dogru_b
        elif mode == "diff_of_diffs_same_test":
            assert pa_ref is not None and pb_ref is not None
            dogru_a_ref = (pa_ref == ya[None, :]).astype(np.float64)
            dogru_b_ref = (pb_ref == ya[None, :]).astype(np.float64)
            fark_gosterge = (dogru_a - dogru_b) - (dogru_a_ref - dogru_b_ref)
        else:
            fark_gosterge = None
    elif metric == "test_macro_f1":
        it_a, ip_a, itp_a = _build_f1_indicator_matrices(pa, ya, num_classes=num_classes)
        it_b, ip_b, itp_b = _build_f1_indicator_matrices(pb, yb, num_classes=num_classes)
        if mode == "diff_of_diffs_same_test":
            assert pa_ref is not None and pb_ref is not None
            _, ip_aref, itp_aref = _build_f1_indicator_matrices(pa_ref, ya, num_classes=num_classes)
            _, ip_bref, itp_bref = _build_f1_indicator_matrices(pb_ref, ya, num_classes=num_classes)
    else:
        raise ValueError(f"Desteklenmeyen metrik: {metric}")

    boot_dagilimi = np.empty(int(n_boot), dtype=np.float64)

    for b_bas, blok_b, s_idx, t_idx_a, t_idx_b in _iter_bootstrap_index_blocks(
        n_seeds=n_seeds,
        n_test_a=n_test_a,
        n_test_b=n_test_b,
        independent_tests=bagimsiz_test,
        n_boot=n_boot,
        rng_seed=rng_seed,
        block_size=block_size,
    ):
        w_s = _rows_to_bincount_matrix(s_idx, n_seeds)
        w_t_a = _rows_to_bincount_matrix(t_idx_a, n_test_a)

        if metric == "test_acc":
            if not bagimsiz_test:
                assert fark_gosterge is not None
                blok_seed_fark = (fark_gosterge @ w_t_a.T) / float(n_test_a)  # (S, blok_b)
            else:
                assert t_idx_b is not None
                w_t_b = _rows_to_bincount_matrix(t_idx_b, n_test_b)
                acc_a = (dogru_a @ w_t_a.T) / float(n_test_a)
                acc_b = (dogru_b @ w_t_b.T) / float(n_test_b)
                blok_seed_fark = acc_a - acc_b
        else:
            true_cnt_a = it_a @ w_t_a.T  # (C, blok_b)
            f1_a = _vectorized_macro_f1_block(ip_a, itp_a, true_cnt_a, w_t_a, n_seeds, num_classes)
            if mode == "pair_same_test":
                f1_b = _vectorized_macro_f1_block(ip_b, itp_b, true_cnt_a, w_t_a, n_seeds, num_classes)
                blok_seed_fark = f1_a - f1_b
            elif mode == "diff_of_diffs_same_test":
                f1_b = _vectorized_macro_f1_block(ip_b, itp_b, true_cnt_a, w_t_a, n_seeds, num_classes)
                f1_aref = _vectorized_macro_f1_block(ip_aref, itp_aref, true_cnt_a, w_t_a, n_seeds, num_classes)
                f1_bref = _vectorized_macro_f1_block(ip_bref, itp_bref, true_cnt_a, w_t_a, n_seeds, num_classes)
                blok_seed_fark = (f1_a - f1_b) - (f1_aref - f1_bref)
            else:
                assert t_idx_b is not None
                w_t_b = _rows_to_bincount_matrix(t_idx_b, n_test_b)
                true_cnt_b = it_b @ w_t_b.T
                f1_b = _vectorized_macro_f1_block(ip_b, itp_b, true_cnt_b, w_t_b, n_seeds, num_classes)
                blok_seed_fark = f1_a - f1_b

        boot_dagilimi[b_bas : b_bas + blok_b] = (w_s * blok_seed_fark.T).sum(axis=1) / float(n_seeds)

    ci_low, ci_high = np.percentile(boot_dagilimi, [2.5, 97.5])
    sonuc: dict[str, Any] = {
        "observed_diff": gozlenen_fark,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "ci_contains_zero": bool(float(ci_low) <= 0.0 <= float(ci_high)),
        "positive_seeds": pozitif_seed,
        "n_seeds": int(n_seeds),
        "n_test_a": int(n_test_a),
        "n_test_b": int(n_test_b),
    }
    if return_distribution:
        sonuc["boot_stats"] = boot_dagilimi
    return sonuc


def paired_two_level_bootstrap_naive(
    mode: str,
    metric: str,
    preds_a: np.ndarray,
    y_true_a: np.ndarray,
    preds_b: np.ndarray,
    y_true_b: np.ndarray | None = None,
    preds_a_ref: np.ndarray | None = None,
    preds_b_ref: np.ndarray | None = None,
    n_boot: int = 200,
    rng_seed: int = BOOTSTRAP_SEED,
    block_size: int = BOOTSTRAP_BLOCK_SIZE,
    return_distribution: bool = False,
) -> dict[str, Any]:
    """
    Vektörel bootstrap doğrulama testi için aynı blok çekim kuralıyla üretilen indeksleri
    b döngüsünde tek tek dizi dilimleyip sklearn f1_score / mean ile hesaplayan referans uygulama.
    """
    pa = np.asarray(preds_a, dtype=np.int64)
    pb = np.asarray(preds_b, dtype=np.int64)
    ya = np.asarray(y_true_a, dtype=np.int64)
    n_seeds, n_test_a = pa.shape
    bagimsiz_test = mode == "pair_independent_tests"
    yb = np.asarray(y_true_b, dtype=np.int64) if bagimsiz_test and y_true_b is not None else ya
    n_test_b = int(pb.shape[1])

    pa_ref = np.asarray(preds_a_ref, dtype=np.int64) if preds_a_ref is not None else None
    pb_ref = np.asarray(preds_b_ref, dtype=np.int64) if preds_b_ref is not None else None

    def _tek_metrik(p_1d: np.ndarray, y_1d: np.ndarray) -> float:
        if metric == "test_acc":
            return float(np.mean(p_1d == y_1d))
        if metric == "test_macro_f1":
            return float(f1_score(y_1d, p_1d, average="macro"))
        raise ValueError(f"Desteklenmeyen metrik: {metric}")

    if mode == "pair_same_test":
        seed_farklari = _compute_per_seed_metric(pa, ya, metric) - _compute_per_seed_metric(pb, ya, metric)
    elif mode == "diff_of_diffs_same_test":
        assert pa_ref is not None and pb_ref is not None
        seed_farklari = (
            _compute_per_seed_metric(pa, ya, metric)
            - _compute_per_seed_metric(pb, ya, metric)
            - (_compute_per_seed_metric(pa_ref, ya, metric) - _compute_per_seed_metric(pb_ref, ya, metric))
        )
    else:
        seed_farklari = _compute_per_seed_metric(pa, ya, metric) - _compute_per_seed_metric(pb, yb, metric)

    boot_dagilimi = np.empty(int(n_boot), dtype=np.float64)
    for b_bas, blok_b, s_idx, t_idx_a, t_idx_b in _iter_bootstrap_index_blocks(
        n_seeds=n_seeds,
        n_test_a=n_test_a,
        n_test_b=n_test_b,
        independent_tests=bagimsiz_test,
        n_boot=n_boot,
        rng_seed=rng_seed,
        block_size=block_size,
    ):
        for r in range(blok_b):
            secilen_tohumlar = np.unique(s_idx[r])
            ta = t_idx_a[r]
            ya_ornek = ya[ta]
            if bagimsiz_test:
                assert t_idx_b is not None
                tb = t_idx_b[r]
                yb_ornek = yb[tb]

            tohum_deger: dict[int, float] = {}
            for s in secilen_tohumlar:
                s_int = int(s)
                if mode == "pair_same_test":
                    tohum_deger[s_int] = _tek_metrik(pa[s_int, ta], ya_ornek) - _tek_metrik(pb[s_int, ta], ya_ornek)
                elif mode == "diff_of_diffs_same_test":
                    assert pa_ref is not None and pb_ref is not None
                    d_k1 = _tek_metrik(pa[s_int, ta], ya_ornek) - _tek_metrik(pb[s_int, ta], ya_ornek)
                    d_all = _tek_metrik(pa_ref[s_int, ta], ya_ornek) - _tek_metrik(pb_ref[s_int, ta], ya_ornek)
                    tohum_deger[s_int] = d_k1 - d_all
                else:
                    tohum_deger[s_int] = _tek_metrik(pa[s_int, ta], ya_ornek) - _tek_metrik(pb[s_int, tb], yb_ornek)

            boot_dagilimi[b_bas + r] = float(np.mean([tohum_deger[int(s)] for s in s_idx[r]]))

    ci_low, ci_high = np.percentile(boot_dagilimi, [2.5, 97.5])
    sonuc: dict[str, Any] = {
        "observed_diff": float(np.mean(seed_farklari)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "ci_contains_zero": bool(float(ci_low) <= 0.0 <= float(ci_high)),
        "positive_seeds": int(np.sum(seed_farklari > 0.0)),
        "n_seeds": int(n_seeds),
        "n_test_a": int(n_test_a),
        "n_test_b": int(n_test_b),
    }
    if return_distribution:
        sonuc["boot_stats"] = boot_dagilimi
    return sonuc


def build_bootstrap_comparison_specs() -> list[dict[str, Any]]:
    """
    PROTOCOL.md Bölüm 8.2–8.3 (v1.7) kapsamında onaylanan 68 benzersiz bootstrap
    karşılaştırma tanımını sabit ve deterministik sırada üretir (ResNet-18 dahil edilmez).
    """
    tanimlar: list[dict[str, Any]] = []
    metrikler = ("test_acc", "test_macro_f1")
    siniflandiricilar = ("lp", "knn")

    # 1) H1 / E1: random, 224, all, SAT - Web (4 satır)
    for clf in siniflandiricilar:
        for met in metrikler:
            birincil = clf == "lp" and met == "test_acc"
            tanimlar.append(
                {
                    "comparison_id": f"H1_sat_vs_web_r224_random_kall_{clf}_{met}",
                    "category": "H1_birincil" if birincil else "H1_ikincil",
                    "is_hypothesis": True,
                    "hypothesis_label": "H1" if birincil else "",
                    "mode": "pair_same_test",
                    "metric": met,
                    "split": "random",
                    "resolution": 224,
                    "shots": "all",
                    "classifier": clf,
                    "model_a": "dinov3_sat",
                    "model_b": "dinov3_web",
                }
            )

    # 2) H2: random, 224, [SAT - Web]_{K=1} - [SAT - Web]_{all} (4 satır)
    for clf in siniflandiricilar:
        for met in metrikler:
            birincil = clf == "lp" and met == "test_acc"
            tanimlar.append(
                {
                    "comparison_id": f"H2_delta_k1_minus_kall_r224_random_{clf}_{met}",
                    "category": "H2_birincil" if birincil else "H2_ikincil",
                    "is_hypothesis": True,
                    "hypothesis_label": "H2" if birincil else "",
                    "mode": "diff_of_diffs_same_test",
                    "metric": met,
                    "split": "random",
                    "resolution": 224,
                    "shots": "1_vs_all",
                    "classifier": clf,
                    "model_a": "dinov3_sat",
                    "model_b": "dinov3_web",
                }
            )

    # 3) E2 K-düzeyi SAT - Web farkları: random, 224, K in {1, 5, 10, 100} (K=all madde 1'de; 16 satır)
    for k_str in ("1", "5", "10", "100"):
        for clf in siniflandiricilar:
            for met in metrikler:
                tanimlar.append(
                    {
                        "comparison_id": f"E2_sat_vs_web_r224_random_k{k_str}_{clf}_{met}",
                        "category": "kesifsel",
                        "is_hypothesis": False,
                        "hypothesis_label": "",
                        "mode": "pair_same_test",
                        "metric": met,
                        "split": "random",
                        "resolution": 224,
                        "shots": k_str,
                        "classifier": clf,
                        "model_a": "dinov3_sat",
                        "model_b": "dinov3_web",
                    }
                )

    # 4) H3: 224, all, random - geo, SAT / Web / CLIP (12 satır)
    h3_etiket_haritasi = {
        "dinov3_sat": "H3-SAT",
        "dinov3_web": "H3-Web",
        "clip": "H3-CLIP",
    }
    for m_adi in ("dinov3_sat", "dinov3_web", "clip"):
        for clf in siniflandiricilar:
            for met in metrikler:
                birincil = clf == "lp" and met == "test_acc"
                ikincil_lp = clf == "lp" and met == "test_macro_f1"
                hipotez_mi = birincil or ikincil_lp
                tanimlar.append(
                    {
                        "comparison_id": f"H3_random_vs_geo_{m_adi}_r224_kall_{clf}_{met}",
                        "category": (
                            "H3_birincil"
                            if birincil
                            else ("H3_ikincil" if ikincil_lp else "kesifsel")
                        ),
                        "is_hypothesis": hipotez_mi,
                        "hypothesis_label": h3_etiket_haritasi[m_adi] if birincil else "",
                        "mode": "pair_independent_tests",
                        "metric": met,
                        "split": "random_vs_geo",
                        "resolution": 224,
                        "shots": "all",
                        "classifier": clf,
                        "model_a": m_adi,
                        "model_b": m_adi,
                    }
                )

    # 5) Keşifsel — E3 ek çözünürlükler: random, R in {64, 128}, K in {10, all}, SAT - Web (16 satır)
    for coz in (64, 128):
        for k_str in ("10", "all"):
            for clf in siniflandiricilar:
                for met in metrikler:
                    tanimlar.append(
                        {
                            "comparison_id": f"E3_sat_vs_web_r{coz}_random_k{k_str}_{clf}_{met}",
                            "category": "kesifsel",
                            "is_hypothesis": False,
                            "hypothesis_label": "",
                            "mode": "pair_same_test",
                            "metric": met,
                            "split": "random",
                            "resolution": coz,
                            "shots": k_str,
                            "classifier": clf,
                            "model_a": "dinov3_sat",
                            "model_b": "dinov3_web",
                        }
                    )

    # 6) Keşifsel — E4 coğrafi bölmede SAT - Web: geo, 224, K in {10, all} (8 satır)
    for k_str in ("10", "all"):
        for clf in siniflandiricilar:
            for met in metrikler:
                tanimlar.append(
                    {
                        "comparison_id": f"E4_sat_vs_web_r224_geo_k{k_str}_{clf}_{met}",
                        "category": "kesifsel",
                        "is_hypothesis": False,
                        "hypothesis_label": "",
                        "mode": "pair_same_test",
                        "metric": met,
                        "split": "geo",
                        "resolution": 224,
                        "shots": k_str,
                        "classifier": clf,
                        "model_a": "dinov3_sat",
                        "model_b": "dinov3_web",
                    }
                )

    # 7) Keşifsel — E1 CLIP karşılaştırmaları: random, 224, all, SAT - CLIP ve Web - CLIP (8 satır)
    for m_ust in ("dinov3_sat", "dinov3_web"):
        for clf in siniflandiricilar:
            for met in metrikler:
                tanimlar.append(
                    {
                        "comparison_id": f"E1_{m_ust}_vs_clip_r224_random_kall_{clf}_{met}",
                        "category": "kesifsel",
                        "is_hypothesis": False,
                        "hypothesis_label": "",
                        "mode": "pair_same_test",
                        "metric": met,
                        "split": "random",
                        "resolution": 224,
                        "shots": "all",
                        "classifier": clf,
                        "model_a": m_ust,
                        "model_b": "clip",
                    }
                )

    assert len(tanimlar) == EXPECTED_BOOTSTRAP_ROW_COUNT, (
        f"Bootstrap karşılaştırma sayısı {EXPECTED_BOOTSTRAP_ROW_COUNT} olmalıydı, alınan: {len(tanimlar)}"
    )
    assert len({t["comparison_id"] for t in tanimlar}) == EXPECTED_BOOTSTRAP_ROW_COUNT
    return tanimlar


def build_hypothesis_decisions_table(bootstrap_df: pd.DataFrame) -> pd.DataFrame:
    """
    Birincil hipotez testlerinin (H1, H2, H3-SAT, H3-Web, H3-CLIP) karar özet tablosunu oluşturur.
    """
    hedef_harita = [
        ("H1", "H1_sat_vs_web_r224_random_kall_lp_test_acc", "E1: random, 224 px, shots=all, LP (DINOv3-SAT - DINOv3-Web)"),
        ("H2", "H2_delta_k1_minus_kall_r224_random_lp_test_acc", "E2: random, 224 px, LP ([SAT - Web]_{K=1} - [SAT - Web]_{all})"),
        ("H3-SAT", "H3_random_vs_geo_dinov3_sat_r224_kall_lp_test_acc", "E4: 224 px, shots=all, LP, DINOv3-SAT (random - geo)"),
        ("H3-Web", "H3_random_vs_geo_dinov3_web_r224_kall_lp_test_acc", "E4: 224 px, shots=all, LP, DINOv3-Web (random - geo)"),
        ("H3-CLIP", "H3_random_vs_geo_clip_r224_kall_lp_test_acc", "E4: 224 px, shots=all, LP, CLIP ViT-L/14 (random - geo)"),
    ]
    by_id = {str(r["comparison_id"]): r for r in bootstrap_df.to_dict(orient="records")}
    satirlar: list[dict[str, Any]] = []
    for hip_kod, cid, kosul_aciklama in hedef_harita:
        assert cid in by_id, f"bootstrap.csv içinde birincil hipotez satırı eksik: {cid}"
        kayit = by_id[cid]
        satirlar.append(
            {
                "hypothesis": hip_kod,
                "comparison_id": cid,
                "condition": kosul_aciklama,
                "metric": str(kayit["metric"]),
                "n_seeds": int(kayit["n_seeds"]),
                "n_test_a": int(kayit["n_test_a"]),
                "n_test_b": int(kayit["n_test_b"]),
                "observed_diff": float(kayit["observed_diff"]),
                "ci_low": float(kayit["ci_low"]),
                "ci_high": float(kayit["ci_high"]),
                "ci_contains_zero": bool(kayit["ci_contains_zero"]),
                "positive_seeds": int(kayit["positive_seeds"]),
                "decision": str(kayit["decision"]),
            }
        )
    return pd.DataFrame(satirlar, columns=HYPOTHESIS_DECISIONS_COLUMNS)


def run_bootstrap_suite(
    index_df: pd.DataFrame,
    random_test_idx: np.ndarray,
    geo_test_info: Mapping[str, Any],
    pred_dir: Path,
    bootstrap_csv_path: Path,
    decisions_csv_path: Path,
    n_boot: int = BOOTSTRAP_B,
    rng_seed: int = BOOTSTRAP_SEED,
    block_size: int = BOOTSTRAP_BLOCK_SIZE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    68 bootstrap karşılaştırmasını dosya bazlı devam ettirme (resume) desteğiyle çalıştırır;
    results/bootstrap.csv ve results/hypothesis_decisions.csv dosyalarını atomik olarak kaydeder.
    """
    tanimlar = build_bootstrap_comparison_specs()
    beklenen_idler = [str(t["comparison_id"]) for t in tanimlar]

    if bootstrap_csv_path.is_file() and decisions_csv_path.is_file():
        mevcut_boot = pd.read_csv(bootstrap_csv_path, dtype={"shots": str, "decision": str})
        mevcut_boot["decision"] = mevcut_boot["decision"].fillna("").astype(str)
        mevcut_karar = pd.read_csv(decisions_csv_path, dtype={"decision": str})
        mevcut_karar["decision"] = mevcut_karar["decision"].fillna("").astype(str)
        if (
            list(mevcut_boot.columns) == BOOTSTRAP_COLUMNS
            and len(mevcut_boot) == EXPECTED_BOOTSTRAP_ROW_COUNT
            and mevcut_boot["comparison_id"].tolist() == beklenen_idler
            and bool(np.isfinite(mevcut_boot[["observed_diff", "ci_low", "ci_high"]].to_numpy()).all())
            and list(mevcut_karar.columns) == HYPOTHESIS_DECISIONS_COLUMNS
            and len(mevcut_karar) == 5
        ):
            print(f"Bootstrap tabloları diskten yüklendi: {bootstrap_csv_path} ({len(mevcut_boot)} satır)")
            return mevcut_boot, mevcut_karar

    all_labels = index_df["label"].to_numpy(dtype=np.int64, copy=True)
    r_test = np.asarray(random_test_idx, dtype=np.int64)
    g_test = np.asarray(geo_test_info["test"], dtype=np.int64)
    y_random = all_labels[r_test]
    y_geo = all_labels[g_test]
    n_r = len(y_random)
    n_g = len(y_geo)

    # Tahmin matrislerini aynı koşul için tekrar diskten okumamak üzere bellekte önbellekle
    tahmin_onbellek: dict[tuple[str, int, str, str, str], np.ndarray] = {}

    def _getir(model: str, coz: int, bolme: str, shots: str, clf: str) -> np.ndarray:
        anahtar = (model, int(coz), bolme, str(shots), clf)
        if anahtar not in tahmin_onbellek:
            tahmin_onbellek[anahtar] = load_condition_seed_predictions(
                model=model,
                resolution=int(coz),
                split=bolme,
                shots=str(shots),
                classifier=clf,
                seeds=FROZEN_SEEDS,
                pred_dir=pred_dir,
                expected_n_test=(n_r if bolme == "random" else n_g),
                num_classes=len(CLASS_NAMES),
            )
        return tahmin_onbellek[anahtar]

    t0 = time.perf_counter()
    satirlar: list[dict[str, Any]] = []

    for tanim in tanimlar:
        mod = str(tanim["mode"])
        metrik = str(tanim["metric"])
        bolme = str(tanim["split"])
        coz = int(tanim["resolution"])
        shots_str = str(tanim["shots"])
        clf = str(tanim["classifier"])
        ma = str(tanim["model_a"])
        mb = str(tanim["model_b"])

        if mod == "pair_same_test":
            pa = _getir(ma, coz, bolme, shots_str, clf)
            pb = _getir(mb, coz, bolme, shots_str, clf)
            y_a = y_random if bolme == "random" else y_geo
            hesap = paired_two_level_bootstrap_vectorized(
                mode=mod,
                metric=metrik,
                preds_a=pa,
                y_true_a=y_a,
                preds_b=pb,
                num_classes=len(CLASS_NAMES),
                n_boot=n_boot,
                rng_seed=rng_seed,
                block_size=block_size,
            )
        elif mod == "diff_of_diffs_same_test":
            pa_k1 = _getir(ma, coz, "random", "1", clf)
            pb_k1 = _getir(mb, coz, "random", "1", clf)
            pa_all = _getir(ma, coz, "random", "all", clf)
            pb_all = _getir(mb, coz, "random", "all", clf)
            hesap = paired_two_level_bootstrap_vectorized(
                mode=mod,
                metric=metrik,
                preds_a=pa_k1,
                y_true_a=y_random,
                preds_b=pb_k1,
                preds_a_ref=pa_all,
                preds_b_ref=pb_all,
                num_classes=len(CLASS_NAMES),
                n_boot=n_boot,
                rng_seed=rng_seed,
                block_size=block_size,
            )
        elif mod == "pair_independent_tests":
            pa_rand = _getir(ma, coz, "random", shots_str, clf)
            pb_geo = _getir(mb, coz, "geo", shots_str, clf)
            hesap = paired_two_level_bootstrap_vectorized(
                mode=mod,
                metric=metrik,
                preds_a=pa_rand,
                y_true_a=y_random,
                preds_b=pb_geo,
                y_true_b=y_geo,
                num_classes=len(CLASS_NAMES),
                n_boot=n_boot,
                rng_seed=rng_seed,
                block_size=block_size,
            )
        else:
            raise ValueError(f"Bilinmeyen mod: {mod}")

        karar = _classify_hypothesis_decision(
            ci_low=hesap["ci_low"],
            ci_high=hesap["ci_high"],
            is_hypothesis=bool(tanim["is_hypothesis"]),
        )
        satirlar.append(
            {
                "comparison_id": str(tanim["comparison_id"]),
                "category": str(tanim["category"]),
                "metric": metrik,
                "split": bolme,
                "resolution": coz,
                "shots": shots_str,
                "classifier": clf,
                "model_a": ma,
                "model_b": mb,
                "n_seeds": int(hesap["n_seeds"]),
                "n_test_a": int(hesap["n_test_a"]),
                "n_test_b": int(hesap["n_test_b"]),
                "n_boot": int(n_boot),
                "rng_seed": int(rng_seed),
                "observed_diff": float(hesap["observed_diff"]),
                "ci_low": float(hesap["ci_low"]),
                "ci_high": float(hesap["ci_high"]),
                "ci_contains_zero": bool(hesap["ci_contains_zero"]),
                "positive_seeds": int(hesap["positive_seeds"]),
                "decision": karar,
            }
        )

    boot_df = pd.DataFrame(satirlar, columns=BOOTSTRAP_COLUMNS)
    karar_df = build_hypothesis_decisions_table(boot_df)
    _atomic_write_csv(boot_df, bootstrap_csv_path)
    _atomic_write_csv(karar_df, decisions_csv_path)
    gecen = time.perf_counter() - t0
    print(
        f"Bootstrap analizi tamamlandı ({len(boot_df)} karşılaştırma, B={n_boot}, süre={gecen:.2f} sn): "
        f"{bootstrap_csv_path}"
    )
    return boot_df, karar_df

# %%
# 6.2 Özet tabloların, bootstrap analizinin ve Hipotez Karar Tablosunun çalıştırılması (PROTOCOL.md 8.1-8.3, 12 v1.7)

_GEO_N_TEST_EXPECTED = int(len(GEO_TEST_INFO["test"])) if GEO_TEST_INFO is not None else 4061
PHASE5_INPUTS_READY, PHASE5_RUNS_DF = check_all_phase5_run_inputs_ready(
    runs_csv_path=RUNS_CSV_PATH,
    pred_dir=PREDICTIONS_DIR,
    n_random_test=RANDOM_TEST_SIZE,
    n_geo_test=_GEO_N_TEST_EXPECTED,
)

SUMMARY_DF: pd.DataFrame | None = None
PER_CLASS_RECALL_DF: pd.DataFrame | None = None
BOOTSTRAP_DF: pd.DataFrame | None = None
HYPOTHESIS_DECISIONS_DF: pd.DataFrame | None = None

if not PHASE5_INPUTS_READY:
    if IS_KAGGLE:
        raise RuntimeError(
            "Faz 5 değerlendirme adımı için 605 koşunun tamamı (runs.csv ve predictions/*.npy) mevcut olmalıdır!"
        )
    print(
        "BİLGİ: 605 koşunun tamamı yerel diskte hazır olmadığı için Faz 5 gerçek veri tabloları atlandı; "
        "sentetik birim testleri çalıştırılacaktır."
    )
else:
    assert PHASE5_RUNS_DF is not None and INDEX_DF is not None and RANDOM_TEST_IDX is not None and GEO_TEST_INFO is not None

    # 1) results/summary.csv (dosya bazlı kontrol)
    _summary_gecerli = False
    if SUMMARY_CSV_PATH.is_file():
        _aday_sum = pd.read_csv(SUMMARY_CSV_PATH, dtype={"shots": str})
        if (
            list(_aday_sum.columns) == SUMMARY_COLUMNS
            and len(_aday_sum) == EXPECTED_SUMMARY_ROW_COUNT
            and int(_aday_sum["n_runs"].sum()) == EXPECTED_TOTAL_RUN_COUNT
            and bool(
                np.isfinite(
                    _aday_sum[
                        [
                            "val_acc_mean",
                            "val_acc_std",
                            "test_acc_mean",
                            "test_acc_std",
                            "test_macro_f1_mean",
                            "test_macro_f1_std",
                        ]
                    ].to_numpy()
                ).all()
            )
        ):
            SUMMARY_DF = _aday_sum
            _summary_gecerli = True
            print(f"Koşul özet tablosu diskten yüklendi: {SUMMARY_CSV_PATH} ({len(SUMMARY_DF)} koşul)")
    if not _summary_gecerli:
        SUMMARY_DF = build_condition_summary_table(PHASE5_RUNS_DF)
        _atomic_write_csv(SUMMARY_DF, SUMMARY_CSV_PATH)
        print(f"Koşul özet tablosu üretildi: {SUMMARY_CSV_PATH} ({len(SUMMARY_DF)} koşul)")

    # 2) results/per_class_recall.csv (dosya bazlı kontrol)
    _recall_gecerli = False
    if PER_CLASS_RECALL_CSV_PATH.is_file():
        _aday_rec = pd.read_csv(PER_CLASS_RECALL_CSV_PATH)
        if (
            list(_aday_rec.columns) == PER_CLASS_RECALL_COLUMNS
            and len(_aday_rec) == 4 * len(CLASS_NAMES)
            and bool(np.isfinite(_aday_rec[["recall_mean", "recall_std"]].to_numpy()).all())
        ):
            PER_CLASS_RECALL_DF = _aday_rec
            _recall_gecerli = True
            print(f"Sınıf bazlı recall tablosu diskten yüklendi: {PER_CLASS_RECALL_CSV_PATH}")
    if not _recall_gecerli:
        PER_CLASS_RECALL_DF = build_e1_per_class_recall_table(
            index_df=INDEX_DF,
            random_test_idx=RANDOM_TEST_IDX,
            pred_dir=PREDICTIONS_DIR,
            class_names=CLASS_NAMES,
        )
        _atomic_write_csv(PER_CLASS_RECALL_DF, PER_CLASS_RECALL_CSV_PATH)
        print(f"Sınıf bazlı recall tablosu üretildi: {PER_CLASS_RECALL_CSV_PATH}")

    # 3) results/bootstrap.csv ve results/hypothesis_decisions.csv
    BOOTSTRAP_DF, HYPOTHESIS_DECISIONS_DF = run_bootstrap_suite(
        index_df=INDEX_DF,
        random_test_idx=RANDOM_TEST_IDX,
        geo_test_info=GEO_TEST_INFO,
        pred_dir=PREDICTIONS_DIR,
        bootstrap_csv_path=BOOTSTRAP_CSV_PATH,
        decisions_csv_path=HYPOTHESIS_DECISIONS_CSV_PATH,
    )

    # E1 ana deney özetinin ve Hipotez Karar Tablosunun konsola yazdırılması
    _e1_ozet = SUMMARY_DF[
        (SUMMARY_DF["split"] == "random")
        & (SUMMARY_DF["resolution"] == 224)
        & (SUMMARY_DF["shots"] == "all")
    ].copy()
    print("\n=== E1 Ana Deney Özeti (Rastgele Bölme, 224 px, Tüm Eğitim Verisi) ===")
    print(_e1_ozet.to_string(index=False))

    _karar_gorunum = HYPOTHESIS_DECISIONS_DF.copy()
    _karar_gorunum["fark_yuzde_puan"] = (_karar_gorunum["observed_diff"] * 100.0).round(3)
    _karar_gorunum["ga95_alt_yp"] = (_karar_gorunum["ci_low"] * 100.0).round(3)
    _karar_gorunum["ga95_ust_yp"] = (_karar_gorunum["ci_high"] * 100.0).round(3)
    _karar_gorunum["pozitif_tohum"] = (
        _karar_gorunum["positive_seeds"].astype(str) + "/" + _karar_gorunum["n_seeds"].astype(str)
    )
    print("\n=== Birincil Hipotez Karar Tablosu (B = 10.000 İki Düzeyli Eşleştirilmiş Bootstrap) ===")
    print(
        _karar_gorunum[
            [
                "hypothesis",
                "condition",
                "fark_yuzde_puan",
                "ga95_alt_yp",
                "ga95_ust_yp",
                "ci_contains_zero",
                "pozitif_tohum",
                "decision",
            ]
        ].to_string(index=False)
    )

# %%
# 6.3 Değerlendirme görselleri: Few-shot eğrisi, SAT - Web farkı ve E1 karışıklık matrisleri (PROTOCOL.md 9 v1.7)

_FEWSHOT_NUMERIC_K: list[int] = [1, 5, 10, 100]
_FEWSHOT_LOG_X: np.ndarray = np.log10(np.array(_FEWSHOT_NUMERIC_K, dtype=np.float64))
_FEWSHOT_SEP_X: float = 2.33
_FEWSHOT_ALL_X: float = 2.66


def _configure_fewshot_log_and_all_axis(eksen: plt.Axes) -> None:
    """K in {1, 5, 10, 100} log10 eksenini ve dikey kesikli ayırıcı sağındaki 'Tümü' noktasını yapılandırır."""
    ana_konumlar = [*_FEWSHOT_LOG_X.tolist(), _FEWSHOT_ALL_X]
    ana_etiketler = ["1", "5", "10", "100", "Tümü"]
    eksen.set_xticks(ana_konumlar)
    eksen.set_xticklabels(ana_etiketler, fontsize=10)
    ara_k = [2, 3, 4, 6, 7, 8, 9, 20, 30, 40, 50, 60, 70, 80, 90]
    eksen.set_xticks(np.log10(np.array(ara_k, dtype=np.float64)), minor=True)
    eksen.axvline(_FEWSHOT_SEP_X, color="#666666", linestyle=":", linewidth=1.3, alpha=0.85)
    eksen.set_xlim(-0.18, _FEWSHOT_ALL_X + 0.24)
    eksen.grid(True, which="major", linestyle="--", alpha=0.35)


def plot_fewshot_curves(summary_df: pd.DataFrame, fig_path: Path) -> bool:
    """
    E2 few-shot eğrisini (1x2 panel: LP ve kNN, % ölçeği, ±1 std bandı, 'Tümü' ayrı nokta ve
    her iki panelde ResNet-18 kesikli referans çizgisiyle) üretir (PROTOCOL.md 9 v1.7).
    """
    if _is_valid_png(fig_path):
        print(f"Görsel mevcut, atlandı: {fig_path}")
        return True

    alt_df = summary_df[
        (summary_df["split"] == "random") & (summary_df["resolution"] == 224)
    ].copy()

    fig, eksenler = plt.subplots(1, 2, figsize=(13.5, 5.4), sharey=True)
    paneller = [
        ("lp", "Linear Probe (LP)"),
        ("knn", "k-En Yakın Komşu (kNN)"),
    ]
    all_kaydirma = {"dinov3_sat": -0.045, "dinov3_web": -0.015, "clip": 0.015, "resnet18": 0.045}

    for panel_idx, (clf_adi, panel_baslik) in enumerate(paneller):
        eksen = eksenler[panel_idx]
        cizilecekler = [
            ("dinov3_sat", clf_adi),
            ("dinov3_web", clf_adi),
            ("clip", clf_adi),
            ("resnet18", "finetune"),
        ]
        for m_adi, etkin_clf in cizilecekler:
            m_df = alt_df[(alt_df["model"] == m_adi) & (alt_df["classifier"] == etkin_clf)]
            by_shots = {str(r["shots"]): r for r in m_df.to_dict(orient="records")}

            y_ort = np.array([float(by_shots[str(k)]["test_acc_mean"]) * 100.0 for k in _FEWSHOT_NUMERIC_K])
            y_std = np.array([float(by_shots[str(k)]["test_acc_std"]) * 100.0 for k in _FEWSHOT_NUMERIC_K])

            renk = MODEL_COLORS[m_adi]
            stil = MODEL_LINESTYLES[m_adi]
            isaret = MODEL_MARKERS[m_adi]
            etiket = MODEL_DISPLAY_NAMES[m_adi]

            eksen.plot(
                _FEWSHOT_LOG_X,
                y_ort,
                color=renk,
                linestyle=stil,
                marker=isaret,
                linewidth=2.1,
                markersize=6.0,
                label=etiket,
            )
            eksen.fill_between(
                _FEWSHOT_LOG_X,
                y_ort - y_std,
                y_ort + y_std,
                color=renk,
                alpha=0.16,
            )

            # "Tümü" düzeyi dikey ayırıcının sağında bağımsız nokta + ±1 std hata çubuğu olarak çizilir
            all_ort = float(by_shots["all"]["test_acc_mean"]) * 100.0
            all_std = float(by_shots["all"]["test_acc_std"]) * 100.0
            eksen.errorbar(
                [_FEWSHOT_ALL_X + all_kaydirma[m_adi]],
                [all_ort],
                yerr=[all_std],
                fmt=isaret,
                color=renk,
                markersize=6.8,
                elinewidth=1.8,
                capsize=4.0,
            )

        _configure_fewshot_log_and_all_axis(eksen)
        eksen.set_title(f"{panel_baslik} — Etiket Sayısına Göre Doğruluk", fontsize=11.5)
        eksen.set_xlabel("Sınıf Başına Etiketli Eğitim Örneği (K, log ölçek) | Tümü")
        if panel_idx == 0:
            eksen.set_ylabel("Test Doğruluğu (%)")
        eksen.legend(loc="lower right", frameon=True, fontsize=9.5)

    fig.suptitle(
        "Etiket Verimliliği (Few-Shot, Rastgele Bölme, 224×224, Ortalama ± 1 Std)",
        fontsize=13,
        y=1.02,
    )
    fig.tight_layout()
    _atomic_save_figure(fig, fig_path)
    print(f"Few-shot eğrisi kaydedildi: {fig_path}")
    return True


def plot_sat_minus_web_delta(bootstrap_df: pd.DataFrame, fig_path: Path) -> bool:
    """
    K düzeyine göre DINOv3-SAT - DINOv3-Web test doğruluğu farkını (%) ve %95 bootstrap
    güven aralığı hata çubuklarını LP ve kNN için y = 0 referans çizgisiyle çizer (PROTOCOL.md 9 v1.7).
    """
    if _is_valid_png(fig_path):
        print(f"Görsel mevcut, atlandı: {fig_path}")
        return True

    alt_df = bootstrap_df[
        (bootstrap_df["split"] == "random")
        & (bootstrap_df["resolution"] == 224)
        & (bootstrap_df["metric"] == "test_acc")
        & (bootstrap_df["model_a"] == "dinov3_sat")
        & (bootstrap_df["model_b"] == "dinov3_web")
        & (bootstrap_df["shots"].isin(["1", "5", "10", "100", "all"]))
    ].copy()

    fig, eksen = plt.subplots(figsize=(8.8, 5.3))
    eksen.axhline(0.0, color="#222222", linestyle="--", linewidth=1.3, label="Fark = 0 (%)")

    clf_stilleri = [
        ("lp", "Linear Probe (LP)", "#0072B2", "o", -0.03),
        ("knn", "k-En Yakın Komşu (kNN)", "#E69F00", "s", 0.03),
    ]

    for clf_adi, etiket, renk, isaret, x_kay in clf_stilleri:
        c_df = alt_df[alt_df["classifier"] == clf_adi]
        by_shots = {str(r["shots"]): r for r in c_df.to_dict(orient="records")}

        obs_k = np.array([float(by_shots[str(k)]["observed_diff"]) * 100.0 for k in _FEWSHOT_NUMERIC_K])
        low_k = np.array([float(by_shots[str(k)]["ci_low"]) * 100.0 for k in _FEWSHOT_NUMERIC_K])
        high_k = np.array([float(by_shots[str(k)]["ci_high"]) * 100.0 for k in _FEWSHOT_NUMERIC_K])
        yerr_k = np.vstack([np.maximum(obs_k - low_k, 0.0), np.maximum(high_k - obs_k, 0.0)])

        eksen.errorbar(
            _FEWSHOT_LOG_X + x_kay,
            obs_k,
            yerr=yerr_k,
            color=renk,
            marker=isaret,
            linestyle="-",
            linewidth=2.0,
            markersize=6.2,
            capsize=4.0,
            elinewidth=1.6,
            label=f"{etiket} (%95 GA)",
        )

        obs_all = float(by_shots["all"]["observed_diff"]) * 100.0
        low_all = float(by_shots["all"]["ci_low"]) * 100.0
        high_all = float(by_shots["all"]["ci_high"]) * 100.0
        yerr_all = np.array([[max(obs_all - low_all, 0.0)], [max(high_all - obs_all, 0.0)]])

        eksen.errorbar(
            [_FEWSHOT_ALL_X + x_kay],
            [obs_all],
            yerr=yerr_all,
            fmt=isaret,
            color=renk,
            markersize=6.8,
            capsize=4.5,
            elinewidth=1.8,
        )

    _configure_fewshot_log_and_all_axis(eksen)
    eksen.set_title(
        "Etiket Sayısına Göre DINOv3-SAT − DINOv3-Web Doğruluk Farkı (%95 Bootstrap GA)",
        fontsize=11.5,
    )
    eksen.set_xlabel("Sınıf Başına Etiketli Eğitim Örneği (K, log ölçek) | Tümü")
    eksen.set_ylabel("Test Doğruluğu Farkı: DINOv3-SAT − DINOv3-Web (%)")
    eksen.legend(loc="best", frameon=True)
    fig.tight_layout()
    _atomic_save_figure(fig, fig_path)
    print(f"SAT - Web fark grafiği kaydedildi: {fig_path}")
    return True


def compute_e1_mean_normalized_confusion_matrices(
    index_df: pd.DataFrame,
    random_test_idx: np.ndarray,
    pred_dir: Path,
    class_names: Sequence[str] = CLASS_NAMES,
) -> dict[str, np.ndarray]:
    """
    E1 (random, 224, all) koşulunda SAT, Web, CLIP (LP, 10 seed) ve ResNet-18 (finetune, 5 seed)
    için her seed'in karışıklık matrisini satır bazında normalize eder ve seed ortalamasını döndürür.
    """
    all_labels = index_df["label"].to_numpy(dtype=np.int64, copy=True)
    test_idx = np.asarray(random_test_idx, dtype=np.int64)
    y_test = all_labels[test_idx]
    n_test = len(y_test)
    n_sinif = len(class_names)
    etiketler = np.arange(n_sinif, dtype=np.int64)

    ayarlar: list[tuple[str, str, Sequence[int]]] = [
        ("dinov3_sat", "lp", FROZEN_SEEDS),
        ("dinov3_web", "lp", FROZEN_SEEDS),
        ("clip", "lp", FROZEN_SEEDS),
        ("resnet18", "finetune", RESNET_SEEDS),
    ]
    sonuc: dict[str, np.ndarray] = {}
    for m_adi, clf_adi, tohumlar in ayarlar:
        tahminler = load_condition_seed_predictions(
            model=m_adi,
            resolution=224,
            split="random",
            shots="all",
            classifier=clf_adi,
            seeds=tohumlar,
            pred_dir=pred_dir,
            expected_n_test=n_test,
            num_classes=n_sinif,
        )
        seed_matrisleri: list[np.ndarray] = []
        for s_i in range(tahminler.shape[0]):
            cm = confusion_matrix(y_test, tahminler[s_i], labels=etiketler).astype(np.float64)
            satir_toplam = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
            seed_matrisleri.append(cm / satir_toplam)
        sonuc[m_adi] = np.mean(np.stack(seed_matrisleri, axis=0), axis=0)
    return sonuc


def plot_e1_confusion_matrices(
    cm_dict: Mapping[str, np.ndarray],
    fig_path: Path,
    class_names: Sequence[str] = CLASS_NAMES,
    force_redraw: bool = False,
) -> bool:
    """E1 satır bazında normalize ortalama karışıklık matrislerini (%) 2x2 panelde çizer."""
    if not force_redraw and _is_valid_png(fig_path):
        print(f"Görsel mevcut, atlandı: {fig_path}")
        return True

    fig, eksenler = plt.subplots(2, 2, figsize=(15.5, 13.8))
    model_sirasi = [
        ("dinov3_sat", "LP, 10 Tohum Ort."),
        ("dinov3_web", "LP, 10 Tohum Ort."),
        ("clip", "LP, 10 Tohum Ort."),
        ("resnet18", "5 Tohum Ort."),
    ]
    n_sinif = len(class_names)
    son_im = None

    for idx, (m_adi, alt_bilgi) in enumerate(model_sirasi):
        eksen = eksenler[idx // 2, idx % 2]
        mat_yuzde = cm_dict[m_adi] * 100.0
        son_im = eksen.imshow(mat_yuzde, cmap="Blues", vmin=0.0, vmax=100.0, aspect="equal")

        for i in range(n_sinif):
            for j in range(n_sinif):
                deger = float(mat_yuzde[i, j])
                metin = f"{deger:.1f}" if deger >= 0.05 else "0"
                yazi_rengi = "white" if deger >= 52.0 else "#1a1a1a"
                eksen.text(
                    j,
                    i,
                    metin,
                    ha="center",
                    va="center",
                    color=yazi_rengi,
                    fontsize=7.8,
                    fontweight="bold" if i == j else "normal",
                )

        eksen.set_title(f"{MODEL_DISPLAY_NAMES[m_adi]} ({alt_bilgi})", fontsize=11.5)
        eksen.set_xticks(np.arange(n_sinif))
        eksen.set_yticks(np.arange(n_sinif))
        eksen.set_xticklabels(class_names, rotation=40, ha="right", fontsize=8.8)
        eksen.set_yticklabels(class_names, fontsize=8.8)
        eksen.set_xlabel("Tahmin Edilen Sınıf")
        eksen.set_ylabel("Gerçek Sınıf")

    fig.suptitle(
        "E1 Karışıklık Matrisleri (Rastgele Bölme, 224×224, Satır Bazında Normalize Ortalama %)",
        fontsize=13.5,
        y=0.995,
    )
    fig.subplots_adjust(right=0.90, hspace=0.34, wspace=0.28)
    cbar_ax = fig.add_axes([0.92, 0.14, 0.018, 0.72])
    assert son_im is not None
    cbar = fig.colorbar(son_im, cax=cbar_ax)
    cbar.set_label("Satır Bazında Normalize Oran (%)", fontsize=10.5)
    _atomic_save_figure(fig, fig_path)
    print(f"Karışıklık matrisleri kaydedildi: {fig_path}")
    return True


E1_CONFUSION_MATRICES: dict[str, np.ndarray] | None = None

if PHASE5_INPUTS_READY and SUMMARY_DF is not None and BOOTSTRAP_DF is not None:
    assert INDEX_DF is not None and RANDOM_TEST_IDX is not None
    plot_fewshot_curves(SUMMARY_DF, FEWSHOT_FIG_PATH)
    plot_sat_minus_web_delta(BOOTSTRAP_DF, SAT_WEB_DELTA_FIG_PATH)
    E1_CONFUSION_MATRICES = compute_e1_mean_normalized_confusion_matrices(
        index_df=INDEX_DF,
        random_test_idx=RANDOM_TEST_IDX,
        pred_dir=PREDICTIONS_DIR,
        class_names=CLASS_NAMES,
    )
    plot_e1_confusion_matrices(E1_CONFUSION_MATRICES, CONFUSION_FIG_PATH, class_names=CLASS_NAMES)

# %%
# 6.4 Öznitelik uzayı (t-SNE) ve Patch-PCA haritaları (PROTOCOL.md 9 v1.7)


def select_canonical_test_subset_per_class(
    test_idx: np.ndarray,
    all_labels: np.ndarray,
    per_class: int,
    num_classes: int = 10,
) -> np.ndarray:
    """
    Sabit test kümesi içinden her sınıf için kanonik sıradaki ilk per_class indeksi seçer
    ve sınıf sırasıyla (0..num_classes-1) birleştirilmiş (num_classes * per_class,) int64 dizi döndürür.
    """
    sirali_test = np.sort(np.asarray(test_idx, dtype=np.int64))
    etiketler = np.asarray(all_labels, dtype=np.int64)
    secilenler: list[np.ndarray] = []
    for sinif_no in range(int(num_classes)):
        sinif_indeksleri = sirali_test[etiketler[sirali_test] == sinif_no]
        assert len(sinif_indeksleri) >= int(per_class), (
            f"Sınıf {sinif_no} için test kümesinde yeterli örnek yok: "
            f"{len(sinif_indeksleri)} < {per_class}"
        )
        secilenler.append(sinif_indeksleri[: int(per_class)])
    return np.concatenate(secilenler, axis=0).astype(np.int64)


def _load_feature_rows_l2_normalized(
    matrix_path: Path,
    row_indices: np.ndarray,
    expected_rows: int = TOTAL_IMAGES,
    expected_dim: int = 2048,
) -> np.ndarray:
    """Öznitelik matrisinden seçili satırları bellek-eşlemeli okur ve satır bazında L2-normalize eder."""
    arr = np.load(matrix_path, mmap_mode="r")
    try:
        assert arr.shape == (expected_rows, expected_dim) and arr.dtype == np.float32
        alt = np.array(arr[np.asarray(row_indices, dtype=np.int64)], dtype=np.float32, copy=True)
    finally:
        if getattr(arr, "_mmap", None) is not None:
            arr._mmap.close()
    assert bool(np.isfinite(alt).all()), f"{matrix_path.name} alt kümesinde NaN/Inf!"
    normlar = np.maximum(np.linalg.norm(alt, axis=1, keepdims=True), 1e-12)
    return (alt / normlar).astype(np.float32)


def compute_and_plot_tsne(
    features_dir: Path,
    index_df: pd.DataFrame,
    random_test_idx: np.ndarray,
    fig_path: Path,
    is_kaggle: bool = IS_KAGGLE,
    per_class: int = TSNE_SAMPLES_PER_CLASS,
    perplexity: int = TSNE_PERPLEXITY,
    random_state: int = TSNE_SEED,
    class_names: Sequence[str] = CLASS_NAMES,
) -> bool:
    """
    random_test.json içinden sınıf başına kanonik sıradaki ilk 200 görüntü (2.000 görüntü) üzerinde
    224 px L2-normalize DINOv3-SAT ve DINOv3-Web özniteliklerinin t-SNE gömmesini yan yana çizer.
    """
    if _is_valid_png(fig_path):
        print(f"Görsel mevcut, atlandı: {fig_path}")
        return True

    sat_yolu = features_dir / "dinov3_sat_224.npy"
    web_yolu = features_dir / "dinov3_web_224.npy"
    if not (sat_yolu.is_file() and web_yolu.is_file()):
        if is_kaggle:
            raise RuntimeError(
                f"t-SNE üretimi için {sat_yolu} ve {web_yolu} dosyaları mevcut olmalıdır!"
            )
        print(
            "BİLGİ: 224 px DINOv3 öznitelik matrisleri yerel diskte bulunmadığı için t-SNE görseli atlandı; "
            "Kaggle koşusunda üretilecektir."
        )
        return False

    all_labels = index_df["label"].to_numpy(dtype=np.int64, copy=True)
    alt_idx = select_canonical_test_subset_per_class(
        test_idx=random_test_idx,
        all_labels=all_labels,
        per_class=per_class,
        num_classes=len(class_names),
    )
    alt_etiketler = all_labels[alt_idx]

    t0 = time.perf_counter()
    x_sat = _load_feature_rows_l2_normalized(sat_yolu, alt_idx)
    x_web = _load_feature_rows_l2_normalized(web_yolu, alt_idx)

    gomme_sat = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        random_state=random_state,
    ).fit_transform(x_sat)
    gomme_web = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        random_state=random_state,
    ).fit_transform(x_web)

    sinif_paleti = plt.get_cmap("tab10")
    fig, eksenler = plt.subplots(1, 2, figsize=(14.2, 6.2))
    for p_i, (m_adi, gomme) in enumerate([("dinov3_sat", gomme_sat), ("dinov3_web", gomme_web)]):
        eksen = eksenler[p_i]
        for s_no, s_ismi in enumerate(class_names):
            maske = alt_etiketler == s_no
            eksen.scatter(
                gomme[maske, 0],
                gomme[maske, 1],
                s=14,
                alpha=0.78,
                color=sinif_paleti(s_no),
                label=s_ismi,
                edgecolors="none",
            )
        eksen.set_title(f"{MODEL_DISPLAY_NAMES[m_adi]} (224×224, L2-Normalize)", fontsize=12)
        eksen.set_xlabel("t-SNE Bileşen 1")
        eksen.set_ylabel("t-SNE Bileşen 2")
        eksen.grid(True, linestyle="--", alpha=0.25)

    handles, labels = eksenler[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        frameon=True,
        fontsize=9.5,
        markerscale=1.6,
        bbox_to_anchor=(0.5, -0.06),
    )
    fig.suptitle(
        f"Öznitelik Uzayı Karşılaştırması — t-SNE (Rastgele Test Kümesi, Sınıf Başına İlk {per_class} Görüntü)",
        fontsize=13,
        y=1.01,
    )
    fig.tight_layout()
    _atomic_save_figure(fig, fig_path)
    print(f"t-SNE görseli kaydedildi ({time.perf_counter() - t0:.1f} sn): {fig_path}")
    return True


def compute_patch_pca_rgb_map(
    patch_tokens: np.ndarray,
    grid_size: int = PATCH_PCA_GRID_SIZE,
) -> np.ndarray:
    """
    Tek bir görüntünün (grid_size^2, D) şeklindeki patch token dizisi üzerinde bağımsız
    PCA(n_components=3, svd_solver='full') uygular; her bileşeni o görüntünün yamaları
    içinde [0, 1] aralığına min-max ölçekleyerek (grid_size, grid_size, 3) float32 RGB döndürür.
    """
    yamalar = np.asarray(patch_tokens, dtype=np.float64)
    beklenen_yama = int(grid_size) * int(grid_size)
    assert yamalar.ndim == 2 and yamalar.shape[0] == beklenen_yama, (
        f"Patch token şekli ({beklenen_yama}, D) olmalıydı, alınan: {yamalar.shape}"
    )
    assert yamalar.shape[1] >= PATCH_PCA_COMPONENTS, "Gizli boyut en az 3 olmalıdır."
    assert bool(np.isfinite(yamalar).all()), "Patch token dizisinde NaN/Inf tespit edildi!"

    # Sıfır varyanslı dejenerasyon durumunda PCA hatasını önlemek için kontrol
    if float(np.max(np.abs(yamalar - yamalar[:1]))) <= 1e-12:
        return np.zeros((int(grid_size), int(grid_size), 3), dtype=np.float32)

    bilesenler = PCA(n_components=PATCH_PCA_COMPONENTS, svd_solver="full").fit_transform(yamalar)
    rgb_duz = np.zeros((beklenen_yama, 3), dtype=np.float64)
    for k in range(3):
        sutun = bilesenler[:, k]
        c_min = float(sutun.min())
        c_max = float(sutun.max())
        if c_max - c_min > 1e-12:
            rgb_duz[:, k] = (sutun - c_min) / (c_max - c_min)
        else:
            rgb_duz[:, k] = 0.0

    rgb_duz = np.clip(rgb_duz, 0.0, 1.0)
    return rgb_duz.reshape(int(grid_size), int(grid_size), 3).astype(np.float32)


def generate_patch_pca_figure(
    rgb_uint8: np.ndarray | None,
    index_df: pd.DataFrame,
    random_test_idx: np.ndarray,
    fig_path: Path,
    is_kaggle: bool = IS_KAGGLE,
    class_names: Sequence[str] = CLASS_NAMES,
) -> bool:
    """
    random_test.json içinden her sınıfın kanonik sıradaki ilk görüntüsü (10 görüntü, 224 px) için
    DINOv3-SAT ve DINOv3-Web modellerinden patch token'larını çıkarır (CLS ve register hariç)
    ve 10x3 (Orijinal, DINOv3-SAT Patch-PCA, DINOv3-Web Patch-PCA) görselini üretir (PROTOCOL.md 9 v1.7).
    """
    if _is_valid_png(fig_path):
        print(f"Görsel mevcut, atlandı (modeller yüklenmedi): {fig_path}")
        return True

    if rgb_uint8 is None or not torch.cuda.is_available():
        if is_kaggle:
            raise RuntimeError(
                "Kaggle ortamında Patch-PCA üretimi için cache/eurosat_rgb_uint8.npy ve CUDA GPU mevcut olmalıdır!"
            )
        print(
            "BİLGİ: RGB görüntü önbelleği veya CUDA GPU yerel ortamda bulunmadığı için Patch-PCA görseli atlandı; "
            "Kaggle koşusunda üretilecektir."
        )
        return False

    hf_token = get_hf_token(is_kaggle)
    if not hf_token:
        if is_kaggle:
            raise RuntimeError("Patch-PCA için DINOv3 model erişiminde HF_TOKEN tanımlı olmalıdır!")
        print("BİLGİ: HF_TOKEN ortam değişkeni tanımlı olmadığı için yerel ortamda Patch-PCA atlandı.")
        return False

    all_labels = index_df["label"].to_numpy(dtype=np.int64, copy=True)
    secili_idx = select_canonical_test_subset_per_class(
        test_idx=random_test_idx,
        all_labels=all_labels,
        per_class=1,
        num_classes=len(class_names),
    )
    orijinal_64 = np.array(rgb_uint8[secili_idx], dtype=np.uint8, copy=True)
    device = torch.device("cuda")

    pca_haritalari: dict[str, np.ndarray] = {}
    param_sayilari: dict[str, int] = {}
    beklenen_yama = PATCH_PCA_GRID_SIZE * PATCH_PCA_GRID_SIZE

    for m_adi in ("dinov3_sat", "dinov3_web"):
        spec = FROZEN_MODEL_SPECS[m_adi]
        model, kontrol = load_and_verify_vision_backbone(
            model_key=m_adi,
            spec=spec,
            rgb_sample_uint8=orijinal_64[:1],
            device=device,
            hf_token=hf_token,
        )
        param_sayilari[m_adi] = int(kontrol["total_params"])
        num_reg = int(kontrol["num_register_tokens"])

        try:
            x_gpu = preprocess_rgb_batch(
                orijinal_64,
                resolution=224,
                mean=MODEL_NORMALIZATION[m_adi]["mean"],
                std=MODEL_NORMALIZATION[m_adi]["std"],
            ).to(device)
            with torch.inference_mode():
                son_gizli = model(pixel_values=x_gpu).last_hidden_state
            assert son_gizli.shape == (len(secili_idx), 1 + num_reg + beklenen_yama, 1024), (
                f"{m_adi} token şekil uyuşmazlığı: {son_gizli.shape}"
            )
            assert bool(torch.isfinite(son_gizli).all()), f"{m_adi} Patch-PCA çıktısında NaN/Inf!"
            patch_np = son_gizli[:, 1 + num_reg :, :].cpu().numpy()
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()

        model_haritalari = np.stack(
            [compute_patch_pca_rgb_map(patch_np[i], grid_size=PATCH_PCA_GRID_SIZE) for i in range(len(secili_idx))],
            axis=0,
        )
        pca_haritalari[m_adi] = model_haritalari

    assert param_sayilari["dinov3_sat"] == param_sayilari["dinov3_web"], (
        "DINOv3-SAT ve DINOv3-Web parametre sayıları eşit olmalıdır!"
    )

    n_satir = len(secili_idx)
    fig, eksenler = plt.subplots(n_satir, 3, figsize=(9.2, 2.35 * n_satir))
    sutun_basliklari = [
        "Orijinal Görüntü (64×64)",
        f"{MODEL_DISPLAY_NAMES['dinov3_sat']} Patch-PCA",
        f"{MODEL_DISPLAY_NAMES['dinov3_web']} Patch-PCA",
    ]

    for i, idx_kanonik in enumerate(secili_idx.tolist()):
        sinif_ismi = str(index_df.loc[idx_kanonik, "class_name"])
        dosya_adi = str(index_df.loc[idx_kanonik, "filename"])

        eksenler[i, 0].imshow(orijinal_64[i], interpolation="nearest")
        eksenler[i, 1].imshow(pca_haritalari["dinov3_sat"][i], interpolation="nearest")
        eksenler[i, 2].imshow(pca_haritalari["dinov3_web"][i], interpolation="nearest")

        eksenler[i, 0].set_ylabel(f"{sinif_ismi}\n({dosya_adi})", fontsize=8.8)
        for j in range(3):
            eksenler[i, j].set_xticks([])
            eksenler[i, j].set_yticks([])
            if i == 0:
                eksenler[i, j].set_title(sutun_basliklari[j], fontsize=10.5, fontweight="bold")

    fig.suptitle(
        "DINOv3 Patch-PCA Haritaları (Rastgele Test Kümesi, Sınıf Başına İlk Görüntü, 224×224 → 14×14)",
        fontsize=12.5,
        y=0.995,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.99])
    _atomic_save_figure(fig, fig_path)
    print(f"Patch-PCA görseli kaydedildi: {fig_path}")
    return True


if INDEX_DF is not None and RANDOM_TEST_IDX is not None:
    compute_and_plot_tsne(
        features_dir=FEATURES_DIR,
        index_df=INDEX_DF,
        random_test_idx=RANDOM_TEST_IDX,
        fig_path=TSNE_FIG_PATH,
        is_kaggle=IS_KAGGLE,
    )
    generate_patch_pca_figure(
        rgb_uint8=RGB_UINT8,
        index_df=INDEX_DF,
        random_test_idx=RANDOM_TEST_IDX,
        fig_path=PATCH_PCA_FIG_PATH,
        is_kaggle=IS_KAGGLE,
    )

# %%
# 6.5 Veriden okunan Ana Bulgular Özeti (sabit sayı içermez; summary.csv, hypothesis_decisions.csv ve bootstrap.csv üzerinden)


def summarize_key_findings_from_results(
    summary_df: pd.DataFrame,
    decisions_df: pd.DataFrame,
    bootstrap_df: pd.DataFrame,
) -> dict[str, Any]:
    """
    Sonuç tablolarından hiçbir sabit sayı varsaymadan ana bulguları derler ve yapılandırılmış sözlük döndürür:
    1) E1 (random, 224 px, shots='all') 4 modelin birincil sınıflandırıcı doğruluk ve Macro-F1 özeti,
    2) K=1 ve K=all düzeylerinde DINOv3-SAT - DINOv3-Web (LP) farkı ve %95 GA,
    3) Birincil hipotez kararları (H1, H2, H3-SAT, H3-Web, H3-CLIP).
    """
    e1_secim = [
        ("dinov3_sat", "lp"),
        ("dinov3_web", "lp"),
        ("clip", "lp"),
        ("resnet18", "finetune"),
    ]
    e1_satirlar: list[dict[str, Any]] = []
    for m_adi, clf_adi in e1_secim:
        alt = summary_df[
            (summary_df["split"] == "random")
            & (summary_df["resolution"].astype(int) == 224)
            & (summary_df["shots"].astype(str) == "all")
            & (summary_df["model"] == m_adi)
            & (summary_df["classifier"] == clf_adi)
        ]
        assert len(alt) == 1, f"E1 özet satırı bulunamadı: {m_adi}, {clf_adi}"
        r = alt.iloc[0]
        e1_satirlar.append(
            {
                "model": m_adi,
                "model_display": MODEL_DISPLAY_NAMES[m_adi],
                "classifier": clf_adi,
                "n_runs": int(r["n_runs"]),
                "test_acc_mean": float(r["test_acc_mean"]),
                "test_acc_std": float(r["test_acc_std"]),
                "test_macro_f1_mean": float(r["test_macro_f1_mean"]),
                "test_macro_f1_std": float(r["test_macro_f1_std"]),
            }
        )
    e1_tablo = pd.DataFrame(e1_satirlar)

    boot_by_id = {str(r["comparison_id"]): r for r in bootstrap_df.to_dict(orient="records")}
    k1_kayit = boot_by_id["E2_sat_vs_web_r224_random_k1_lp_test_acc"]
    kall_kayit = boot_by_id["H1_sat_vs_web_r224_random_kall_lp_test_acc"]
    h2_kayit = boot_by_id["H2_delta_k1_minus_kall_r224_random_lp_test_acc"]

    karar_listesi = [
        {
            "hypothesis": str(r["hypothesis"]),
            "observed_diff": float(r["observed_diff"]),
            "ci_low": float(r["ci_low"]),
            "ci_high": float(r["ci_high"]),
            "positive_seeds": int(r["positive_seeds"]),
            "n_seeds": int(r["n_seeds"]),
            "decision": str(r["decision"]),
        }
        for r in decisions_df.to_dict(orient="records")
    ]

    return {
        "e1_models": e1_tablo,
        "decisions": pd.DataFrame(karar_listesi),
        "delta_k1_lp": {
            "observed_diff": float(k1_kayit["observed_diff"]),
            "ci_low": float(k1_kayit["ci_low"]),
            "ci_high": float(k1_kayit["ci_high"]),
        },
        "delta_all_lp": {
            "observed_diff": float(kall_kayit["observed_diff"]),
            "ci_low": float(kall_kayit["ci_low"]),
            "ci_high": float(kall_kayit["ci_high"]),
        },
        "h2_diff_of_diffs_lp": {
            "observed_diff": float(h2_kayit["observed_diff"]),
            "ci_low": float(h2_kayit["ci_low"]),
            "ci_high": float(h2_kayit["ci_high"]),
        },
    }


KEY_FINDINGS_SUMMARY: dict[str, Any] | None = None

if (
    SUMMARY_DF is not None
    and HYPOTHESIS_DECISIONS_DF is not None
    and BOOTSTRAP_DF is not None
):
    KEY_FINDINGS_SUMMARY = summarize_key_findings_from_results(
        summary_df=SUMMARY_DF,
        decisions_df=HYPOTHESIS_DECISIONS_DF,
        bootstrap_df=BOOTSTRAP_DF,
    )
    print("=== ANA BULGULAR ÖZETİ (Veriden Otomatik Derlenmiştir) ===")
    _e1_goster = KEY_FINDINGS_SUMMARY["e1_models"].copy()
    _e1_goster["Doğruluk (%)"] = _e1_goster.apply(
        lambda r: f"{r['test_acc_mean'] * 100.0:.2f} ± {r['test_acc_std'] * 100.0:.2f}",
        axis=1,
    )
    _e1_goster["Macro-F1 (%)"] = _e1_goster.apply(
        lambda r: f"{r['test_macro_f1_mean'] * 100.0:.2f} ± {r['test_macro_f1_std'] * 100.0:.2f}",
        axis=1,
    )
    print("\n[1] E1 Ana Deney (Rastgele Bölme, 224×224, Tüm Eğitim Verisi):")
    print(
        _e1_goster[["model_display", "classifier", "n_runs", "Doğruluk (%)", "Macro-F1 (%)"]].to_string(
            index=False
        )
    )

    _dk1 = KEY_FINDINGS_SUMMARY["delta_k1_lp"]
    _dall = KEY_FINDINGS_SUMMARY["delta_all_lp"]
    _dh2 = KEY_FINDINGS_SUMMARY["h2_diff_of_diffs_lp"]
    print(
        "\n[2] Etiket Düzeyine Göre DINOv3-SAT − DINOv3-Web Farkı (Linear Probe, Yüzde Puan):\n"
        f"  K = 1    : {_dk1['observed_diff'] * 100.0:+.2f} yp "
        f"(%95 GA: [{_dk1['ci_low'] * 100.0:+.2f}, {_dk1['ci_high'] * 100.0:+.2f}])\n"
        f"  K = Tümü : {_dall['observed_diff'] * 100.0:+.2f} yp "
        f"(%95 GA: [{_dall['ci_low'] * 100.0:+.2f}, {_dall['ci_high'] * 100.0:+.2f}])\n"
        f"  Δ(K=1) − Δ(Tümü) [H2]: {_dh2['observed_diff'] * 100.0:+.2f} yp "
        f"(%95 GA: [{_dh2['ci_low'] * 100.0:+.2f}, {_dh2['ci_high'] * 100.0:+.2f}])"
    )

    _karar_g = KEY_FINDINGS_SUMMARY["decisions"].copy()
    _karar_g["Fark (yp)"] = _karar_g["observed_diff"].map(lambda v: f"{v * 100.0:+.3f}")
    _karar_g["%95 GA (yp)"] = _karar_g.apply(
        lambda r: f"[{r['ci_low'] * 100.0:+.3f}, {r['ci_high'] * 100.0:+.3f}]",
        axis=1,
    )
    _karar_g["Pozitif Tohum"] = (
        _karar_g["positive_seeds"].astype(str) + "/" + _karar_g["n_seeds"].astype(str)
    )
    print("\n[3] Birincil Hipotez Kararları:")
    print(
        _karar_g[["hypothesis", "Fark (yp)", "%95 GA (yp)", "Pozitif Tohum", "decision"]].to_string(
            index=False
        )
    )

# %% [markdown]
# ## 7. Ablasyon
#
# Bu bölümde uydu ön eğitim verisi (`SAT-493M`, `~0,6 m/piksel`) ile EuroSAT (`Sentinel-2`, `10 m/piksel`) arasındaki ölçek farkının etkisini incelemek üzere giriş çözünürlüğü (**E3:** `64 / 128 / 224 px`) ablasyonu görselleştirilir (`PROTOCOL.md` Bölüm 2, 7 ve 9). Ardından standart rastgele bölme ile `0,5°` coğrafi blok bölmesi (**E4 / H₃**) arasındaki doğruluk değişimi `DINOv3-SAT`, `DINOv3-Web` ve `CLIP ViT-L/14` modelleri üzerinde karşılaştırılır. `H₃` kapsamında gözlenen performans düşüşünün mekanizmasını açıklamak için her test görüntüsünün `eğitim ∪ doğrulama` kümesindeki en yakın görüntüye küresel büyük daire (Haversine, `R = 6371,0 km`) mesafesi **betimsel ek analiz** olarak hesaplanır (`PROTOCOL.md` Bölüm 8.4). Bu ek analiz hipotez karar kuralını etkilemez; rastgele bölmedeki `< 1 km` yakın komşu yoğunluğunu nicel olarak ortaya koyar.

# %%
# 7.1 Çözünürlük (E3) ve bölme (E4) ablasyon görselleri (PROTOCOL.md 7, 9 v1.7)


def plot_resolution_ablation(summary_df: pd.DataFrame, fig_path: Path) -> bool:
    """
    E3 çözünürlük deneyini (64, 128, 224 px; DINOv3-SAT ve DINOv3-Web; % ölçeği, ±1 std)
    2x2 panel düzeninde (LP / kNN x K=10 / K=Tümü) çizer (PROTOCOL.md 9 v1.7).
    """
    if _is_valid_png(fig_path):
        print(f"Görsel mevcut, atlandı: {fig_path}")
        return True

    alt_df = summary_df[
        (summary_df["split"] == "random")
        & (summary_df["model"].isin(["dinov3_sat", "dinov3_web"]))
        & (summary_df["shots"].isin(["10", "all"]))
    ].copy()

    cozunurlukler = [64, 128, 224]
    satir_paneller = [("lp", "Linear Probe (LP)"), ("knn", "k-En Yakın Komşu (kNN)")]
    sutun_paneller = [("10", "Az Etiketli (K = 10)"), ("all", "Tam Veri (K = Tümü)")]

    fig, eksenler = plt.subplots(2, 2, figsize=(12.4, 8.8), sharex=True)
    for r_i, (clf_adi, clf_baslik) in enumerate(satir_paneller):
        for c_i, (shots_str, shots_baslik) in enumerate(sutun_paneller):
            eksen = eksenler[r_i, c_i]
            panel_df = alt_df[(alt_df["classifier"] == clf_adi) & (alt_df["shots"] == shots_str)]
            for m_adi in ("dinov3_sat", "dinov3_web"):
                m_df = panel_df[panel_df["model"] == m_adi].set_index("resolution")
                y_ort = np.array([float(m_df.loc[coz, "test_acc_mean"]) * 100.0 for coz in cozunurlukler])
                y_std = np.array([float(m_df.loc[coz, "test_acc_std"]) * 100.0 for coz in cozunurlukler])

                renk = MODEL_COLORS[m_adi]
                eksen.plot(
                    cozunurlukler,
                    y_ort,
                    color=renk,
                    linestyle=MODEL_LINESTYLES[m_adi],
                    marker=MODEL_MARKERS[m_adi],
                    linewidth=2.1,
                    markersize=6.5,
                    label=MODEL_DISPLAY_NAMES[m_adi],
                )
                eksen.fill_between(
                    cozunurlukler,
                    y_ort - y_std,
                    y_ort + y_std,
                    color=renk,
                    alpha=0.17,
                )

            eksen.set_title(f"{clf_baslik} — {shots_baslik}", fontsize=11.2)
            eksen.set_xticks(cozunurlukler)
            eksen.set_xticklabels(["64×64", "128×128", "224×224"])
            if r_i == 1:
                eksen.set_xlabel("Giriş Çözünürlüğü (piksel)")
            if c_i == 0:
                eksen.set_ylabel("Test Doğruluğu (%)")
            eksen.grid(True, linestyle="--", alpha=0.35)
            eksen.legend(loc="lower right", frameon=True, fontsize=9.5)

    fig.suptitle(
        "E3 Çözünürlük Ablasyonu (Rastgele Bölme, 10 Tohum Ortalaması ± 1 Std)",
        fontsize=13,
        y=1.01,
    )
    fig.tight_layout()
    _atomic_save_figure(fig, fig_path)
    print(f"Çözünürlük ablasyon grafiği kaydedildi: {fig_path}")
    return True


def plot_split_comparison(
    summary_df: pd.DataFrame,
    fig_path: Path,
    force_redraw: bool = False,
) -> bool:
    """
    E4 bölme karşılaştırmasını (224 px, K=Tümü; Rastgele vs. Coğrafi bölme; % ölçeği, ±1 std)
    LP ve kNN için 1x2 panelde sabit model renkleriyle çizer (PROTOCOL.md 9 v1.7).
    """
    if not force_redraw and _is_valid_png(fig_path):
        print(f"Görsel mevcut, atlandı: {fig_path}")
        return True

    from matplotlib.patches import Patch

    alt_df = summary_df[
        (summary_df["resolution"] == 224)
        & (summary_df["shots"] == "all")
        & (summary_df["model"].isin(["dinov3_sat", "dinov3_web", "clip"]))
    ].copy()

    en_dusuk_deger = float(
        (alt_df["test_acc_mean"] * 100.0 - alt_df["test_acc_std"] * 100.0).min()
    )
    alt_y_sinir = max(0.0, math.floor((en_dusuk_deger - 5.0) / 5.0) * 5.0)

    modeller = ["dinov3_sat", "dinov3_web", "clip"]
    x_merkez = np.arange(len(modeller), dtype=np.float64)
    cubuk_genislik = 0.34

    fig, eksenler = plt.subplots(1, 2, figsize=(13.0, 5.4), sharey=True)
    paneller = [("lp", "Linear Probe (LP)"), ("knn", "k-En Yakın Komşu (kNN)")]

    for p_i, (clf_adi, p_baslik) in enumerate(paneller):
        eksen = eksenler[p_i]
        p_df = alt_df[alt_df["classifier"] == clf_adi]

        for m_idx, m_adi in enumerate(modeller):
            renk = MODEL_COLORS[m_adi]
            r_satir = p_df[(p_df["model"] == m_adi) & (p_df["split"] == "random")].iloc[0]
            g_satir = p_df[(p_df["model"] == m_adi) & (p_df["split"] == "geo")].iloc[0]

            r_ort, r_std = float(r_satir["test_acc_mean"]) * 100.0, float(r_satir["test_acc_std"]) * 100.0
            g_ort, g_std = float(g_satir["test_acc_mean"]) * 100.0, float(g_satir["test_acc_std"]) * 100.0

            x_r = x_merkez[m_idx] - cubuk_genislik / 2.0
            x_g = x_merkez[m_idx] + cubuk_genislik / 2.0

            eksen.bar(
                x_r,
                r_ort,
                width=cubuk_genislik,
                yerr=r_std,
                capsize=4.0,
                color=renk,
                alpha=0.90,
                edgecolor="#222222",
                linewidth=0.9,
            )
            eksen.bar(
                x_g,
                g_ort,
                width=cubuk_genislik,
                yerr=g_std,
                capsize=4.0,
                color=renk,
                alpha=0.38,
                edgecolor=renk,
                linewidth=1.5,
                hatch="//",
            )
            eksen.text(x_r, r_ort + r_std + 0.25, f"{r_ort:.1f}", ha="center", va="bottom", fontsize=8.8)
            eksen.text(x_g, g_ort + g_std + 0.25, f"{g_ort:.1f}", ha="center", va="bottom", fontsize=8.8)

        eksen.set_title(f"{p_baslik} — Rastgele ve Coğrafi Bölme", fontsize=11.5)
        eksen.set_xticks(x_merkez)
        eksen.set_xticklabels([MODEL_DISPLAY_NAMES[m] for m in modeller], fontsize=10)
        if p_i == 0:
            eksen.set_ylabel("Test Doğruluğu (%)")
        eksen.set_ylim(alt_y_sinir, 101.5)
        eksen.grid(True, axis="y", linestyle="--", alpha=0.35)

        bolme_lejant = [
            Patch(facecolor="#555555", alpha=0.90, edgecolor="#222222", label="Rastgele Bölme"),
            Patch(facecolor="#555555", alpha=0.35, edgecolor="#222222", hatch="//", label="Coğrafi Bölme"),
        ]
        eksen.legend(handles=bolme_lejant, loc="lower right", frameon=True, fontsize=9.5)

    fig.suptitle(
        "E4 Veri Bölme Stratejisi Karşılaştırması (224×224, Tam Veri, 10 Tohum Ortalaması ± 1 Std)",
        fontsize=13,
        y=1.02,
    )
    fig.tight_layout()
    _atomic_save_figure(fig, fig_path)
    print(f"Bölme karşılaştırma grafiği kaydedildi: {fig_path}")
    return True


if PHASE5_INPUTS_READY and SUMMARY_DF is not None:
    plot_resolution_ablation(SUMMARY_DF, RESOLUTION_FIG_PATH)
    plot_split_comparison(SUMMARY_DF, SPLIT_COMP_FIG_PATH)

# %%
# 7.2 Betimsel ek analiz (hipotez kararını etkilemez): Test -> Eğitim+Doğrulama en yakın Haversine mesafesi (PROTOCOL.md 8.4 v1.7)


def haversine_distance_matrix_km(
    lat1_deg: np.ndarray,
    lon1_deg: np.ndarray,
    lat2_deg: np.ndarray,
    lon2_deg: np.ndarray,
    radius_km: float = EARTH_RADIUS_KM,
) -> np.ndarray:
    """
    (N1,) ve (N2,) derece cinsinden WGS84 enlem/boylam dizileri arasındaki (N1, N2)
    büyük daire (Haversine) mesafe matrisini km cinsinden float64 olarak hesaplar.
    """
    phi1 = np.radians(np.asarray(lat1_deg, dtype=np.float64))[:, None]
    lam1 = np.radians(np.asarray(lon1_deg, dtype=np.float64))[:, None]
    phi2 = np.radians(np.asarray(lat2_deg, dtype=np.float64))[None, :]
    lam2 = np.radians(np.asarray(lon2_deg, dtype=np.float64))[None, :]

    dphi = phi2 - phi1
    dlam = lam2 - lam1
    a = np.sin(dphi * 0.5) ** 2 + np.cos(phi1) * np.cos(phi2) * (np.sin(dlam * 0.5) ** 2)
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * float(radius_km) * np.arcsin(np.sqrt(a))


def compute_nearest_trainval_distances_km(
    geo_coords_df: pd.DataFrame,
    test_idx: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    radius_km: float = EARTH_RADIUS_KM,
    chunk_size: int = 512,
) -> tuple[np.ndarray, int]:
    """
    Verilen bölmede (matched == True olan görüntüler üzerinde) her test görüntüsünün
    eğitim U doğrulama kümesindeki en yakın görüntüye Haversine mesafesini (km) bloklu hesaplar.
    """
    te_arr = np.asarray(test_idx, dtype=np.int64)
    trval_arr = np.union1d(
        np.asarray(train_idx, dtype=np.int64),
        np.asarray(val_idx, dtype=np.int64),
    )
    assert set(te_arr.tolist()).isdisjoint(set(trval_arr.tolist())), (
        "Test ve eğitim+doğrulama kümeleri kesişemez!"
    )

    eslesen = geo_coords_df["matched"].to_numpy(dtype=bool)
    lat_tum = geo_coords_df["lat"].to_numpy(dtype=np.float64)
    lon_tum = geo_coords_df["lon"].to_numpy(dtype=np.float64)

    te_gecerli = te_arr[eslesen[te_arr]]
    ref_gecerli = trval_arr[eslesen[trval_arr]]
    assert len(te_gecerli) > 0 and len(ref_gecerli) > 0

    lat_te, lon_te = lat_tum[te_gecerli], lon_tum[te_gecerli]
    lat_ref, lon_ref = lat_tum[ref_gecerli], lon_tum[ref_gecerli]
    assert bool(np.isfinite(lat_te).all() and np.isfinite(lon_te).all())
    assert bool(np.isfinite(lat_ref).all() and np.isfinite(lon_ref).all())

    en_yakin_km = np.empty(len(te_gecerli), dtype=np.float64)
    for bas in range(0, len(te_gecerli), int(chunk_size)):
        bit = min(bas + int(chunk_size), len(te_gecerli))
        d_mat = haversine_distance_matrix_km(
            lat1_deg=lat_te[bas:bit],
            lon1_deg=lon_te[bas:bit],
            lat2_deg=lat_ref,
            lon2_deg=lon_ref,
            radius_km=radius_km,
        )
        en_yakin_km[bas:bit] = d_mat.min(axis=1)
    return en_yakin_km, int(len(ref_gecerli))


def summarize_nearest_distances_km(
    split_name: str,
    seed: int,
    distances_km: np.ndarray,
    n_trainval: int,
    near_threshold_km: float = SPATIAL_NEAR_THRESHOLD_KM,
) -> dict[str, Any]:
    """En yakın komşu mesafe dizisinin çeyrekliklerini ve < 1 km oranını özetler."""
    d = np.asarray(distances_km, dtype=np.float64)
    assert len(d) > 0 and bool(np.isfinite(d).all())
    p25, med, p75 = np.percentile(d, [25.0, 50.0, 75.0])
    yakin_maske = d < float(near_threshold_km)
    return {
        "split": str(split_name),
        "seed": int(seed),
        "n_test": int(len(d)),
        "n_trainval": int(n_trainval),
        "min_km": float(d.min()),
        "p25_km": float(p25),
        "median_km": float(med),
        "p75_km": float(p75),
        "mean_km": float(d.mean()),
        "max_km": float(d.max()),
        "lt_1km_count": int(np.sum(yakin_maske)),
        "lt_1km_ratio": float(np.mean(yakin_maske)),
    }


def plot_spatial_nearest_distance_distribution(
    dist_random_km: np.ndarray,
    dist_geo_km: np.ndarray,
    fig_path: Path,
    near_threshold_km: float = SPATIAL_NEAR_THRESHOLD_KM,
) -> bool:
    """
    Rastgele (seed 0) ve coğrafi (seed 0) bölmelerde test -> eğitim+doğrulama en yakın Haversine
    mesafesinin log-ölçekli histogramını (%) ve birikimli dağılım fonksiyonunu (ECDF, %) çizer.
    """
    if _is_valid_png(fig_path):
        print(f"Görsel mevcut, atlandı: {fig_path}")
        return True

    alt_sinir = 0.05
    ust_sinir = max(float(dist_random_km.max()), float(dist_geo_km.max()), 100.0) * 1.15
    kutular = np.logspace(np.log10(alt_sinir), np.log10(ust_sinir), 42)

    d_r_kirp = np.clip(dist_random_km, alt_sinir, ust_sinir)
    d_g_kirp = np.clip(dist_geo_km, alt_sinir, ust_sinir)

    fig, eksenler = plt.subplots(1, 2, figsize=(13.4, 5.2))

    # Sol panel: Yüzde ağırlıklı log-x histogram
    eksen_h = eksenler[0]
    eksen_h.hist(
        d_r_kirp,
        bins=kutular,
        weights=np.full(len(d_r_kirp), 100.0 / len(d_r_kirp)),
        color="#0072B2",
        alpha=0.55,
        edgecolor="#004c77",
        linewidth=0.6,
        label="Rastgele Bölme (Tohum 0)",
    )
    eksen_h.hist(
        d_g_kirp,
        bins=kutular,
        weights=np.full(len(d_g_kirp), 100.0 / len(d_g_kirp)),
        color="#D55E00",
        alpha=0.55,
        edgecolor="#8c3d00",
        linewidth=0.6,
        label="Coğrafi Bölme (Tohum 0)",
    )
    eksen_h.axvline(near_threshold_km, color="#111111", linestyle="--", linewidth=1.4, label="1,0 km Eşiği")
    eksen_h.set_xscale("log")
    eksen_h.set_title("En Yakın Komşu Mesafesi Dağılımı (Histogram)", fontsize=11.5)
    eksen_h.set_xlabel("En Yakın Eğitim+Doğrulama Görüntüsüne Mesafe (km, log ölçek)")
    eksen_h.set_ylabel("Test Görüntüsü Oranı (%)")
    eksen_h.grid(True, which="major", linestyle="--", alpha=0.35)
    eksen_h.legend(loc="upper right", frameon=True, fontsize=9.2)

    # Sağ panel: Birikimli dağılım (ECDF, %)
    eksen_e = eksenler[1]
    for d_ham, etiket, renk, stil in [
        (dist_random_km, "Rastgele Bölme (Tohum 0)", "#0072B2", "-"),
        (dist_geo_km, "Coğrafi Bölme (Tohum 0)", "#D55E00", "-"),
    ]:
        sirali = np.sort(np.clip(d_ham, alt_sinir, ust_sinir))
        ecdf_y = np.arange(1, len(sirali) + 1, dtype=np.float64) * (100.0 / len(sirali))
        oran_1km = float(np.mean(d_ham < near_threshold_km)) * 100.0
        eksen_e.step(
            sirali,
            ecdf_y,
            where="post",
            color=renk,
            linestyle=stil,
            linewidth=2.2,
            label=f"{etiket} (<1 km: %{oran_1km:.1f})",
        )

    eksen_e.axvline(near_threshold_km, color="#111111", linestyle="--", linewidth=1.4, label="1,0 km Eşiği")
    eksen_e.set_xscale("log")
    eksen_e.set_ylim(0.0, 102.0)
    eksen_e.set_title("Birikimli Mesafe Dağılımı (ECDF)", fontsize=11.5)
    eksen_e.set_xlabel("En Yakın Eğitim+Doğrulama Görüntüsüne Mesafe (km, log ölçek)")
    eksen_e.set_ylabel("Birikimli Test Görüntüsü Oranı (%)")
    eksen_e.grid(True, which="major", linestyle="--", alpha=0.35)
    eksen_e.legend(loc="lower right", frameon=True, fontsize=9.2)

    fig.suptitle(
        "Betimsel Mekânsal Yakınlık Analizi: Test Kümesinden Eğitim+Doğrulama Kümesine En Yakın Haversine Mesafesi",
        fontsize=12.5,
        y=1.02,
    )
    fig.tight_layout()
    _atomic_save_figure(fig, fig_path)
    print(f"Mekânsal yakınlık dağılım grafiği kaydedildi: {fig_path}")
    return True


def run_spatial_leakage_descriptive_analysis(
    geo_coords_df: pd.DataFrame,
    random_test_idx: np.ndarray,
    random_splits: Mapping[int, Mapping[str, np.ndarray]],
    geo_test_info: Mapping[str, Any],
    geo_splits: Mapping[int, Mapping[str, Any]],
    csv_path: Path,
    fig_path: Path,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Betimsel mekânsal yakınlık analizini dosya bazlı devam ettirme (resume) desteğiyle yürütür;
    results/spatial_nearest_distance_summary.csv ve figures/mekansal_yakinlik_dagilimi.png üretir.
    """
    csv_hazir = False
    ozet_df: pd.DataFrame | None = None
    if csv_path.is_file():
        aday = pd.read_csv(csv_path)
        if list(aday.columns) == SPATIAL_DIST_COLUMNS and len(aday) == 2:
            ozet_df = aday
            csv_hazir = True

    fig_hazir = _is_valid_png(fig_path)
    if csv_hazir and fig_hazir and ozet_df is not None:
        print(f"Mekânsal yakınlık tablosu ve görseli mevcut, yüklendi: {csv_path}")
        return ozet_df

    d_rand, n_ref_rand = compute_nearest_trainval_distances_km(
        geo_coords_df=geo_coords_df,
        test_idx=random_test_idx,
        train_idx=random_splits[seed]["train"],
        val_idx=random_splits[seed]["val"],
    )
    d_geo, n_ref_geo = compute_nearest_trainval_distances_km(
        geo_coords_df=geo_coords_df,
        test_idx=np.asarray(geo_test_info["test"], dtype=np.int64),
        train_idx=geo_splits[seed]["train"],
        val_idx=geo_splits[seed]["val"],
    )

    if not csv_hazir or ozet_df is None:
        satirlar = [
            summarize_nearest_distances_km("random", seed, d_rand, n_ref_rand),
            summarize_nearest_distances_km("geo", seed, d_geo, n_ref_geo),
        ]
        ozet_df = pd.DataFrame(satirlar, columns=SPATIAL_DIST_COLUMNS)
        _atomic_write_csv(ozet_df, csv_path)
        print(f"Mekânsal yakınlık özet tablosu üretildi: {csv_path}")

    plot_spatial_nearest_distance_distribution(d_rand, d_geo, fig_path)
    return ozet_df


SPATIAL_DIST_SUMMARY_DF: pd.DataFrame | None = None

if (
    GEO_COORDS_DF is not None
    and RANDOM_TEST_IDX is not None
    and RANDOM_SPLITS
    and GEO_TEST_INFO is not None
    and GEO_SPLITS
):
    SPATIAL_DIST_SUMMARY_DF = run_spatial_leakage_descriptive_analysis(
        geo_coords_df=GEO_COORDS_DF,
        random_test_idx=RANDOM_TEST_IDX,
        random_splits=RANDOM_SPLITS,
        geo_test_info=GEO_TEST_INFO,
        geo_splits=GEO_SPLITS,
        csv_path=SPATIAL_DIST_CSV_PATH,
        fig_path=SPATIAL_DIST_FIG_PATH,
        seed=0,
    )
    print("\n=== Betimsel Ek Analiz: Test -> Eğitim+Doğrulama En Yakın Haversine Mesafesi (km) ===")
    print(SPATIAL_DIST_SUMMARY_DF.to_string(index=False))

# %% [markdown]
# ## 8. Başarısızlık analizi
#
# Sayısal metriklerin ötesinde modellerin hangi arazi örtüsü sınırlarında yanıldığını görmek amacıyla **E1 (`random`, `224 px`, `shots="all"`), Linear Probe (`lp`), `seed 0`** koşulu üzerinde niteliksel hata analizi yapılır (`PROTOCOL.md` Bölüm 9 ve 12, `v1.8`). İlk adımda **DINOv3-SAT** modelinin yanlış sınıflandırdığı test görüntüleri tahmin olasılığına göre azalan (eşitlikte kanonik indeks artan) sırada sıralanarak en yüksek güvenli 5 hata `results/failure_top5_sat.csv` ve `figures/basarisizlik_sat_en_yuksek_guvenli_5.png` dosyalarına kaydedilir. İkinci adımda `DINOv3-SAT` ve `DINOv3-Web` tahminleri arasındaki `2×2` mutabakat dağılımı çıkarılır; `SAT yanlış / Web doğru` ile `SAT doğru / Web yanlış` kümelerinden **yanılan modelin tahmin olasılığı en yüksek 3'er örnek** simetrik biçimde seçilerek `results/failure_sat_vs_web.csv` ve `figures/basarisizlik_sat_web_karsilastirma.png` üretilir. Bu inceleme iki ön eğitim alanının hangi görsel dokularda birbirinden ayrıştığını somut örneklerle gösterir.

# %%
# 8.1 E1, LP, seed 0 başarısızlık tabloları ve görselleri (PROTOCOL.md 9, 12 v1.7)


def analyze_e1_seed0_failures(
    index_df: pd.DataFrame,
    random_test_idx: np.ndarray,
    pred_dir: Path,
    class_names: Sequence[str] = CLASS_NAMES,
    top_k_errors: int = 5,
    disagreement_k: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """
    E1, LP, seed 0 koşularının (dinov3_sat ve dinov3_web) softmax olasılıklarından:
    1) DINOv3-SAT'ın en yüksek olasılıklı top_k_errors yanlış tahmin tablosunu,
    2) SAT/Web anlaşmazlık gruplarından yanılan modelin güveni en yüksek disagreement_k örnek tablosunu,
    3) 2x2 mutabakat sayılarını döndürür.
    """
    rid_sat = make_run_id("dinov3_sat", 224, "random", "all", "lp", 0)
    rid_web = make_run_id("dinov3_web", 224, "random", "all", "lp", 0)
    yol_sat = pred_dir / f"{rid_sat}.npy"
    yol_web = pred_dir / f"{rid_web}.npy"

    test_idx = np.asarray(random_test_idx, dtype=np.int64)
    n_test = len(test_idx)
    n_sinif = len(class_names)
    assert validate_prediction_probs_file(yol_sat, expected_rows=n_test, num_classes=n_sinif)
    assert validate_prediction_probs_file(yol_web, expected_rows=n_test, num_classes=n_sinif)

    probs_sat = np.load(yol_sat)
    probs_web = np.load(yol_web)

    all_labels = index_df["label"].to_numpy(dtype=np.int64, copy=True)
    filenames = index_df["filename"].astype(str).to_numpy()
    y_true = all_labels[test_idx]

    sira_araligi = np.arange(n_test, dtype=np.int64)
    sat_pred = np.argmax(probs_sat, axis=1).astype(np.int64)
    sat_conf = probs_sat[sira_araligi, sat_pred].astype(np.float64)
    sat_true_prob = probs_sat[sira_araligi, y_true].astype(np.float64)

    web_pred = np.argmax(probs_web, axis=1).astype(np.int64)
    web_conf = probs_web[sira_araligi, web_pred].astype(np.float64)

    sat_dogru = sat_pred == y_true
    web_dogru = web_pred == y_true

    sayilar = {
        "n_test": int(n_test),
        "both_correct": int(np.sum(sat_dogru & web_dogru)),
        "sat_wrong_web_right": int(np.sum((~sat_dogru) & web_dogru)),
        "sat_right_web_wrong": int(np.sum(sat_dogru & (~web_dogru))),
        "both_wrong": int(np.sum((~sat_dogru) & (~web_dogru))),
    }
    assert (
        sayilar["both_correct"]
        + sayilar["sat_wrong_web_right"]
        + sayilar["sat_right_web_wrong"]
        + sayilar["both_wrong"]
        == n_test
    )

    # 1) DINOv3-SAT yanlış tahminleri içinde tahmin olasılığı en yüksek ilk 5 örnek
    sat_yanlis_konumlar = np.flatnonzero(~sat_dogru).tolist()
    sat_yanlis_sirali = sorted(
        sat_yanlis_konumlar,
        key=lambda p: (-float(sat_conf[p]), int(test_idx[p])),
    )[: int(top_k_errors)]

    top5_satirlar: list[dict[str, Any]] = []
    for sira, p in enumerate(sat_yanlis_sirali, start=1):
        kanonik_i = int(test_idx[p])
        g_lbl = int(y_true[p])
        s_lbl = int(sat_pred[p])
        w_lbl = int(web_pred[p])
        top5_satirlar.append(
            {
                "rank": int(sira),
                "index": kanonik_i,
                "filename": str(filenames[kanonik_i]),
                "true_label": g_lbl,
                "true_class": str(class_names[g_lbl]),
                "sat_pred_label": s_lbl,
                "sat_pred_class": str(class_names[s_lbl]),
                "sat_pred_prob": float(sat_conf[p]),
                "sat_true_prob": float(sat_true_prob[p]),
                "web_pred_label": w_lbl,
                "web_pred_class": str(class_names[w_lbl]),
                "web_pred_prob": float(web_conf[p]),
                "web_correct": bool(web_dogru[p]),
            }
        )
    top5_df = pd.DataFrame(top5_satirlar, columns=FAILURE_TOP5_COLUMNS)

    # 2) Anlaşmazlık grupları: her gruptan yanılan modelin tahmin olasılığı en yüksek ilk 3 örnek
    sw_konumlar = sorted(
        np.flatnonzero((~sat_dogru) & web_dogru).tolist(),
        key=lambda p: (-float(sat_conf[p]), int(test_idx[p])),
    )[: int(disagreement_k)]
    ws_konumlar = sorted(
        np.flatnonzero(sat_dogru & (~web_dogru)).tolist(),
        key=lambda p: (-float(web_conf[p]), int(test_idx[p])),
    )[: int(disagreement_k)]

    karsilastirma_satirlari: list[dict[str, Any]] = []
    for grup_adi, grup_toplam, secili_konumlar in [
        ("sat_wrong_web_right", sayilar["sat_wrong_web_right"], sw_konumlar),
        ("sat_right_web_wrong", sayilar["sat_right_web_wrong"], ws_konumlar),
    ]:
        for g_sira, p in enumerate(secili_konumlar, start=1):
            kanonik_i = int(test_idx[p])
            g_lbl = int(y_true[p])
            s_lbl = int(sat_pred[p])
            w_lbl = int(web_pred[p])
            karsilastirma_satirlari.append(
                {
                    "group": grup_adi,
                    "group_total_count": int(grup_toplam),
                    "both_correct_count": int(sayilar["both_correct"]),
                    "both_wrong_count": int(sayilar["both_wrong"]),
                    "rank_in_group": int(g_sira),
                    "index": kanonik_i,
                    "filename": str(filenames[kanonik_i]),
                    "true_label": g_lbl,
                    "true_class": str(class_names[g_lbl]),
                    "sat_pred_label": s_lbl,
                    "sat_pred_class": str(class_names[s_lbl]),
                    "sat_pred_prob": float(sat_conf[p]),
                    "web_pred_label": w_lbl,
                    "web_pred_class": str(class_names[w_lbl]),
                    "web_pred_prob": float(web_conf[p]),
                }
            )
    compare_df = pd.DataFrame(karsilastirma_satirlari, columns=FAILURE_COMPARE_COLUMNS)
    return top5_df, compare_df, sayilar


def plot_top5_sat_failures(
    top5_df: pd.DataFrame,
    rgb_uint8: np.ndarray | None,
    fig_path: Path,
    is_kaggle: bool = IS_KAGGLE,
) -> bool:
    """DINOv3-SAT'ın en yüksek olasılıklı yanlış tahminlerini 1xN görsel şeridinde çizer."""
    if _is_valid_png(fig_path):
        print(f"Görsel mevcut, atlandı: {fig_path}")
        return True

    if rgb_uint8 is None:
        if is_kaggle:
            raise RuntimeError(
                "Kaggle ortamında başarısızlık görseli için cache/eurosat_rgb_uint8.npy mevcut olmalıdır!"
            )
        print(
            "BİLGİ: RGB görüntü önbelleği yerel diskte bulunmadığı için en yüksek güvenli 5 hata görseli atlandı; "
            "CSV tablosu üretildi, görsel Kaggle koşusunda çizilecektir."
        )
        return False

    n_ornek = len(top5_df)
    assert n_ornek > 0, "Çizilecek yanlış tahmin bulunamadı."
    fig, eksenler = plt.subplots(1, n_ornek, figsize=(3.15 * n_ornek, 4.1))
    if n_ornek == 1:
        eksenler = [eksenler]

    for i, satir in enumerate(top5_df.to_dict(orient="records")):
        eksen = eksenler[i]
        idx_k = int(satir["index"])
        eksen.imshow(rgb_uint8[idx_k], interpolation="nearest")
        eksen.set_xticks([])
        eksen.set_yticks([])
        sat_yuzde = float(satir["sat_pred_prob"]) * 100.0
        gercek_yuzde = float(satir["sat_true_prob"]) * 100.0
        web_durum = "Doğru" if bool(satir["web_correct"]) else "Yanlış"
        eksen.set_title(
            f"#{int(satir['rank'])} | {satir['filename']}\n"
            f"Gerçek: {satir['true_class']} (%{gercek_yuzde:.1f})\n"
            f"SAT Tahmin: {satir['sat_pred_class']} (%{sat_yuzde:.1f})\n"
            f"Web: {satir['web_pred_class']} ({web_durum})",
            fontsize=8.6,
        )

    fig.suptitle(
        "E1 Başarısızlık Analizi — DINOv3-SAT En Yüksek Olasılıklı Yanlış Tahminler (LP, Tohum 0)",
        fontsize=12,
        y=1.03,
    )
    fig.tight_layout()
    _atomic_save_figure(fig, fig_path)
    print(f"En yüksek güvenli 5 hata görseli kaydedildi: {fig_path}")
    return True


def plot_sat_vs_web_disagreements(
    compare_df: pd.DataFrame,
    rgb_uint8: np.ndarray | None,
    fig_path: Path,
    is_kaggle: bool = IS_KAGGLE,
) -> bool:
    """SAT yanlış/Web doğru ve SAT doğru/Web yanlış gruplarından 3'er örneği 2x3 ızgarada çizer."""
    if _is_valid_png(fig_path):
        print(f"Görsel mevcut, atlandı: {fig_path}")
        return True

    if rgb_uint8 is None:
        if is_kaggle:
            raise RuntimeError(
                "Kaggle ortamında SAT vs Web anlaşmazlık görseli için cache/eurosat_rgb_uint8.npy mevcut olmalıdır!"
            )
        print(
            "BİLGİ: RGB görüntü önbelleği yerel diskte bulunmadığı için SAT vs Web anlaşmazlık görseli atlandı; "
            "CSV tablosu üretildi, görsel Kaggle koşusunda çizilecektir."
        )
        return False

    gruplar = [
        ("sat_wrong_web_right", "DINOv3-SAT Yanlış / DINOv3-Web Doğru"),
        ("sat_right_web_wrong", "DINOv3-SAT Doğru / DINOv3-Web Yanlış"),
    ]
    fig, eksenler = plt.subplots(2, 3, figsize=(11.6, 7.6))

    for r_i, (g_kod, g_baslik) in enumerate(gruplar):
        g_df = compare_df[compare_df["group"] == g_kod].sort_values("rank_in_group")
        kayitlar = g_df.to_dict(orient="records")
        g_toplam = int(kayitlar[0]["group_total_count"]) if len(kayitlar) > 0 else 0

        for c_i in range(3):
            eksen = eksenler[r_i, c_i]
            if c_i >= len(kayitlar):
                eksen.axis("off")
                continue
            satir = kayitlar[c_i]
            eksen.imshow(rgb_uint8[int(satir["index"])], interpolation="nearest")
            eksen.set_xticks([])
            eksen.set_yticks([])
            if c_i == 0:
                eksen.set_ylabel(f"{g_baslik}\n(Toplam: {g_toplam})", fontsize=9.5, fontweight="bold")
            eksen.set_title(
                f"{satir['filename']}\n"
                f"Gerçek: {satir['true_class']}\n"
                f"SAT: {satir['sat_pred_class']} (%{float(satir['sat_pred_prob']) * 100.0:.1f})\n"
                f"Web: {satir['web_pred_class']} (%{float(satir['web_pred_prob']) * 100.0:.1f})",
                fontsize=8.6,
            )

    fig.suptitle(
        "E1 Model Anlaşmazlık Örnekleri — Yanılan Modelin Güveni En Yüksek 3'er Örnek (LP, Tohum 0)",
        fontsize=12,
        y=1.01,
    )
    fig.tight_layout()
    _atomic_save_figure(fig, fig_path)
    print(f"SAT vs Web anlaşmazlık görseli kaydedildi: {fig_path}")
    return True


FAILURE_TOP5_DF: pd.DataFrame | None = None
FAILURE_COMPARE_DF: pd.DataFrame | None = None

if PHASE5_INPUTS_READY and INDEX_DF is not None and RANDOM_TEST_IDX is not None:
    _top5_hazir = False
    _comp_hazir = False
    if FAILURE_TOP5_CSV_PATH.is_file() and FAILURE_COMPARE_CSV_PATH.is_file():
        _aday_t5 = pd.read_csv(FAILURE_TOP5_CSV_PATH)
        _aday_cp = pd.read_csv(FAILURE_COMPARE_CSV_PATH)
        if (
            list(_aday_t5.columns) == FAILURE_TOP5_COLUMNS
            and len(_aday_t5) > 0
            and list(_aday_cp.columns) == FAILURE_COMPARE_COLUMNS
            and len(_aday_cp) > 0
        ):
            FAILURE_TOP5_DF = _aday_t5
            FAILURE_COMPARE_DF = _aday_cp
            _top5_hazir = True
            _comp_hazir = True
            print(f"Başarısızlık analizi tabloları diskten yüklendi: {FAILURE_TOP5_CSV_PATH}")

    if not (_top5_hazir and _comp_hazir):
        FAILURE_TOP5_DF, FAILURE_COMPARE_DF, _mutabakat = analyze_e1_seed0_failures(
            index_df=INDEX_DF,
            random_test_idx=RANDOM_TEST_IDX,
            pred_dir=PREDICTIONS_DIR,
            class_names=CLASS_NAMES,
        )
        _atomic_write_csv(FAILURE_TOP5_DF, FAILURE_TOP5_CSV_PATH)
        _atomic_write_csv(FAILURE_COMPARE_DF, FAILURE_COMPARE_CSV_PATH)
        print(f"Başarısızlık analizi tabloları üretildi: {FAILURE_TOP5_CSV_PATH}, {FAILURE_COMPARE_CSV_PATH}")

    assert FAILURE_TOP5_DF is not None and FAILURE_COMPARE_DF is not None
    _ilk_cp = FAILURE_COMPARE_DF.iloc[0]
    _sw_adet = int(
        FAILURE_COMPARE_DF[FAILURE_COMPARE_DF["group"] == "sat_wrong_web_right"]["group_total_count"].iloc[0]
    ) if (FAILURE_COMPARE_DF["group"] == "sat_wrong_web_right").any() else 0
    _ws_adet = int(
        FAILURE_COMPARE_DF[FAILURE_COMPARE_DF["group"] == "sat_right_web_wrong"]["group_total_count"].iloc[0]
    ) if (FAILURE_COMPARE_DF["group"] == "sat_right_web_wrong").any() else 0

    print(
        "\n=== E1 (LP, Tohum 0) DINOv3-SAT vs. DINOv3-Web Mutabakat Özeti ===\n"
        f"  İkisi de doğru           : {int(_ilk_cp['both_correct_count'])}\n"
        f"  SAT yanlış / Web doğru   : {_sw_adet}\n"
        f"  SAT doğru  / Web yanlış  : {_ws_adet}\n"
        f"  İkisi de yanlış          : {int(_ilk_cp['both_wrong_count'])}"
    )
    print("\n=== DINOv3-SAT En Yüksek Olasılıklı 5 Yanlış Tahmin (E1, LP, Tohum 0) ===")
    print(FAILURE_TOP5_DF.to_string(index=False))

    plot_top5_sat_failures(FAILURE_TOP5_DF, RGB_UINT8, FAILURE_TOP5_FIG_PATH, is_kaggle=IS_KAGGLE)
    plot_sat_vs_web_disagreements(FAILURE_COMPARE_DF, RGB_UINT8, FAILURE_COMPARE_FIG_PATH, is_kaggle=IS_KAGGLE)

# %% [markdown]
# ## 9. Birim testleri
#
# Veri sızıntısını, şekil/normalizasyon hatalarını ve istatistiksel hesaplama sapmalarını otomatik yakalamak amacıyla bu bölümde `PROTOCOL.md` Bölüm 11 kapsamındaki bütün doğrulamalar `assert` ifadeleriyle çalıştırılır. İlk hücre (**`9.1`**) GPU, ağ bağlantısı veya büyük veri dosyası gerektirmeden her ortamda çalışan **30 grupluk sentetik birim testini** (veri bölmeleri, ön işleme, token havuzlama, ResNet-18, L-BFGS/kNN, vektörel bootstrap, Haversine, Patch-PCA, Demo LP kaydet-yükle döngüsü, keyfi boyutlu demo görüntüsü, ortam kaydı şeması ve demo özniteliği ↔ Faz 2 kosinüs tutarlılık eşiği) yürütür. İkinci hücre (**`9.2`**) diskte mevcut olan gerçek Faz 1–6 çıktılarının (`splits/`, `features/`, `runs.csv`, `predictions/`, `summary.csv`, `bootstrap.csv`, `hypothesis_decisions.csv`, `environment.json` ve varsa `results/demo/*.npz`) protokol değişmezlerine tam uyumunu denetler. Herhangi bir koşul ihlal edildiğinde sessizce devam edilmez; çalışma açık bir doğrulama hatasıyla durur (`PROTOCOL.md` Bölüm 0.2).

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

    # 10) ResNet-18 mimari şekli ve trainable_params == total_params == 11.181.642 kontrolü
    rn_model = create_resnet18_classifier(num_classes=10, pretrained=False)
    rn_cikti = rn_model(torch.zeros((4, 3, 224, 224), dtype=torch.float32))
    assert rn_cikti.shape == (4, 10) and rn_cikti.dtype == torch.float32
    rn_toplam = sum(p.numel() for p in rn_model.parameters())
    rn_egitilebilir = sum(p.numel() for p in rn_model.parameters() if p.requires_grad)
    assert rn_toplam == rn_egitilebilir == RESNET_EXPECTED_PARAMS
    del rn_model, rn_cikti

    # 11) Görüntü başına bağımsız veri artırma: şekil, 8 dik açı izometrisi (D4 grubu) ve batch içi çeşitlilik
    asimetrik_ornek = torch.arange(3 * 8 * 8, dtype=torch.float32).reshape(1, 3, 8, 8)
    # D4 dihedral grubunun 8 tekil izometrisi (hflip x {0, 90, 180, 270}; vflip = hflip + 180° bu 8'linin içindedir)
    gecerli_izometriler: list[torch.Tensor] = []
    for hf in (False, True):
        baz_t = torch.flip(asimetrik_ornek, dims=[3]) if hf else asimetrik_ornek.clone()
        for rk in range(4):
            gecerli_izometriler.append(torch.rot90(baz_t, k=rk, dims=[2, 3]).squeeze(0))
    assert len(gecerli_izometriler) == 8
    for idx_i in range(8):
        for idx_j in range(idx_i + 1, 8):
            assert not torch.equal(gecerli_izometriler[idx_i], gecerli_izometriler[idx_j])

    yigin_64 = asimetrik_ornek.repeat(64, 1, 1, 1)
    etiket_64 = np.arange(64, dtype=np.int64)
    etiket_kopya = etiket_64.copy()
    aug_test_gen = torch.Generator(device="cpu").manual_seed(2026)
    artirilmis_64 = augment_satellite_batch(yigin_64, aug_test_gen)
    assert artirilmis_64.shape == (64, 3, 8, 8) and artirilmis_64.dtype == torch.float32
    assert np.array_equal(etiket_64, etiket_kopya), "Veri artırma etiketleri değiştirmemelidir!"

    gorulen_simetriler: set[int] = set()
    for ornek_i in range(64):
        eslesen_simetriler = [
            sim_id
            for sim_id, referans in enumerate(gecerli_izometriler)
            if torch.equal(artirilmis_64[ornek_i], referans)
        ]
        assert len(eslesen_simetriler) == 1, (
            "Üretilen dönüşüm 4 dik açı döndürmesi + yatay/dikey çevirme kümesinin dışına çıktı!"
        )
        gorulen_simetriler.add(eslesen_simetriler[0])
    assert len(gorulen_simetriler) >= 4, (
        f"Batch içinde görüntü başına bağımsız dönüşüm uygulanmadı (farklı dönüşüm sayısı={len(gorulen_simetriler)})!"
    )

    # 12) CPU determinizm testi: aynı seed ile iki kısa ResNet-18 eğitimi birebir aynı kayıp dizisini verir
    rng_rn = np.random.default_rng(99)
    kucuk_img_224 = rng_rn.integers(0, 256, size=(12, 224, 224, 3), dtype=np.uint8)
    kucuk_etiketler = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1], dtype=np.int64)
    k_tr = np.arange(0, 8, dtype=np.int64)
    k_va = np.array([8, 9], dtype=np.int64)
    k_te = np.array([10, 11], dtype=np.int64)

    satir_d1, gecmis_d1, olasilik_d1 = train_resnet18_single_run(
        shots="1",
        seed=3,
        images_224_uint8=kucuk_img_224,
        all_labels=kucuk_etiketler,
        train_idx=k_tr,
        val_idx=k_va,
        test_idx=k_te,
        device=torch.device("cpu"),
        pretrained=False,
        num_classes=10,
        batch_size=4,
        fewshot_steps=4,
        eval_every_steps=2,
    )
    satir_d2, gecmis_d2, olasilik_d2 = train_resnet18_single_run(
        shots="1",
        seed=3,
        images_224_uint8=kucuk_img_224,
        all_labels=kucuk_etiketler,
        train_idx=k_tr,
        val_idx=k_va,
        test_idx=k_te,
        device=torch.device("cpu"),
        pretrained=False,
        num_classes=10,
        batch_size=4,
        fewshot_steps=4,
        eval_every_steps=2,
    )
    _, gecmis_farkli, _ = train_resnet18_single_run(
        shots="1",
        seed=4,
        images_224_uint8=kucuk_img_224,
        all_labels=kucuk_etiketler,
        train_idx=k_tr,
        val_idx=k_va,
        test_idx=k_te,
        device=torch.device("cpu"),
        pretrained=False,
        num_classes=10,
        batch_size=4,
        fewshot_steps=4,
        eval_every_steps=2,
    )
    assert gecmis_d1["step_or_epoch"].tolist() == [2, 4], "0. adımda doğrulama yapılmamalıdır!"
    assert np.allclose(gecmis_d1["train_loss"], gecmis_d2["train_loss"], atol=1e-6), (
        "Aynı seed ile eğitim kayıp dizisi deterministik değil!"
    )
    assert np.allclose(gecmis_d1["val_loss"], gecmis_d2["val_loss"], atol=1e-6), (
        "Aynı seed ile doğrulama kayıp dizisi deterministik değil!"
    )
    assert np.allclose(olasilik_d1, olasilik_d2, atol=1e-6)
    assert not np.allclose(gecmis_d1["train_loss"], gecmis_farkli["train_loss"], atol=1e-6)
    assert satir_d1["feature_dim"] == 512 and pd.isna(satir_d1["converged"])
    assert 0.0 <= satir_d1["test_acc"] <= 1.0

    # 13) Few-shot eğitim kümesinin splits/fewshot_random_seed{s}.json ile birebir eşleşmesi
    sahte_rnd_splits = {0: {"train": np.array([10, 20, 30], dtype=np.int64), "val": np.array([40], dtype=np.int64)}}
    sahte_fs_splits = {0: {"1": np.array([10], dtype=np.int64), "5": np.array([10, 20], dtype=np.int64)}}
    assert np.array_equal(get_resnet_train_indices("all", 0, sahte_rnd_splits, sahte_fs_splits), np.array([10, 20, 30]))
    assert np.array_equal(get_resnet_train_indices("5", 0, sahte_rnd_splits, sahte_fs_splits), np.array([10, 20]))

    if RANDOM_SPLITS and FEWSHOT_RANDOM:
        for s_kontrol in RESNET_SEEDS:
            disk_rnd_tr = np.asarray(
                json.loads((SPLITS_DIR / f"random_seed{s_kontrol}.json").read_text(encoding="utf-8"))["train"],
                dtype=np.int64,
            )
            assert np.array_equal(
                get_resnet_train_indices("all", s_kontrol, RANDOM_SPLITS, FEWSHOT_RANDOM),
                disk_rnd_tr,
            )
            disk_fs = json.loads(
                (SPLITS_DIR / f"fewshot_random_seed{s_kontrol}.json").read_text(encoding="utf-8")
            )
            for k_str in ("1", "5", "10", "100"):
                assert np.array_equal(
                    get_resnet_train_indices(k_str, s_kontrol, RANDOM_SPLITS, FEWSHOT_RANDOM),
                    np.asarray(disk_fs[k_str], dtype=np.int64),
                ), f"Seed {s_kontrol}, K={k_str} eğitim seti fewshot JSON ile eşleşmiyor!"

    # 14) ResNet-18 koşu bazlı devam ettirme (resume), yarım koşu temizliği ve diğer run_id'leri koruma testi
    calisan_run_idler: list[str] = []

    def _sahte_rn_egitim(
        shots: str,
        seed: int,
        images_224_uint8: np.ndarray,
        all_labels: np.ndarray,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        test_idx: np.ndarray,
        device: torch.device,
        pretrained: bool = True,
        num_classes: int = 10,
        **_: Any,
    ) -> tuple[dict[str, Any], pd.DataFrame, np.ndarray]:
        rid = make_run_id("resnet18", 224, "random", str(shots), "finetune", int(seed))
        calisan_run_idler.append(rid)
        n_te = len(test_idx)
        olasilik = np.full((n_te, num_classes), 1.0 / num_classes, dtype=np.float32)
        birim = "epoch" if str(shots) == "all" else "step"
        adimlar = [1, 2] if str(shots) == "all" else [50, 100]
        hist = pd.DataFrame(
            [
                {
                    "run_id": rid,
                    "shots": str(shots),
                    "seed": int(seed),
                    "unit": birim,
                    "step_or_epoch": st,
                    "train_loss": 0.5,
                    "train_acc": 0.8,
                    "val_loss": 0.4,
                    "val_acc": 0.85,
                    "is_best": bool(st == adimlar[-1]),
                }
                for st in adimlar
            ],
            columns=RESNET_HISTORY_COLUMNS,
        )
        satir = {
            "run_id": rid,
            "experiment": "E1" if str(shots) == "all" else "E2",
            "split": "random",
            "model": "resnet18",
            "resolution": 224,
            "shots": str(shots),
            "classifier": "finetune",
            "seed": int(seed),
            "hparam_name": "best_epoch" if str(shots) == "all" else "best_step",
            "hparam_value": adimlar[-1],
            "n_train": len(train_idx),
            "feature_dim": 512,
            "val_acc": 0.85,
            "test_acc": 0.84,
            "test_macro_f1": 0.83,
            "train_time_s": 1.2,
            "infer_time_s": 0.1,
            "converged": np.nan,
        }
        return satir, hist, olasilik

    with tempfile.TemporaryDirectory() as rn_tmp_str:
        rn_tmp = Path(rn_tmp_str)
        t_runs_csv = rn_tmp / "runs.csv"
        t_hist_csv = rn_tmp / "resnet_history.csv"
        t_pred_dir = rn_tmp / "predictions"
        t_comp_csv = rn_tmp / "complexity.csv"
        t_fig_png = rn_tmp / "egri.png"

        kucuk_gorevler = [
            {
                "run_id": make_run_id("resnet18", 224, "random", "all", "finetune", 0),
                "shots": "all",
                "seed": 0,
                "expected_hist_len": 2,
            },
            {
                "run_id": make_run_id("resnet18", 224, "random", "1", "finetune", 0),
                "shots": "1",
                "seed": 0,
                "expected_hist_len": 2,
            },
            {
                "run_id": make_run_id("resnet18", 224, "random", "1", "finetune", 1),
                "shots": "1",
                "seed": 1,
                "expected_hist_len": 2,
            },
        ]

        sahte_idx_df = pd.DataFrame({"index": np.arange(12), "label": kucuk_etiketler})
        sahte_r_splits = {
            0: {"train": np.arange(0, 8, dtype=np.int64), "val": np.array([8, 9], dtype=np.int64)},
            1: {"train": np.arange(0, 8, dtype=np.int64), "val": np.array([8, 9], dtype=np.int64)},
        }
        sahte_fs_map = {
            0: {"1": np.array([0, 1, 2, 3], dtype=np.int64)},
            1: {"1": np.array([4, 5, 6, 7], dtype=np.int64)},
        }
        sahte_test_idx = np.array([10, 11], dtype=np.int64)

        # Başka bir modele (Faz 4 LP) ait satır runs.csv'ye önceden konur -> kesinlikle korunmalıdır
        faz4_satir = {
            "run_id": "dinov3_sat_r224_random_kall_lp_s0",
            "experiment": "E1",
            "split": "random",
            "model": "dinov3_sat",
            "resolution": 224,
            "shots": "all",
            "classifier": "lp",
            "seed": 0,
            "hparam_name": "lambda",
            "hparam_value": 1e-3,
            "n_train": 18900,
            "feature_dim": 2048,
            "val_acc": 0.98,
            "test_acc": 0.98,
            "test_macro_f1": 0.98,
            "train_time_s": 0.5,
            "infer_time_s": 0.01,
            "converged": True,
        }
        pd.DataFrame([faz4_satir], columns=RUNS_COLUMNS).to_csv(t_runs_csv, index=False)

        # 1. görev eksiksiz kaydedilir
        tam_satir, tam_hist, tam_prob = _sahte_rn_egitim(
            "all", 0, kucuk_img_224, kucuk_etiketler, sahte_r_splits[0]["train"], sahte_r_splits[0]["val"], sahte_test_idx, torch.device("cpu")
        )
        save_resnet_run_outputs(tam_satir, tam_hist, tam_prob, t_runs_csv, t_hist_csv, t_pred_dir)

        # 2. görev YARIM/TUTARSIZ bırakılır: history yazılmış ama predictions/.npy yok!
        _, yarim_hist, _ = _sahte_rn_egitim(
            "1", 0, kucuk_img_224, kucuk_etiketler, sahte_fs_map[0]["1"], sahte_r_splits[0]["val"], sahte_test_idx, torch.device("cpu")
        )
        pd.concat([pd.read_csv(t_hist_csv, dtype={"shots": str}), yarim_hist], ignore_index=True).to_csv(
            t_hist_csv, index=False
        )
        calisan_run_idler.clear()

        with (
            patch.dict(
                globals(),
                {
                    "train_resnet18_single_run": _sahte_rn_egitim,
                    "measure_resnet18_complexity": lambda **_: pd.DataFrame(columns=COMPLEXITY_COLUMNS),
                    "prepare_uint8_224_ram_cache": lambda arr, **_: np.zeros((len(arr), 224, 224, 3), dtype=np.uint8),
                },
            ),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "empty_cache", return_value=None),
            contextlib.redirect_stdout(_io.StringIO()),
        ):
            # İlk devam ettirme: yalnızca yarım görev (1, s0) ve eksik görev (1, s1) çalışmalıdır
            r_tamam_1, r_df_1, h_df_1 = run_resnet18_baseline_suite(
                rgb_uint8=np.zeros((12, 64, 64, 3), dtype=np.uint8),
                index_df=sahte_idx_df,
                random_test_idx=sahte_test_idx,
                random_splits=sahte_r_splits,
                fewshot_random=sahte_fs_map,
                runs_csv_path=t_runs_csv,
                hist_csv_path=t_hist_csv,
                pred_dir=t_pred_dir,
                complexity_csv_path=t_comp_csv,
                curve_fig_path=t_fig_png,
                run_specs=kucuk_gorevler,
            )
            assert r_tamam_1 is True and r_df_1 is not None and h_df_1 is not None
            assert calisan_run_idler == [
                kucuk_gorevler[1]["run_id"],
                kucuk_gorevler[2]["run_id"],
            ], f"Yalnızca yarım ve eksik koşular çalışmalıydı: {calisan_run_idler}"
            assert len(r_df_1) == 4, f"Faz 4 satırı + 3 ResNet satırı = 4 olmalıydı: {len(r_df_1)}"
            assert "dinov3_sat_r224_random_kall_lp_s0" in set(r_df_1["run_id"].tolist())
            assert len(h_df_1) == 6, f"Yarım koşunun eski history satırları temizlenip toplam 6 satır olmalıydı: {len(h_df_1)}"

            # İkinci çalıştırma: tamamı bittiği için hiçbir koşu çalışmamalıdır
            calisan_run_idler.clear()
            r_tamam_2, _, _ = run_resnet18_baseline_suite(
                rgb_uint8=None,
                index_df=sahte_idx_df,
                random_test_idx=sahte_test_idx,
                random_splits=sahte_r_splits,
                fewshot_random=sahte_fs_map,
                runs_csv_path=t_runs_csv,
                hist_csv_path=t_hist_csv,
                pred_dir=t_pred_dir,
                complexity_csv_path=t_comp_csv,
                curve_fig_path=t_fig_png,
                run_specs=kucuk_gorevler,
            )
            assert r_tamam_2 is True and calisan_run_idler == []

    # 15) Faz 4 deney matrisi: 580 benzersiz koşu (60 E1 + 240 E2 + 160 E3 + 120 E4) ve ResNet ayrıklığı
    faz4_gorevler = build_frozen_experiment_specs()
    assert len(faz4_gorevler) == EXPECTED_FROZEN_RUN_COUNT == 580, (
        f"Faz 4 koşu sayısı 580 olmalıydı, alınan: {len(faz4_gorevler)}"
    )
    faz4_idler = {g["run_id"] for g in faz4_gorevler}
    assert len(faz4_idler) == 580, "Faz 4 run_id değerleri benzersiz değil!"
    rn_idler = {g["run_id"] for g in build_resnet_run_specs()}
    assert len(faz4_idler & rn_idler) == 0, "Faz 4 ve Faz 3 run_id kümeleri çakışıyor!"
    exp_sayilari = pd.Series([g["experiment"] for g in faz4_gorevler]).value_counts().to_dict()
    assert exp_sayilari == {"E2": 240, "E3": 160, "E4": 120, "E1": 60}, (
        f"Deney dağılımı beklenenle uyuşmuyor: {exp_sayilari}"
    )

    # 16) PyTorch L-BFGS LP ile scikit-learn LogisticRegression (C = 1/(lambda*n)) doğruluk farkı <= 1 puan (PROTOCOL.md 5.1, 11)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    rng_lp = np.random.default_rng(2026)
    n_lp_tr, n_lp_te, d_lp, c_lp = 2000, 500, 64, 10
    merkezler = rng_lp.normal(0.0, 1.2, size=(c_lp, d_lp)).astype(np.float32)
    y_lp_tr_np = rng_lp.integers(0, c_lp, size=n_lp_tr, dtype=np.int64)
    y_lp_te_np = rng_lp.integers(0, c_lp, size=n_lp_te, dtype=np.int64)
    x_lp_tr_np = merkezler[y_lp_tr_np] + rng_lp.normal(0.0, 1.5, size=(n_lp_tr, d_lp)).astype(np.float32)
    x_lp_te_np = merkezler[y_lp_te_np] + rng_lp.normal(0.0, 1.5, size=(n_lp_te, d_lp)).astype(np.float32)

    x_lp_tr_std, x_lp_te_std, _, _, _ = standardize_from_train(
        torch.from_numpy(x_lp_tr_np),
        torch.from_numpy(x_lp_te_np),
    )
    sk_scaler = StandardScaler()
    sk_tr_std = sk_scaler.fit_transform(x_lp_tr_np)
    sk_te_std = sk_scaler.transform(x_lp_te_np)
    assert np.allclose(x_lp_tr_std.numpy(), sk_tr_std, atol=1e-5), "ddof=0 standartlaştırma StandardScaler ile uyuşmuyor!"

    lam_test = 1e-3
    pt_lp = fit_linear_probe_lbfgs(
        x_train_std=x_lp_tr_std,
        y_train=torch.from_numpy(y_lp_tr_np),
        reg_lambda=lam_test,
        num_classes=c_lp,
        max_iter=1000,
    )
    assert pt_lp["converged"] is True
    with torch.no_grad():
        pt_preds = (x_lp_te_std @ pt_lp["W"].t() + pt_lp["b"]).argmax(dim=1).numpy()
    pt_acc = float((pt_preds == y_lp_te_np).mean())

    sk_clf = LogisticRegression(
        C=1.0 / (lam_test * n_lp_tr),
        solver="lbfgs",
        max_iter=1000,
    )
    sk_clf.fit(sk_tr_std, y_lp_tr_np)
    sk_acc = float((sk_clf.predict(sk_te_std) == y_lp_te_np).mean())
    assert abs(pt_acc - sk_acc) <= 0.01, (
        f"PyTorch LP ({pt_acc:.4f}) ve scikit-learn LP ({sk_acc:.4f}) farkı > 1 puan!"
    )

    # 17) LP sızıntısız standartlaştırma, std=0 -> 1 ve lambda eşitlik kırma (büyük lambda seçimi)
    x_tr_sabit = torch.tensor([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]], dtype=torch.float32)
    x_va_normal = torch.tensor([[2.0, 5.0]], dtype=torch.float32)
    x_va_uc = torch.tensor([[1e9, -1e9]], dtype=torch.float32)
    tr_n1, _, _, m1, s1 = standardize_from_train(x_tr_sabit, x_va_normal)
    tr_n2, va_n2, _, m2, s2 = standardize_from_train(x_tr_sabit, x_va_uc)
    assert torch.equal(m1, m2) and torch.equal(s1, s2) and torch.equal(tr_n1, tr_n2), (
        "Doğrulama kümesi eğitim standartlaştırma istatistiklerine sızdı!"
    )
    assert float(s1[0, 1].item()) == 1.0 and torch.all(tr_n1[:, 1] == 0.0) and bool(torch.isfinite(va_n2).all())

    secilen_lam_esit = select_best_lambda_candidate(
        [
            {"lambda": 1e-4, "val_correct": 80, "val_acc": 0.80},
            {"lambda": 1e-1, "val_correct": 80, "val_acc": 0.80},
            {"lambda": 1.0, "val_correct": 79, "val_acc": 0.79},
        ]
    )
    assert secilen_lam_esit["lambda"] == 1e-1, "Eşit doğrulukta büyük lambda seçilmedi!"

    # 18) kNN öz-sorgu (k=1), k <= K kısıtı, en yakın komşu eşitlik kırma ve küçük k seçimi (PROTOCOL.md 5.2, 11)
    assert get_allowed_knn_ks("1") == [1]
    assert get_allowed_knn_ks("5") == [1, 3, 5]
    assert get_allowed_knn_ks("10") == [1, 3, 5, 10]
    assert get_allowed_knn_ks("100") == [1, 3, 5, 10, 20, 50]
    assert get_allowed_knn_ks("all") == [1, 3, 5, 10, 20, 50]

    x_knn_egitim = F.normalize(torch.randn((30, 16), dtype=torch.float32), p=2.0, dim=1)
    y_knn_egitim = torch.arange(30, dtype=torch.long) % 10
    oz_benzerlik = x_knn_egitim @ x_knn_egitim.t()
    oz_tahmin = knn_cosine_vote_predict(oz_benzerlik, y_knn_egitim, k=1, num_classes=10)
    assert torch.equal(oz_tahmin, y_knn_egitim), "kNN (k=1) eğitim noktası sorgulandığında kendi sınıfını vermedi!"

    # k=4 eşit oy testi: Sınıf 7 iki oy [0.96, 0.55] (toplam=1.51, maks=0.96); Sınıf 2 iki oy [0.89, 0.88] (toplam=1.77, maks=0.89)
    # En yakın komşusu daha benzer olan Sınıf 7 (0.96 > 0.89) kazanmalıdır!
    esitlik_sim = torch.tensor([[0.96, 0.89, 0.88, 0.55, 0.10]], dtype=torch.float32)
    esitlik_etiket = torch.tensor([7, 2, 2, 7, 0], dtype=torch.long)
    esitlik_tahmin = knn_cosine_vote_predict(esitlik_sim, esitlik_etiket, k=4, num_classes=10)
    assert int(esitlik_tahmin.item()) == 7, (
        f"kNN eşit oy kırma hatası: beklenen=7, alınan={int(esitlik_tahmin.item())}"
    )

    secilen_k_esit = select_best_k_candidate(
        [
            {"k": 3, "val_correct": 90, "val_acc": 0.90},
            {"k": 10, "val_correct": 90, "val_acc": 0.90},
            {"k": 1, "val_correct": 88, "val_acc": 0.88},
        ]
    )
    assert secilen_k_esit["k"] == 3, "Eşit doğrulukta küçük k seçilmedi!"

    # 19) Coğrafi bölme excluded dışlama kontrolü
    tr_g, va_g, te_g = get_split_and_fewshot_indices(
        split="geo",
        shots="all",
        seed=0,
        random_test_idx=np.array([0], dtype=np.int64),
        random_splits={0: {"train": np.array([1], dtype=np.int64), "val": np.array([2], dtype=np.int64)}},
        geo_test_info={"test": np.array([6, 7], dtype=np.int64), "excluded": np.array([4, 5], dtype=np.int64)},
        geo_splits={0: {"train": np.array([0, 1], dtype=np.int64), "val": np.array([2, 3], dtype=np.int64)}},
        fewshot_random={0: {"1": np.array([1], dtype=np.int64)}},
        fewshot_geo={0: {"1": np.array([0], dtype=np.int64)}},
    )
    assert set(tr_g.tolist()).isdisjoint({4, 5}) and set(va_g.tolist()).isdisjoint({4, 5}) and set(te_g.tolist()).isdisjoint({4, 5})

    # 20) Faz 4 grup bazlı resume, lp_convergence 7-satır kontrolü, ResNet koruma ve complexity.csv 224px testi
    with tempfile.TemporaryDirectory() as f4_tmp_str:
        f4_tmp = Path(f4_tmp_str)
        f4_feat = f4_tmp / "features"
        f4_feat.mkdir(parents=True, exist_ok=True)
        f4_runs = f4_tmp / "runs.csv"
        f4_conv = f4_tmp / "lp_convergence.csv"
        f4_pred = f4_tmp / "predictions"
        f4_comp = f4_tmp / "complexity.csv"

        rng_f4 = np.random.default_rng(123)
        np.save(f4_feat / "dinov3_sat_224.npy", rng_f4.normal(size=(70, 2048)).astype(np.float32))
        np.save(f4_feat / "dinov3_sat_64.npy", rng_f4.normal(size=(70, 2048)).astype(np.float32))

        pd.DataFrame(
            [
                {
                    "model": "dinov3_sat",
                    "resolution": 64,
                    "total_params": 303129600,
                    "trainable_params": 0,
                    "flops_per_image": 100,
                    "throughput_img_per_s": 250.0,
                    "feature_extract_time_s": 10.0,
                    "lp_train_time_s": np.nan,
                    "lp_infer_time_s": np.nan,
                    "knn_train_time_s": np.nan,
                    "knn_infer_time_s": np.nan,
                },
                {
                    "model": "dinov3_sat",
                    "resolution": 224,
                    "total_params": 303129600,
                    "trainable_params": 0,
                    "flops_per_image": 400,
                    "throughput_img_per_s": 23.0,
                    "feature_extract_time_s": 40.0,
                    "lp_train_time_s": np.nan,
                    "lp_infer_time_s": np.nan,
                    "knn_train_time_s": np.nan,
                    "knn_infer_time_s": np.nan,
                },
                {
                    "model": "resnet18",
                    "resolution": 224,
                    "total_params": RESNET_EXPECTED_PARAMS,
                    "trainable_params": RESNET_EXPECTED_PARAMS,
                    "flops_per_image": 50,
                    "throughput_img_per_s": 660.0,
                    "feature_extract_time_s": np.nan,
                    "lp_train_time_s": np.nan,
                    "lp_infer_time_s": np.nan,
                    "knn_train_time_s": np.nan,
                    "knn_infer_time_s": np.nan,
                },
            ],
            columns=COMPLEXITY_COLUMNS,
        ).to_csv(f4_comp, index=False)

        # Önceden mevcut ResNet satırı + 1 tam LP koşusu + 1 yarım LP koşusu (lp_convergence 5 satırda kalmış!)
        rid_rn = make_run_id("resnet18", 224, "random", "all", "finetune", 0)
        rid_lp0 = make_run_id("dinov3_sat", 224, "random", "all", "lp", 0)
        rid_lp1 = make_run_id("dinov3_sat", 224, "random", "all", "lp", 1)
        rid_knn0 = make_run_id("dinov3_sat", 224, "random", "all", "knn", 0)
        rid_geo_knn0 = make_run_id("dinov3_sat", 224, "geo", "all", "knn", 0)

        f4_mini_specs = [
            {"run_id": rid_lp0, "experiment": "E1", "model": "dinov3_sat", "resolution": 224, "split": "random", "shots": "all", "classifier": "lp", "seed": 0, "feature_dim": 2048},
            {"run_id": rid_lp1, "experiment": "E1", "model": "dinov3_sat", "resolution": 224, "split": "random", "shots": "all", "classifier": "lp", "seed": 1, "feature_dim": 2048},
            {"run_id": rid_knn0, "experiment": "E1", "model": "dinov3_sat", "resolution": 224, "split": "random", "shots": "all", "classifier": "knn", "seed": 0, "feature_dim": 2048},
            {"run_id": rid_geo_knn0, "experiment": "E4", "model": "dinov3_sat", "resolution": 224, "split": "geo", "shots": "all", "classifier": "knn", "seed": 0, "feature_dim": 2048},
        ]

        save_single_prediction_atomic(np.full((4, 10), 0.1, dtype=np.float32), f4_pred / f"{rid_lp0}.npy")
        save_single_prediction_atomic(np.full((4, 10), 0.1, dtype=np.float32), f4_pred / f"{rid_lp1}.npy")
        pd.DataFrame(
            [
                {"run_id": rid_rn, "experiment": "E1", "split": "random", "model": "resnet18", "resolution": 224, "shots": "all", "classifier": "finetune", "seed": 0, "hparam_name": "best_epoch", "hparam_value": 7, "n_train": 10, "feature_dim": 512, "val_acc": 0.9, "test_acc": 0.9, "test_macro_f1": 0.9, "train_time_s": 10.0, "infer_time_s": 0.5, "converged": np.nan},
                {"run_id": rid_lp0, "experiment": "E1", "split": "random", "model": "dinov3_sat", "resolution": 224, "shots": "all", "classifier": "lp", "seed": 0, "hparam_name": "lambda", "hparam_value": 1e-2, "n_train": 10, "feature_dim": 2048, "val_acc": 0.95, "test_acc": 0.95, "test_macro_f1": 0.95, "train_time_s": 1.1, "infer_time_s": 0.02, "converged": True},
                {"run_id": rid_lp1, "experiment": "E1", "split": "random", "model": "dinov3_sat", "resolution": 224, "shots": "all", "classifier": "lp", "seed": 1, "hparam_name": "lambda", "hparam_value": 1e-2, "n_train": 10, "feature_dim": 2048, "val_acc": 0.91, "test_acc": 0.91, "test_macro_f1": 0.91, "train_time_s": 1.1, "infer_time_s": 0.02, "converged": True},
            ],
            columns=RUNS_COLUMNS,
        ).to_csv(f4_runs, index=False)

        # rid_lp0 için tam 7 satır, rid_lp1 için eksik 5 satır -> rid_lp1 tutarsız sayılıp yeniden çalışmalı!
        conv_test_satirlar = [
            {"run_id": rid_lp0, "lambda": lam, "val_acc": 0.9, "n_iter": 10, "func_evals": 12, "final_loss": 0.2, "converged": True, "selected": (i == 0)}
            for i, lam in enumerate(LP_LAMBDA_GRID)
        ] + [
            {"run_id": rid_lp1, "lambda": lam, "val_acc": 0.9, "n_iter": 10, "func_evals": 12, "final_loss": 0.2, "converged": True, "selected": (i == 0)}
            for i, lam in enumerate(LP_LAMBDA_GRID[:5])
        ]
        pd.DataFrame(conv_test_satirlar, columns=LP_CONVERGENCE_COLUMNS).to_csv(f4_conv, index=False)

        f4_idx_df = pd.DataFrame({"index": np.arange(70), "label": np.arange(70) % 10})
        f4_r_test = np.array([66, 67, 68, 69], dtype=np.int64)  # N_random_test = 4
        f4_r_splits = {
            0: {"train": np.arange(0, 60, dtype=np.int64), "val": np.arange(60, 66, dtype=np.int64)},
            1: {"train": np.arange(0, 60, dtype=np.int64), "val": np.arange(60, 66, dtype=np.int64)},
        }
        f4_g_test = {"test": np.array([65, 66, 67, 68, 69], dtype=np.int64), "excluded": np.array([], dtype=np.int64)}  # N_geo_test = 5
        f4_g_splits = {0: {"train": np.arange(0, 60, dtype=np.int64), "val": np.arange(60, 65, dtype=np.int64)}}

        lp_cagri_idleri: list[str] = []
        gercek_lp_ara = run_linear_probe_search

        def _izlenen_lp_ara(run_id: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
            lp_cagri_idleri.append(run_id)
            return gercek_lp_ara(run_id, *args, **kwargs)

        gercek_torch_device = torch.device
        with (
            patch.dict(globals(), {"run_linear_probe_search": _izlenen_lp_ara}),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "empty_cache", return_value=None),
            patch.object(torch.cuda, "synchronize", return_value=None),
            patch.object(torch, "device", side_effect=lambda d: gercek_torch_device("cpu")),
            contextlib.redirect_stdout(_io.StringIO()),
            contextlib.redirect_stderr(_io.StringIO()),
        ):
            f4_ok_1, f4_r_df, f4_c_df = run_frozen_experiments_suite(
                features_dir=f4_feat,
                index_df=f4_idx_df,
                random_test_idx=f4_r_test,
                random_splits=f4_r_splits,
                geo_test_info=f4_g_test,
                geo_splits=f4_g_splits,
                fewshot_random={0: {"1": np.array([0], dtype=np.int64)}, 1: {"1": np.array([0], dtype=np.int64)}},
                fewshot_geo={0: {"1": np.array([0], dtype=np.int64)}},
                runs_csv_path=f4_runs,
                lp_conv_csv_path=f4_conv,
                pred_dir=f4_pred,
                complexity_csv_path=f4_comp,
                experiment_specs=f4_mini_specs,
                expected_feature_rows=70,
            )
            assert f4_ok_1 is True and f4_r_df is not None and f4_c_df is not None
            assert lp_cagri_idleri == [rid_lp1], f"Tam olan lp0 atlanıp yalnızca yarım lp1 çalışmalıydı: {lp_cagri_idleri}"
            assert len(f4_r_df) == 5 and rid_rn in set(f4_r_df["run_id"].tolist())
            assert len(f4_c_df) == 14, f"lp_convergence 2x7=14 satır olmalıydı: {len(f4_c_df)}"
            assert validate_knn_predictions_file(f4_pred / f"{rid_knn0}.npy", expected_rows=4, num_classes=10)
            assert validate_knn_predictions_file(f4_pred / f"{rid_geo_knn0}.npy", expected_rows=5, num_classes=10)

            guncel_comp = pd.read_csv(f4_comp)
            sat224 = guncel_comp[(guncel_comp["model"] == "dinov3_sat") & (guncel_comp["resolution"] == 224)].iloc[0]
            sat64 = guncel_comp[(guncel_comp["model"] == "dinov3_sat") & (guncel_comp["resolution"] == 64)].iloc[0]
            rn224 = guncel_comp[(guncel_comp["model"] == "resnet18") & (guncel_comp["resolution"] == 224)].iloc[0]
            assert pd.notna(sat224["lp_train_time_s"]) and pd.notna(sat224["knn_train_time_s"])
            assert pd.isna(sat64["lp_train_time_s"]) and pd.isna(rn224["lp_train_time_s"])

            # İkinci çalıştırma: tamamı diskte olduğu için 0 koşu çalışmalıdır
            lp_cagri_idleri.clear()
            f4_ok_2, _, _ = run_frozen_experiments_suite(
                features_dir=f4_feat,
                index_df=f4_idx_df,
                random_test_idx=f4_r_test,
                random_splits=f4_r_splits,
                geo_test_info=f4_g_test,
                geo_splits=f4_g_splits,
                fewshot_random={0: {"1": np.array([0], dtype=np.int64)}, 1: {"1": np.array([0], dtype=np.int64)}},
                fewshot_geo={0: {"1": np.array([0], dtype=np.int64)}},
                runs_csv_path=f4_runs,
                lp_conv_csv_path=f4_conv,
                pred_dir=f4_pred,
                complexity_csv_path=f4_comp,
                experiment_specs=f4_mini_specs,
                expected_feature_rows=70,
            )
            assert f4_ok_2 is True and lp_cagri_idleri == []

    # 21) Bootstrap özdeş tahmin dizilerinde GA = [0, 0] ve sabit seed tekrar üretilebilirliği (PROTOCOL.md 11)
    rng_b_test = np.random.default_rng(2026)
    y_b_ortak = rng_b_test.integers(0, 10, size=60, dtype=np.int64)
    p_b_ozdes = rng_b_test.integers(0, 10, size=(6, 60), dtype=np.int64)
    for met_b in ("test_acc", "test_macro_f1"):
        sifir_sonuc = paired_two_level_bootstrap_vectorized(
            mode="pair_same_test",
            metric=met_b,
            preds_a=p_b_ozdes,
            y_true_a=y_b_ortak,
            preds_b=p_b_ozdes.copy(),
            num_classes=10,
            n_boot=300,
            rng_seed=12345,
            block_size=120,
            return_distribution=True,
        )
        assert sifir_sonuc["observed_diff"] == 0.0
        assert sifir_sonuc["ci_low"] == 0.0 and sifir_sonuc["ci_high"] == 0.0, (
            f"Özdeş tahminlerde GA [0, 0] olmalıydı ({met_b}): {[sifir_sonuc['ci_low'], sifir_sonuc['ci_high']]}"
        )
        assert sifir_sonuc["ci_contains_zero"] is True and sifir_sonuc["positive_seeds"] == 0
        assert np.all(sifir_sonuc["boot_stats"] == 0.0)

    p_b_farkli = rng_b_test.integers(0, 10, size=(6, 60), dtype=np.int64)
    tekrar_1 = paired_two_level_bootstrap_vectorized(
        mode="pair_same_test",
        metric="test_acc",
        preds_a=p_b_ozdes,
        y_true_a=y_b_ortak,
        preds_b=p_b_farkli,
        n_boot=250,
        rng_seed=12345,
        block_size=100,
        return_distribution=True,
    )
    tekrar_2 = paired_two_level_bootstrap_vectorized(
        mode="pair_same_test",
        metric="test_acc",
        preds_a=p_b_ozdes,
        y_true_a=y_b_ortak,
        preds_b=p_b_farkli,
        n_boot=250,
        rng_seed=12345,
        block_size=100,
        return_distribution=True,
    )
    assert np.array_equal(tekrar_1["boot_stats"], tekrar_2["boot_stats"])

    # 22) Vektörel ve naif bootstrap birebir eşitliği (H1, H2, H3 modları; Acc ve Macro-F1; atol=1e-12)
    p_ref_a = rng_b_test.integers(0, 10, size=(6, 60), dtype=np.int64)
    p_ref_b = rng_b_test.integers(0, 10, size=(6, 60), dtype=np.int64)
    y_b_geo = rng_b_test.integers(0, 10, size=48, dtype=np.int64)
    p_b_geo = rng_b_test.integers(0, 10, size=(6, 48), dtype=np.int64)

    for met_b in ("test_acc", "test_macro_f1"):
        for mod_b, ek_kwargs in [
            ("pair_same_test", {"preds_b": p_b_farkli}),
            (
                "diff_of_diffs_same_test",
                {"preds_b": p_b_farkli, "preds_a_ref": p_ref_a, "preds_b_ref": p_ref_b},
            ),
            (
                "pair_independent_tests",
                {"preds_b": p_b_geo, "y_true_b": y_b_geo},
            ),
        ]:
            vek = paired_two_level_bootstrap_vectorized(
                mode=mod_b,
                metric=met_b,
                preds_a=p_b_ozdes,
                y_true_a=y_b_ortak,
                n_boot=230,
                rng_seed=12345,
                block_size=100,
                return_distribution=True,
                **ek_kwargs,
            )
            naif = paired_two_level_bootstrap_naive(
                mode=mod_b,
                metric=met_b,
                preds_a=p_b_ozdes,
                y_true_a=y_b_ortak,
                n_boot=230,
                rng_seed=12345,
                block_size=100,
                return_distribution=True,
                **ek_kwargs,
            )
            assert np.allclose(vek["boot_stats"], naif["boot_stats"], atol=1e-12, rtol=0.0), (
                f"Vektörel vs naif bootstrap uyuşmazlığı ({mod_b}, {met_b}): "
                f"maks fark={np.max(np.abs(vek['boot_stats'] - naif['boot_stats'])):.3e}"
            )
            assert abs(vek["ci_low"] - naif["ci_low"]) <= 1e-12
            assert abs(vek["ci_high"] - naif["ci_high"]) <= 1e-12
            assert abs(vek["observed_diff"] - naif["observed_diff"]) <= 1e-12

    # 23) H3 modunda iki test kümesi için T*'nin bağımsız örneklendiğinin doğrulanması
    bloklar_h3 = list(
        _iter_bootstrap_index_blocks(
            n_seeds=6,
            n_test_a=60,
            n_test_b=60,
            independent_tests=True,
            n_boot=100,
            rng_seed=12345,
            block_size=100,
        )
    )
    _, _, _, t_a_h3, t_b_h3 = bloklar_h3[0]
    assert t_b_h3 is not None and not np.array_equal(t_a_h3, t_b_h3), (
        "H3 modunda T*_a ve T*_b bağımsız örneklenmedi!"
    )
    h3_bagimsiz_ozdes = paired_two_level_bootstrap_vectorized(
        mode="pair_independent_tests",
        metric="test_acc",
        preds_a=p_b_ozdes,
        y_true_a=y_b_ortak,
        preds_b=p_b_ozdes.copy(),
        y_true_b=y_b_ortak.copy(),
        n_boot=200,
        rng_seed=12345,
        block_size=100,
        return_distribution=True,
    )
    assert float(np.std(h3_bagimsiz_ozdes["boot_stats"])) > 0.0, (
        "H3 bağımsız T* örneklemesinde özdeş diziler arasında bootstrap varyansı sıfır çıktı!"
    )

    # 24) Haversine mesafesi analitik doğrulama testi
    d_sifir = haversine_distance_matrix_km(
        np.array([39.92]), np.array([32.85]), np.array([39.92]), np.array([32.85])
    )
    assert abs(float(d_sifir[0, 0])) <= 1e-12
    d_ekvator_1deg = haversine_distance_matrix_km(
        np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([1.0]), radius_km=EARTH_RADIUS_KM
    )
    beklenen_1deg_km = EARTH_RADIUS_KM * (math.pi / 180.0)
    assert abs(float(d_ekvator_1deg[0, 0]) - beklenen_1deg_km) <= 1e-9
    d_kutup = haversine_distance_matrix_km(
        np.array([0.0]), np.array([25.0]), np.array([90.0]), np.array([25.0]), radius_km=EARTH_RADIUS_KM
    )
    beklenen_ceyrek_kure = EARTH_RADIUS_KM * (math.pi * 0.5)
    assert abs(float(d_kutup[0, 0]) - beklenen_ceyrek_kure) <= 1e-9

    # 25) Patch-PCA saf fonksiyon şekil (14, 14, 3) ve [0, 1] aralık kontrolü (224 / 16 = 14)
    sentetik_patch = rng_b_test.normal(size=(196, 1024)).astype(np.float32)
    pca_rgb = compute_patch_pca_rgb_map(sentetik_patch, grid_size=14)
    assert pca_rgb.shape == (14, 14, 3) and pca_rgb.dtype == np.float32
    assert bool(np.isfinite(pca_rgb).all())
    assert float(pca_rgb.min()) >= 0.0 and float(pca_rgb.max()) <= 1.0
    for k_c in range(3):
        assert abs(float(pca_rgb[:, :, k_c].min()) - 0.0) <= 1e-6
        assert abs(float(pca_rgb[:, :, k_c].max()) - 1.0) <= 1e-6

    sabit_patch = np.ones((196, 32), dtype=np.float32) * 3.5
    pca_sabit = compute_patch_pca_rgb_map(sabit_patch, grid_size=14)
    assert pca_sabit.shape == (14, 14, 3) and np.all(pca_sabit == 0.0)

    # 26) Demo LP yeniden eğitimi: kaydet -> features/ olmadan yükle -> tahmin olasılıkları eşleşmesi (PROTOCOL.md 9 v1.8)
    with tempfile.TemporaryDirectory() as demo_tmp_str:
        demo_tmp = Path(demo_tmp_str)
        demo_feat_dir = demo_tmp / "features"
        demo_out_dir = demo_tmp / "demo"
        demo_feat_dir.mkdir(parents=True, exist_ok=True)

        # Hem .npz hem features/ yokken hata vermeden None döndürmeli
        bos_baslik = fit_or_load_demo_lp_head(
            model_key="clip",
            demo_dir=demo_out_dir,
            features_dir=demo_tmp / "olmayan_features",
        )
        assert bos_baslik is None

        rng_demo = np.random.default_rng(77)
        n_demo_ornek = 50
        d_clip = int(FROZEN_MODEL_SPECS["clip"]["feature_dim"])  # 1024
        x_demo_mat = rng_demo.normal(size=(n_demo_ornek, d_clip)).astype(np.float32)
        y_demo_lbl = np.arange(n_demo_ornek, dtype=np.int64) % 10
        np.save(demo_feat_dir / "clip_224.npy", x_demo_mat)

        demo_tr_idx = np.arange(0, 40, dtype=np.int64)
        demo_te_idx = np.arange(40, 50, dtype=np.int64)
        # Referans LP, fit_or_load_demo_lp_head ile aynı cihazda eğitilir (CPU/GPU farki olasılıkları saptırır)
        ref_cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        x_tr_t = torch.tensor(x_demo_mat[demo_tr_idx], dtype=torch.float32, device=ref_cihaz)
        y_tr_t = torch.tensor(y_demo_lbl[demo_tr_idx], dtype=torch.long, device=ref_cihaz)
        x_te_t = torch.tensor(x_demo_mat[demo_te_idx], dtype=torch.float32, device=ref_cihaz)
        x_tr_s, _, x_te_s, _, _ = standardize_from_train(x_tr_t, x_tr_t[:1], x_te_t)
        assert x_te_s is not None
        ref_lp = fit_linear_probe_lbfgs(x_tr_s, y_tr_t, reg_lambda=1e-2, num_classes=10, max_iter=LP_MAX_ITER)
        with torch.no_grad():
            ref_logits = x_te_s @ ref_lp["W"].t() + ref_lp["b"]
            ref_probs = torch.softmax(ref_logits, dim=-1).cpu().numpy()
            ref_acc = float(np.mean(ref_logits.argmax(dim=1).cpu().numpy() == y_demo_lbl[demo_te_idx]))

        demo_rid = make_run_id("clip", 224, "random", "all", "lp", 0)
        demo_runs_df = pd.DataFrame(
            [
                {
                    "run_id": demo_rid,
                    "experiment": "E1",
                    "split": "random",
                    "model": "clip",
                    "resolution": 224,
                    "shots": "all",
                    "classifier": "lp",
                    "seed": 0,
                    "hparam_name": "lambda",
                    "hparam_value": 1e-2,
                    "n_train": 40,
                    "feature_dim": d_clip,
                    "val_acc": ref_acc,
                    "test_acc": ref_acc,
                    "test_macro_f1": ref_acc,
                    "train_time_s": 0.1,
                    "infer_time_s": 0.01,
                    "converged": True,
                }
            ],
            columns=RUNS_COLUMNS,
        )
        demo_idx_df = pd.DataFrame(
            {"index": np.arange(n_demo_ornek), "label": y_demo_lbl, "filename": [f"f_{i}.jpg" for i in range(n_demo_ornek)], "class_name": [CLASS_NAMES[c] for c in y_demo_lbl]}
        )

        baslik_egitilen = fit_or_load_demo_lp_head(
            model_key="clip",
            demo_dir=demo_out_dir,
            features_dir=demo_feat_dir,
            runs_df=demo_runs_df,
            index_df=demo_idx_df,
            random_splits={0: {"train": demo_tr_idx, "val": demo_te_idx}},
            random_test_idx=demo_te_idx,
            warn_on_mismatch=False,
        )
        assert baslik_egitilen is not None and baslik_egitilen["loaded_from_disk"] is False
        assert abs(baslik_egitilen["recomputed_test_acc"] - ref_acc) <= 1e-12

        # features_dir=None verilerek yalnızca .npz dosyasından geri yükleme testi
        baslik_yuklenen = fit_or_load_demo_lp_head(
            model_key="clip",
            demo_dir=demo_out_dir,
            features_dir=None,
            warn_on_mismatch=False,
        )
        assert baslik_yuklenen is not None and baslik_yuklenen["loaded_from_disk"] is True
        p_egit = predict_demo_lp_probs(x_demo_mat[demo_te_idx[0]], baslik_egitilen)
        p_yukle = predict_demo_lp_probs(x_demo_mat[demo_te_idx[0]], baslik_yuklenen)
        assert np.allclose(p_egit, p_yukle, atol=1e-6)
        assert np.allclose(p_yukle, ref_probs[0], atol=1e-5)
        assert abs(float(p_yukle.sum()) - 1.0) <= 1e-5

    # 27) DEMO_IMAGE_PATH keyfi boyutlu görüntünün (100x80 ve 40x50) 64x64 -> 224x224 hattından geçişi
    with tempfile.TemporaryDirectory() as img_tmp_str:
        img_tmp = Path(img_tmp_str)
        for gen, yuk in [(100, 80), (40, 50)]:
            rastgele_piksel = rng_b_test.integers(0, 256, size=(yuk, gen, 3), dtype=np.uint8)
            gecici_gorsel = img_tmp / f"ornek_{gen}x{yuk}.png"
            Image.fromarray(rastgele_piksel, mode="RGB").save(gecici_gorsel)

            arr64_u8, meta_bilgi = prepare_demo_rgb64_uint8(image_path=gecici_gorsel)
            assert arr64_u8 is not None and arr64_u8.shape == (64, 64, 3) and arr64_u8.dtype == np.uint8
            assert meta_bilgi["original_size"] == (gen, yuk) and meta_bilgi["source"] == "custom_file"

            x224_t = preprocess_rgb_batch(
                arr64_u8[None, ...],
                resolution=224,
                mean=MODEL_NORMALIZATION["dinov3_sat"]["mean"],
                std=MODEL_NORMALIZATION["dinov3_sat"]["std"],
            )
            assert x224_t.shape == (1, 3, 224, 224) and x224_t.dtype == torch.float32
            assert bool(torch.isfinite(x224_t).all())

        # random_test dışındaki indeksin reddedildiğini doğrula
        hatali_indeks_yakalandi = False
        try:
            prepare_demo_rgb64_uint8(
                index=3,
                image_path=None,
                rgb_uint8=None,
                random_test_idx=np.array([10, 20, 30], dtype=np.int64),
            )
        except AssertionError:
            hatali_indeks_yakalandi = True
        assert hatali_indeks_yakalandi, "random_test dışındaki demo indeksi reddedilmedi!"

    # 28) environment.json ortam kaydı şema ve gizlilik kontrolü
    with tempfile.TemporaryDirectory() as env_tmp_str:
        env_yol = Path(env_tmp_str) / "environment.json"
        yazilan_env = save_environment_record(ENV_INFO, env_yol, protocol_version="v1.8", is_kaggle=False)
        okunan_env = json.loads(env_yol.read_text(encoding="utf-8"))
        zorunlu_env_anahtarlari = {
            "protocol_version",
            "is_kaggle",
            "generated_at_utc",
            "python",
            "torch",
            "torchvision",
            "transformers",
            "numpy",
            "scikit_learn",
            "pandas",
            "cuda_available",
            "cuda_version",
            "gpu_name",
        }
        assert zorunlu_env_anahtarlari.issubset(set(okunan_env.keys()))
        assert yazilan_env["protocol_version"] == "v1.8"
        assert all("token" not in k.lower() and "secret" not in k.lower() for k in okunan_env.keys())

    # 29) Ana bulgular özeti fonksiyonu (summarize_key_findings_from_results) tutarlılık testi
    sentetik_sum = pd.DataFrame(
        [
            {"split": "random", "resolution": 224, "shots": "all", "model": "dinov3_sat", "classifier": "lp", "n_runs": 10, "val_acc_mean": 0.98, "val_acc_std": 0.001, "test_acc_mean": 0.978, "test_acc_std": 0.001, "test_macro_f1_mean": 0.977, "test_macro_f1_std": 0.001},
            {"split": "random", "resolution": 224, "shots": "all", "model": "dinov3_web", "classifier": "lp", "n_runs": 10, "val_acc_mean": 0.98, "val_acc_std": 0.001, "test_acc_mean": 0.979, "test_acc_std": 0.001, "test_macro_f1_mean": 0.978, "test_macro_f1_std": 0.001},
            {"split": "random", "resolution": 224, "shots": "all", "model": "clip", "classifier": "lp", "n_runs": 10, "val_acc_mean": 0.97, "val_acc_std": 0.001, "test_acc_mean": 0.975, "test_acc_std": 0.001, "test_macro_f1_mean": 0.974, "test_macro_f1_std": 0.001},
            {"split": "random", "resolution": 224, "shots": "all", "model": "resnet18", "classifier": "finetune", "n_runs": 5, "val_acc_mean": 0.98, "val_acc_std": 0.002, "test_acc_mean": 0.983, "test_acc_std": 0.002, "test_macro_f1_mean": 0.982, "test_macro_f1_std": 0.002},
        ],
        columns=SUMMARY_COLUMNS,
    )
    sentetik_boot = pd.DataFrame(
        [
            {"comparison_id": "H1_sat_vs_web_r224_random_kall_lp_test_acc", "category": "H1_birincil", "metric": "test_acc", "split": "random", "resolution": 224, "shots": "all", "classifier": "lp", "model_a": "dinov3_sat", "model_b": "dinov3_web", "n_seeds": 10, "n_test_a": 4050, "n_test_b": 4050, "n_boot": 100, "rng_seed": 12345, "observed_diff": -0.001, "ci_low": -0.005, "ci_high": 0.003, "ci_contains_zero": True, "positive_seeds": 5, "decision": "desteklenmiyor"},
            {"comparison_id": "E2_sat_vs_web_r224_random_k1_lp_test_acc", "category": "kesifsel", "metric": "test_acc", "split": "random", "resolution": 224, "shots": "1", "classifier": "lp", "model_a": "dinov3_sat", "model_b": "dinov3_web", "n_seeds": 10, "n_test_a": 4050, "n_test_b": 4050, "n_boot": 100, "rng_seed": 12345, "observed_diff": -0.11, "ci_low": -0.15, "ci_high": -0.07, "ci_contains_zero": False, "positive_seeds": 0, "decision": ""},
            {"comparison_id": "H2_delta_k1_minus_kall_r224_random_lp_test_acc", "category": "H2_birincil", "metric": "test_acc", "split": "random", "resolution": 224, "shots": "1_vs_all", "classifier": "lp", "model_a": "dinov3_sat", "model_b": "dinov3_web", "n_seeds": 10, "n_test_a": 4050, "n_test_b": 4050, "n_boot": 100, "rng_seed": 12345, "observed_diff": -0.109, "ci_low": -0.149, "ci_high": -0.069, "ci_contains_zero": False, "positive_seeds": 0, "decision": "ters yönde anlamlı"},
        ],
        columns=BOOTSTRAP_COLUMNS,
    )
    sentetik_dec = pd.DataFrame(
        [
            {"hypothesis": "H1", "comparison_id": "H1_sat_vs_web_r224_random_kall_lp_test_acc", "condition": "E1", "metric": "test_acc", "n_seeds": 10, "n_test_a": 4050, "n_test_b": 4050, "observed_diff": -0.001, "ci_low": -0.005, "ci_high": 0.003, "ci_contains_zero": True, "positive_seeds": 5, "decision": "desteklenmiyor"},
        ],
        columns=HYPOTHESIS_DECISIONS_COLUMNS,
    )
    sentetik_bulgular = summarize_key_findings_from_results(sentetik_sum, sentetik_dec, sentetik_boot)
    assert abs(sentetik_bulgular["delta_k1_lp"]["observed_diff"] - (-0.11)) <= 1e-12
    assert abs(sentetik_bulgular["delta_all_lp"]["observed_diff"] - (-0.001)) <= 1e-12

    # 30) Demo özniteliği ↔ Faz 2 matris satırı kosinüs eşiği mantığı (sahte matris, GPU gerektirmez)
    with tempfile.TemporaryDirectory() as tut_tmp_str:
        tut_dir = Path(tut_tmp_str)
        sahte_mat = rng_b_test.normal(0.0, 1.0, size=(20, 64)).astype(np.float32)
        np.save(tut_dir / "clip_224.npy", sahte_mat)
        satir_7 = sahte_mat[7].astype(np.float64)

        # a) Küçük fp32 gürültüsü (batch 64 -> 1 farkı benzetimi): tutarlı sayılmalı
        kucuk_gurultu = satir_7 + rng_b_test.normal(0.0, 1e-4, size=64)
        s_ok = check_demo_feature_consistency(kucuk_gurultu, "clip", 7, tut_dir, cos_tol=0.9999, verbose=False)
        assert s_ok is not None and s_ok["consistent"] is True and s_ok["cosine"] >= 0.9999
        assert 0.0 < s_ok["max_abs_diff"] < 1e-3

        # b) Birebir aynı satır: cos = 1, maks |Δ| = 0
        s_esit = check_demo_feature_consistency(satir_7, "clip", 7, tut_dir, verbose=False)
        assert s_esit is not None and abs(s_esit["cosine"] - 1.0) <= 1e-12 and s_esit["max_abs_diff"] == 0.0

        # c) Yanlış satırla karşılaştırma / büyük sapma: eşiğin altında, UYARI durumu (hata fırlatmaz)
        s_kotu = check_demo_feature_consistency(sahte_mat[3], "clip", 7, tut_dir, cos_tol=0.9999, verbose=False)
        assert s_kotu is not None and s_kotu["consistent"] is False and s_kotu["cosine"] < 0.9999
        buyuk_sapma = satir_7 + rng_b_test.normal(0.0, 0.1, size=64)
        s_sapma = check_demo_feature_consistency(buyuk_sapma, "clip", 7, tut_dir, cos_tol=0.9999, verbose=False)
        assert s_sapma is not None and s_sapma["consistent"] is False

        # d) Matris yoksa veya features_dir=None ise kontrol atlanır
        assert check_demo_feature_consistency(satir_7, "dinov3_sat", 7, tut_dir, verbose=False) is None
        assert check_demo_feature_consistency(satir_7, "clip", 7, None, verbose=False) is None

    print(
        "BAŞARILI: Tüm sentetik birim testleri (30/30 grup: veri + ön işleme + ResNet-18 + LP/kNN + Faz 5 istatistik + Faz 6 demo/ortam) hatasız geçti."
    )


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


def run_resnet_real_output_tests(
    runs_csv_path: Path,
    hist_csv_path: Path,
    pred_dir: Path,
    complexity_csv_path: Path,
    curve_fig_path: Path,
) -> None:
    """25 ResNet-18 koşusu tamamlandığında tüm çıktı dosyalarının protokol bütünlüğünü doğrular."""
    beklenen_gorevler = build_resnet_run_specs()
    runs_df = pd.read_csv(runs_csv_path, dtype={"run_id": str, "shots": str})
    hist_df = pd.read_csv(hist_csv_path, dtype={"run_id": str, "shots": str})

    for gorev in beklenen_gorevler:
        rid = str(gorev["run_id"])
        assert is_resnet_run_complete(
            run_id=rid,
            expected_hist_len=int(gorev["expected_hist_len"]),
            runs_csv_path=runs_csv_path,
            hist_csv_path=hist_csv_path,
            pred_dir=pred_dir,
            expected_test_rows=RANDOM_TEST_SIZE,
            num_classes=len(CLASS_NAMES),
        ), f"ResNet-18 koşu çıktısı eksik veya bozuk: {rid}"

        satir = runs_df[runs_df["run_id"] == rid].iloc[0]
        assert int(satir["feature_dim"]) == RESNET_FEATURE_DIM
        assert pd.isna(satir["converged"]), f"{rid} için converged boş/NaN olmalıdır!"
        for m_sutun in ("val_acc", "test_acc", "test_macro_f1"):
            deger = float(satir[m_sutun])
            assert 0.0 <= deger <= 1.0, f"{rid} {m_sutun} [0, 1] aralığında değil: {deger}"

    assert len(hist_df[hist_df["run_id"].str.startswith("resnet18_")]) == 5 * 15 + 20 * 10
    assert curve_fig_path.is_file(), f"Öğrenme eğrisi görseli eksik: {curve_fig_path}"

    if complexity_csv_path.is_file():
        comp_df = pd.read_csv(complexity_csv_path)
        rn_comp = comp_df[
            (comp_df["model"].astype(str) == RESNET_MODEL_KEY)
            & (comp_df["resolution"].astype(int) == RESNET_RESOLUTION)
        ]
        assert len(rn_comp) == 1, "complexity.csv içinde resnet18 satırı eksik!"
        assert int(rn_comp.iloc[0]["total_params"]) == RESNET_EXPECTED_PARAMS
        assert int(rn_comp.iloc[0]["trainable_params"]) == RESNET_EXPECTED_PARAMS
        assert len(comp_df) >= 8, "complexity.csv içinde Faz 2 satırları korunmamış!"

    print("BAŞARILI: Gerçek ResNet-18 baseline çıktıları (25/25 koşu + karmaşıklık + grafik) doğrulandı.")


if RUNS_CSV_PATH.is_file() and RESNET_HISTORY_CSV_PATH.is_file() and all(
    is_resnet_run_complete(
        run_id=str(g["run_id"]),
        expected_hist_len=int(g["expected_hist_len"]),
        runs_csv_path=RUNS_CSV_PATH,
        hist_csv_path=RESNET_HISTORY_CSV_PATH,
        pred_dir=PREDICTIONS_DIR,
    )
    for g in build_resnet_run_specs()
):
    run_resnet_real_output_tests(
        runs_csv_path=RUNS_CSV_PATH,
        hist_csv_path=RESNET_HISTORY_CSV_PATH,
        pred_dir=PREDICTIONS_DIR,
        complexity_csv_path=COMPLEXITY_CSV_PATH,
        curve_fig_path=RESNET_CURVE_FIG_PATH,
    )
else:
    print(
        "BİLGİ: ResNet-18 25 koşu çıktıları yerel diskte henüz tamamlanmadığı için "
        "gerçek ResNet çıktı testleri atlandı; Kaggle koşusunda otomatik çalışacaktır."
    )


def run_frozen_experiments_real_tests(
    runs_csv_path: Path,
    lp_conv_csv_path: Path,
    pred_dir: Path,
    complexity_csv_path: Path,
    n_random_test: int = RANDOM_TEST_SIZE,
    n_geo_test: int = 4061,
) -> None:
    """580 dondurulmuş öznitelik koşusu tamamlandığında tüm çıktı dosyalarının protokol bütünlüğünü doğrular."""
    gorevler = build_frozen_experiment_specs()
    runs_map, valid_lp_conv_ids = _load_runs_and_lp_conv_state(runs_csv_path, lp_conv_csv_path)

    for g in gorevler:
        beklenen_nt = n_random_test if g["split"] == "random" else n_geo_test
        assert is_frozen_run_complete(
            spec=g,
            expected_n_test=beklenen_nt,
            runs_map=runs_map,
            valid_lp_conv_ids=valid_lp_conv_ids,
            pred_dir=pred_dir,
            num_classes=len(CLASS_NAMES),
        ), f"Faz 4 koşu çıktısı eksik veya bozuk: {g['run_id']}"

    conv_df = pd.read_csv(lp_conv_csv_path, dtype={"run_id": str})
    assert len(conv_df) == 290 * len(LP_LAMBDA_GRID), (
        f"lp_convergence.csv 2030 satır olmalıydı, alınan: {len(conv_df)}"
    )

    if complexity_csv_path.is_file():
        comp_df = pd.read_csv(complexity_csv_path)
        for m_224 in ("dinov3_sat", "dinov3_web", "clip"):
            alt = comp_df[(comp_df["model"] == m_224) & (comp_df["resolution"] == 224)]
            assert len(alt) == 1
            for sutun in ("lp_train_time_s", "lp_infer_time_s", "knn_train_time_s", "knn_infer_time_s"):
                assert pd.notna(alt.iloc[0][sutun]), f"complexity.csv ({m_224}, 224) {sutun} boş!"

    print("BAŞARILI: Gerçek Faz 4 dondurulmuş öznitelik çıktıları (580/580 koşu + yakınsama + karmaşıklık) doğrulandı.")


if RUNS_CSV_PATH.is_file() and LP_CONVERGENCE_CSV_PATH.is_file():
    _r_map_kontrol, _lp_conv_kontrol = _load_runs_and_lp_conv_state(
        RUNS_CSV_PATH, LP_CONVERGENCE_CSV_PATH
    )
    _geo_nt = int(len(GEO_TEST_INFO["test"])) if GEO_TEST_INFO is not None else 4061
    if all(
        is_frozen_run_complete(
            spec=g,
            expected_n_test=(RANDOM_TEST_SIZE if g["split"] == "random" else _geo_nt),
            runs_map=_r_map_kontrol,
            valid_lp_conv_ids=_lp_conv_kontrol,
            pred_dir=PREDICTIONS_DIR,
            num_classes=len(CLASS_NAMES),
        )
        for g in build_frozen_experiment_specs()
    ):
        run_frozen_experiments_real_tests(
            runs_csv_path=RUNS_CSV_PATH,
            lp_conv_csv_path=LP_CONVERGENCE_CSV_PATH,
            pred_dir=PREDICTIONS_DIR,
            complexity_csv_path=COMPLEXITY_CSV_PATH,
            n_random_test=RANDOM_TEST_SIZE,
            n_geo_test=_geo_nt,
        )
    else:
        print(
            "BİLGİ: Faz 4 580 koşu çıktıları yerel diskte henüz tamamlanmadığı için "
            "gerçek Faz 4 çıktı testleri atlandı; Kaggle koşusunda otomatik çalışacaktır."
        )
else:
    print(
        "BİLGİ: Faz 4 580 koşu çıktıları yerel diskte henüz üretilmediği için "
        "gerçek Faz 4 çıktı testleri atlandı; Kaggle koşusunda otomatik çalışacaktır."
    )


def run_phase5_real_output_tests(
    runs_csv_path: Path,
    summary_csv_path: Path,
    recall_csv_path: Path,
    bootstrap_csv_path: Path,
    decisions_csv_path: Path,
    spatial_csv_path: Path,
    failure_top5_csv_path: Path,
    failure_compare_csv_path: Path,
    pred_dir: Path,
    index_df: pd.DataFrame,
    random_test_idx: np.ndarray,
    geo_test_info: Mapping[str, Any],
    cm_dict: Mapping[str, np.ndarray] | None,
    is_kaggle: bool = IS_KAGGLE,
) -> None:
    """
    Faz 5 tarafından üretilen gerçek CSV ve PNG çıktılarının protokol şemalarını, runs.csv ve
    predictions/*.npy ile tutarlılığını ve matematiksel değişmezlerini assert ile denetler.
    """
    runs_df = pd.read_csv(runs_csv_path, dtype={"run_id": str, "shots": str})
    sum_df = pd.read_csv(summary_csv_path, dtype={"shots": str})
    rec_df = pd.read_csv(recall_csv_path)
    boot_df = pd.read_csv(bootstrap_csv_path, dtype={"shots": str, "decision": str})
    boot_df["decision"] = boot_df["decision"].fillna("").astype(str)
    dec_df = pd.read_csv(decisions_csv_path, dtype={"decision": str})
    dec_df["decision"] = dec_df["decision"].fillna("").astype(str)
    spat_df = pd.read_csv(spatial_csv_path)
    top5_df = pd.read_csv(failure_top5_csv_path)
    comp_df = pd.read_csv(failure_compare_csv_path)

    # 1) summary.csv bağımsız yeniden hesaplama doğrulaması (63 koşul, toplam 605 koşu)
    assert list(sum_df.columns) == SUMMARY_COLUMNS and len(sum_df) == EXPECTED_SUMMARY_ROW_COUNT
    assert int(sum_df["n_runs"].sum()) == EXPECTED_TOTAL_RUN_COUNT
    for satir in sum_df.to_dict(orient="records"):
        alt = runs_df[
            (runs_df["split"] == satir["split"])
            & (runs_df["resolution"].astype(int) == int(satir["resolution"]))
            & (runs_df["shots"].astype(str) == str(satir["shots"]))
            & (runs_df["model"] == satir["model"])
            & (runs_df["classifier"] == satir["classifier"])
        ]
        assert len(alt) == int(satir["n_runs"])
        bek_acc_ort = float(alt["test_acc"].mean())
        bek_acc_std = float(np.std(alt["test_acc"].to_numpy(dtype=np.float64), ddof=1))
        bek_f1_ort = float(alt["test_macro_f1"].mean())
        bek_f1_std = float(np.std(alt["test_macro_f1"].to_numpy(dtype=np.float64), ddof=1))
        assert abs(float(satir["test_acc_mean"]) - bek_acc_ort) <= 1e-10
        assert abs(float(satir["test_acc_std"]) - bek_acc_std) <= 1e-10
        assert abs(float(satir["test_macro_f1_mean"]) - bek_f1_ort) <= 1e-10
        assert abs(float(satir["test_macro_f1_std"]) - bek_f1_std) <= 1e-10

    # 2) Tahmin dosyalarından yeniden hesaplanan doğruluk ve Macro-F1'in runs.csv ile eşleşmesi
    all_labels = index_df["label"].to_numpy(dtype=np.int64, copy=True)
    y_rand = all_labels[np.asarray(random_test_idx, dtype=np.int64)]
    y_geo = all_labels[np.asarray(geo_test_info["test"], dtype=np.int64)]

    ornek_kosular = [
        "dinov3_sat_r224_random_kall_lp_s0",
        "dinov3_sat_r224_random_kall_knn_s3",
        "dinov3_web_r224_random_k1_lp_s7",
        "dinov3_web_r64_random_kall_lp_s2",
        "clip_r224_geo_kall_lp_s0",
        "clip_r224_geo_k10_knn_s5",
        "resnet18_r224_random_kall_finetune_s0",
        "resnet18_r224_random_k5_finetune_s4",
    ]
    runs_by_id = {str(r["run_id"]): r for r in runs_df.to_dict(orient="records")}
    for rid in ornek_kosular:
        kayit = runs_by_id[rid]
        bolme = str(kayit["split"])
        y_hedef = y_rand if bolme == "random" else y_geo
        tahmin_1d = load_run_class_predictions(
            run_id=rid,
            classifier=str(kayit["classifier"]),
            pred_dir=pred_dir,
            expected_n_test=len(y_hedef),
            num_classes=len(CLASS_NAMES),
        )
        hesap_acc = float(np.mean(tahmin_1d == y_hedef))
        hesap_f1 = float(f1_score(y_hedef, tahmin_1d, average="macro"))
        assert abs(hesap_acc - float(kayit["test_acc"])) <= 1e-6, f"{rid} test_acc uyuşmazlığı!"
        assert abs(hesap_f1 - float(kayit["test_macro_f1"])) <= 1e-6, f"{rid} test_macro_f1 uyuşmazlığı!"

    # 3) Karışıklık matrisi köşegeni ile per_class_recall.csv recall_mean birebir eşleşmesi
    assert list(rec_df.columns) == PER_CLASS_RECALL_COLUMNS and len(rec_df) == 4 * len(CLASS_NAMES)
    etkin_cm = (
        cm_dict
        if cm_dict is not None
        else compute_e1_mean_normalized_confusion_matrices(index_df, random_test_idx, pred_dir)
    )
    for m_adi in ("dinov3_sat", "dinov3_web", "clip", "resnet18"):
        mat = etkin_cm[m_adi]
        assert mat.shape == (len(CLASS_NAMES), len(CLASS_NAMES))
        assert np.allclose(mat.sum(axis=1), 1.0, atol=1e-12), f"{m_adi} karışıklık matrisi satır toplamı 1 değil!"
        m_rec = rec_df[rec_df["model"] == m_adi].sort_values("label")["recall_mean"].to_numpy(dtype=np.float64)
        assert np.allclose(np.diag(mat), m_rec, atol=1e-12), (
            f"{m_adi} karışıklık matrisi köşegeni per_class_recall.csv ile eşleşmiyor!"
        )

    # 4) bootstrap.csv ve hypothesis_decisions.csv doğrulaması
    assert list(boot_df.columns) == BOOTSTRAP_COLUMNS and len(boot_df) == EXPECTED_BOOTSTRAP_ROW_COUNT
    assert "resnet18" not in set(boot_df["model_a"]).union(set(boot_df["model_b"]))
    assert bool((boot_df["ci_low"] <= boot_df["ci_high"] + 1e-12).all())
    for satir in boot_df.to_dict(orient="records"):
        sifir_icinde = bool(float(satir["ci_low"]) <= 0.0 <= float(satir["ci_high"]))
        assert bool(satir["ci_contains_zero"]) == sifir_icinde
        if str(satir["category"]) == "kesifsel":
            assert str(satir["decision"]) == ""
        else:
            assert str(satir["decision"]) in {"destekleniyor", "desteklenmiyor", "ters yönde anlamlı"}

    assert list(dec_df.columns) == HYPOTHESIS_DECISIONS_COLUMNS and len(dec_df) == 5
    assert dec_df["hypothesis"].tolist() == ["H1", "H2", "H3-SAT", "H3-Web", "H3-CLIP"]

    # 5) Mekânsal yakınlık ve başarısızlık tabloları doğrulaması
    assert list(spat_df.columns) == SPATIAL_DIST_COLUMNS and len(spat_df) == 2
    for satir in spat_df.to_dict(orient="records"):
        assert 0.0 <= float(satir["min_km"]) <= float(satir["p25_km"]) <= float(satir["median_km"]) <= float(satir["p75_km"]) <= float(satir["max_km"])
        assert 0.0 <= float(satir["lt_1km_ratio"]) <= 1.0

    assert list(top5_df.columns) == FAILURE_TOP5_COLUMNS and len(top5_df) == 5
    assert bool((top5_df["true_label"] != top5_df["sat_pred_label"]).all())
    top5_olasilik = top5_df["sat_pred_prob"].to_numpy(dtype=np.float64)
    assert bool(np.all(np.diff(top5_olasilik) <= 1e-12)), "Top-5 yanlış tahminler olasılığa göre azalan sırada değil!"

    assert list(comp_df.columns) == FAILURE_COMPARE_COLUMNS and len(comp_df) > 0
    for g_kod, yanilan_sutun in [("sat_wrong_web_right", "sat_pred_prob"), ("sat_right_web_wrong", "web_pred_prob")]:
        g_alt = comp_df[comp_df["group"] == g_kod].sort_values("rank_in_group")
        assert len(g_alt) <= 3
        if g_kod == "sat_wrong_web_right":
            assert bool((g_alt["sat_pred_label"] != g_alt["true_label"]).all())
            assert bool((g_alt["web_pred_label"] == g_alt["true_label"]).all())
        else:
            assert bool((g_alt["sat_pred_label"] == g_alt["true_label"]).all())
            assert bool((g_alt["web_pred_label"] != g_alt["true_label"]).all())
        if len(g_alt) > 1:
            assert bool(np.all(np.diff(g_alt[yanilan_sutun].to_numpy(dtype=np.float64)) <= 1e-12))

    # 6) Görsel dosyalarının geçerlilik kontrolü
    her_yerde_beklenen_gorseller = [
        FEWSHOT_FIG_PATH,
        SAT_WEB_DELTA_FIG_PATH,
        CONFUSION_FIG_PATH,
        RESOLUTION_FIG_PATH,
        SPLIT_COMP_FIG_PATH,
        SPATIAL_DIST_FIG_PATH,
    ]
    for g_yol in her_yerde_beklenen_gorseller:
        assert _is_valid_png(g_yol), f"Beklenen Faz 5 görseli eksik veya geçersiz: {g_yol}"

    kaggle_ek_gorseller = [
        TSNE_FIG_PATH,
        PATCH_PCA_FIG_PATH,
        FAILURE_TOP5_FIG_PATH,
        FAILURE_COMPARE_FIG_PATH,
    ]
    for g_yol in kaggle_ek_gorseller:
        if is_kaggle or g_yol.is_file():
            assert _is_valid_png(g_yol), f"Faz 5 görseli eksik veya geçersiz: {g_yol}"

    print("BAŞARILI: Gerçek Faz 5 değerlendirme, bootstrap, ablasyon ve başarısızlık çıktıları doğrulandı.")


if (
    PHASE5_INPUTS_READY
    and SUMMARY_CSV_PATH.is_file()
    and BOOTSTRAP_CSV_PATH.is_file()
    and INDEX_DF is not None
    and RANDOM_TEST_IDX is not None
    and GEO_TEST_INFO is not None
):
    run_phase5_real_output_tests(
        runs_csv_path=RUNS_CSV_PATH,
        summary_csv_path=SUMMARY_CSV_PATH,
        recall_csv_path=PER_CLASS_RECALL_CSV_PATH,
        bootstrap_csv_path=BOOTSTRAP_CSV_PATH,
        decisions_csv_path=HYPOTHESIS_DECISIONS_CSV_PATH,
        spatial_csv_path=SPATIAL_DIST_CSV_PATH,
        failure_top5_csv_path=FAILURE_TOP5_CSV_PATH,
        failure_compare_csv_path=FAILURE_COMPARE_CSV_PATH,
        pred_dir=PREDICTIONS_DIR,
        index_df=INDEX_DF,
        random_test_idx=RANDOM_TEST_IDX,
        geo_test_info=GEO_TEST_INFO,
        cm_dict=E1_CONFUSION_MATRICES,
        is_kaggle=IS_KAGGLE,
    )
else:
    print(
        "BİLGİ: Faz 5 gerçek veri çıktıları yerel diskte hazır olmadığı için "
        "Faz 5 gerçek çıktı testleri atlandı."
    )


def run_phase6_real_output_tests(
    env_json_path: Path,
    random_test_idx: np.ndarray | None,
    summary_csv_path: Path,
    decisions_csv_path: Path,
    bootstrap_csv_path: Path,
    key_findings: Mapping[str, Any] | None,
    demo_dir: Path,
    features_dir: Path,
    runs_df: pd.DataFrame | None,
    index_df: pd.DataFrame | None,
    random_splits: Mapping[int, Mapping[str, np.ndarray]] | None,
    acc_tol: float = DEMO_LP_ACC_TOL,
) -> None:
    """
    Faz 6 gerçek çıktı kontrolleri (PROTOCOL.md 9, 11, 12 v1.8):
    1) results/environment.json dosyasının şema ve anahtar bütünlüğü,
    2) DEFAULT_DEMO_INDEX (11229) ve hazır alternatiflerin (15583, 22462) random_test.json içinde oluşu,
    3) Bölüm 6.5 Ana Bulgular Özeti sayılarının summary.csv, hypothesis_decisions.csv ve bootstrap.csv ile eşleşmesi,
    4) Demo LP başlıkları (.npz veya features/) mevcutsa yeniden eğitilen test_acc değerinin runs.csv ile <= acc_tol eşleşmesi.
    """
    assert env_json_path.is_file(), f"Ortam kaydı eksik: {env_json_path}"
    env_icerik = json.loads(env_json_path.read_text(encoding="utf-8"))
    for zorunlu_k in (
        "protocol_version",
        "is_kaggle",
        "generated_at_utc",
        "python",
        "torch",
        "torchvision",
        "transformers",
        "numpy",
        "scikit_learn",
        "pandas",
        "cuda_version",
        "gpu_name",
    ):
        assert zorunlu_k in env_icerik, f"environment.json içinde eksik anahtar: {zorunlu_k}"

    if random_test_idx is not None:
        r_kume = set(np.asarray(random_test_idx, dtype=np.int64).tolist())
        assert DEFAULT_DEMO_INDEX in r_kume, f"DEFAULT_DEMO_INDEX ({DEFAULT_DEMO_INDEX}) random_test.json dışında!"
        for alt_idx in DEMO_ALT_INDICES:
            assert int(alt_idx) in r_kume, f"Alternatif demo indeksi ({alt_idx}) random_test.json dışında!"

    if (
        key_findings is not None
        and summary_csv_path.is_file()
        and decisions_csv_path.is_file()
        and bootstrap_csv_path.is_file()
    ):
        sum_df = pd.read_csv(summary_csv_path, dtype={"shots": str})
        dec_df = pd.read_csv(decisions_csv_path, dtype={"decision": str})
        dec_df["decision"] = dec_df["decision"].fillna("").astype(str)
        boot_df = pd.read_csv(bootstrap_csv_path, dtype={"shots": str, "decision": str})
        boot_df["decision"] = boot_df["decision"].fillna("").astype(str)

        e1_bulgu = key_findings["e1_models"]
        for satir in e1_bulgu.to_dict(orient="records"):
            es = sum_df[
                (sum_df["split"] == "random")
                & (sum_df["resolution"].astype(int) == 224)
                & (sum_df["shots"].astype(str) == "all")
                & (sum_df["model"] == satir["model"])
                & (sum_df["classifier"] == satir["classifier"])
            ].iloc[0]
            assert abs(float(satir["test_acc_mean"]) - float(es["test_acc_mean"])) <= 1e-12
            assert abs(float(satir["test_acc_std"]) - float(es["test_acc_std"])) <= 1e-12
            assert abs(float(satir["test_macro_f1_mean"]) - float(es["test_macro_f1_mean"])) <= 1e-12

        karar_bulgu = key_findings["decisions"]
        assert karar_bulgu["hypothesis"].tolist() == dec_df["hypothesis"].tolist()
        assert karar_bulgu["decision"].tolist() == dec_df["decision"].tolist()
        assert np.allclose(
            karar_bulgu["observed_diff"].to_numpy(dtype=np.float64),
            dec_df["observed_diff"].to_numpy(dtype=np.float64),
            atol=1e-12,
        )

        k1_satir = boot_df[boot_df["comparison_id"] == "E2_sat_vs_web_r224_random_k1_lp_test_acc"].iloc[0]
        assert abs(float(key_findings["delta_k1_lp"]["observed_diff"]) - float(k1_satir["observed_diff"])) <= 1e-12

    dogrulanan_demo_lp = 0
    for m_adi in DEMO_MODELS:
        baslik = fit_or_load_demo_lp_head(
            model_key=m_adi,
            demo_dir=demo_dir,
            features_dir=features_dir,
            runs_df=runs_df,
            index_df=index_df,
            random_splits=random_splits,
            random_test_idx=random_test_idx,
            acc_tol=acc_tol,
            warn_on_mismatch=False,
        )
        if baslik is not None:
            fark = abs(float(baslik["recomputed_test_acc"]) - float(baslik["recorded_test_acc"]))
            assert fark <= float(acc_tol), (
                f"{m_adi} demo LP test_acc farkı ({fark:.6f}) > tolerans ({acc_tol})!"
            )
            dogrulanan_demo_lp += 1

    print(
        f"BAŞARILI: Faz 6 ortam kaydı, demo indeksleri, Ana Bulgular tutarlılığı "
        f"(ve mevcut {dogrulanan_demo_lp}/3 demo LP başlığı) doğrulandı."
    )


run_phase6_real_output_tests(
    env_json_path=ENVIRONMENT_JSON_PATH,
    random_test_idx=RANDOM_TEST_IDX,
    summary_csv_path=SUMMARY_CSV_PATH,
    decisions_csv_path=HYPOTHESIS_DECISIONS_CSV_PATH,
    bootstrap_csv_path=BOOTSTRAP_CSV_PATH,
    key_findings=KEY_FINDINGS_SUMMARY,
    demo_dir=DEMO_DIR,
    features_dir=FEATURES_DIR,
    runs_df=PHASE5_RUNS_DF,
    index_df=INDEX_DF,
    random_splits=RANDOM_SPLITS,
    acc_tol=DEMO_LP_ACC_TOL,
)

# %% [markdown]
# ## 10. Demo
#
# Sunumda canlı çalıştırılmak üzere tasarlanan bu bölüm, tek bir uydu görüntüsü için **DINOv3-SAT**, **DINOv3-Web** ve **CLIP ViT-L/14** modellerinin Linear Probe sınıf olasılığı tahminlerini ve iki DINOv3 modelinin `14×14` **Patch-PCA** haritalarını `2×3` panelde yan yana gösterir (`PROTOCOL.md` Bölüm 9 ve 12, `v1.8`). Bu adım yeni bir deney değildir: E1 (`random`, `224 px`, `shots="all"`, `seed 0`) koşularında `results/runs.csv` içinde seçilmiş `λ` değerleriyle Faz 4'ün aynı standartlaştırma ve L-BFGS fonksiyonları kullanılarak LP ağırlıkları (`W, b, mean, std`) `results/demo/lp_{model}_e1_s0.npz` dosyalarına kaydedilir ve `test_acc` eşleşmesi (`tolerans = 1e-3`) denetlenir. Görüntü kodlayıcıları oturum belleğinde (`_DEMO_BACKBONE_CACHE`) tutulduğundan ilk yüklemeden sonraki canlı `run_demo(...)` çağrıları saniyenin altında tamamlanır ve GPU bulunmayan bilgisayarlarda CPU üzerinde de çalışır.

# %%
# 10.1 Canlı sunum demosu fonksiyon tanımları: oturum içi model önbelleği, tek görüntü çıkarımı ve 2x3 görsel panel

_DEMO_BACKBONE_CACHE: dict[tuple[str, str], tuple[torch.nn.Module, int]] = {}


def get_or_load_demo_backbone(
    model_key: str,
    device: torch.device,
    hf_token: str | None,
    rgb_sample_uint8: np.ndarray,
) -> tuple[torch.nn.Module, int]:
    """
    Faz 2'nin load_and_verify_vision_backbone fonksiyonunu yeniden kullanarak modeli yükler;
    aynı oturumda aynı cihaz üzerinde zaten yüklüyse bellekteki örneği doğrudan döndürür.
    """
    anahtar = (str(model_key), str(device))
    if anahtar in _DEMO_BACKBONE_CACHE:
        return _DEMO_BACKBONE_CACHE[anahtar]

    model, kontrol = load_and_verify_vision_backbone(
        model_key=model_key,
        spec=FROZEN_MODEL_SPECS[model_key],
        rgb_sample_uint8=rgb_sample_uint8[:1],
        device=device,
        hf_token=hf_token,
    )
    num_reg = int(kontrol["num_register_tokens"])
    _DEMO_BACKBONE_CACHE[anahtar] = (model, num_reg)
    return model, num_reg


def extract_single_image_demo_representations(
    rgb64_uint8: np.ndarray,
    device: torch.device,
    hf_token: str | None,
    models: Sequence[str] = DEMO_MODELS,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """
    Tek bir (64, 64, 3) uint8 RGB görüntü için:
    - models listesindeki her modelin 224 px öznitelik vektörünü (DINOv3: 2048B, CLIP: 1024B),
    - DINOv3-SAT ve DINOv3-Web modellerinin (14, 14, 3) RGB Patch-PCA haritalarını döndürür.
    """
    ornek_yigin = np.asarray(rgb64_uint8, dtype=np.uint8)[None, ...]
    assert ornek_yigin.shape == (1, *IMAGE_SHAPE)

    oznitelikler: dict[str, np.ndarray] = {}
    patch_pca_haritalari: dict[str, np.ndarray] = {}
    beklenen_yama = PATCH_PCA_GRID_SIZE * PATCH_PCA_GRID_SIZE  # 196

    for m_adi in models:
        spec = FROZEN_MODEL_SPECS[m_adi]
        arch = str(spec["arch"])
        patch_size = int(spec["patch_size"])
        model, num_reg = get_or_load_demo_backbone(
            model_key=m_adi,
            device=device,
            hf_token=hf_token,
            rgb_sample_uint8=ornek_yigin,
        )
        x_t = preprocess_rgb_batch(
            ornek_yigin,
            resolution=224,
            mean=MODEL_NORMALIZATION[m_adi]["mean"],
            std=MODEL_NORMALIZATION[m_adi]["std"],
        ).to(device)

        with torch.inference_mode():
            if arch == "dinov3":
                ciktilar = model(pixel_values=x_t)
                son_gizli = ciktilar.last_hidden_state
                havuzlanmis = pool_dinov3_tokens(
                    last_hidden_state=son_gizli,
                    num_register_tokens=num_reg,
                    expected_patches=beklenen_yama,
                )
                patch_np = son_gizli[0, 1 + num_reg :, :].detach().cpu().numpy()
                patch_pca_haritalari[m_adi] = compute_patch_pca_rgb_map(
                    patch_np, grid_size=PATCH_PCA_GRID_SIZE
                )
            elif arch == "clip":
                havuzlanmis = forward_vision_features(
                    model=model,
                    pixel_values=x_t,
                    arch=arch,
                    num_register_tokens=num_reg,
                    resolution=224,
                    patch_size=patch_size,
                )
            else:
                raise ValueError(f"Desteklenmeyen demo mimarisi: {arch}")

        feat_1d = havuzlanmis[0].detach().cpu().numpy().astype(np.float32)
        assert bool(np.isfinite(feat_1d).all()), f"{m_adi} demo özniteliğinde NaN/Inf!"
        oznitelikler[m_adi] = feat_1d

    return oznitelikler, patch_pca_haritalari


def render_demo_panel(
    rgb64_uint8: np.ndarray,
    meta: Mapping[str, Any],
    probs_by_model: Mapping[str, np.ndarray],
    patch_pca_by_model: Mapping[str, np.ndarray],
    save_path: Path | None = DEMO_FIG_PATH,
    class_names: Sequence[str] = CLASS_NAMES,
) -> plt.Figure:
    """
    2x3 canlı demo görselini oluşturur:
    - Üst satır: Girdi görüntüsü (64x64) | DINOv3-SAT Patch-PCA (14x14) | DINOv3-Web Patch-PCA (14x14)
    - Alt satır: DINOv3-SAT | DINOv3-Web | CLIP ViT-L/14 için ilk 3 sınıf olasılığı yatay çubuk grafiği (%)
    """
    fig, eksenler = plt.subplots(2, 3, figsize=(13.8, 7.8))

    # Üst sol: girdi görüntüsü
    ax_img = eksenler[0, 0]
    ax_img.imshow(rgb64_uint8, interpolation="nearest")
    ax_img.set_xticks([])
    ax_img.set_yticks([])
    if meta.get("true_class") is not None:
        girdi_baslik = (
            f"Test Görüntüsü (idx={meta['index']})\n"
            f"{meta['filename']} | Gerçek: {meta['true_class']}"
        )
    else:
        orj_g, orj_y = meta.get("original_size", (64, 64))
        girdi_baslik = f"Kullanıcı Görüntüsü ({meta['filename']})\nOrijinal: {orj_g}×{orj_y} → 64×64"
    ax_img.set_title(girdi_baslik, fontsize=10.5, fontweight="bold")

    # Üst orta ve sağ: DINOv3-SAT ve DINOv3-Web Patch-PCA
    for sutun_i, m_pca in enumerate(("dinov3_sat", "dinov3_web"), start=1):
        ax_pca = eksenler[0, sutun_i]
        ax_pca.imshow(patch_pca_by_model[m_pca], interpolation="nearest")
        ax_pca.set_xticks([])
        ax_pca.set_yticks([])
        ax_pca.set_title(
            f"{MODEL_DISPLAY_NAMES[m_pca]}\nPatch-PCA Haritası (14×14)",
            fontsize=10.5,
            fontweight="bold",
        )

    # Alt satır: 3 model için ilk 3 sınıf olasılığı (%)
    gercek_etiket = meta.get("true_label")
    for sutun_i, m_adi in enumerate(DEMO_MODELS):
        ax_bar = eksenler[1, sutun_i]
        olasiliklar = np.asarray(probs_by_model[m_adi], dtype=np.float64)
        ilk3_idx = np.argsort(-olasiliklar)[:3]
        ilk3_isim = [str(class_names[int(c)]) for c in ilk3_idx]
        ilk3_yuzde = [float(olasiliklar[int(c)]) * 100.0 for c in ilk3_idx]

        y_konum = np.arange(3, dtype=np.float64)[::-1]
        renk = MODEL_COLORS[m_adi]
        ax_bar.barh(
            y_konum,
            ilk3_yuzde,
            height=0.56,
            color=renk,
            alpha=0.88,
            edgecolor="#222222",
            linewidth=0.8,
        )
        for y_k, deger_yuzde in zip(y_konum, ilk3_yuzde):
            metin_x = min(deger_yuzde + 1.8, 96.0)
            ax_bar.text(metin_x, y_k, f"%{deger_yuzde:.1f}", va="center", ha="left", fontsize=9.2)

        ax_bar.set_yticks(y_konum)
        ax_bar.set_yticklabels(ilk3_isim, fontsize=9.5)
        ax_bar.set_xlim(0.0, 114.0)
        ax_bar.set_xlabel("Tahmin Olasılığı (%)")
        ax_bar.grid(True, axis="x", linestyle="--", alpha=0.35)

        en_ust_tahmin = int(ilk3_idx[0])
        if gercek_etiket is not None:
            durum = "Doğru" if en_ust_tahmin == int(gercek_etiket) else "Yanlış"
            alt_baslik = f"{MODEL_DISPLAY_NAMES[m_adi]} (LP — {durum})"
        else:
            alt_baslik = f"{MODEL_DISPLAY_NAMES[m_adi]} (LP — İlk 3 Sınıf)"
        ax_bar.set_title(alt_baslik, fontsize=10.5, fontweight="bold")

    fig.suptitle(
        "Canlı Demo — Dondurulmuş Görüntü Temsilleri (E1 Linear Probe Tahminleri ve DINOv3 Patch-PCA)",
        fontsize=12.5,
        y=1.01,
    )
    fig.tight_layout()

    if save_path is not None:
        _atomic_save_figure(fig, Path(save_path))
        print(f"Demo görseli kaydedildi: {save_path}")
    else:
        if "agg" not in str(plt.get_backend()).lower():
            plt.show()
        plt.close(fig)
    return fig


def run_demo(
    index: int | None = None,
    image_path: str | Path | None = None,
    save_path: Path | None = DEMO_FIG_PATH,
) -> dict[str, Any] | None:
    """
    Sunumda tek hücreden çağrılan canlı demo fonksiyonu (PROTOCOL.md 9, 12 v1.8):
    - Varsayılan olarak splits/random_test.json içinden DEFAULT_DEMO_INDEX (11229) görüntüsünü kullanır.
    - image_path verilirse dışarıdan yüklenen RGB görüntüyü 64x64 -> 224x224 hattından geçirir.
    - GPU varsa GPU'da, yoksa CPU üzerinde çalışır; modeller oturum içinde bir kez yüklenir.
    """
    runs_kaynagi = (
        PHASE5_RUNS_DF
        if PHASE5_RUNS_DF is not None
        else (
            pd.read_csv(RUNS_CSV_PATH, dtype={"run_id": str, "shots": str})
            if RUNS_CSV_PATH.is_file()
            else None
        )
    )

    rgb64_u8, meta = prepare_demo_rgb64_uint8(
        index=index,
        image_path=image_path,
        rgb_uint8=RGB_UINT8,
        index_df=INDEX_DF,
        random_test_idx=RANDOM_TEST_IDX,
        default_index=DEFAULT_DEMO_INDEX,
    )

    lp_basliklari: dict[str, dict[str, Any]] = {}
    for m_adi in DEMO_MODELS:
        baslik = fit_or_load_demo_lp_head(
            model_key=m_adi,
            demo_dir=DEMO_DIR,
            features_dir=FEATURES_DIR,
            runs_df=runs_kaynagi,
            index_df=INDEX_DF,
            random_splits=RANDOM_SPLITS,
            random_test_idx=RANDOM_TEST_IDX,
            acc_tol=DEMO_LP_ACC_TOL,
            warn_on_mismatch=True,
        )
        if baslik is None:
            print(
                f"BİLGİ: Demo LP ağırlıkları ({DEMO_DIR / f'lp_{m_adi}_e1_s0.npz'}) ve "
                f"224 px öznitelik matrisi yerel diskte bulunmadığı için canlı demo atlandı."
            )
            return None
        lp_basliklari[m_adi] = baslik

    if rgb64_u8 is None:
        if IS_KAGGLE:
            raise RuntimeError(
                "Kaggle ortamında test indeksiyle demo çalıştırmak için cache/eurosat_rgb_uint8.npy mevcut olmalıdır!"
            )
        print(
            "BİLGİ: cache/eurosat_rgb_uint8.npy yerel diskte bulunmadığı ve image_path verilmediği için "
            "canlı demo atlandı (image_path verilerek veya Kaggle'da çalıştırılabilir)."
        )
        return None

    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_token = get_hf_token(IS_KAGGLE)
    onbellekte_tam = all((m_adi, str(cihaz)) in _DEMO_BACKBONE_CACHE for m_adi in DEMO_MODELS)
    if not onbellekte_tam and not hf_token:
        if IS_KAGGLE:
            raise RuntimeError(
                "Canlı demoda DINOv3 modellerini yüklemek için Kaggle Secrets altında HF_TOKEN tanımlı olmalıdır!"
            )
        print("BİLGİ: HF_TOKEN ortam değişkeni tanımlı olmadığı için yerel ortamda canlı demo atlandı.")
        return None

    oznitelikler, patch_pca = extract_single_image_demo_representations(
        rgb64_uint8=rgb64_u8,
        device=cihaz,
        hf_token=hf_token,
        models=DEMO_MODELS,
    )
    olasiliklar = {
        m_adi: predict_demo_lp_probs(oznitelikler[m_adi], lp_basliklari[m_adi])
        for m_adi in DEMO_MODELS
    }

    # Test kümesi indeksiyle çağrıldıysa demo özniteliğini Faz 2 matris satırıyla karşılaştır
    # (image_path ile verilen görüntülerde veya features/ yoksa kontrol atlanır)
    tutarlilik: dict[str, dict[str, Any]] = {}
    if meta.get("source") == "random_test":
        for m_adi in DEMO_MODELS:
            sonuc = check_demo_feature_consistency(
                feature_1d=oznitelikler[m_adi],
                model_key=m_adi,
                index=int(meta["index"]),
                features_dir=FEATURES_DIR,
                cos_tol=DEMO_FEATURE_COS_TOL,
            )
            if sonuc is not None:
                tutarlilik[m_adi] = sonuc

    ozet_satirlari: list[dict[str, Any]] = []
    for m_adi in DEMO_MODELS:
        p_vec = olasiliklar[m_adi]
        ust_c = int(np.argmax(p_vec))
        ozet_satirlari.append(
            {
                "Model": MODEL_DISPLAY_NAMES[m_adi],
                "Tahmin": CLASS_NAMES[ust_c],
                "Olasılık (%)": round(float(p_vec[ust_c]) * 100.0, 2),
                "Gerçek Sınıf": meta.get("true_class") or "-",
            }
        )
    print("\n=== Canlı Demo Tahmin Özeti ===")
    print(pd.DataFrame(ozet_satirlari).to_string(index=False))

    render_demo_panel(
        rgb64_uint8=rgb64_u8,
        meta=meta,
        probs_by_model=olasiliklar,
        patch_pca_by_model=patch_pca,
        save_path=save_path,
        class_names=CLASS_NAMES,
    )
    return {
        "meta": dict(meta),
        "probs": olasiliklar,
        "patch_pca": patch_pca,
        "feature_consistency": tutarlilik,
    }

# %%
# 10.2 Sunumda çalıştırılacak tekil canlı demo hücresi
# Hazır test kümesi alternatifleri (splits/random_test.json içinden):
#   - index=11229 : Highway_2230.jpg (Varsayılan — DINOv3-SAT ve DINOv3-Web yüksek güvenle uzlaşıyor)
#   - index=15583 : Pasture_1584.jpg (Anlaşmazlık — DINOv3-SAT doğru [Pasture], DINOv3-Web yanlış [PermanentCrop])
#   - index=22462 : River_963.jpg    (Anlaşmazlık — DINOv3-Web doğru [River], DINOv3-SAT yanlış [Highway])
# Kullanıcı görüntüsü için: run_demo(image_path="ornek_goruntu.jpg")

DEMO_RESULT = run_demo(
    index=DEFAULT_DEMO_INDEX,
    image_path=DEMO_IMAGE_PATH,
    save_path=DEMO_FIG_PATH,
)

# %% [markdown]
# ## Çıktı paketi
#
# Kaggle oturumunun sonunda üretilen bütün bölme dosyaları (`splits/`), sonuç tabloları ve demo ağırlıkları (`results/`) ile görseller (`figures/`) tek bir `/kaggle/working/ciktilar.zip` arşivinde paketlenir (`PROTOCOL.md` Bölüm 12). Büyük ham veri arşivleri (`data/`), sıkıştırılmamış piksel önbelleği (`cache/`) ve öznitelik matrisleri (`features/`) arşive dahil edilmeyerek dosya boyutu küçük tutulur. Defter çıktısının okunabilir kalması amacıyla yüzlerce tahmin dosyasının tek tek dökümü yerine klasör bazında özet tablo ve örnek dosya kayıtları yazdırılır.

# %%
# Kaggle çıktılarının tekil küçük zip arşivinde paketlenmesi ve kompakt özet raporu (PROTOCOL.md 12 v1.8)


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


def summarize_output_zip_contents(zip_df: pd.DataFrame) -> pd.DataFrame:
    """ciktilar.zip içerik tablosunu yüzlerce satır basmadan alt klasör gruplarına göre özetler."""
    if len(zip_df) == 0:
        return pd.DataFrame(columns=["grup", "dosya_sayisi", "ham_mb", "sikistirilmis_mb"])

    def _grup_adi(yol_str: str) -> str:
        parcalar = PurePosixPath(yol_str).parts
        if len(parcalar) >= 3 and parcalar[0] == "results":
            return f"results/{parcalar[1]}"
        return parcalar[0] if parcalar else "diger"

    calisma = zip_df.copy()
    calisma["grup"] = calisma["dosya"].astype(str).map(_grup_adi)
    ozet = (
        calisma.groupby("grup", as_index=False)
        .agg(
            dosya_sayisi=("dosya", "count"),
            ham_mb=("ham_kb", lambda s: round(float(s.sum()) / 1024.0, 2)),
            sikistirilmis_mb=("sikistirilmis_kb", lambda s: round(float(s.sum()) / 1024.0, 2)),
        )
        .sort_values("grup", kind="mergesort")
        .reset_index(drop=True)
    )
    return ozet


if IS_KAGGLE:
    _zip_icerik_df = build_kaggle_output_zip(ROOT_DIR, OUTPUT_ZIP_PATH)
    _toplam_zip_mb = OUTPUT_ZIP_PATH.stat().st_size / (1024 * 1024)
    print(
        f"=== Çıktı Paketi Oluşturuldu: {OUTPUT_ZIP_PATH} "
        f"({len(_zip_icerik_df)} dosya, {_toplam_zip_mb:.2f} MB) ==="
    )
    if len(_zip_icerik_df) > 0:
        print(summarize_output_zip_contents(_zip_icerik_df).to_string(index=False))
        _ornek_dosyalar = pd.concat([_zip_icerik_df.head(3), _zip_icerik_df.tail(3)]).drop_duplicates()
        print("\nÖrnek arşiv girdileri (ilk 3 ve son 3):")
        print(_ornek_dosyalar.to_string(index=False))
    else:
        print("  Uyarı: Arşive eklenecek dosya bulunamadı.")
else:
    print("BİLGİ: IS_KAGGLE=False olduğu için ciktilar.zip üretimi atlandı.")
