"""
Temiz çalıştırma (clean run) çıktıları ile referans faz çıktılarını karşılaştırma aracı.

Kullanım:
    python scripts/compare_runs.py <referans_klasor_veya_zip> <yeni_klasor_veya_zip>

Bu betik notebook dışındadır; iki çıktı kökünü (veya iki ciktilar.zip arşivini) şu 4 katmanda denetler:
1. splits/ dosyaları: Kanonik indeks, coğrafi koordinatlar ve tüm bölme/few-shot indekslerinde 0 fark.
2. results/runs.csv (605 koşu): Koşu bazında en büyük mutlak fark, farkın sıfır olmadığı koşu sayısı;
   koşul ortalamalarında LP/kNN <= 0.002 (0,2 yp) ve ResNet-18 <= 0.005 (0,5 yp) eşikleri.
3. results/bootstrap.csv (68 karşılaştırma): Gözlenen fark ve %95 GA sınır farkları.
4. results/hypothesis_decisions.csv (5 birincil hipotez): 5/5 hipotez kararının birebir aynı kalması.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

LP_KNN_COND_MEAN_TOL = 0.002
RESNET_COND_MEAN_TOL = 0.005


@contextlib.contextmanager
def _resolve_output_root(hedef: Path) -> Iterator[Path]:
    """Klasör yolunu doğrudan, .zip arşivini ise geçici dizine açarak kök Path olarak döndürür."""
    if hedef.is_dir():
        yield hedef
        return
    if hedef.is_file() and hedef.suffix.lower() == ".zip":
        with tempfile.TemporaryDirectory() as gecici_str:
            gecici_kok = Path(gecici_str)
            with zipfile.ZipFile(hedef, "r") as zf:
                zf.extractall(gecici_kok)
            yield gecici_kok
        return
    raise FileNotFoundError(f"Geçerli bir klasör veya .zip arşivi bulunamadı: {hedef}")


def _compare_splits(kok_a: Path, kok_b: Path) -> list[str]:
    """splits/ altındaki CSV ve JSON bölme dosyalarının birebir eşleştiğini kontrol eder."""
    hatalar: list[str] = []
    splits_a = kok_a / "splits"
    splits_b = kok_b / "splits"

    idx_a = pd.read_csv(splits_a / "index.csv")
    idx_b = pd.read_csv(splits_b / "index.csv")
    if not idx_a.equals(idx_b):
        hatalar.append("splits/index.csv birebir eşleşmiyor!")

    geo_a = pd.read_csv(splits_a / "geo_coords.csv")
    geo_b = pd.read_csv(splits_b / "geo_coords.csv")
    if len(geo_a) != len(geo_b) or not (geo_a["filename"] == geo_b["filename"]).all():
        hatalar.append("splits/geo_coords.csv satır/dosya sırası eşleşmiyor!")
    else:
        if not (geo_a["matched"] == geo_b["matched"]).all():
            hatalar.append("splits/geo_coords.csv matched sütunu eşleşmiyor!")
        if not (geo_a["block_lat"].fillna(-99999) == geo_b["block_lat"].fillna(-99999)).all():
            hatalar.append("splits/geo_coords.csv block_lat sütunu eşleşmiyor!")
        if not (geo_a["block_lon"].fillna(-99999) == geo_b["block_lon"].fillna(-99999)).all():
            hatalar.append("splits/geo_coords.csv block_lon sütunu eşleşmiyor!")
        if not np.allclose(geo_a["lat"].to_numpy(), geo_b["lat"].to_numpy(), atol=1e-9, equal_nan=True):
            hatalar.append("splits/geo_coords.csv lat değerleri (>1e-9) farklı!")
        if not np.allclose(geo_a["lon"].to_numpy(), geo_b["lon"].to_numpy(), atol=1e-9, equal_nan=True):
            hatalar.append("splits/geo_coords.csv lon değerleri (>1e-9) farklı!")

    json_adlari = ["random_test.json", "geo_test.json"]
    for s in range(10):
        json_adlari.extend(
            [
                f"random_seed{s}.json",
                f"geo_seed{s}.json",
                f"fewshot_random_seed{s}.json",
                f"fewshot_geo_seed{s}.json",
            ]
        )

    for ad in json_adlari:
        ja = json.loads((splits_a / ad).read_text(encoding="utf-8"))
        jb = json.loads((splits_b / ad).read_text(encoding="utf-8"))
        if ja != jb:
            hatalar.append(f"splits/{ad} içeriği farklı!")

    return hatalar


def compare_two_outputs(kok_a: Path, kok_b: Path) -> int:
    """İki çıktı dizinini karşılaştırır; tüm kriterler sağlanırsa 0, aksi halde 1 döndürür."""
    tum_hatalar: list[str] = []

    print(f"=== Çıktı Karşılaştırma Raporu ===\n  Referans : {kok_a}\n  Yeni     : {kok_b}\n")

    # 1) Bölmeler
    split_hatalari = _compare_splits(kok_a, kok_b)
    if split_hatalari:
        tum_hatalar.extend(split_hatalari)
        print("[1] splits/ Kontrolü: BAŞARISIZ")
        for h in split_hatalari:
            print(f"  - {h}")
    else:
        print("[1] splits/ Kontrolü: BAŞARILI (index.csv, geo_coords.csv ve 42 JSON dosyasında 0 fark)")

    # 2) runs.csv
    runs_a = pd.read_csv(kok_a / "results" / "runs.csv", dtype={"run_id": str, "shots": str})
    runs_b = pd.read_csv(kok_b / "results" / "runs.csv", dtype={"run_id": str, "shots": str})
    kume_a = set(runs_a["run_id"])
    kume_b = set(runs_b["run_id"])
    if kume_a != kume_b:
        tum_hatalar.append(
            f"runs.csv run_id kümeleri farklı! (yalnız A={len(kume_a - kume_b)}, yalnız B={len(kume_b - kume_a)})"
        )
    birlesik = runs_a.merge(runs_b, on="run_id", suffixes=("_ref", "_yeni"))
    birlesik["abs_diff_acc"] = (birlesik["test_acc_yeni"] - birlesik["test_acc_ref"]).abs()
    birlesik["abs_diff_f1"] = (birlesik["test_macro_f1_yeni"] - birlesik["test_macro_f1_ref"]).abs()

    sifir_olmayan_acc = int((birlesik["abs_diff_acc"] > 0.0).sum())
    maks_idx = int(birlesik["abs_diff_acc"].idxmax())
    maks_satir = birlesik.loc[maks_idx]

    print(f"\n[2] results/runs.csv Koşu Bazlı Karşılaştırma ({len(birlesik)} ortak koşu):")
    print(f"  test_acc farkı != 0 olan koşu sayısı : {sifir_olmayan_acc} / {len(birlesik)}")
    print(
        f"  En büyük tekil |Δ test_acc|          : {float(maks_satir['abs_diff_acc']):.6f} "
        f"({float(maks_satir['abs_diff_acc']) * 100.0:.4f} yp) -> {maks_satir['run_id']}"
    )

    for grup_etiket, maske in [
        ("Dondurulmuş LP", birlesik["classifier_ref"] == "lp"),
        ("Dondurulmuş kNN", birlesik["classifier_ref"] == "knn"),
        ("ResNet-18 ince ayar", birlesik["classifier_ref"] == "finetune"),
    ]:
        alt = birlesik[maske]
        if len(alt) > 0:
            en_b = alt.loc[int(alt["abs_diff_acc"].idxmax())]
            print(
                f"  - {grup_etiket:20s}: n={len(alt):3d} | farklı={int((alt['abs_diff_acc'] > 0.0).sum()):3d} | "
                f"maks |Δ acc|={float(en_b['abs_diff_acc']):.6f} ({en_b['run_id']})"
            )

    # Koşul ortalamaları kontrolü
    kosul_sutunlari = ["split", "resolution", "shots", "model", "classifier"]
    ort_a = runs_a.groupby(kosul_sutunlari, as_index=False).agg(acc_ref=("test_acc", "mean"))
    ort_b = runs_b.groupby(kosul_sutunlari, as_index=False).agg(acc_yeni=("test_acc", "mean"))
    ort_m = ort_a.merge(ort_b, on=kosul_sutunlari)
    ort_m["abs_diff_mean_acc"] = (ort_m["acc_yeni"] - ort_m["acc_ref"]).abs()

    dondurulmus_ort = ort_m[ort_m["model"] != "resnet18"]
    resnet_ort = ort_m[ort_m["model"] == "resnet18"]
    maks_dondurulmus_ort = float(dondurulmus_ort["abs_diff_mean_acc"].max()) if len(dondurulmus_ort) else 0.0
    maks_resnet_ort = float(resnet_ort["abs_diff_mean_acc"].max()) if len(resnet_ort) else 0.0

    print(
        f"  Koşul ortalaması maks |Δ test_acc_mean|:\n"
        f"    LP / kNN (eşik <= {LP_KNN_COND_MEAN_TOL:.4f})  : {maks_dondurulmus_ort:.6f}\n"
        f"    ResNet-18 (eşik <= {RESNET_COND_MEAN_TOL:.4f}) : {maks_resnet_ort:.6f}"
    )
    if maks_dondurulmus_ort > LP_KNN_COND_MEAN_TOL:
        tum_hatalar.append(
            f"LP/kNN koşul ortalaması farkı eşiği aştı: {maks_dondurulmus_ort:.6f} > {LP_KNN_COND_MEAN_TOL}"
        )
    if maks_resnet_ort > RESNET_COND_MEAN_TOL:
        tum_hatalar.append(
            f"ResNet-18 koşul ortalaması farkı eşiği aştı: {maks_resnet_ort:.6f} > {RESNET_COND_MEAN_TOL}"
        )

    # 3) bootstrap.csv
    boot_yol_a = kok_a / "results" / "bootstrap.csv"
    boot_yol_b = kok_b / "results" / "bootstrap.csv"
    if boot_yol_a.is_file() and boot_yol_b.is_file():
        boot_a = pd.read_csv(boot_yol_a, dtype={"shots": str})
        boot_b = pd.read_csv(boot_yol_b, dtype={"shots": str})
        bm = boot_a.merge(boot_b, on="comparison_id", suffixes=("_ref", "_yeni"))
        maks_obs = float((bm["observed_diff_yeni"] - bm["observed_diff_ref"]).abs().max())
        maks_low = float((bm["ci_low_yeni"] - bm["ci_low_ref"]).abs().max())
        maks_high = float((bm["ci_high_yeni"] - bm["ci_high_ref"]).abs().max())
        sifir_degisen = int((bm["ci_contains_zero_ref"] != bm["ci_contains_zero_yeni"]).sum())
        print(
            f"\n[3] results/bootstrap.csv ({len(bm)} karşılaştırma):\n"
            f"  maks |Δ observed_diff| = {maks_obs:.6f} | maks |Δ ci_low| = {maks_low:.6f} | "
            f"maks |Δ ci_high| = {maks_high:.6f} | GA sıfır kapsama değişimi = {sifir_degisen}"
        )

    # 4) hypothesis_decisions.csv
    dec_a = pd.read_csv(kok_a / "results" / "hypothesis_decisions.csv", dtype={"decision": str})
    dec_b = pd.read_csv(kok_b / "results" / "hypothesis_decisions.csv", dtype={"decision": str})
    dm = dec_a.merge(dec_b, on="hypothesis", suffixes=("_ref", "_yeni"))
    dm["ayni_karar"] = dm["decision_ref"] == dm["decision_yeni"]

    print("\n[4] results/hypothesis_decisions.csv (Birincil Hipotez Kararları):")
    for r in dm.to_dict(orient="records"):
        print(
            f"  {str(r['hypothesis']):8s}: ref='{r['decision_ref']}' ({float(r['observed_diff_ref']) * 100:+.3f} yp) "
            f"<-> yeni='{r['decision_yeni']}' ({float(r['observed_diff_yeni']) * 100:+.3f} yp) "
            f"[eşleşme={bool(r['ayni_karar'])}]"
        )
    if not bool(dm["ayni_karar"].all()):
        tum_hatalar.append("Birincil hipotez kararlarından en az biri değişti!")

    if tum_hatalar:
        print("\nSONUÇ: UYUMSUZLUK TESPİT EDİLDİ!")
        for h in tum_hatalar:
            print(f"  [HATA] {h}")
        return 1

    print("\nSONUÇ: BAŞARILI — Tüm bölme değişmezleri, doğruluk toleransları ve 5/5 hipotez kararı doğrulandı.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="İki BİL458 proje çıktı klasörünü/zip'ini karşılaştırır.")
    parser.add_argument("ref_path", type=Path, help="Referans çıktı klasörü veya ciktilar.zip yolu")
    parser.add_argument("new_path", type=Path, help="Yeni temiz çalıştırma çıktı klasörü veya ciktilar.zip yolu")
    args = parser.parse_args()

    with _resolve_output_root(args.ref_path) as kok_a, _resolve_output_root(args.new_path) as kok_b:
        return compare_two_outputs(kok_a, kok_b)


if __name__ == "__main__":
    sys.exit(main())
