"""
README.md içindeki tüm sonuç tablolarının results/*.csv dosyalarıyla birebir eşleştiğini doğrulayan araç.

Kullanım:
    python scripts/check_readme.py [repo_koku]

Bu betik notebook dışındadır (Kaggle ortamında README.md bulunmadığı için ayrı araç olarak çalışır).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd


def _extract_marked_table_rows(readme_text: str, marker_name: str) -> list[list[str]]:
    """<!-- TABLE:NAME --> ile <!-- /TABLE:NAME --> arasındaki veri satırlarını hücre listesi olarak döndürür."""
    desen = rf"<!--\s*TABLE:{re.escape(marker_name)}\s*-->(.*?)<!--\s*/TABLE:{re.escape(marker_name)}\s*-->"
    eslesme = re.search(desen, readme_text, flags=re.DOTALL)
    if eslesme is None:
        raise AssertionError(f"README.md içinde tablo işaretleyicisi bulunamadı: TABLE:{marker_name}")

    ham_satirlar = [
        s.strip()
        for s in eslesme.group(1).strip().splitlines()
        if s.strip().startswith("|")
    ]
    if len(ham_satirlar) < 3:
        raise AssertionError(f"TABLE:{marker_name} içinde geçerli Markdown tablosu bulunamadı.")

    veri_satirlari: list[list[str]] = []
    for satir in ham_satirlar[2:]:  # başlık ve ayırıcı satırdan sonrası
        hucreler = [h.strip().strip("`") for h in satir.strip("|").split("|")]
        veri_satirlari.append(hucreler)
    return veri_satirlari


def _fmt_mean_std_pct(mean_val: float, std_val: float) -> str:
    return f"{mean_val * 100.0:.2f} ± {std_val * 100.0:.2f}"


def verify_readme_against_csvs(repo_root: Path) -> None:
    """README.md içindeki 6 sonuç tablosunun tamamını results/*.csv kayıtlarıyla birebir karşılaştırır."""
    readme_path = repo_root / "README.md"
    results_dir = repo_root / "results"
    readme_text = readme_path.read_text(encoding="utf-8")

    sum_df = pd.read_csv(results_dir / "summary.csv", dtype={"shots": str})
    dec_df = pd.read_csv(results_dir / "hypothesis_decisions.csv", dtype={"decision": str})
    spat_df = pd.read_csv(results_dir / "spatial_nearest_distance_summary.csv")
    comp_df = pd.read_csv(results_dir / "complexity.csv")

    def _sum_lookup(split: str, res: int, shots: str, model: str, clf: str) -> pd.Series:
        alt = sum_df[
            (sum_df["split"] == split)
            & (sum_df["resolution"].astype(int) == int(res))
            & (sum_df["shots"].astype(str) == str(shots))
            & (sum_df["model"] == model)
            & (sum_df["classifier"] == clf)
        ]
        assert len(alt) == 1, f"summary.csv içinde tekil satır bulunamadı: {(split, res, shots, model, clf)}"
        return alt.iloc[0]

    # 1) HYPOTHESIS_DECISIONS
    t_dec = _extract_marked_table_rows(readme_text, "HYPOTHESIS_DECISIONS")
    assert len(t_dec) == len(dec_df), "HYPOTHESIS_DECISIONS satır sayısı uyuşmuyor!"
    for r_md, (_, r_csv) in zip(t_dec, dec_df.iterrows()):
        assert r_md[0] == str(r_csv["hypothesis"]), f"Hipotez kodu uyuşmuyor: {r_md[0]} != {r_csv['hypothesis']}"
        assert r_md[2] == f"{float(r_csv['observed_diff']) * 100.0:+.3f}", f"{r_md[0]} observed_diff uyuşmuyor: {r_md[2]}"
        assert r_md[3] == f"{float(r_csv['ci_low']) * 100.0:+.3f}", f"{r_md[0]} ci_low uyuşmuyor: {r_md[3]}"
        assert r_md[4] == f"{float(r_csv['ci_high']) * 100.0:+.3f}", f"{r_md[0]} ci_high uyuşmuyor: {r_md[4]}"
        assert r_md[5] == f"{int(r_csv['positive_seeds'])}/{int(r_csv['n_seeds'])}", f"{r_md[0]} pozitif tohum uyuşmuyor!"
        assert r_md[6] == str(r_csv["decision"]), f"{r_md[0]} karar metni uyuşmuyor: {r_md[6]} != {r_csv['decision']}"

    # 2) E1_MAIN
    t_e1 = _extract_marked_table_rows(readme_text, "E1_MAIN")
    assert len(t_e1) == 7, f"E1_MAIN 7 satır olmalıydı, alınan: {len(t_e1)}"
    for r_md in t_e1:
        m_adi, clf_adi, n_str, acc_str, f1_str = r_md
        r_csv = _sum_lookup("random", 224, "all", m_adi, clf_adi)
        assert int(n_str) == int(r_csv["n_runs"]), f"E1 {m_adi}/{clf_adi} n_runs uyuşmuyor!"
        assert acc_str == _fmt_mean_std_pct(float(r_csv["test_acc_mean"]), float(r_csv["test_acc_std"])), (
            f"E1 {m_adi}/{clf_adi} doğruluk uyuşmuyor: README='{acc_str}'"
        )
        assert f1_str == _fmt_mean_std_pct(float(r_csv["test_macro_f1_mean"]), float(r_csv["test_macro_f1_std"])), (
            f"E1 {m_adi}/{clf_adi} Macro-F1 uyuşmuyor: README='{f1_str}'"
        )

    # 3) E2_FEWSHOT_LP
    t_e2 = _extract_marked_table_rows(readme_text, "E2_FEWSHOT_LP")
    assert [r[0] for r in t_e2] == ["1", "5", "10", "100", "all"]
    for r_md in t_e2:
        k_str, sat_s, web_s, clip_s, rn_s = r_md
        for hucre, (m_adi, clf_adi) in [
            (sat_s, ("dinov3_sat", "lp")),
            (web_s, ("dinov3_web", "lp")),
            (clip_s, ("clip", "lp")),
            (rn_s, ("resnet18", "finetune")),
        ]:
            r_csv = _sum_lookup("random", 224, k_str, m_adi, clf_adi)
            beklenen = _fmt_mean_std_pct(float(r_csv["test_acc_mean"]), float(r_csv["test_acc_std"]))
            assert hucre == beklenen, f"E2 K={k_str} {m_adi} uyuşmuyor: README='{hucre}', CSV='{beklenen}'"

    # 4) E3_E4_ABLATION
    t_ab = _extract_marked_table_rows(readme_text, "E3_E4_ABLATION")
    assert len(t_ab) == 8
    for r_md in t_ab:
        bolme, coz_s, k_str, sat_s, web_s, clip_s = r_md
        coz = int(coz_s)
        for hucre, m_adi in [(sat_s, "dinov3_sat"), (web_s, "dinov3_web"), (clip_s, "clip")]:
            if m_adi == "clip" and coz != 224:
                assert hucre == "-", f"CLIP {coz} px hücresi '-' olmalıydı: {hucre}"
                continue
            r_csv = _sum_lookup(bolme, coz, k_str, m_adi, "lp")
            beklenen = _fmt_mean_std_pct(float(r_csv["test_acc_mean"]), float(r_csv["test_acc_std"]))
            assert hucre == beklenen, (
                f"E3/E4 ({bolme}, {coz}, K={k_str}, {m_adi}) uyuşmuyor: README='{hucre}', CSV='{beklenen}'"
            )

    # 5) SPATIAL_PROXIMITY
    t_sp = _extract_marked_table_rows(readme_text, "SPATIAL_PROXIMITY")
    assert len(t_sp) == 2
    for r_md in t_sp:
        bolme, n_s, p25_s, med_s, p75_s, adet_s, oran_s = r_md
        r_csv = spat_df[spat_df["split"] == bolme].iloc[0]
        assert int(n_s) == int(r_csv["n_test"])
        assert p25_s == f"{float(r_csv['p25_km']):.2f}"
        assert med_s == f"{float(r_csv['median_km']):.2f}"
        assert p75_s == f"{float(r_csv['p75_km']):.2f}"
        assert int(adet_s) == int(r_csv["lt_1km_count"])
        assert oran_s == f"{float(r_csv['lt_1km_ratio']) * 100.0:.2f}"

    # 6) COMPLEXITY
    t_cp = _extract_marked_table_rows(readme_text, "COMPLEXITY")
    assert len(t_cp) == len(comp_df)
    for r_md, (_, r_csv) in zip(t_cp, comp_df.iterrows()):
        m_adi, coz_s, tot_p, tr_p, gflop_s, hiz_s, sure_s = r_md
        assert m_adi == str(r_csv["model"]) and int(coz_s) == int(r_csv["resolution"])
        assert int(tot_p) == int(r_csv["total_params"])
        assert int(tr_p) == int(r_csv["trainable_params"])
        assert gflop_s == f"{float(r_csv['flops_per_image']) / 1e9:.2f}", (
            f"COMPLEXITY {m_adi}/{coz_s} GFLOP uyuşmuyor: README='{gflop_s}'"
        )
        assert hiz_s == f"{float(r_csv['throughput_img_per_s']):.3f}", (
            f"COMPLEXITY {m_adi}/{coz_s} hız uyuşmuyor: README='{hiz_s}', CSV='{float(r_csv['throughput_img_per_s']):.3f}'"
        )
        if pd.isna(r_csv["feature_extract_time_s"]):
            assert sure_s == "-"
        else:
            assert sure_s == f"{float(r_csv['feature_extract_time_s']):.3f}", (
                f"COMPLEXITY {m_adi}/{coz_s} süre uyuşmuyor: README='{sure_s}', CSV='{float(r_csv['feature_extract_time_s']):.3f}'"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="README.md sonuç tablolarını results/*.csv ile doğrular.")
    parser.add_argument("repo_root", nargs="?", default=".", type=Path, help="Depo kök klasörü (varsayılan: .)")
    args = parser.parse_args()
    verify_readme_against_csvs(args.repo_root.resolve())
    print("DOĞRULANDI: README.md içindeki 6 tablonun tamamı results/*.csv dosyalarıyla birebir eşleşiyor.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
