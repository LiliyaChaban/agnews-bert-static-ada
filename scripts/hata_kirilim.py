# -*- coding: utf-8 -*-
"""Hata kırılımı önce/sonra (baseline → kazanan H01), yalnız val.

Girdi: k35_hata_analizi.py çıktıları (sonuclar/hata-analizi-*.csv ve hata-analizi-H01-*.csv).
Çıktı: sonuclar/hata-kirilim.csv (grup türü, grup, metrik, önce, sonra, fark).
Yeniden üretmek için: önce k35_hata_analizi.py (varsayılan = baseline; --runs <H01 s0,s1,s2> --etiket H01), sonra bu betik.
"""
import sys
from pathlib import Path
import pandas as pd

S = Path(__file__).resolve().parents[1] / "sonuclar"
KIRILIM = {  # dosya ekiyle: grup sütunu, karşılaştırılan metrikler
    "sinif": ("sinif", ["acc_ort", "aua_ort", "asr_ort", "degisen_kelime_pct_basarili", "sorgu_ort_saldirilan"]),
    "uzunluk": ("token_dilim", ["acc_ort", "aua_ort", "asr_ort", "sorgu_ort"]),
    "artefakt": ("grup", ["acc_ort", "aua_ort", "asr_ort"]),
}


def main():
    satir = []
    for ek, (g, metrikler) in KIRILIM.items():
        b = pd.read_csv(S / f"hata-analizi-{ek}.csv").set_index(g)
        h = pd.read_csv(S / f"hata-analizi-H01-{ek}.csv").set_index(g)
        for grup in b.index:
            if grup not in h.index:
                continue
            for m in metrikler:
                if m in b.columns and m in h.columns:
                    once, sonra = float(b.at[grup, m]), float(h.at[grup, m])
                    satir.append({"kirilim": ek, "grup": grup, "metrik": m, "baseline": round(once, 4),
                                  "H01": round(sonra, 4), "fark": round(sonra - once, 4)})
    kb = pd.read_csv(S / "hata-analizi-kelime-turu.csv"); kh = pd.read_csv(S / "hata-analizi-H01-kelime-turu.csv")
    for (kap, tur), r in kb.set_index(["kapsam", "tur"]).iterrows():
        try:
            s = kh.set_index(["kapsam", "tur"]).loc[(kap, tur)]
        except KeyError:
            continue
        satir.append({"kirilim": f"kelime_turu:{kap}", "grup": tur, "metrik": "pct", "baseline": r["pct"], "H01": s["pct"],
                      "fark": round(s["pct"] - r["pct"], 2)})
    df = pd.DataFrame(satir)
    df.to_csv(S / "hata-kirilim.csv", index=False, encoding="utf-8")
    print(f"YAZILDI: sonuclar/hata-kirilim.csv ({len(df)} satır)")
    print(df[df.metrik.isin(["aua_ort", "pct"])].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
