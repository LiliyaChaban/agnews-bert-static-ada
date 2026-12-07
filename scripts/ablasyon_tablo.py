# -*- coding: utf-8 -*-
"""Ablasyon tablosu (yalnız val, ≥3 seed, seed-eşleştirmeli) → sonuclar/ablasyon.csv + sonuclar/ablasyon.md.

Kazanan zinciri tek adımlıdır: baseline → H01 (+9 386 TextFooler-ADA satırı). Ablasyonlar:
  A0  tam model (H01)
  A1  ADA satırlarını çıkar                 → baseline (K3)
  A2  adversaryal seçimi rastgeleye çevir   → H04 (aynı kaynak, aynı k_i, aynı aday uzayı, model sorgusuz)
Girdi: sonuclar/leaderboard.csv (önce leaderboard.py koşar).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

WS = Path(__file__).resolve().parents[1]
SATIR = [("A0", "tam model (H01: train + 9 386 TF-ADA)", "H01_ada10", "pwws_H01_ada10"),
         ("A1", "ADA satırları çıkarıldı (= baseline)", "baseline", "pwws_baseline"),
         ("A2", "ADA seçimi rastgele (H04: aynı kaynak/k_i/aday uzayı, sorgusuz)", "H04_rastgele_ikame", "pwws_H04_rastgele_ikame")]
METRIK = [("val_aua_textfooler", 0), ("val_aua_pwws", 1), ("val_accuracy", 0)]


def seedler(d, v, m):
    s = d[(d.varyant == v)].dropna(subset=[m]).sort_values("seed")
    return dict(zip(s.seed.astype(int), s[m].astype(float))), s.run_id.tolist()


def main():
    d = pd.read_csv(WS / "sonuclar" / "leaderboard.csv", low_memory=False)
    rows = []
    for kod, ad, v_tf, v_pw in SATIR:
        for m, pw in METRIK:
            v = v_pw if pw else v_tf
            x, runs = seedler(d, v, m)
            ref, _ = seedler(d, (SATIR[0][3] if pw else SATIR[0][2]), m)
            assert len(x) >= 3 and set(x) == set(ref), (v, m, x)
            a = np.array([x[s] for s in sorted(x)]); r = np.array([ref[s] for s in sorted(ref)])
            fark = a - r
            p = float(stats.ttest_rel(a, r).pvalue) if kod != "A0" else float("nan")
            rows.append({"kod": kod, "ablasyon": ad, "varyant": v, "metrik": m, "n_seed": len(a),
                         "s0": a[0], "s1": a[1], "s2": a[2], "ort": round(a.mean(), 4), "std": round(a.std(ddof=1), 4),
                         "fark_vs_A0_puan": round(fark.mean() * 100, 2), "p_eslestirilmis": round(p, 4) if p == p else "",
                         "runlar": ";".join(runs)})
    df = pd.DataFrame(rows)
    df.to_csv(WS / "sonuclar" / "ablasyon.csv", index=False, encoding="utf-8")
    md = ["# Ablasyon (val, 3 seed, seed-eşleştirmeli; fark = ablasyon − tam model, puan)", "",
          "| kod | ablasyon | metrik | ort ± std | fark vs A0 | p |", "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['kod']} | {r['ablasyon']} | {r['metrik']} | {r['ort']:.4f} ± {r['std']:.4f} | "
                  f"{r['fark_vs_A0_puan']:+.2f} | {r['p_eslestirilmis']} |")
    md += ["", "Not: n = 3, df = 2. H04 kartı (§C) için örnek-bootstrap GA'ları `sonuclar/h04-karar.md`'dedir. "
           "PWWS 500 örnek, TF 1 000 örnek, accuracy 6 000 val örneği; tümü uyarlamalı."]
    (WS / "sonuclar" / "ablasyon.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
