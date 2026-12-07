#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
asama_b_kosul.py — H02 kartının Aşama B ön koşulu (kart "Öldürme kuralı"; yalnız ölçüm, KARAR deney-tahlilci'nindir):
  Aşama B (2'li ensemble'lar {s0,s1},{s0,s2},{s1,s2}) YALNIZ Aşama A şunları sağlarsa koşulur:
    (i)   doğruluk denetimi geçti (ens_val_dogrulama_ok=1) ve saldırı alt kümesinde temiz uyum ≥ 0.99, n = 1000;
    (ii)  ΔAuA = AuA(ens3) − ort(AuA s0,s1,s2) ≥ +2.0 puan (kart ÖLDÜR eşiği; altı → Aşama B koşulmaz);
    (iii) örnek düzeyi eşleştirilmiş bootstrap (B=10 000; birim = ens sağ kalımı − 3 seed'in sağ kalım ortalaması) %95 GA alt > 0;
    (iv)  İNCELE sınırının altında: ΔAuA ≤ +15 puan ve AuA ≤ 0.35 (kart "görülmemiş kadar iyi"; aşılırsa önce İNCELE).
kuyruk.py koşullu satır desteklemediği için Aşama B ayrı kuyruktur (kuyruk/tur1-h02b.jsonl); kaggle_k4.py Oturum B'de bu
betiği koşar ve yalnız rc=0 ise tur1-h02b'yi başlatır. Şef aynı betiği yerelde (runs_k4t1_A.zip açıldıktan sonra) koşabilir.

  python varyantlar/H02_ensemble/asama_b_kosul.py [--kuyruk tur1-h02]
Çıkış: 0 koşul sağlandı (B koşulur) · 1 sağlanmadı (B koşulmaz) · 2 veri yok/geçersiz (B koşulmaz; şefe).
Rapor: sonuclar/h02-asama-b-kosul.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
import k4_ortak as K  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kuyruk", default="tur1-h02")
    p.add_argument("--varyant", default="H02_ensemble")
    p.add_argument("--esik", type=float, default=0.02)
    p.add_argument("--n", type=int, default=1000, help="Aşama A örnek sayısı (kart: 1 000)")
    p.add_argument("--run", default=None, help="(test) koşum dizinini doğrudan ver")
    a = p.parse_args()
    import numpy as np
    aday = []
    for d in ([WS / "runs" / a.run] if a.run else (WS / "runs").glob("*/")):
        c, dn = d / "config.json", d / ".done"
        if not (c.exists() and dn.exists()):
            continue
        cj, dj = json.loads(c.read_text(encoding="utf-8")), json.loads(dn.read_text(encoding="utf-8"))
        kq = str(cj.get("kuyruk", ""))
        if a.run or (cj.get("varyant") == a.varyant and (kq == a.kuyruk or kq.startswith(a.kuyruk + "-"))
                     and int(cj.get("asama", 3)) == 3):
            aday.append((cj.get("baslangic", ""), d, dj))
    rapor = {"kuyruk": a.kuyruk, "varyant": a.varyant}
    out = WS / "sonuclar" / ("h02-asama-b-kosul.json" if not a.run else "h02-asama-b-kosul-TEST.json")
    out.parent.mkdir(exist_ok=True)
    basarili = [x for x in aday if x[2].get("rc") == 0 and (x[2].get("metrics") or {}).get("saldiri_n") == a.n]
    if not basarili:
        rapor.update({"kosul": False, "neden": f"Aşama A için başarılı (rc=0, n={a.n}) koşum yok (aday {len(aday)})"})
        K.atomik_json(out, rapor)
        print(f"[h02b] {rapor['neden']} → Aşama B KOŞULMAZ (rc=2)")
        return 2
    _, d, dj = sorted(basarili)[-1]
    m = dj["metrics"]
    kay = [json.loads(s) for s in (d / "saldiri_sonuclari.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    ens = K.sagkalim(kay)
    uyeler = (str(m["ens_uye_runlar"]).split(",") if m.get("ens_uye_runlar")
              else [K.REF_RUNS[s[1:]] for s in str(m.get("ens_uyeler", "s0,s1,s2")).split(",")])
    tek = []
    for r in uyeler:
        rk = K.ref_kayitlar(r, len(kay))
        assert [x["idx"] for x in rk] == [x["idx"] for x in kay]
        tek.append(K.sagkalim(rk))
    fark = ens - np.mean(np.stack(tek), 0)
    d_ort, ga_alt, ga_ust = K.eslesmis_bootstrap(fark)
    aua = float(m["val_aua_textfooler"])
    kosullar = {"i_dogrulama": bool(m.get("ens_val_dogrulama_ok") == 1 and m.get("saldiri_temiz_uyum", 0) >= 0.99),
                "ii_delta_ge_esik": bool(d_ort >= a.esik - 1e-12), "iii_ga_alt_gt_0": bool(ga_alt > 0),
                "iv_incele_alti": bool(d_ort <= 0.15 and aua <= 0.35)}
    kosul = all(kosullar.values())
    rapor.update({"run_id": d.name, "val_aua_textfooler": aua, "delta_aua": d_ort, "ga95": [ga_alt, ga_ust],
                  "delta_aua_metrics": m.get("delta_aua_vs_tekil"), "esik": a.esik, "kosullar": kosullar, "kosul": kosul,
                  "not": "Mekanik ön koşul; TUT/ÖLDÜR kararı deney-tahlilci'nin (kart). Aşama B yalnız M5 kanıtı içindir."})
    K.atomik_json(out, rapor)
    print(f"[h02b] {d.name}: AuA {aua:.4f}, ΔAuA {d_ort:+.4f} GA95 [{ga_alt:+.4f}, {ga_ust:+.4f}] koşullar {kosullar} → "
          f"Aşama B {'KOŞULUR' if kosul else 'KOŞULMAZ'}", flush=True)
    return 0 if kosul else 1


if __name__ == "__main__":
    sys.exit(main())
