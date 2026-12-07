#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
h04_karar_sina.py — scripts/h04_karar.py'nin SAHTE H04 koşumlarıyla sınanması (CPU; ölçüm DEĞİL). Her senaryo için geçici bir
kök kurulur: GERÇEK referans koşumları (B/H01 TF + PWWS kayıtları; runs/'tan kopya), gerçek alt küme dosyaları ve sahte H04
koşumları (seed s'de her örnek q olasılıkla H01_s sonucunu, aksi hâlde B_s sonucunu alır → R ≈ q; K4 için H01 sonucu + başarılı →
başarısız çevirme f). Beklenen sınıf çıkmazsa rc=1.

  python scripts/h04_karar_sina.py --gecici <scratch dizini>
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "scripts"))
import h04_karar as HK  # noqa: E402

SAHTE_SHA = "ab" * 32
SAHTE_TRAIN_SHA = "cd" * 32
META_OK = {"ada_ornekleri_sha256": SAHTE_SHA, "n_eklenen": 9386, "sorgu_sayaci": 0, "dur": [], "eslesme_orani": 1.0,
           "eksik_oran": 0.0, "eksik_satir": 0, "ozgun_ayni_oran": 0.0, "h01_ayni_oran": 0.0}


def kopya_ref(kok):
    for run in [*HK.B_TF.values(), *HK.H01_TF.values(), *HK.B_PW.values(), *HK.H01_PW.values()]:
        d = kok / "runs" / run
        d.mkdir(parents=True, exist_ok=True)
        for ad in ("metrics.json", "config.json", ".done", "saldiri_sonuclari.jsonl"):
            if (WS / "runs" / run / ad).exists():
                shutil.copy2(WS / "runs" / run / ad, d / ad)
    (kok / "data" / "splits").mkdir(parents=True, exist_ok=True)
    for ad in ("ag_news_val_saldiri1000_seed2026.json", "ag_news_val_saldiri500_pwws_seed2026.json"):
        shutil.copy2(WS / "data" / "splits" / ad, kok / "data" / "splits" / ad)


def oku(run):
    return [json.loads(s) for s in (WS / "runs" / run / "saldiri_sonuclari.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]


def karistir(kb, k1, q, f, rng):
    out = []
    for xb, x1 in zip(kb, k1):
        x = dict(x1 if rng.random() < q else xb)
        if f and x["sonuc"] == "SuccessfulAttackResult" and rng.random() < f:
            x["sonuc"], x["saldirilmis_metin"], x["degisen_kelime"] = "FailedAttackResult", None, 0
        out.append(x)
    return out


def sahte_kos(kok, ad, varyant, kuyruk, seed, kay, m_ek, zaman):
    import numpy as np
    run = f"20261106-{zaman}_{varyant}_s{seed}"
    d = kok / "runs" / run
    d.mkdir(parents=True, exist_ok=True)
    (d / "saldiri_sonuclari.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in kay), encoding="utf-8")
    aua = float(np.mean([x["sonuc"] == "FailedAttackResult" for x in kay]))
    m = {ad: aua, "m4_testsiz": 1, **m_ek}
    (d / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
    (d / "config.json").write_text(json.dumps({"run_id": run, "varyant": varyant, "seed": str(seed), "kuyruk": kuyruk, "asama": 3}),
                                   encoding="utf-8")
    (d / ".done").write_text(json.dumps({"rc": 0, "metrics_var": True, "metrics": m}), encoding="utf-8")
    return run


def senaryo_kur(kok, q_tf, f_tf=0.0, q_pw=None, f_pw=None, seedler=("0", "1", "2"), meta=None, train_sha=SAHTE_TRAIN_SHA,
                acc_ek=0.0002):
    import numpy as np
    if kok.exists():
        shutil.rmtree(kok)
    kopya_ref(kok)
    v = kok / "varyantlar" / "H04_rastgele_ikame"
    v.mkdir(parents=True, exist_ok=True)
    (v / "ada_meta.json").write_text(json.dumps(meta or META_OK), encoding="utf-8")
    q_pw = q_tf if q_pw is None else q_pw
    f_pw = f_tf if f_pw is None else f_pw
    for s in seedler:
        rng = np.random.default_rng([99, int(s)])
        mb = json.loads((WS / "runs" / HK.B_TF[s] / "metrics.json").read_text(encoding="utf-8"))
        kt = karistir(oku(HK.B_TF[s]), oku(HK.H01_TF[s]), q_tf, f_tf, rng)
        tf_run = sahte_kos(kok, "val_aua_textfooler", "H04_rastgele_ikame", "tur3-h04", s, kt,
                           {"val_accuracy": mb["val_accuracy"] + acc_ek, "ada_dosya_sha256": SAHTE_SHA,
                            "train_ada_dosya_sha256": train_sha, "ada_n_eklenen": 9386, "n_train_ozgun": 114000, "epoch": 3.0,
                            "saldiri_n": 1000, "egitim_sure_orani_vs_ebeveyn": 1.05}, f"1{s}0000")
        kp = karistir(oku(HK.B_PW[s]), oku(HK.H01_PW[s]), q_pw, f_pw, rng)
        sahte_kos(kok, "val_aua_pwws", "pwws_H04_rastgele_ikame", "tur3-h04p", s, kp,
                  {"olculen_run": tf_run, "saldiri_n": 500, "val_aua_tf_transfer_b0": 0.8}, f"2{s}0000")


SENARYOLAR = [
    # ad, beklenen sınıf, kur argümanları, ek karar argümanları
    ("K1", "K1", dict(q_tf=0.22), []),
    ("K1-0", "K1/K1-0", dict(q_tf=0.04), []),
    ("K2", "K2", dict(q_tf=0.95), []),
    ("K3", "K3", dict(q_tf=0.55), []),
    ("K3_pwws_K1", "K3", dict(q_tf=0.55, q_pw=0.12), []),
    ("K4", "K4", dict(q_tf=1.0, f_tf=0.12), []),
    ("K5", "K5", dict(q_tf=0.82), []),
    ("K0_sorgu", "K0", dict(q_tf=0.55, meta={**META_OK, "sorgu_sayaci": 3}), []),
    ("K0_n2", "K0", dict(q_tf=0.55, seedler=("0", "1")), []),
    ("K0_plasebo", "K0", dict(q_tf=0.55, train_sha="d61775c20b2b05b7601de2a39d840c651a363d662be2324369e893e1179ba0ef"), []),
    ("K0_eslesme", "K0", dict(q_tf=0.55, meta={**META_OK, "eslesme_orani": 0.97}), []),
    ("K0_incele", "K0", dict(q_tf=1.0, f_tf=0.25), []),
    ("K4_incele_aciklandi", "K4", dict(q_tf=1.0, f_tf=0.25), ["--incele-aciklandi", "SINAMA: sahte veri"]),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gecici", required=True)
    p.add_argument("--n-boot", type=int, default=10000)
    a = p.parse_args()
    g = Path(a.gecici)
    g.mkdir(parents=True, exist_ok=True)
    sonuc, hata = [], 0
    for ad, bek, kur, ek in SENARYOLAR:
        kok = g / f"h04karar_{ad}"
        senaryo_kur(kok, **kur)
        cikti = kok / "sonuclar" / "h04-karar"
        r = subprocess.run([sys.executable, str(WS / "scripts" / "h04_karar.py"), "--kok", str(kok), "--cikti", str(cikti),
                            "--n-boot", str(a.n_boot)] + ek, capture_output=True, text=True, encoding="utf-8", errors="replace")
        try:
            j = json.loads(Path(str(cikti) + ".json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            print(r.stdout[-3000:], r.stderr[-3000:])
            raise
        bek_s, _, bek_alt = bek.partition("/")
        ok = (j["sinif"] == bek_s and (j.get("alt_bayrak") or "") == bek_alt and (r.returncode == 3) == (bek_s == "K0"))
        hata += not ok
        tf = j.get("tf") or {}
        sonuc.append((ad, bek, j["sinif"], j.get("alt_bayrak"), r.returncode, tf.get("R"), tf.get("D4"), tf.get("D"),
                      j.get("pwws_sinif"), (j.get("K0_nedenleri") or [""])[0][:90], ok))
    print("| senaryo | beklenen | çıkan | alt | rc | R | Δ4 | D | PWWS | K0 nedeni (ilk) | ok |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for s in sonuc:
        f = lambda x: "—" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))  # noqa: E731
        print("| " + " | ".join(f(x) for x in s) + " |")
    print(f"SONUÇ: {len(sonuc) - hata}/{len(sonuc)} senaryo beklenen sınıfı verdi")
    return 0 if not hata else 1


if __name__ == "__main__":
    sys.exit(main())
