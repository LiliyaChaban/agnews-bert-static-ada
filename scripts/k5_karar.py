#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
k5_karar.py — K5 ön-kayıtlı test karar kuralını (sonuclar/k5-test-plani.md §5; kullanıcı onayı 2026-10-25: G1'de "VE") MEKANİK
olarak hesaplar. Test parquet'ini OKUMAZ: yalnız k5-test kuyruğunun damgalı koşumlarının metrics.json'u, saldırı kayıtları
(textfooler/ pwws/ saldiri_sonuclari.jsonl) ve preds_test.npz (McNemar). Karar taslağını tahlilci yazar; bu betik sayıları verir.

Birincil: test_aua_textfooler (test alt kümesi 1 000, uyarlamalı, ρmax yok), H01_ada10 − baseline, seed {0,1,2} eşleştirilmiş.
  G1  ort ΔAuA ≥ +8.9 puan  VE  eşleştirilmiş t (n=3) p < 0.05
  G2  örnek-bootstrap (d_i = ort_seed H01 sağ kalım − ort_seed B sağ kalım; B=10 000, rng 2026) GA95 alt > 0
  G3  Δ test_accuracy (7 600) ≥ −1.0 puan  VE  Δ test_accuracy_temiz7550 ≥ −1.0 puan
  G4  artefaktsız ΔAuA ≥ 0.5 × genel ΔAuA
  G5  kırmızı bayrak yok: H01 test AuA ort ≤ 0.60, ΔAuA ≤ +35 puan, H01 test_acc ort ≤ 0.956, Δacc ≤ +0.8 puan
      (+ mekanik: n=3/3 eşleşik, sahte veri yok, alt küme hash'i, temiz uyum ≥ 0.99, plasebo: aynı seed kayıt özdeşliği < 0.90)
  Sonuç: G5 ✗ → İNCELE · G1 veya G2 ✗ → B · G3 ✗ → B (ödünleşim) · G4 ✗ → İNCELE · hepsi ✓ → A (GEÇTİ)
İkincil (kapı değil): S1 PWWS-500 (Δ, p, bootstrap, PWWS-Δ/TF-Δ aynı 500'de) · S2 post-hoc ρmax 0.3/0.2 · S3 val→test düşüşü
(Δtest < 0.5 × Δval → bayrak) · S4 sınıf/HTML/ajans, transfer sütunu, H02 ens3 vs tekil, H03 vs B, McNemar, replikasyon satırı.

  python scripts/k5_karar.py [--runs-dizini WS/runs] [--kuyruk-onek k5-test] [--cikti sonuclar/k5-karar-sayilar.json]
Çıkış: 0 hesaplandı · 3 veri eksik/tutarsız (karar hesaplanamaz).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "scripts"))

V_B, V_H, V_E, V_F = "k5_test_baseline-test", "k5_test_H01_ada10-test", "k5_test_H02_ens3-test", "k5_test_H03_freelb-test"
SEEDLER = ["0", "1", "2"]
ESIK = {"G1_delta": 0.089, "G1_p": 0.05, "G3_dacc": -0.010, "G4_oran": 0.5, "G5_aua": 0.60, "G5_delta": 0.35,
        "G5_acc": 0.956, "G5_dacc": 0.008, "uyum": 0.99, "plasebo": 0.90, "S3_oran": 0.5}
VAL_DELTA_YEDEK = {"tf": 0.2843333333333334, "pwws": 0.2606666666666667}   # tahlil-tur1/2-sayilar.json (yoksa)
LIT = (0.9443, 0.9514)
SIN = ["World", "Sports", "Business", "SciTech"]


def ttest_rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    if n < 2:
        return float("nan")
    sd = d.std(ddof=1)
    if sd == 0:
        return 0.0 if d.mean() != 0 else 1.0
    t = d.mean() / (sd / math.sqrt(n))
    try:
        from scipy import stats
        return float(2 * stats.t.sf(abs(t), n - 1))
    except ImportError:   # n=3 → df=2 kapalı biçim: p = 1 − |t|/sqrt(t²+2)
        if n == 3:
            return float(1 - abs(t) / math.sqrt(t * t + 2))
        raise


def boot(d, B=10000, tohum=2026):
    d = np.asarray(d, float)
    rng = np.random.default_rng(tohum)
    n = len(d)
    ort = np.empty(B)
    for b in range(0, B, 1000):
        k = min(1000, B - b)
        ort[b:b + k] = d[rng.integers(0, n, size=(k, n))].mean(1)
    return [float(d.mean()), float(np.quantile(ort, 0.025)), float(np.quantile(ort, 0.975))]


def mcnemar(a_iyi, b_iyi):
    try:
        from scipy import stats
        return float(stats.binomtest(b_iyi, a_iyi + b_iyi, 0.5).pvalue) if a_iyi + b_iyi else 1.0
    except ImportError:
        return float("nan")


def jsonl(p):
    return [json.loads(s) for s in Path(p).read_text(encoding="utf-8").splitlines() if s.strip()] if Path(p).exists() else None


def topla(runs, onek):
    """→ {varyant: {seed: kosum}} (aynı varyant/seed birden çoksa en yeni run_id)."""
    out = {}
    for d in sorted(runs.glob("*/")):
        c, dn, mj = d / "config.json", d / ".done", d / "metrics.json"
        if not (c.exists() and dn.exists() and mj.exists()):
            continue
        cj, dj = json.loads(c.read_text(encoding="utf-8")), json.loads(dn.read_text(encoding="utf-8"))
        if not str(cj.get("kuyruk", "")).startswith(onek) or int(cj.get("asama", 3)) != 3 or dj.get("rc") != 0:
            continue
        m = json.loads(mj.read_text(encoding="utf-8"))
        if m.get("k5_bolum") != "test" or m.get("k5_olcum_tamam") != 1:
            continue
        out.setdefault(cj["varyant"], {})[str(cj["seed"])] = {
            "run_id": d.name, "m": m, "tf": jsonl(d / "textfooler" / "saldiri_sonuclari.jsonl"),
            "pwws": jsonl(d / "pwws" / "saldiri_sonuclari.jsonl"), "npz": d / "preds_test.npz"}
    return out


def sag(kay):
    return np.array([r["sonuc"] == "FailedAttackResult" for r in kay], float)


def aua_cap(kay, cap):
    return float(np.mean([r["sonuc"] == "FailedAttackResult" or (r["sonuc"] == "SuccessfulAttackResult" and
                                                                 r["degisen_kelime"] / max(1, r["kelime_sayisi"]) > cap)
                          for r in kay]))


def kayit_esit(x, y):
    return {k: v for k, v in x.items() if k != "sure_sn"} == {k: v for k, v in y.items() if k != "sure_sn"}


def eslesmis(A, Bv, ad):
    a, b = np.array(A, float), np.array(Bv, float)
    return {"ad": ad, "H": a.tolist(), "B": b.tolist(), "H_ort": float(a.mean()), "B_ort": float(b.mean()),
            "H_std": float(a.std(ddof=1)) if len(a) > 1 else float("nan"), "B_std": float(b.std(ddof=1)) if len(b) > 1 else float("nan"),
            "fark": (a - b).tolist(), "ort_fark": float((a - b).mean()), "p": ttest_rel(a, b)}


def val_delta():
    out = dict(VAL_DELTA_YEDEK)
    try:
        t1 = json.loads((WS / "sonuclar" / "tahlil-tur1-sayilar.json").read_text(encoding="utf-8"))
        out["tf"] = t1["seed_eslesmis"]["val_aua_textfooler"]["ort_fark"]
        t2 = json.loads((WS / "sonuclar" / "tahlil-tur2-sayilar.json").read_text(encoding="utf-8"))
        out["pwws"] = t2["PWWS"]["bootstrap_ort"][0]
    except (OSError, KeyError):
        pass
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dizini", default=str(WS / "runs"))
    p.add_argument("--kuyruk-onek", default="k5-test")
    p.add_argument("--cikti", default=str(WS / "sonuclar" / "k5-karar-sayilar.json"))
    p.add_argument("--sahte-izinli", action="store_true", help="(yalnız CPU duman) k5_sahte_test=1 koşumları kabul et")
    a = p.parse_args()
    R = topla(Path(a.runs_dizini), a.kuyruk_onek)
    eksik = [f"{v}/s{s}" for v in (V_B, V_H) for s in SEEDLER if s not in R.get(v, {})]
    if eksik:
        print(f"VERİ EKSİK: {eksik} → karar hesaplanamaz (rc=3). Bulunan: { {v: sorted(x) for v, x in R.items()} }")
        return 3
    B = [R[V_B][s] for s in SEEDLER]
    H = [R[V_H][s] for s in SEEDLER]
    OUT = {"kosumlar": {v: {s: k["run_id"] for s, k in x.items()} for v, x in R.items()}, "esikler": ESIK}
    bayrak = []
    # ── mekanik denetimler
    sahte = [k["run_id"] for x in R.values() for k in x.values() if k["m"].get("k5_sahte_test")]
    if sahte and not a.sahte_izinli:
        bayrak.append(f"SAHTE veri koşumları: {sahte}")
    ref_idx = [int(r["idx"]) for r in B[0]["tf"]] if B[0]["tf"] else None
    for k in B + H:
        if not k["tf"] or [int(r["idx"]) for r in k["tf"]] != ref_idx:
            bayrak.append(f"{k['run_id']}: TF kayıtları yok/sıra farklı")
        if k["m"].get("saldiri_temiz_uyum", 0) < ESIK["uyum"]:
            bayrak.append(f"{k['run_id']}: TF temiz uyum {k['m'].get('saldiri_temiz_uyum')} < 0.99")
        if k["m"].get("k5_alt_kume_sha_sira") != B[0]["m"].get("k5_alt_kume_sha_sira"):
            bayrak.append(f"{k['run_id']}: alt küme hash'i farklı")
    if bayrak and any("kayıtları yok" in b for b in bayrak):
        print("VERİ TUTARSIZ:", bayrak)
        return 3
    plasebo = [sum(kayit_esit(x, y) for x, y in zip(h["tf"], b["tf"])) / len(b["tf"]) for h, b in zip(H, B)]
    OUT["plasebo_tf_kayit_ayni_oran"] = plasebo
    if max(plasebo) >= ESIK["plasebo"]:
        bayrak.append(f"plasebo: H01 ve B aynı seed TF kayıtları ≥ %90 özdeş ({plasebo})")
    SB, SH = np.stack([sag(k["tf"]) for k in B]), np.stack([sag(k["tf"]) for k in H])
    for k, s in zip(B + H, list(SB) + list(SH)):   # kayıttan yeniden hesap = metrics
        if abs(float(s.mean()) - k["m"]["test_aua_textfooler"]) > 1e-9:
            bayrak.append(f"{k['run_id']}: kayıttan AuA ≠ metrics")
    # ── G1/G2
    tf = eslesmis(SH.mean(1), SB.mean(1), "test_aua_textfooler")
    tf["bootstrap"] = boot(SH.mean(0) - SB.mean(0))
    tf["bootstrap_seed"] = [boot(SH[i] - SB[i]) for i in range(3)]
    OUT["birincil"] = tf
    G1 = tf["ort_fark"] >= ESIK["G1_delta"] and tf["p"] < ESIK["G1_p"]
    G2 = tf["bootstrap"][1] > 0
    # ── G3
    acc = eslesmis([k["m"]["test_accuracy"] for k in H], [k["m"]["test_accuracy"] for k in B], "test_accuracy")
    acc75 = eslesmis([k["m"]["test_accuracy_temiz7550"] for k in H], [k["m"]["test_accuracy_temiz7550"] for k in B],
                     "test_accuracy_temiz7550")
    OUT["temiz"] = {"7600": acc, "7550": acc75}
    G3 = acc["ort_fark"] >= ESIK["G3_dacc"] and acc75["ort_fark"] >= ESIK["G3_dacc"]
    # ── G4
    art = eslesmis([k["m"]["test_aua_textfooler_artefaktsiz"] for k in H], [k["m"]["test_aua_textfooler_artefaktsiz"] for k in B],
                   "test_aua_textfooler_artefaktsiz")
    art["n"] = H[0]["m"].get("test_aua_textfooler_artefaktsiz_n")
    art["oran_genel"] = art["ort_fark"] / tf["ort_fark"] if tf["ort_fark"] else float("nan")
    OUT["artefaktsiz"] = art
    G4 = tf["ort_fark"] > 0 and art["ort_fark"] >= ESIK["G4_oran"] * tf["ort_fark"]
    # ── G5
    g5 = {"H01_aua_ort": tf["H_ort"] <= ESIK["G5_aua"], "delta_aua": tf["ort_fark"] <= ESIK["G5_delta"],
          "H01_acc_ort": acc["H_ort"] <= ESIK["G5_acc"], "delta_acc": acc["ort_fark"] <= ESIK["G5_dacc"]}
    OUT["G5_ayrinti"] = {**g5, "H01_aua_seed_maks": float(SH.mean(1).max()), "mekanik_bayraklar": bayrak}
    G5 = all(g5.values()) and not bayrak
    G = {"G1": bool(G1), "G2": bool(G2), "G3": bool(G3), "G4": bool(G4), "G5": bool(G5)}
    if not G5:
        sonuc = "İNCELE (G5 kırmızı bayrak — GEÇTİ verilmez; teşhis, test yeniden açılmaz)"
    elif not (G1 and G2):
        sonuc = "B (GEÇEMEDİ — G1/G2 tutmadı; mekanizma + val→test düşüşü analizi)"
    elif not G3:
        sonuc = "B (ödünleşim — G3 temiz bedel > 1 puan)"
    elif not G4:
        sonuc = "İNCELE (G4 — kazanç artefakt bileşimine bağlı olabilir)"
    else:
        sonuc = "A (GEÇTİ)"
    OUT["kapilar"], OUT["sonuc"] = G, sonuc
    # ── S1 PWWS
    S = {}
    if all(k["pwws"] for k in B + H):
        PB, PH = np.stack([sag(k["pwws"]) for k in B]), np.stack([sag(k["pwws"]) for k in H])
        pw = eslesmis(PH.mean(1), PB.mean(1), "test_aua_pwws")
        pw["bootstrap"] = boot(PH.mean(0) - PB.mean(0))
        n5 = PB.shape[1]
        tf5 = eslesmis(SH[:, :n5].mean(1), SB[:, :n5].mean(1), "test_aua_textfooler_ilk500")
        pw["tf_ayni500"] = tf5
        pw["oran_pwws_tf"] = pw["ort_fark"] / tf5["ort_fark"] if tf5["ort_fark"] else float("nan")
        pw["iki_tarif_iddiasi_kurulur"] = bool(pw["ort_fark"] > 0 and pw["p"] < 0.05 and pw["bootstrap"][1] > 0)
        pw["artefaktsiz"] = eslesmis([k["m"]["test_aua_pwws_artefaktsiz"] for k in H], [k["m"]["test_aua_pwws_artefaktsiz"] for k in B],
                                     "test_aua_pwws_artefaktsiz")
        S["S1_pwws"] = pw
    # ── S2 ρmax
    S["S2_rho"] = {}
    for tarif in ("tf", "pwws"):
        for cap in (0.3, 0.2):
            if all(k[tarif] for k in B + H):
                S["S2_rho"][f"{tarif}_{cap}"] = eslesmis([aua_cap(k[tarif], cap) for k in H], [aua_cap(k[tarif], cap) for k in B],
                                                         f"{tarif} rho {cap}")
    # ── S3 val → test
    vd = val_delta()
    S["S3_val_test"] = {"tf_val": vd["tf"], "tf_test": tf["ort_fark"], "tf_oran": tf["ort_fark"] / vd["tf"],
                        "tf_bayrak": bool(tf["ort_fark"] < ESIK["S3_oran"] * vd["tf"])}
    if "S1_pwws" in S:
        S["S3_val_test"].update({"pwws_val": vd["pwws"], "pwws_test": S["S1_pwws"]["ort_fark"],
                                 "pwws_oran": S["S1_pwws"]["ort_fark"] / vd["pwws"],
                                 "pwws_bayrak": bool(S["S1_pwws"]["ort_fark"] < ESIK["S3_oran"] * vd["pwws"])})
    # ── S4
    y = np.array([int(r["etiket"]) for r in B[0]["tf"]])
    S["S4_sinif"] = {SIN[c]: {"B": float(SB[:, y == c].mean()), "H01": float(SH[:, y == c].mean()),
                              "delta": float(SH[:, y == c].mean() - SB[:, y == c].mean()), "n": int((y == c).sum())} for c in range(4)}
    S["S4_artefakt_grup"] = {g: eslesmis([k["m"].get(f"test_aua_textfooler_{g}", float("nan")) for k in H],
                                         [k["m"].get(f"test_aua_textfooler_{g}", float("nan")) for k in B], g) for g in ("html", "ajans")}
    S["S4_transfer_b0"] = {v: {s: k["m"].get("test_aua_tf_transfer_b0") for s, k in x.items()} for v, x in R.items()}
    S["S4_transfer_oz_b0"] = B[0]["m"].get("test_transfer_b0_oz_dogru_oran")
    S["S4_yan"] = {k_: eslesmis([k["m"].get(k_, float("nan")) for k in H], [k["m"].get(k_, float("nan")) for k in B], k_)
                   for k_ in ("test_ece", "test_nll", "test_macro_f1", "test_asr", "test_sorgu_ort", "test_pert_kelime_pct")}
    mc = []
    for h, b in zip(H, B):
        if h["npz"].exists() and b["npz"].exists():
            zh, zb = np.load(h["npz"]), np.load(b["npz"])
            dh, db = zh["pred"] == zh["label"], zb["pred"] == zb["label"]
            mc.append({"H_iyi": int((dh & ~db).sum()), "B_iyi": int((~dh & db).sum()),
                       "p": mcnemar(int((dh & ~db).sum()), int((~dh & db).sum()))})
    S["S4_mcnemar_temiz"] = mc
    if V_E in R and R[V_E].get("0", {}).get("tf"):
        e = R[V_E]["0"]
        se = sag(e["tf"])
        S["S4_H02_ens3"] = {"aua": float(se.mean()), "tekil_ort": float(SB.mean()), "delta": float(se.mean() - SB.mean()),
                            "bootstrap": boot(se - SB.mean(0)), "test_accuracy": e["m"].get("test_accuracy"),
                            "aua_pwws": e["m"].get("test_aua_pwws"), "transfer_b0": e["m"].get("test_aua_tf_transfer_b0"),
                            "transfer_eksi_uyarlamali": (e["m"].get("test_aua_tf_transfer_b0") or float("nan")) - float(se.mean())}
    if all(s in R.get(V_F, {}) for s in SEEDLER):
        F = [R[V_F][s] for s in SEEDLER]
        SF = np.stack([sag(k["tf"]) for k in F])
        hf = eslesmis(SF.mean(1), SB.mean(1), "H03 test_aua_textfooler")
        hf["bootstrap"] = boot(SF.mean(0) - SB.mean(0))
        hf["acc"] = eslesmis([k["m"]["test_accuracy"] for k in F], [k["m"]["test_accuracy"] for k in B], "H03 test_accuracy")
        if all(k["pwws"] for k in F):
            hf["pwws"] = eslesmis([sag(k["pwws"]).mean() for k in F], [sag(k["pwws"]).mean() for k in B], "H03 test_aua_pwws")
        S["S4_H03"] = hf
    S["S4_replikasyon"] = {"baseline_test_acc_ort": acc["B_ort"], "lit_aralik": LIT,
                           "aralikta": bool(LIT[0] <= acc["B_ort"] <= LIT[1]), "not": "bilgi; replikasyon kapısı val'de YEŞİL, yeniden açılmaz"}
    OUT["ikincil"] = S
    Path(a.cikti).parent.mkdir(parents=True, exist_ok=True)
    Path(a.cikti).write_text(json.dumps(OUT, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    pz = lambda x: f"{100 * x:+.2f}"  # noqa: E731
    print(f"# K5 mekanik karar — {sonuc}")
    print(f"TF-AuA test: B {tf['B_ort']:.4f} ({', '.join(f'{v:.3f}' for v in tf['B'])}) · H01 {tf['H_ort']:.4f} "
          f"({', '.join(f'{v:.3f}' for v in tf['H'])}) · Δ {pz(tf['ort_fark'])} puan p={tf['p']:.4g} · "
          f"bootstrap [{pz(tf['bootstrap'][1])}, {pz(tf['bootstrap'][2])}]")
    print(f"temiz Δacc 7600 {pz(acc['ort_fark'])} · 7550 {pz(acc75['ort_fark'])} · artefaktsız Δ {pz(art['ort_fark'])} "
          f"(oran {art['oran_genel']:.2f})")
    print("kapılar: " + " ".join(f"{k}={'✓' if v else '✗'}" for k, v in G.items()) + (f" · bayraklar {bayrak}" if bayrak else ""))
    if "S1_pwws" in S:
        pw = S["S1_pwws"]
        print(f"S1 PWWS Δ {pz(pw['ort_fark'])} p={pw['p']:.4g} GA [{pz(pw['bootstrap'][1])}, {pz(pw['bootstrap'][2])}] "
              f"oran PWWS/TF(500) {pw['oran_pwws_tf']:.2f} · iki-tarif iddiası {'kurulur' if pw['iki_tarif_iddiasi_kurulur'] else 'KURULMAZ'}")
    print(f"S3 val→test TF {pz(vd['tf'])} → {pz(tf['ort_fark'])} (bayrak {S['S3_val_test']['tf_bayrak']})")
    print(f"yazıldı: {a.cikti}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
