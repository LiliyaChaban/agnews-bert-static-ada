#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
h04_karar.py — H04 (hipotezler/H04.md; ön-kayıt hipotezler/ONKAYIT-H04.sha256) mekanizma sınıfı K0–K5, kart §C + §F'nin MEKANİK
uygulaması (CPU; yalnız validation kayıtları okunur, test dosyası açılmaz). Karar dili §D'den seçilir; sayılar doldurulur.

Referanslar (§F.4; yeniden koşulmaz):
  TF  : B  = 20261014-175107/-193251/-211400_baseline_s{0,1,2} · H01 = 20261016-173414/-191512/-205539_H01_ada10_s{0,1,2}
        alt küme data/splits/ag_news_val_saldiri1000_seed2026.json (1 000; sha sirali ef8a6d5a…, sira f02048e9…)
  PWWS: B  = 20261020-151108/-152132/-153158_pwws_baseline_s{0,1,2} · H01 = 20261020-151607/-152633/-153658_pwws_H01_ada10_s{0,1,2}
        alt küme data/splits/ag_news_val_saldiri500_pwws_seed2026.json (= 1 000'liğin ilk 500'ü)
  H04 : kuyruk tur3-h04 (TF eğitim+saldırı, varyant H04_rastgele_ikame, aşama 3) ve tur3-h04p (pwws_H04_rastgele_ikame); devam
        adları (-devamN, -rN) dahil; seed başına en yeni rc=0 koşum. --h04-tf / --h04-pwws ile açıkça verilebilir.
Tanımlar (§C; seed eşleştirmeli s0↔s0, s1↔s1, s2↔s2; puan = ×100):
  Δ4 = ort_s(H04_s − B_s), p4 eşleştirilmiş t (df=2);  D = ort_s(H01_s − H04_s), pD;  Δ1 = ort_s(H01_s − B_s) (yeniden hesap;
  +28.43 ± 0.005 değilse referans uyuşmazlığı → K0);  R = Δ4/Δ1.  PWWS (§F.1): R_pwws = Δ4_pwws/Δ1_pwws, Δ1_pwws = +26.07 (aynı denetim).
  Örnek-bootstrap: B = 10 000, numpy default_rng(2026), örnek indeksleri ortak yeniden örneklenir (9 model birlikte: seed-ortalamalı
  örnek başı farklar aynı çekilişte) → GA4, GA_D, GA_R (%2.5/%97.5); R her çekilişte Δ4*/Δ1*. PWWS için ayrı rng(2026), n=500.
Sınıf (ilk tutan; §C; §F.2: birincil yalnız TF; PWWS yalnız tutarlılık/niteleyici, K1↔K2 → K5 kuralı KALDIRILDI):
  K0 §F DUR/bekçi ihlali, n < 3, kayıt/sha/sıra uyuşmazlığı, ya da İNCELE eşiği (Δ4 > +35, ort. AuA_H04 > 0.60, D ≤ −8.9,
     ort. val_acc_H04 > 0.956, Δval_acc > +0.8) aşılıp --incele-aciklandi verilmedi
  K4 D ≤ −3.0 ve GA_D üst < 0 · K1 R ≤ 0.35 ve GA_D alt > 0 ve pD < 0.05 (K1-0: Δ4 < +3.0 veya GA4 alt ≤ 0)
  K2 R ≥ 0.80 ve D < +5.0 ve GA_R alt ≥ 0.60 · K3 0.35 < R < 0.80 ve GA_D alt > 0 ve GA4 alt > 0 · K5 diğer
İkincil (rapor; sınıfı değiştirmez): ρmax 0.5/0.3/0.2 post-hoc Δ4_ρ, R_ρ (ön-kayıtlı öngörü R_ρ0.3 < R_yok), Δval_acc ve bedel
bayrağı (Δacc < −1.0 veya val_acc < 0.940), artefaktsız Δ4, "baseline'a karşı TUT koşulları", süre oranı (> 1.15 not), transfer
sütunu (val_aua_tf_transfer_b0; karar girdisi DEĞİL, §F.3).

  python scripts/h04_karar.py [--kok WS] [--cikti sonuclar/h04-karar] [--incele-aciklandi "<tahlilci notu>"]
Çıkış: 0 sınıf K1–K5 · 3 K0 · 2 kurulum/girdi hatası.  Çıktı: <cikti>.json + <cikti>.md
"""
import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
WS_GERCEK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS_GERCEK / "scripts"))
import k4_ortak as K  # noqa: E402

B_TF = {"0": "20261014-175107_baseline_s0", "1": "20261014-193251_baseline_s1", "2": "20261014-211400_baseline_s2"}
H01_TF = {"0": "20261016-173414_H01_ada10_s0", "1": "20261016-191512_H01_ada10_s1", "2": "20261016-205539_H01_ada10_s2"}
B_PW = {"0": "20261020-151108_pwws_baseline_s0", "1": "20261020-152132_pwws_baseline_s1", "2": "20261020-153158_pwws_baseline_s2"}
H01_PW = {"0": "20261020-151607_pwws_H01_ada10_s0", "1": "20261020-152633_pwws_H01_ada10_s1", "2": "20261020-153658_pwws_H01_ada10_s2"}
SEEDLER = ["0", "1", "2"]
ALT_KUME_SHA = {"sirali": "ef8a6d5a209b12002a5c005712a62372f4dce0cec058c2af2fb325e13c7607cc",
                "sira": "f02048e94757edbbb69d970393a9134250ae908f92701ab3e149ec027fc797ef"}
H01_ADA_SHA = "47583f91f213dd4d7ff4dfe37a05f83bb9ce8880978c7916c4e63c1df76a65cc"
DELTA1_KART, DELTA1_PWWS_KART, DELTA1_TOL = 28.43, 26.07, 0.005
ESIK = {"K4_D": -3.0, "K1_R": 0.35, "K1_p": 0.05, "K1_0_D4": 3.0, "K2_R": 0.80, "K2_D": 5.0, "K2_GA_R": 0.60, "K3_R_alt": 0.35,
        "K3_R_ust": 0.80, "INC_D4": 35.0, "INC_AUA": 0.60, "INC_D": -8.9, "INC_ACC": 0.956, "INC_DACC": 0.8,
        "BEDEL_DACC": -1.0, "BEDEL_ACC": 0.940, "SURE_ORAN": 1.15, "TUT_D4": 8.9}
B_BOOT, RNG = 10000, 2026


def idx_sha(idx, sirali):
    v = sorted(idx) if sirali else idx
    return hashlib.sha256(",".join(str(int(i)) for i in v).encode("ascii")).hexdigest()


class Girdi:
    def __init__(self, kok):
        self.kok = Path(kok).resolve()

    def dizin(self, run):
        for alt in ("runs", "ref_k3", "ref_k4", "ref_k5"):
            d = self.kok / alt / run
            if (d / "metrics.json").exists():
                return d
        raise FileNotFoundError(f"koşum dizini yok: {run} (runs/ ref_k3/ ref_k4/ ref_k5/)")

    def oku(self, run):
        d = self.dizin(run)
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        c = json.loads((d / "config.json").read_text(encoding="utf-8")) if (d / "config.json").exists() else {}
        k = [json.loads(s) for s in (d / "saldiri_sonuclari.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
        dn = json.loads((d / ".done").read_text(encoding="utf-8")) if (d / ".done").exists() else {}
        return {"run": run, "m": m, "c": c, "k": k, "done": dn}

    def bul(self, kuyruk, varyant, asama=3):
        desen = re.compile(rf"^{re.escape(kuyruk)}(-devam\d+|-r\d+)?$")
        out = {}
        for d in sorted((self.kok / "runs").glob("*/")):
            c, dn = d / "config.json", d / ".done"
            if not (c.exists() and dn.exists()):
                continue
            cj, dj = json.loads(c.read_text(encoding="utf-8")), json.loads(dn.read_text(encoding="utf-8"))
            if (desen.match(str(cj.get("kuyruk", ""))) and cj.get("varyant") == varyant and int(cj.get("asama", 3)) == asama
                    and dj.get("rc") == 0 and dj.get("metrics_var")):
                out[str(cj.get("seed"))] = d.name   # sıralı gezinti → seed başına en yeni
        return out


def sagkalim(kayit):
    import numpy as np
    return np.array([1.0 if r["sonuc"] == "FailedAttackResult" else 0.0 for r in kayit])


def aua_cap(kayit, cap):
    n = 0
    for x in kayit:
        if x["sonuc"] == "FailedAttackResult":
            n += 1
        elif x["sonuc"] == "SuccessfulAttackResult" and x["kelime_sayisi"] and x["degisen_kelime"] / x["kelime_sayisi"] > cap:
            n += 1
    return n / len(kayit)


def ttest(a, b):
    import numpy as np
    from scipy import stats
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if len(d) < 2:
        return float("nan")
    if np.allclose(d, d[0]):
        return 0.0 if d[0] != 0 else 1.0
    return float(stats.ttest_rel(a, b).pvalue)


def buyuklukler(S_B, S_H01, S_H04, n_boot=B_BOOT, tohum=RNG):
    """S_*: (3, N) sağkalım matrisleri (seed sırası s0,s1,s2). → sözlük (puan)."""
    import numpy as np
    aB, a1, a4 = S_B.mean(1), S_H01.mean(1), S_H04.mean(1)
    d4, dD, d1 = a4 - aB, a1 - a4, a1 - aB
    out = {"aua_B": aB.tolist(), "aua_H01": a1.tolist(), "aua_H04": a4.tolist(),
           "D4": float(d4.mean() * 100), "D4_seed": (d4 * 100).tolist(), "p4": ttest(a4, aB),
           "D": float(dD.mean() * 100), "D_seed": (dD * 100).tolist(), "pD": ttest(a1, a4),
           "D1": float(d1.mean() * 100), "D1_seed": (d1 * 100).tolist(), "p1": ttest(a1, aB)}
    out["R"] = out["D4"] / out["D1"] if out["D1"] else float("nan")
    e4, eD, e1 = S_H04.mean(0) - S_B.mean(0), S_H01.mean(0) - S_H04.mean(0), S_H01.mean(0) - S_B.mean(0)
    rng = np.random.default_rng(tohum)
    N = S_B.shape[1]
    b4, bD, b1 = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    for s in range(0, n_boot, 1000):
        k = min(1000, n_boot - s)
        ii = rng.integers(0, N, size=(k, N))
        b4[s:s + k], bD[s:s + k], b1[s:s + k] = e4[ii].mean(1), eD[ii].mean(1), e1[ii].mean(1)
    bR = np.where(b1 != 0, b4 / np.where(b1 == 0, 1, b1), np.nan)
    q = lambda v: [float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975))]  # noqa: E731
    out.update({"GA4": [x * 100 for x in q(b4)], "GA_D": [x * 100 for x in q(bD)], "GA1": [x * 100 for x in q(b1)],
                "GA_R": q(bR), "bootstrap": {"B": n_boot, "rng": f"numpy default_rng({tohum})", "N": N,
                                             "yontem": "seed-ortalamalı örnek başı farklar, ortak indeks çekilişi"}})
    return out


def sinif_ver(b):
    """§C sınıf kuralı (ilk tutan; K0 ayrıca). → (sınıf, alt bayrak, gerekçe)."""
    D4, D, R, pD = b["D4"], b["D"], b["R"], b["pD"]
    GA4, GAD, GAR = b["GA4"], b["GA_D"], b["GA_R"]
    if D <= ESIK["K4_D"] and GAD[1] < 0:
        return "K4", None, f"D {D:+.2f} ≤ −3.0 ve GA_D üst {GAD[1]:+.2f} < 0"
    if R <= ESIK["K1_R"] and GAD[0] > 0 and pD < ESIK["K1_p"]:
        alt = "K1-0" if (D4 < ESIK["K1_0_D4"] or GA4[0] <= 0) else None
        return "K1", alt, f"R {R:.3f} ≤ 0.35, GA_D alt {GAD[0]:+.2f} > 0, pD {pD:.4f} < 0.05" + (
            f"; K1-0 (Δ4 {D4:+.2f} < +3.0 veya GA4 alt {GA4[0]:+.2f} ≤ 0)" if alt else "")
    if R >= ESIK["K2_R"] and D < ESIK["K2_D"] and GAR[0] >= ESIK["K2_GA_R"]:
        return "K2", None, f"R {R:.3f} ≥ 0.80, D {D:+.2f} < +5.0, GA_R alt {GAR[0]:.3f} ≥ 0.60"
    if ESIK["K3_R_alt"] < R < ESIK["K3_R_ust"] and GAD[0] > 0 and GA4[0] > 0:
        return "K3", None, f"0.35 < R {R:.3f} < 0.80, GA_D alt {GAD[0]:+.2f} > 0, GA4 alt {GA4[0]:+.2f} > 0"
    return "K5", None, (f"hiçbir koşul tutmadı (R {R:.3f} GA_R [{GAR[0]:.3f}, {GAR[1]:.3f}], D {D:+.2f} GA_D [{GAD[0]:+.2f}, "
                        f"{GAD[1]:+.2f}] pD {pD:.4f}, Δ4 {D4:+.2f} GA4 [{GA4[0]:+.2f}, {GA4[1]:+.2f}])")


def cumle(sinif, alt, tf, pw, rho, niteleyici):
    ga = lambda v: f"[{v[0]:+.1f}, {v[1]:+.1f}]"  # noqa: E731
    ortak = ("Test kümesi açıldıktan sonra yalnız validation'da, ön-kayıtlı olarak koşulan keşif niteliğinde bir mekanizma "
             "kontrolü (H04; 3 seed, test'te koşulmadı)")
    R, D4, D = tf["R"], tf["D4"], tf["D"]
    gar = f"[{tf['GA_R'][0]:.2f}, {tf['GA_R'][1]:.2f}]"
    t = {"K1": (f"Aynı kaynak örneklerde, örnek başına aynı sayıda kelimenin aynı aday uzayından modelden bağımsız rastgele "
                f"ikamesi, TextFooler-ADA'nın val kazancının yalnız %{100 * R:.0f}'ini verdi (Δ {D4:+.1f} ve +28.4; fark {D:+.1f} "
                f"{ga(tf['GA_D'])}). Kazancın çoğu, ikamelerin modele karşı adversaryal seçilmesine bağlıdır."
                + (" Rastgele eş-anlamlı ikame tek başına ölçülebilir bir kazanç vermedi." if alt == "K1-0" else "")),
         "K2": (f"Eşleştirilmiş rastgele eş-anlamlı ikame, adversaryal ADA'nın kazancından ayırt edilemeyen bir kazanç verdi "
                f"(Δ {D4:+.1f} ve +28.4; R {R:.2f} {gar}). Bu nedenle kazancı modele karşı seçilmiş örneklere değil, saldırının "
                "aday uzayından yapılan eş-anlamlı veri artırmasına bağlıyoruz. 'Adversaryal' nitelemesi yöntemin üretim "
                "biçimini tanımlar, mekanizmasını değil."),
         "K3": (f"Kazancın yaklaşık %{100 * R:.0f}'i {gar} eşleştirilmiş rastgele eş-anlamlı ikameyle, kalanı ({D:+.1f} puan) "
                "ikamelerin adversaryal seçimiyle açıklanıyor."),
         "K4": (f"Val'de rastgele ikame, adversaryal ADA'dan daha yüksek AuA verdi ({D:+.1f} {ga(tf['GA_D'])}). Bu ayarda "
                "adversaryal seçimin ek yararı gösterilemedi. Test'te doğrulanmadığı için önerilen yöntem değiştirilmedi."),
         "K5": f"Mekanizma kontrolü iki açıklamayı ayırt edemedi (R {R:.2f} {gar}). Makale bir mekanizma iddiası kurmaz.",
         "K0": "Kontrol tamamlanamadı/geçersiz; sınırlılık 1 eski hâliyle kalır."}[sinif]
    s = f"{ortak}: {t}"
    if sinif != "K0" and rho.get("0.3") is not None:
        s += (f" Rastgele ikamenin payı ρmax 0.3 okumasında {rho['0.3']['R']:.3f}, ρmax'sızda {R:.3f}'dir"
              f" (ön-kayıtlı öngörü R_ρ0.3 < R_yok {'tuttu' if rho['0.3']['R'] < R else 'tutmadı'}).")
    if niteleyici:
        s += f" {niteleyici}"
    return s


def main():
    import numpy as np
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kok", default=str(WS_GERCEK))
    p.add_argument("--cikti", default=None, help="vars. <kok>/sonuclar/h04-karar")
    p.add_argument("--h04-tf", default=None, help="s0,s1,s2 run_id (vars. kuyruk tur3-h04'ten keşif)")
    p.add_argument("--h04-pwws", default=None, help="s0,s1,s2 run_id (vars. kuyruk tur3-h04p'den keşif)")
    p.add_argument("--h04-varyant", default="H04_rastgele_ikame")
    p.add_argument("--incele-aciklandi", default=None, help="İNCELE eşiği aşıldıysa tahlilcinin açıklama notu")
    p.add_argument("--n-boot", type=int, default=B_BOOT)
    a = p.parse_args()
    G = Girdi(a.kok)
    cikti = Path(a.cikti) if a.cikti else G.kok / "sonuclar" / "h04-karar"
    cikti.parent.mkdir(parents=True, exist_ok=True)
    K0, notlar, incele = [], [], []

    # ── alt kümeler (§F.4)
    tf_alt = json.loads((G.kok / "data/splits/ag_news_val_saldiri1000_seed2026.json").read_text(encoding="utf-8"))["idx"]
    pw_alt = json.loads((G.kok / "data/splits/ag_news_val_saldiri500_pwws_seed2026.json").read_text(encoding="utf-8"))["idx"]
    if (idx_sha(tf_alt, True), idx_sha(tf_alt, False)) != (ALT_KUME_SHA["sirali"], ALT_KUME_SHA["sira"]):
        K0.append("TF 1 000 alt kümesi sha'sı ön-kayıtlı değerle uyuşmuyor")
    if pw_alt != tf_alt[:500]:
        K0.append("PWWS 500 alt kümesi 1 000'liğin ilk 500'ü değil")

    # ── H04 koşumları
    h04_tf = dict(zip(SEEDLER, a.h04_tf.split(","))) if a.h04_tf else G.bul("tur3-h04-v2", a.h04_varyant)
    h04_pw = dict(zip(SEEDLER, a.h04_pwws.split(","))) if a.h04_pwws else G.bul("tur3-h04p-v2", f"pwws_{a.h04_varyant}")
    eksik_tf = [s for s in SEEDLER if s not in h04_tf]
    if eksik_tf:
        K0.append(f"n < 3: H04 TF koşumu eksik seed {eksik_tf} (§F.5)")

    def yukle(harita, ad, n_alt, alt_idx):
        out = {}
        for s in SEEDLER:
            if s not in harita:
                continue
            try:
                r = G.oku(harita[s])
            except FileNotFoundError as e:
                K0.append(f"{ad} s{s}: {e}")
                continue
            if str(r["c"].get("seed", s)) != s:
                K0.append(f"{ad} s{s}: config seed {r['c'].get('seed')} ≠ {s} (eşleştirme)")
            if [int(x["idx"]) for x in r["k"]] != [int(i) for i in alt_idx[:n_alt]] or [x["sira"] for x in r["k"]] != list(range(n_alt)):
                K0.append(f"{ad} s{s} ({harita[s]}): kayıt idx/sıra alt kümeyle uyuşmuyor (n={len(r['k'])})")
            if r["done"] and r["done"].get("rc") not in (0, None):
                K0.append(f"{ad} s{s}: rc={r['done'].get('rc')}")
            if any(str(k_).startswith("test_") for k_ in r["m"]):
                K0.append(f"{ad} s{s}: metrics.json'da test_ anahtarı (M4)")
            out[s] = r
        return out

    R_ = {"B": yukle(B_TF, "B-TF", 1000, tf_alt), "H01": yukle(H01_TF, "H01-TF", 1000, tf_alt),
          "H04": yukle(h04_tf, "H04-TF", 1000, tf_alt)}
    P_ = {"B": yukle(B_PW, "B-PWWS", 500, pw_alt), "H01": yukle(H01_PW, "H01-PWWS", 500, pw_alt),
          "H04": yukle(h04_pw, "H04-PWWS", 500, pw_alt)}
    for ad, aua_k, grup in (("TF", "val_aua_textfooler", R_), ("PWWS", "val_aua_pwws", P_)):
        for kol, rr in grup.items():
            for s, r in rr.items():
                if abs(float(r["m"].get(aua_k, -1)) - sagkalim(r["k"]).mean()) > 1e-9:
                    K0.append(f"{ad} {kol} s{s}: metrics {aua_k} kayıtlardan hesaplananla aynı değil")
    for s in SEEDLER:   # PWWS koşumu doğru TF modelini mi ölçtü
        for kol, tfh in (("B", B_TF), ("H01", H01_TF), ("H04", h04_tf)):
            r = P_[kol].get(s)
            if r is not None and tfh.get(s) and r["m"].get("olculen_run") != tfh[s]:
                K0.append(f"PWWS {kol} s{s}: olculen_run {r['m'].get('olculen_run')} ≠ TF koşumu {tfh[s]}")
    for kol in ("B", "H01"):
        if len(R_[kol]) < 3 or len(P_[kol]) < 3:
            K0.append(f"referans {kol} koşumları eksik (TF {len(R_[kol])}, PWWS {len(P_[kol])})")

    # ── ADA meta + plasebo (§F.1–§F.3)
    meta_yol = G.kok / "varyantlar" / a.h04_varyant / "ada_meta.json"
    meta = json.loads(meta_yol.read_text(encoding="utf-8")) if meta_yol.exists() else {}
    if not meta:
        K0.append(f"ADA meta yok: {meta_yol}")
    else:
        if int(meta.get("sorgu_sayaci", -1)) != 0:
            K0.append(f"sorgu bekçisi {meta.get('sorgu_sayaci')} ≠ 0 (§F.1)")
        if meta.get("dur"):
            K0.append(f"üretim DUR kaydı {meta['dur']} (§F.2)")
        for k_, esik, yon in (("eslesme_orani", 0.98, "min"), ("eksik_oran", 0.05, "max"), ("ozgun_ayni_oran", 0.01, "max"),
                              ("h01_ayni_oran", 0.01, "max")):
            v = meta.get(k_)
            if v is None or (v < esik if yon == "min" else v > esik):
                K0.append(f"ADA {k_} = {v} (eşik {esik}) (§F.2/§F.3)")
        if meta.get("ada_ornekleri_sha256") in (None, H01_ADA_SHA):
            K0.append("ADA sha yok veya = H01 sha (plasebo, §F.3)")
    h01_train_sha = {R_["H01"][s]["m"].get("train_ada_dosya_sha256") for s in R_["H01"]}
    for s, r in R_["H04"].items():
        m = r["m"]
        kos = {"ada_dosya_sha256 = H04 meta": m.get("ada_dosya_sha256") == meta.get("ada_ornekleri_sha256"),
               "train_ada_dosya_sha256 ≠ H01": bool(m.get("train_ada_dosya_sha256")) and m.get("train_ada_dosya_sha256") not in h01_train_sha,
               "ada_n_eklenen = 9386": int(m.get("ada_n_eklenen", -1)) == int(meta.get("n_eklenen", 9386)),
               "n_train_ozgun = 114000": int(m.get("n_train_ozgun", -1)) == 114000,
               "epoch = 3": float(m.get("epoch", -1)) == 3.0, "saldiri_n = 1000": int(m.get("saldiri_n", -1)) == 1000,
               "m4_testsiz = 1": int(m.get("m4_testsiz", 0)) == 1}
        for k_, ok in kos.items():
            if not ok:
                K0.append(f"H04 s{s} ({r['run']}): {k_} tutmadı (§F.3/§F.4)")

    # ── büyüklükler
    sonuc = {"kart": "hipotezler/H04.md", "kok": str(G.kok), "esikler": ESIK, "h04_tf": h04_tf, "h04_pwws": h04_pw,
             "referans": {"B_TF": B_TF, "H01_TF": H01_TF, "B_PWWS": B_PW, "H01_PWWS": H01_PW},
             "ada_sha": meta.get("ada_ornekleri_sha256"), "ada_meta_ozet": {k_: meta.get(k_) for k_ in (
                 "sorgu_sayaci", "eslesme_orani", "eksik_oran", "eksik_satir", "ozgun_ayni_oran", "h01_ayni_oran", "n_eklenen")}}
    tf = pw = None
    if all(len(R_[k_]) == 3 for k_ in ("B", "H01", "H04")):
        S = {k_: np.stack([sagkalim(R_[k_][s]["k"]) for s in SEEDLER]) for k_ in R_}
        tf = buyuklukler(S["B"], S["H01"], S["H04"], a.n_boot)
        if abs(tf["D1"] - DELTA1_KART) > DELTA1_TOL:
            K0.append(f"Δ1 yeniden hesap {tf['D1']:+.4f} ≠ kart +28.43 (referans koşum uyuşmazlığı, §F.4)")
        acc = {k_: [float(R_[k_][s]["m"]["val_accuracy"]) for s in SEEDLER] for k_ in R_}
        tf["val_acc"] = acc
        tf["dval_acc_puan"] = float(np.mean(np.array(acc["H04"]) - np.array(acc["B"])) * 100)
        tf["dval_acc_p"] = ttest(acc["H04"], acc["B"])
        metin, _ = K.metin_sozluk()
        art = np.array([K.artefakt(metin[int(i)]) == "yok" for i in tf_alt])
        tf["artefaktsiz"] = {"n": int(art.sum()), "D4": float((S["H04"][:, art].mean(1) - S["B"][:, art].mean(1)).mean() * 100),
                             "D1": float((S["H01"][:, art].mean(1) - S["B"][:, art].mean(1)).mean() * 100)}
        rho = {}
        for cap in (0.5, 0.3, 0.2):
            c = {k_: np.array([aua_cap(R_[k_][s]["k"], cap) for s in SEEDLER]) for k_ in R_}
            d4, d1 = float((c["H04"] - c["B"]).mean() * 100), float((c["H01"] - c["B"]).mean() * 100)
            rho[str(cap)] = {"D4": d4, "D1": d1, "R": d4 / d1 if d1 else float("nan"), "D": float((c["H01"] - c["H04"]).mean() * 100)}
        tf["rho"] = rho
        tf["sure_orani"] = [R_["H04"][s]["m"].get("egitim_sure_orani_vs_ebeveyn") for s in SEEDLER]
        tf["baseline_tut_satiri"] = {
            "D4_ge_8.9_veya_p4_lt_0.05": bool(tf["D4"] >= ESIK["TUT_D4"] or tf["p4"] < 0.05),
            "dacc_ge_-1.0": bool(tf["dval_acc_puan"] >= -1.0),
            "artefaktsiz_ge_0.5x": bool(tf["artefaktsiz"]["D4"] >= 0.5 * tf["D4"])}
        tf["baseline_tut_satiri"]["hepsi"] = all(tf["baseline_tut_satiri"].values())
        # İNCELE (§ görülmemiş kadar iyi eşiği)
        if tf["D4"] > ESIK["INC_D4"]:
            incele.append(f"Δ4 {tf['D4']:+.2f} > +35")
        if float(np.mean(tf["aua_H04"])) > ESIK["INC_AUA"]:
            incele.append(f"ort. AuA_H04 {np.mean(tf['aua_H04']):.3f} > 0.60")
        if tf["D"] <= ESIK["INC_D"]:
            incele.append(f"D {tf['D']:+.2f} ≤ −8.9")
        if float(np.mean(acc["H04"])) > ESIK["INC_ACC"]:
            incele.append(f"ort. val_acc_H04 {np.mean(acc['H04']):.4f} > 0.956")
        if tf["dval_acc_puan"] > ESIK["INC_DACC"]:
            incele.append(f"Δval_acc {tf['dval_acc_puan']:+.2f} > +0.8 puan")
        if tf["dval_acc_puan"] < ESIK["BEDEL_DACC"] or float(np.mean(acc["H04"])) < ESIK["BEDEL_ACC"]:
            notlar.append(f"BEDEL BAYRAĞI: Δval_acc {tf['dval_acc_puan']:+.2f} puan, ort. val_acc {np.mean(acc['H04']):.4f} "
                          "→ makalede 'temiz bedelli' (§F.6)")
        if any(x is not None and x > ESIK["SURE_ORAN"] for x in tf["sure_orani"]):
            notlar.append(f"egitim_sure_orani_vs_ebeveyn {tf['sure_orani']} > 1.15 (not; DUR değil)")
        tf["transfer_b0"] = {s: P_["H04"][s]["m"].get("val_aua_tf_transfer_b0") for s in P_["H04"]}
    if all(len(P_[k_]) == 3 for k_ in ("B", "H01", "H04")):
        SP = {k_: np.stack([sagkalim(P_[k_][s]["k"]) for s in SEEDLER]) for k_ in P_}
        pw = buyuklukler(SP["B"], SP["H01"], SP["H04"], a.n_boot)
        if abs(pw["D1"] - DELTA1_PWWS_KART) > DELTA1_TOL:
            K0.append(f"Δ1_pwws yeniden hesap {pw['D1']:+.4f} ≠ kart +26.07 (referans koşum uyuşmazlığı, §F.4)")
    else:
        notlar.append(f"PWWS tutarlılığı tamamlanamadı (H04 PWWS n = {len(P_['H04'])}); TF sınıfı etkilenmez (§F.2)")
    if incele and not a.incele_aciklandi:
        K0.append(f"İNCELE eşiği aşıldı ve açıklanmadı: {incele} (--incele-aciklandi ile tahlilci notu)")
    elif incele:
        notlar.append(f"İNCELE eşiği aşıldı, tahlilci açıklaması: {a.incele_aciklandi} ({incele})")

    # ── sınıf
    if K0 or tf is None:
        sinif, alt, gerekce = "K0", None, "; ".join(K0) or "TF büyüklükleri hesaplanamadı"
    else:
        sinif, alt, gerekce = sinif_ver(tf)
    pw_sinif = pw_alt_b = pw_gerekce = None
    niteleyici = ""
    if pw is not None and sinif != "K0":
        pw_sinif, pw_alt_b, pw_gerekce = sinif_ver(pw)
        niteleyici = "" if pw_sinif == sinif else f"PWWS'de {pw_sinif}; mekanizma tarife bağlı."
    sonuc.update({"sinif": sinif, "alt_bayrak": alt, "gerekce": gerekce, "K0_nedenleri": K0, "incele": incele, "notlar": notlar,
                  "tf": tf, "pwws": pw, "pwws_sinif": pw_sinif, "pwws_alt_bayrak": pw_alt_b, "pwws_gerekce": pw_gerekce,
                  "pwws_tutarlilik": (None if pw_sinif is None else ("iki tarifte tutarlı" if pw_sinif == sinif else niteleyici)),
                  "makale_cumlesi": cumle(sinif, alt, tf or {"R": float("nan"), "D4": float("nan"), "D": float("nan"),
                                                               "GA_R": [float("nan")] * 2, "GA_D": [float("nan")] * 2},
                                          pw, (tf or {}).get("rho", {}), niteleyici),
                  "guc_notu": "n = 3, df = 2; örnek-bootstrap eldeki modellere koşulludur, eğitim varyansını içermez; ADA tek "
                              "üretim → sınıflar 'keşif niteliğinde' (§C güç notu)",
                  "tarih": __import__("time").strftime("%Y-%m-%dT%H:%M:%S")})
    Path(str(cikti) + ".json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    f = lambda x: "—" if x is None or (isinstance(x, float) and math.isnan(x)) else (f"{x:+.2f}" if isinstance(x, float) else str(x))  # noqa: E731
    L = [f"# H04 mekanizma sınıfı — **{sinif}{' / ' + alt if alt else ''}**", "",
         f"*{sonuc['tarih']} · scripts/h04_karar.py · kart §C + §F (mekanik) · keşif niteliğinde (n = 3)*", "",
         f"**Gerekçe:** {gerekce}", ""]
    for ad, b in (("TextFooler (birincil)", tf), ("PWWS (tutarlılık)", pw)):
        if b is None:
            L += [f"## {ad}: hesaplanmadı", ""]
            continue
        L += [f"## {ad}", "| büyüklük | değer | GA %95 / p | seed |", "|---|---|---|---|",
              f"| Δ4 = H04 − B (puan) | {f(b['D4'])} | [{f(b['GA4'][0])}, {f(b['GA4'][1])}] · p4 {b['p4']:.4f} | "
              f"{', '.join(f(x) for x in b['D4_seed'])} |",
              f"| D = H01 − H04 (puan) | {f(b['D'])} | [{f(b['GA_D'][0])}, {f(b['GA_D'][1])}] · pD {b['pD']:.4f} | "
              f"{', '.join(f(x) for x in b['D_seed'])} |",
              f"| Δ1 = H01 − B (puan) | {f(b['D1'])} | [{f(b['GA1'][0])}, {f(b['GA1'][1])}] | {', '.join(f(x) for x in b['D1_seed'])} |",
              f"| R = Δ4/Δ1 | {b['R']:.3f} | [{b['GA_R'][0]:.3f}, {b['GA_R'][1]:.3f}] | |",
              f"| AuA B / H01 / H04 | {np.mean(b['aua_B']):.4f} / {np.mean(b['aua_H01']):.4f} / {np.mean(b['aua_H04']):.4f} | | |", ""]
    if tf:
        L += [f"- val_acc Δ (H04 − B): {f(tf['dval_acc_puan'])} puan (p {tf['dval_acc_p']:.3f}); artefaktsız Δ4 "
              f"{f(tf['artefaktsiz']['D4'])} (n {tf['artefaktsiz']['n']})",
              "- ρmax post-hoc: " + "; ".join(f"ρ{k_}: Δ4 {f(v['D4'])}, Δ1 {f(v['D1'])}, R {v['R']:.3f}" for k_, v in tf["rho"].items()),
              f"- baseline'a karşı TUT koşulları (yalnız rapor): {tf['baseline_tut_satiri']}",
              f"- transfer (B s0 TF metinleri, ek sütun, karar girdisi değil): {tf.get('transfer_b0')}"]
    L += ["", f"**PWWS tutarlılığı:** {sonuc['pwws_tutarlilik'] or 'hesaplanmadı'}", "",
          f"**§D cümlesi:** {sonuc['makale_cumlesi']}", ""]
    if K0:
        L += ["## K0 nedenleri"] + [f"- {x}" for x in K0] + [""]
    if notlar:
        L += ["## Notlar"] + [f"- {x}" for x in notlar] + [""]
    L += [f"*Güç notu:* {sonuc['guc_notu']}"]
    Path(str(cikti) + ".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 3 if sinif == "K0" else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyError, ValueError, json.JSONDecodeError) as e:
        print(f"[h04-karar] HATA (girdi): {type(e).__name__}: {e}")
        sys.exit(2)
