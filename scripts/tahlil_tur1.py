#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""tahlil_tur1.py — K4c tur 1 tahlili (deney-tahlilci). Yalnız mevcut koşum çıktılarını OKUR (CPU, saniyeler).
Test kümesine dokunmaz: metinler train parquet'ten (val, train_fit'ten bölünmüştür). Çıktı: sonuclar/tahlil-tur1-sayilar.json
Kullanım: env/.venv-cpu/Scripts/python.exe -I scripts/tahlil_tur1.py
"""
import json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[1]
R = WS / "runs"
B = ["20261014-175107_baseline_s0", "20261014-193251_baseline_s1", "20261014-211400_baseline_s2"]
H = ["20261016-173414_H01_ada10_s0", "20261016-191512_H01_ada10_s1", "20261016-205539_H01_ada10_s2"]
E = "20261016-112559_H02_ensemble_s0"
SIN = ["World", "Sports", "Business", "SciTech"]

t = pq.read_table(WS / "data/ag_news/data/train-00000-of-00001.parquet")
TXT, LAB = t.column("text").to_pylist(), t.column("label").to_pylist()
split = json.loads((WS / "data/splits/ag_news_seed2026.json").read_text(encoding="utf-8"))
alt = json.loads((WS / "data/splits/ag_news_val_saldiri1000_seed2026.json").read_text(encoding="utf-8"))["idx"]
adak = json.loads((WS / "data/splits/ag_news_train_ada10_kaynak_seed2026.json").read_text(encoding="utf-8"))["idx"]


def artefakt(s):
    tl = s.lower()
    if "&lt;" in tl or "href" in tl: return "html"
    if re.search(r"\((reuters|ap|afp|ap photo)\)|reuters -|\bap -|afp -", tl): return "ajans"
    return "yok"


def oku(run):
    return [json.loads(l) for l in (R / run / "saldiri_sonuclari.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def met(run):
    return json.loads((R / run / "metrics.json").read_text(encoding="utf-8"))


OUT = {}
recs = {r: oku(r) for r in B + H + [E]}
for r, rr in recs.items():
    assert [x["idx"] for x in rr] == alt, r  # aynı 1000 örnek, aynı sıra
idx = np.array(alt); y = np.array([LAB[i] for i in idx]); art = np.array([artefakt(TXT[i]) for i in idx])


def ozet(rr):
    s = np.array([x["sonuc"] for x in rr])
    ok, fl, sk = s == "SuccessfulAttackResult", s == "FailedAttackResult", s == "SkippedAttackResult"
    q = np.array([x["sorgu"] for x in rr], float)
    dk = np.array([x["degisen_kelime"] for x in rr], float); kk = np.array([x["kelime_sayisi"] for x in rr], float)
    pc = dk[ok] / kk[ok]
    d = {"n": len(rr), "basarili": int(ok.sum()), "basarisiz": int(fl.sum()), "atlanan": int(sk.sum()),
         "aua": float(fl.mean()), "asr": float(ok.sum() / (ok.sum() + fl.sum())),
         "sorgu_ort_tum_saldirilan": float(q[ok | fl].mean()), "sorgu_ort_basarili": float(q[ok].mean()),
         "sorgu_medyan_basarili": float(np.median(q[ok])), "sorgu_ort_basarisiz": float(q[fl].mean()),
         "basarisiz_sorgu_lt100_oran": float((q[fl] < 100).mean()),
         "degisen_pct_ort_basarili": float(100 * pc.mean()), "degisen_pct_medyan_basarili": float(100 * np.median(pc)),
         "degisen_ge50pct_oran_basarili": float((pc >= 0.5).mean()), "degisen_1kelime_oran_basarili": float((dk[ok] == 1).mean()),
         "aua_sinif": {SIN[c]: float(fl[y == c].mean()) for c in range(4)},
         "aua_artefakt": {g: float(fl[art == g].mean()) for g in ("yok", "html", "ajans")},
         "temiz_dogru_alt": float((~sk).mean())}
    return d, fl.astype(float), ok


S = {}; SV = {}; OK = {}
for r in B + H + [E]:
    S[r], SV[r], OK[r] = ozet(recs[r])
OUT["kosum"] = S
OUT["artefakt_n"] = {g: int((art == g).sum()) for g in ("yok", "html", "ajans")}

# seed düzeyi eşleştirilmiş t-testleri
mB = [met(r) for r in B]; mH = [met(r) for r in H]
def tt(k):
    a = np.array([m[k] for m in mH]); b = np.array([m[k] for m in mB])
    d = a - b; p = float(stats.ttest_rel(a, b).pvalue)
    return {"H": a.tolist(), "B": b.tolist(), "fark": d.tolist(), "ort_fark": float(d.mean()), "std_fark": float(d.std(ddof=1)),
            "H_ort": float(a.mean()), "H_std": float(a.std(ddof=1)), "B_ort": float(b.mean()), "B_std": float(b.std(ddof=1)), "p": p}
sys.path.insert(0, str(WS / "scripts"))
from k4_ortak import ece_nll
for r, m in zip(B + H, mB + mH):
    pz = np.load(R / r / "preds_val.npz"); m["_ece"], m["_nll"] = ece_nll(pz["logits"], pz["label"])
    m["_aua_yok"] = S[r]["aua_artefakt"]["yok"]
OUT["seed_eslesmis"] = {k: tt(k) for k in ("val_aua_textfooler", "val_accuracy", "_ece", "_nll", "_aua_yok", "val_asr", "val_sorgu_ort",
                                          "val_pert_kelime_pct", "egitim_sure_sn")}
OUT["H01_metrics_ece"] = [m["val_ece"] for m in mH]; OUT["H01_metrics_artefaktsiz"] = [m["val_aua_artefaktsiz"] for m in mH]
OUT["H01_sizintisiz"] = [m["val_aua_textfooler_sizintisiz"] for m in mH]
OUT["sure"] = {"B_egitim_sn": [m["egitim_sure_sn"] for m in mB], "H_egitim_sn": [m["egitim_sure_sn"] for m in mH],
               "B_toplam_sn": [m["toplam_sure_sn"] for m in mB], "H_toplam_sn": [m["toplam_sure_sn"] for m in mH],
               "H_saldiri_sn": [m["saldiri_sure_sn"] for m in mH], "B_saldiri_sn": [m["saldiri_sure_sn"] for m in mB],
               "en_iyi_epoch_B": [m["en_iyi_epoch"] for m in mB], "en_iyi_epoch_H": [m["en_iyi_epoch"] for m in mH]}

# örnek düzeyi bootstrap: d_i = ort_seed(H sağ) - ort_seed(B sağ)
rng = np.random.default_rng(2026)
SB = np.stack([SV[r] for r in B]); SH = np.stack([SV[r] for r in H])
def boot(d, Bn=10000):
    ii = rng.integers(0, len(d), size=(Bn, len(d))); m = d[ii].mean(1)
    return [float(d.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))]
OUT["bootstrap_ort"] = boot(SH.mean(0) - SB.mean(0))
OUT["bootstrap_seed"] = [boot(SH[k] - SB[k]) for k in range(3)]
OUT["bootstrap_artefaktsiz"] = boot((SH.mean(0) - SB.mean(0))[art == "yok"])
# geçişler + McNemar
gec = []
for k in range(3):
    b, h = SB[k].astype(bool), SH[k].astype(bool)
    n10, n01 = int((h & ~b).sum()), int((~h & b).sum())
    gec.append({"H_sag_B_dustu": n10, "H_dustu_B_sag": n01, "ikisi_sag": int((h & b).sum()),
                "B_sag_icinde_H_sag_oran": float((h & b).sum() / b.sum()),
                "mcnemar_p": float(stats.binomtest(n01, n10 + n01, 0.5).pvalue)})
OUT["gecis"] = gec
# sınıf Δ
dc = {SIN[c]: float(SH[:, y == c].mean() - SB[:, y == c].mean()) for c in range(4)}
dcs = {SIN[c]: [float(SH[k, y == c].mean() - SB[k, y == c].mean()) for k in range(3)] for c in range(4)}
OUT["sinif_delta_ort"] = dc; OUT["sinif_delta_seed"] = dcs; OUT["sinif_delta_genel"] = float(SH.mean() - SB.mean())
OUT["sinif_aua_B"] = {SIN[c]: float(SB[:, y == c].mean()) for c in range(4)}
OUT["sinif_aua_H"] = {SIN[c]: float(SH[:, y == c].mean()) for c in range(4)}
# seed'ler arası sağ kalım örtüşmesi (H01 s0 = ADA kaynağıyla aynı seed)
def jac(a, b): a, b = a.astype(bool), b.astype(bool); return float((a & b).sum() / (a | b).sum())
OUT["jaccard_H"] = {f"{i}{j}": jac(SH[i], SH[j]) for i in range(3) for j in range(i + 1, 3)}
OUT["jaccard_B"] = {f"{i}{j}": jac(SB[i], SB[j]) for i in range(3) for j in range(i + 1, 3)}
OUT["jaccard_HB_aynı_seed"] = [jac(SH[k], SB[k]) for k in range(3)]
OUT["H_3te3"] = float((SH.sum(0) == 3).mean()); OUT["B_3te3"] = float((SB.sum(0) == 3).mean())
# s0 ADA kaynağı: baseline s0'ın saldırıda kırdığı örnekler vs diğerleri (H01 s0 ile s1/s2 farkı)
b0_kirildi = OK[B[0]]
OUT["H_aua_B0kirdigi"] = [float(SH[k][b0_kirildi].mean()) for k in range(3)]

# marj / doygunluk (6000 val, preds_val.npz)
marj = {}
pos = {int(v): k for k, v in enumerate(np.load(R / B[0] / "preds_val.npz")["idx"])}
sel = np.array([pos[i] for i in idx])
for r in B + H:
    z = np.load(R / r / "preds_val.npz")["logits"].astype(np.float64)[sel]
    zs = np.sort(z, 1); m_ = zs[:, -1] - zs[:, -2]
    p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    p32 = np.exp((z - z.max(1, keepdims=True)).astype(np.float32)); p32 = p32 / p32.sum(1, keepdims=True)
    marj[r] = {"marj_medyan": float(np.median(m_)), "marj_p90": float(np.quantile(m_, .9)), "logit_maks_medyan": float(np.median(zs[:, -1])),
               "pmaks_medyan": float(np.median(p.max(1))), "p32_tam1_oran": float((p32.max(1) == 1.0).mean())}
OUT["marj_alt1000"] = marj

# sızıntı denetimi
vs, ak, ads = set(split["val_idx"]), set(alt), set(adak)
OUT["sizinti"] = {"ada_kaynak_kesisim_val": len(ads & vs), "ada_kaynak_kesisim_alt": len(ads & ak),
                  "ada_kaynak_metin_eq_alt_metin": sum(TXT[i] in {TXT[j] for j in ads} for i in alt)}
ada = [json.loads(l) for l in (WS / "varyantlar/H01_ada10/ada_ornekleri.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
ada_txt = {a["text"] for a in ada}
OUT["sizinti"]["ada_metin_eq_alt_metin"] = sum(TXT[i] in ada_txt for i in alt)

# ikame sözlüğü örtüşmesi: ADA'nın getirdiği (eski→yeni) çiftleri, val saldırılarında ne sıklıkla tekrar ediliyor?
def ikameler(orj, adv):
    a, b = orj.split(), adv.split()
    if len(a) != len(b): return None
    return [(x.lower(), w.lower()) for x, w in zip(a, b) if x != w]
ada_cift, ada_yeni = Counter(), Counter(); hiz = 0
for a in ada:
    c = ikameler(TXT[a["kaynak_idx"]], a["text"])
    if c is None: continue
    hiz += 1; ada_cift.update(c); ada_yeni.update(w for _, w in c)
OUT["ada_hizali_oran"] = hiz / len(ada)
ort = {}
for r in B + H + [E]:
    n_c = n_in = n_y = 0; hz = tot = 0
    for x in recs[r]:
        if x["sonuc"] != "SuccessfulAttackResult": continue
        tot += 1; c = ikameler(TXT[x["idx"]], x["saldirilmis_metin"])
        if c is None: continue
        hz += 1
        for p_ in c:
            n_c += 1; n_in += p_ in ada_cift; n_y += p_[1] in ada_yeni
    ort[r] = {"hizali_oran": hz / max(tot, 1), "ikame_n": n_c, "cift_ADAda_oran": n_in / max(n_c, 1), "yeni_kelime_ADAda_oran": n_y / max(n_c, 1)}
OUT["ikame_ortusme"] = ort

# örnek metinler (H01 s0'a karşı başarılı; baseline s0 ile aynı örnek)
orn = []
rr = recs[H[0]]; rb = recs[B[0]]
cand = [k for k, x in enumerate(rr) if x["sonuc"] == "SuccessfulAttackResult"]
rs = np.random.default_rng(7).choice(cand, 6, replace=False)
for k in sorted(rs):
    orn.append({"idx": rr[k]["idx"], "etiket": SIN[rr[k]["etiket"]], "orijinal": TXT[rr[k]["idx"]],
                "H01_s0": rr[k]["saldirilmis_metin"], "H01_tahmin": SIN[rr[k]["saldiri_tahmin"]],
                "H01_degisen": f'{rr[k]["degisen_kelime"]}/{rr[k]["kelime_sayisi"]}', "B0_sonuc": rb[k]["sonuc"],
                "B0_metin": rb[k]["saldirilmis_metin"], "B0_degisen": f'{rb[k]["degisen_kelime"]}/{rb[k]["kelime_sayisi"]}'})
OUT["ornekler"] = orn
# H01 başarılı saldırılarında değişen kelime oranı dağılımı vs B (aynı örnek, ikisi de başarılı)
both = [k for k in range(1000) if rr[k]["sonuc"] == rb[k]["sonuc"] == "SuccessfulAttackResult"]
OUT["ikisi_basarili_n"] = len(both)
OUT["ikisi_basarili_degisen_ort"] = {"H01_s0": float(np.mean([rr[k]["degisen_kelime"] for k in both])),
                                    "B_s0": float(np.mean([rb[k]["degisen_kelime"] for k in both])),
                                    "H01_s0_sorgu": float(np.mean([rr[k]["sorgu"] for k in both])),
                                    "B_s0_sorgu": float(np.mean([rb[k]["sorgu"] for k in both]))}

(WS / "sonuclar/tahlil-tur1-sayilar.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in OUT.items() if k != "ornekler"}, ensure_ascii=False, indent=1))

# --- ek: post-hoc ρmax duyarlılığı (greedy TF: başarılı saldırı değişen/kelime > ρ ise ρmax kısıtı altında başarısız olurdu)
def aua_cap(rr, cap):
    n = 0
    for x in rr:
        if x["sonuc"] == "FailedAttackResult": n += 1
        elif x["sonuc"] == "SuccessfulAttackResult" and x["degisen_kelime"] / x["kelime_sayisi"] > cap: n += 1
    return n / len(rr)
OUT["rho_duyarlilik"] = {}
for cap in (0.1, 0.2, 0.3, 0.5):
    a = np.array([aua_cap(recs[r], cap) for r in B]); h = np.array([aua_cap(recs[r], cap) for r in H])
    OUT["rho_duyarlilik"][str(cap)] = {"B": a.tolist(), "H": h.tolist(), "B_ort": float(a.mean()), "H_ort": float(h.mean()),
                                       "delta": float((h - a).mean()), "p": float(stats.ttest_rel(h, a).pvalue),
                                       "E": aua_cap(recs[E], cap)}
# --- ek: H02 bootstrap yeniden hesap (kart: d_i = ens sağ − 3 seed sağ ort)
dE = SV[E] - SB.mean(0)
OUT["H02_bootstrap_yeniden"] = boot(dE)
OUT["H02_artefaktsiz"] = {"E": float(SV[E][art == "yok"].mean()), "B_ort": float(SB[:, art == "yok"].mean())}
OUT["H02_sinif"] = {SIN[c]: float(SV[E][y == c].mean() - SB[:, y == c].mean()) for c in range(4)}
(WS / "sonuclar/tahlil-tur1-sayilar.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1), encoding="utf-8")
print("EK", json.dumps({k: OUT[k] for k in ("rho_duyarlilik", "H02_bootstrap_yeniden", "H02_artefaktsiz", "H02_sinif")}, ensure_ascii=False))
