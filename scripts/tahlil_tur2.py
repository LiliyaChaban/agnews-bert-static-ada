#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""tahlil_tur2.py — K4c tur 2 tahlili (deney-tahlilci). Yalnız mevcut koşum çıktılarını OKUR (CPU, saniyeler).
Test kümesine dokunmaz (data/test_locked okunmaz): metinler train parquet'ten (val ⊂ HF train).
Yöntemler tahlil_tur1.py ile aynı (seed-eşleştirilmiş t, örnek-bootstrap B=10 000 rng 2026, McNemar, artefakt regex'i,
post-hoc ρmax). Çıktı: sonuclar/tahlil-tur2-sayilar.json
Kullanım: env/.venv-cpu/Scripts/python.exe -I scripts/tahlil_tur2.py
"""
import json, re, sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[1]
R = WS / "runs"
B = ["20261014-175107_baseline_s0", "20261014-193251_baseline_s1", "20261014-211400_baseline_s2"]
H1 = ["20261016-173414_H01_ada10_s0", "20261016-191512_H01_ada10_s1", "20261016-205539_H01_ada10_s2"]
H3 = ["20261020-163324_H03_freelb_s0", "20261023-144408_H03_freelb_s1", "20261023-173854_H03_freelb_s2"]
OU_K0 = ["20261020-155153_H03_freelb_k0_onucus_s0", "20261020-161244_H03_freelb_k0_onucus_s1"]
OU_K2 = ["20261020-160002_H03_freelb_onucus_s0", "20261020-162048_H03_freelb_onucus_s1"]
PB = ["20261020-151108_pwws_baseline_s0", "20261020-152132_pwws_baseline_s1", "20261020-153158_pwws_baseline_s2"]
PH = ["20261020-151607_pwws_H01_ada10_s0", "20261020-152633_pwws_H01_ada10_s1", "20261020-153658_pwws_H01_ada10_s2"]
SIN = ["World", "Sports", "Business", "SciTech"]

t = pq.read_table(WS / "data/ag_news/data/train-00000-of-00001.parquet")
TXT, LAB = t.column("text").to_pylist(), t.column("label").to_pylist()
alt = json.loads((WS / "data/splits/ag_news_val_saldiri1000_seed2026.json").read_text(encoding="utf-8"))["idx"]
alt500 = json.loads((WS / "data/splits/ag_news_val_saldiri500_pwws_seed2026.json").read_text(encoding="utf-8"))["idx"]
assert alt500 == alt[:500]


def artefakt(s):  # tahlil_tur1.py ile birebir
    tl = s.lower()
    if "&lt;" in tl or "href" in tl: return "html"
    if re.search(r"\((reuters|ap|afp|ap photo)\)|reuters -|\bap -|afp -", tl): return "ajans"
    return "yok"


def oku(run):
    return [json.loads(l) for l in (R / run / "saldiri_sonuclari.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def met(run):
    return json.loads((R / run / "metrics.json").read_text(encoding="utf-8"))


rng = np.random.default_rng(2026)


def boot(d, Bn=10000):
    ii = rng.integers(0, len(d), size=(Bn, len(d))); m = d[ii].mean(1)
    return [float(d.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def tt(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); d = a - b
    return {"A": a.tolist(), "B": b.tolist(), "fark": d.tolist(), "ort_fark": float(d.mean()), "std_fark": float(d.std(ddof=1)),
            "A_ort": float(a.mean()), "A_std": float(a.std(ddof=1)), "B_ort": float(b.mean()), "B_std": float(b.std(ddof=1)),
            "p": float(stats.ttest_rel(a, b).pvalue)}


def sag(rr):
    return np.array([x["sonuc"] == "FailedAttackResult" for x in rr], float)


def aua_cap(rr, cap):
    n = 0
    for x in rr:
        if x["sonuc"] == "FailedAttackResult": n += 1
        elif x["sonuc"] == "SuccessfulAttackResult" and x["degisen_kelime"] / x["kelime_sayisi"] > cap: n += 1
    return n / len(rr)


def mcnemar(a, b):  # a, b: sağ kalım/doğru vektörleri (bool)
    a, b = a.astype(bool), b.astype(bool); n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    return {"A_iyi": n10, "B_iyi": n01, "p": float(stats.binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if n10 + n01 else 1.0}


def jac(a, b): a, b = a.astype(bool), b.astype(bool); return float((a & b).sum() / (a | b).sum())


OUT = {}
idx = np.array(alt); y = np.array([LAB[i] for i in idx]); art = np.array([artefakt(TXT[i]) for i in idx])
recs = {r: oku(r) for r in B + H1 + H3}
for r in B + H1 + H3:
    assert [x["idx"] for x in recs[r]] == alt, r
SB = np.stack([sag(recs[r]) for r in B]); S1 = np.stack([sag(recs[r]) for r in H1]); S3 = np.stack([sag(recs[r]) for r in H3])
mB, m1, m3 = [met(r) for r in B], [met(r) for r in H1], [met(r) for r in H3]
for r, m in zip(H3, m3):
    assert m["freelb_k"] == 2 and m["freelb_yukselis_adim"] > 0 and m["freelb_naninf_atlanan"] == 0, r
    assert not any(str(k).startswith("test_") for k in m), r

# ---------------- H03 vs baseline ----------------
sys.path.insert(0, str(WS / "scripts"))
from k4_ortak import ece_nll
H = {}
H["ebeveyn_eslesme"] = [m["ebeveyn_run"] for m in m3] == B
H["seed_t"] = {}
for k in ("val_aua_textfooler", "val_accuracy", "val_asr", "val_sorgu_ort", "val_pert_kelime_pct", "egitim_sure_sn"):
    H["seed_t"][k] = tt([m[k] for m in m3], [m[k] for m in mB])
# artefaktsız / html / ajans: baseline değerleri kayıttan yeniden hesap (aynı regex)
H["artefakt_n"] = {g: int((art == g).sum()) for g in ("yok", "html", "ajans")}
for g in ("yok", "html", "ajans"):
    H["seed_t"]["aua_" + g] = tt(S3[:, art == g].mean(1), SB[:, art == g].mean(1))
H["metrics_artefaktsiz_H03"] = [m["val_aua_artefaktsiz"] for m in m3]
ece = {}
for nm, runs in (("B", B), ("H03", H3), ("H01", H1)):
    v = []
    for r in runs:
        pz = np.load(R / r / "preds_val.npz"); v.append(ece_nll(pz["logits"], pz["label"]))
    ece[nm] = v
H["seed_t"]["ece"] = tt([e[0] for e in ece["H03"]], [e[0] for e in ece["B"]])
H["seed_t"]["nll"] = tt([e[1] for e in ece["H03"]], [e[1] for e in ece["B"]])
H["bootstrap_ort"] = boot(S3.mean(0) - SB.mean(0))
H["bootstrap_seed"] = [boot(S3[k] - SB[k]) for k in range(3)]
H["bootstrap_artefaktsiz"] = boot((S3.mean(0) - SB.mean(0))[art == "yok"])
H["mcnemar_aua_seed"] = [mcnemar(S3[k], SB[k]) for k in range(3)]
H["B_sag_icinde_H03_sag"] = [float((S3[k].astype(bool) & SB[k].astype(bool)).sum() / SB[k].sum()) for k in range(3)]
# temiz acc: 6000 val, örnek düzeyi McNemar + bootstrap (seed ortalaması)
pos0 = None; CB, C3, C1 = [], [], []
for runs, L in ((B, CB), (H3, C3), (H1, C1)):
    for r in runs:
        pz = np.load(R / r / "preds_val.npz")
        if pos0 is None: pos0 = pz["idx"]
        assert (pz["idx"] == pos0).all(); L.append((pz["pred"] == pz["label"]).astype(float))
CB, C3, C1 = np.stack(CB), np.stack(C3), np.stack(C1)
H["acc_mcnemar_seed"] = [mcnemar(C3[k], CB[k]) for k in range(3)]
H["acc_bootstrap_ort"] = boot(C3.mean(0) - CB.mean(0))
H["acc_sinif_delta"] = {SIN[c]: float(C3[:, np.load(R / B[0] / "preds_val.npz")["label"] == c].mean()
                                      - CB[:, np.load(R / B[0] / "preds_val.npz")["label"] == c].mean()) for c in range(4)}
H["sinif_delta_aua"] = {SIN[c]: float(S3[:, y == c].mean() - SB[:, y == c].mean()) for c in range(4)}
H["sinif_delta_aua_seed"] = {SIN[c]: [float(S3[k, y == c].mean() - SB[k, y == c].mean()) for k in range(3)] for c in range(4)}
H["jaccard_H03"] = {f"{i}{j}": jac(S3[i], S3[j]) for i in range(3) for j in range(i + 1, 3)}
H["jaccard_B"] = {f"{i}{j}": jac(SB[i], SB[j]) for i in range(3) for j in range(i + 1, 3)}
H["jaccard_H03_B_ayni_seed"] = [jac(S3[k], SB[k]) for k in range(3)]
H["marj"] = {"H03_medyan": [m["val_marj_medyan"] for m in m3], "B_medyan": [m["ebeveyn_marj_medyan"] for m in m3],
             "H03_sagkalim_q1_q4": [[m[f"val_sagkalim_marj_q{q}"] for q in (1, 2, 3, 4)] for m in m3]}
H["rho"] = {}
for cap in (0.1, 0.2, 0.3, 0.5):
    a = np.array([aua_cap(recs[r], cap) for r in B]); h = np.array([aua_cap(recs[r], cap) for r in H3])
    H["rho"][str(cap)] = {"B": a.tolist(), "H03": h.tolist(), "delta": float((h - a).mean()), "p": float(stats.ttest_rel(h, a).pvalue)}
# s2 seed varyansı: baseline seed'leri arası AuA farkları ve H03 ↔ baseline çapraz farklar
H["s2"] = {"B_aua": SB.mean(1).tolist(), "H03_aua": S3.mean(1).tolist(),
           "B_seedler_arasi_maks_fark": float(SB.mean(1).max() - SB.mean(1).min()),
           "H03_s2_vs_B_s0_s1": [float(S3[2].mean() - SB[0].mean()), float(S3[2].mean() - SB[1].mean())],
           "capraz_tum_9_fark_ort": float(np.mean([S3[i].mean() - SB[j].mean() for i in range(3) for j in range(3)])),
           "capraz_tum_9_fark": [float(S3[i].mean() - SB[j].mean()) for i in range(3) for j in range(3)]}
# Welch (eşleştirmesiz) ve seed-düzeyi permütasyon: eşleştirmenin önemi
H["welch_p"] = float(stats.ttest_ind(S3.mean(1), SB.mean(1), equal_var=False).pvalue)
# H03 vs lider H01
H["vs_H01"] = {"aua": tt([m["val_aua_textfooler"] for m in m3], [m["val_aua_textfooler"] for m in m1]),
               "acc": tt([m["val_accuracy"] for m in m3], [m["val_accuracy"] for m in m1]),
               "acc_bootstrap": boot(C3.mean(0) - C1.mean(0))}
H["sure"] = {"egitim_orani": [m["egitim_sure_orani_vs_ebeveyn"] for m in m3], "adim_orani": [m["adim_sure_orani_vs_k3"] for m in m3],
             "gpu_bellek_gpu0": [m["gpu_tepe_bellek_mib_gpu0"] for m in m3], "B_gpu0": [mB[k].get("gpu_tepe_bellek_mib_gpu0") for k in range(3)],
             "toplam_sn": [m["toplam_sure_sn"] for m in m3], "saldiri_sn": [m["saldiri_sure_sn"] for m in m3],
             "delta_norm": [m["freelb_delta_norm_ort"] for m in m3], "delta0_norm": [m["freelb_delta0_norm_ort"] for m in m3]}
OUT["H03"] = H

# ---------------- ön-uçuş K=0 vs K=2 ----------------
O = {}
ro = {r: oku(r) for r in OU_K0 + OU_K2}
for r in ro: assert [x["idx"] for x in ro[r]] == alt[:len(ro[r])], r
O["n"] = {r: len(ro[r]) for r in ro}
O["K0_aua"] = [met(r)["val_aua_textfooler"] for r in OU_K0]; O["K2_aua"] = [met(r)["val_aua_textfooler"] for r in OU_K2]
O["K0_acc"] = [met(r)["val_accuracy"] for r in OU_K0]; O["K2_acc"] = [met(r)["val_accuracy"] for r in OU_K2]
d = np.stack([sag(ro[r]) for r in OU_K2]).mean(0) - np.stack([sag(ro[r]) for r in OU_K0]).mean(0)
O["bootstrap_K2_eksi_K0"] = boot(d)
O["K0_marj"] = [met(r)["val_marj_medyan"] for r in OU_K0]; O["K2_marj"] = [met(r)["val_marj_medyan"] for r in OU_K2]
O["adim_orani_K2"] = [met(r)["adim_sure_orani_vs_k3"] for r in OU_K2]
# aynı ilk 100'de tam koşumların farkı (ön-uçuş ölçeğinde ne görülürdü?)
O["tam_ilk100_H03_eksi_B"] = float(S3[:, :100].mean() - SB[:, :100].mean())
O["tam_ilk100_binom_se_puan"] = float(100 * np.sqrt(0.16 * 0.84 / 100))
OUT["onucus"] = O

# ---------------- PWWS-500 ----------------
P = {}
rp = {r: oku(r) for r in PB + PH}
for r in rp: assert [x["idx"] for x in rp[r]] == alt500, r
mPB, mPH = [met(r) for r in PB], [met(r) for r in PH]
assert [m["olculen_run"] for m in mPB] == B and [m["olculen_run"] for m in mPH] == H1
PSB = np.stack([sag(rp[r]) for r in PB]); PSH = np.stack([sag(rp[r]) for r in PH])
y5, art5 = y[:500], art[:500]
P["artefakt_n"] = {g: int((art5 == g).sum()) for g in ("yok", "html", "ajans")}
P["seed_t"] = {"aua_pwws": tt(PSH.mean(1), PSB.mean(1)),
               "asr": tt([m["val_asr_pwws"] for m in mPH], [m["val_asr_pwws"] for m in mPB]),
               "pert": tt([m["val_pert_kelime_pct_pwws"] for m in mPH], [m["val_pert_kelime_pct_pwws"] for m in mPB]),
               "sorgu_basarili": tt([m["val_sorgu_basarili_ort_pwws"] for m in mPH], [m["val_sorgu_basarili_ort_pwws"] for m in mPB])}
for g in ("yok", "html", "ajans"):
    P["seed_t"]["aua_" + g] = tt(PSH[:, art5 == g].mean(1), PSB[:, art5 == g].mean(1))
P["metrics_aua"] = {"B": [m["val_aua_pwws"] for m in mPB], "H01": [m["val_aua_pwws"] for m in mPH]}
P["bootstrap_ort"] = boot(PSH.mean(0) - PSB.mean(0))
P["bootstrap_seed"] = [boot(PSH[k] - PSB[k]) for k in range(3)]
P["bootstrap_artefaktsiz"] = boot((PSH.mean(0) - PSB.mean(0))[art5 == "yok"])
P["mcnemar_seed"] = [mcnemar(PSH[k], PSB[k]) for k in range(3)]
P["sinif_delta"] = {SIN[c]: float(PSH[:, y5 == c].mean() - PSB[:, y5 == c].mean()) for c in range(4)}
P["sinif_aua_B"] = {SIN[c]: float(PSB[:, y5 == c].mean()) for c in range(4)}
P["sinif_aua_H01"] = {SIN[c]: float(PSH[:, y5 == c].mean()) for c in range(4)}
# aynı 500'de TF (tur 1 kayıtları)
tfB, tfH = SB[:, :500], S1[:, :500]
P["tf_ayni500"] = tt(tfH.mean(1), tfB.mean(1))
P["tf_ayni500_bootstrap"] = boot(tfH.mean(0) - tfB.mean(0))
P["oran_pwws_tf"] = float((PSH.mean() - PSB.mean()) / (tfH.mean() - tfB.mean()))
dd = (PSH.mean(0) - PSB.mean(0)) - (tfH.mean(0) - tfB.mean(0))
P["oran_bootstrap"] = None
ii = rng.integers(0, 500, size=(10000, 500))
num = (PSH.mean(0) - PSB.mean(0))[ii].mean(1); den = (tfH.mean(0) - tfB.mean(0))[ii].mean(1)
P["oran_bootstrap"] = [P["oran_pwws_tf"], float(np.quantile(num / den, .025)), float(np.quantile(num / den, .975))]
P["fark_pwwsD_eksi_tfD_bootstrap"] = boot(dd)
P["sinif_delta_tf500"] = {SIN[c]: float(tfH[:, y5 == c].mean() - tfB[:, y5 == c].mean()) for c in range(4)}
P["iki_saldiri_sagkalim"] = {"B": [float((PSB[k] * tfB[k]).mean()) for k in range(3)], "H01": [float((PSH[k] * tfH[k]).mean()) for k in range(3)]}
P["pwws_sag_tf_dustu"] = {"B": [float((PSB[k] * (1 - tfB[k])).mean()) for k in range(3)], "H01": [float((PSH[k] * (1 - tfH[k])).mean()) for k in range(3)]}
P["rho"] = {}
for cap in (0.1, 0.2, 0.3):
    a = np.array([aua_cap(rp[r], cap) for r in PB]); h = np.array([aua_cap(rp[r], cap) for r in PH])
    P["rho"][str(cap)] = {"B": a.tolist(), "H01": h.tolist(), "delta": float((h - a).mean()), "p": float(stats.ttest_rel(h, a).pvalue)}
# PWWS başarılı saldırılarda değişen kelime oranı dağılımı
def pert_dag(rr):
    pc = [x["degisen_kelime"] / x["kelime_sayisi"] for x in rr if x["sonuc"] == "SuccessfulAttackResult"]
    return {"ort": float(np.mean(pc)), "gt30": float(np.mean(np.array(pc) > 0.3)), "n": len(pc)}
P["pert_dag"] = {r: pert_dag(rp[r]) for r in PB + PH}
# TF transferi (B s0 başarılı TF metinleri → model; ileri geçiş)
P["transfer_b0"] = {"B": [m["val_aua_tf_transfer_b0"] for m in mPB], "H01": [m["val_aua_tf_transfer_b0"] for m in mPH],
                    "B_basarili_dogru": [m["transfer_b0_basarili_dogru_oran"] for m in mPB],
                    "H01_basarili_dogru": [m["transfer_b0_basarili_dogru_oran"] for m in mPH]}
tb = np.array(P["transfer_b0"]["H01"]); bb = np.array(P["transfer_b0"]["B"][1:])
P["transfer_b0"]["H01_ort"] = float(tb.mean()); P["transfer_b0"]["B_s1s2_ort"] = float(bb.mean())
P["transfer_b0"]["H01_eksi_Bs1s2"] = float(tb.mean() - bb.mean())
P["transfer_b0"]["H01_transfer_eksi_uyarlamali"] = float(tb.mean() - S1.mean())
P["transfer_b0"]["B_s1s2_transfer_eksi_uyarlamali"] = float(bb.mean() - SB[1:].mean())
P["sure_sn"] = {"B": [m["saldiri_sure_sn"] for m in mPB], "H01": [m["saldiri_sure_sn"] for m in mPH],
                "toplam_B": [m["toplam_sure_sn"] for m in mPB], "toplam_H01": [m["toplam_sure_sn"] for m in mPH]}
OUT["PWWS"] = P

# ---------------- K5 maliyet girdileri (ölçülmüş süreler) ----------------
OUT["sure_olcum"] = {"tf1000_saldiri_sn": {r[16:]: met(r)["saldiri_sure_sn"] for r in B + H1 + H3},
                     "tf1000_bolme": {r[16:]: met(r).get("saldiri_bolme") for r in B + H1 + H3},
                     "H02_ens_tf1000_sn": met("20261016-112559_H02_ensemble_s0")["saldiri_sure_sn"]}

(WS / "sonuclar/tahlil-tur2-sayilar.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(OUT, ensure_ascii=False, indent=1))
