#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
k5_tahlil.py — K5 karar taslağı (deney-tahlilci, mod 3) için BAĞIMSIZ CPU yeniden hesap. YENİ TEST KOŞUMU YOK; test parquet'i
OKUNMAZ. Girdi yalnız k5-test kuyruğunun damgalı çıktıları: metrics.json, textfooler/ ve pwws/ saldiri_sonuclari.jsonl,
preds_test.npz; temiz-test indis dosyası (yalnız indis); val koşumlarının metrics.json'u (val sütunu ve eğitim maliyeti).

k5_karar.py'den bağımsız yazıldı (ortak kod yok): sağ kalım = sonuc == FailedAttackResult; t testi n=3 için kapalı biçim
(df=2: p = 1 − |t|/sqrt(t²+2)); McNemar tam binom (math.comb); bootstrap örnek düzeyinde, seed ortalaması, B=10 000, rng 2026.

  env/.venv-veri/Scripts/python.exe -I scripts/k5_tahlil.py   →  sonuclar/k5-tahlil-sayilar.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[1]
R = WS / "runs"
K = json.loads((WS / "sonuclar" / "k5-karar-sayilar.json").read_text(encoding="utf-8"))["kosumlar"]
B_, H_, E_, F_ = "k5_test_baseline-test", "k5_test_H01_ada10-test", "k5_test_H02_ens3-test", "k5_test_H03_freelb-test"
S3 = ["0", "1", "2"]
SIN = ["World", "Sports", "Business", "SciTech"]
VAL = {"baseline": ["20261014-175107_baseline_s0", "20261014-193251_baseline_s1", "20261014-211400_baseline_s2"],
       "H01": ["20261016-173414_H01_ada10_s0", "20261016-191512_H01_ada10_s1", "20261016-205539_H01_ada10_s2"],
       "H03": ["20261020-163324_H03_freelb_s0", "20261023-144408_H03_freelb_s1", "20261023-173854_H03_freelb_s2"]}
VAL_PWWS = {"baseline": ["20261020-151108_pwws_baseline_s0", "20261020-152132_pwws_baseline_s1", "20261020-153158_pwws_baseline_s2"],
            "H01": ["20261020-151607_pwws_H01_ada10_s0", "20261020-152633_pwws_H01_ada10_s1", "20261020-153658_pwws_H01_ada10_s2"]}
ADA_URETIM = "20261016-115354_H01_ada10_uretim_s0"


def js(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def jl(p):
    return [json.loads(s) for s in Path(p).read_text(encoding="utf-8").splitlines() if s.strip()]


def p_t(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    sd = d.std(ddof=1)
    t = d.mean() / (sd / math.sqrt(n))
    assert n == 3
    return float(1 - abs(t) / math.sqrt(t * t + 2))


def boot(d, B=10000, tohum=2026):
    d = np.asarray(d, float)
    rng = np.random.default_rng(tohum)
    o = d[rng.integers(0, len(d), size=(B, len(d)))].mean(1)
    return [float(d.mean()), float(np.quantile(o, .025)), float(np.quantile(o, .975))]


def mcn(a, b):
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return float(min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n))


def sag(k):
    return np.array([r["sonuc"] == "FailedAttackResult" for r in k], float)


def cap(k, c):
    return np.array([r["sonuc"] == "FailedAttackResult" or (r["sonuc"] == "SuccessfulAttackResult" and
                                                            r["degisen_kelime"] / max(1, r["kelime_sayisi"]) > c) for r in k], float)


def es(h, b):
    h, b = np.asarray(h, float), np.asarray(b, float)
    return {"H": h.round(4).tolist(), "B": b.round(4).tolist(), "H_ort": float(h.mean()), "B_ort": float(b.mean()),
            "H_std": float(h.std(ddof=1)), "B_std": float(b.std(ddof=1)), "fark": (h - b).round(4).tolist(),
            "ort_fark": float((h - b).mean()), "p": p_t(h, b)}


def kos(v, s):
    d = R / K[v][s]
    return {"m": js(d / "metrics.json"), "tf": jl(d / "textfooler" / "saldiri_sonuclari.jsonl"),
            "pw": jl(d / "pwws" / "saldiri_sonuclari.jsonl") if (d / "pwws" / "saldiri_sonuclari.jsonl").exists() else None,
            "npz": np.load(d / "preds_test.npz")}


def main():
    O, uyari = {}, []
    B = [kos(B_, s) for s in S3]
    H = [kos(H_, s) for s in S3]
    F = [kos(F_, s) for s in S3]
    E = kos(E_, "0")
    tum = B + H + F + [E]
    # ── mekanik: aynı alt küme / sıra, kayıt = metrics
    ref = [r["idx"] for r in B[0]["tf"]]
    refp = [r["idx"] for r in B[0]["pw"]]
    for k in tum:
        if [r["idx"] for r in k["tf"]] != ref:
            uyari.append(f"{k['m'].get('k5_aile')}: TF idx sırası farklı")
        if k["pw"] and [r["idx"] for r in k["pw"]] != refp:
            uyari.append("PWWS idx sırası farklı")
        if abs(sag(k["tf"]).mean() - k["m"]["test_aua_textfooler"]) > 1e-9:
            uyari.append(f"{k['m'].get('k5_olculen_runlar')}: kayıt AuA ≠ metrics")
        if k["pw"] and abs(sag(k["pw"]).mean() - k["m"]["test_aua_pwws"]) > 1e-9:
            uyari.append("PWWS kayıt ≠ metrics")
        if k["m"].get("k5_sahte_test") != 0 or k["m"].get("test_kilidi_acik") != 1 or k["m"].get("ckpt_metrics_sha_ayni") != 1:
            uyari.append(f"{k['m'].get('k5_olculen_runlar')}: kilit/sahte/ckpt bayrağı")
    O["pwws_ilk500_tf_onek"] = refp == ref[:len(refp)]
    O["alt_kume_sha_tek"] = sorted({k["m"]["k5_alt_kume_sha_sira"] for k in tum})
    O["kilit_kaydi_sha_tek"] = sorted({k["m"]["k5_kilit_kaydi_sha256"] for k in tum})
    O["temiz_uyum_min"] = min(min(k["m"]["saldiri_temiz_uyum"], k["m"].get("pwws_saldiri_temiz_uyum", 1)) for k in tum)
    O["artefaktsiz_n_tek"] = sorted({k["m"]["test_aua_textfooler_artefaktsiz_n"] for k in tum})
    # sınıf sayıları (etiket kayıttan; açılış sonrası raporlama)
    y = np.array([r["etiket"] for r in B[0]["tf"]])
    O["saldiri1000_sinif_n"] = {SIN[c]: int((y == c).sum()) for c in range(4)}
    yp = np.array([r["etiket"] for r in B[0]["pw"]])
    O["pwws500_sinif_n"] = {SIN[c]: int((yp == c).sum()) for c in range(4)}
    # ── birincil TF
    SB, SH, SF = (np.stack([sag(k["tf"]) for k in X]) for X in (B, H, F))
    tf = es(SH.mean(1), SB.mean(1))
    tf["bootstrap"] = boot(SH.mean(0) - SB.mean(0))
    tf["bootstrap_seed"] = [boot(SH[i] - SB[i]) for i in range(3)]
    tf["mcnemar_seed"] = [{"H_iyi": int(((SH[i] == 1) & (SB[i] == 0)).sum()), "B_iyi": int(((SH[i] == 0) & (SB[i] == 1)).sum()),
                           "p": mcn(int(((SH[i] == 1) & (SB[i] == 0)).sum()), int(((SH[i] == 0) & (SB[i] == 1)).sum()))} for i in range(3)]
    tf["capraz_9cift"] = sorted(float(SH[i].mean() - SB[j].mean()) for i in range(3) for j in range(3))
    O["TF"] = tf
    # ── PWWS
    PB, PH, PF = (np.stack([sag(k["pw"]) for k in X]) for X in (B, H, F))
    pw = es(PH.mean(1), PB.mean(1))
    pw["bootstrap"] = boot(PH.mean(0) - PB.mean(0))
    pw["mcnemar_seed"] = [{"H_iyi": int(((PH[i] == 1) & (PB[i] == 0)).sum()), "B_iyi": int(((PH[i] == 0) & (PB[i] == 1)).sum()),
                           "p": mcn(int(((PH[i] == 1) & (PB[i] == 0)).sum()), int(((PH[i] == 0) & (PB[i] == 1)).sum()))} for i in range(3)]
    n5 = PB.shape[1]
    tf5 = es(SH[:, :n5].mean(1), SB[:, :n5].mean(1))
    pw["tf_ayni500"] = tf5
    # oran için örnek-bootstrap (aynı 500, ortak yeniden örnekleme)
    rng = np.random.default_rng(2026)
    dP, dT = PH.mean(0) - PB.mean(0), SH[:, :n5].mean(0) - SB[:, :n5].mean(0)
    ii = rng.integers(0, n5, size=(10000, n5))
    oran = dP[ii].mean(1) / dT[ii].mean(1)
    pw["oran_pwws_tf"] = [float(dP.mean() / dT.mean()), float(np.quantile(oran, .025)), float(np.quantile(oran, .975))]
    iki = lambda X, Y: np.stack([X[i][:n5] * Y[i] for i in range(3)])  # noqa: E731
    pw["iki_saldiriya_dayanma"] = {"B": iki(SB, PB).mean(1).round(3).tolist(), "H01": iki(SH, PH).mean(1).round(3).tolist()}
    O["PWWS"] = pw
    # ── ρmax post-hoc
    O["rho"] = {}
    for ad, XB, XH, XF in (("tf", [k["tf"] for k in B], [k["tf"] for k in H], [k["tf"] for k in F]),
                           ("pwws", [k["pw"] for k in B], [k["pw"] for k in H], [k["pw"] for k in F])):
        for c in (0.5, 0.3, 0.2, 0.1):
            hb = es([cap(x, c).mean() for x in XH], [cap(x, c).mean() for x in XB])
            fb = es([cap(x, c).mean() for x in XF], [cap(x, c).mean() for x in XB])
            O["rho"][f"{ad}_{c}"] = {"H01": hb, "H03": fb}
    # ── temiz acc + McNemar (npz'den bağımsız)
    temiz_idx = set(js(WS / "data" / "splits" / "ag_news_test_temiz_idx.json")["test_idx"])
    def acc(k, alt=False):
        z = k["npz"]
        m = np.array([i in temiz_idx for i in z["idx"]]) if alt else np.ones(len(z["idx"]), bool)
        return float((z["pred"][m] == z["label"][m]).mean())
    for k in tum:
        if abs(acc(k) - k["m"]["test_accuracy"]) > 1e-9 or abs(acc(k, True) - k["m"]["test_accuracy_temiz7550"]) > 1e-9:
            uyari.append(f"{k['m'].get('k5_olculen_runlar')}: npz acc ≠ metrics")
    O["acc7600"] = es([acc(k) for k in H], [acc(k) for k in B])
    O["acc7550"] = es([acc(k, True) for k in H], [acc(k, True) for k in B])
    O["acc7600_H03"] = es([acc(k) for k in F], [acc(k) for k in B])
    O["acc_H02"] = {"7600": acc(E), "7550": acc(E, True)}
    lab = B[0]["npz"]["label"]
    O["etiket_ayni"] = all(np.array_equal(k["npz"]["label"], lab) and np.array_equal(k["npz"]["idx"], B[0]["npz"]["idx"]) for k in tum)
    # ensemble temiz acc = baseline logit ortalaması mı? (yol sağlaması)
    lg = np.mean([k["npz"]["logits"] for k in B], 0)
    O["H02_logit_ort_acc"] = float((lg.argmax(1) == lab).mean())
    mc = []
    for h, b in zip(H, B):
        dh, db = h["npz"]["pred"] == lab, b["npz"]["pred"] == lab
        a_, b2 = int((dh & ~db).sum()), int((~dh & db).sum())
        mc.append({"H_iyi": a_, "B_iyi": b2, "p": mcn(a_, b2)})
    O["mcnemar_temiz_H01"] = mc
    # temiz bootstrap (seed ortalaması, 7600)
    dd = np.mean([(h["npz"]["pred"] == lab).astype(float) - (b["npz"]["pred"] == lab).astype(float) for h, b in zip(H, B)], 0)
    O["acc7600_bootstrap"] = boot(dd)
    # sınıf bazında temiz acc
    O["acc_sinif"] = {SIN[c]: {"B": float(np.mean([(k["npz"]["pred"][lab == c] == c).mean() for k in B])),
                               "H01": float(np.mean([(k["npz"]["pred"][lab == c] == c).mean() for k in H]))} for c in range(4)}
    # ── sınıf bazında AuA (TF + PWWS)
    O["sinif_TF"] = {SIN[c]: {"B": float(SB[:, y == c].mean()), "H01": float(SH[:, y == c].mean()), "H03": float(SF[:, y == c].mean()),
                              "dH01_seed": [round(float(SH[i, y == c].mean() - SB[i, y == c].mean()), 4) for i in range(3)],
                              "n": int((y == c).sum())} for c in range(4)}
    O["sinif_PWWS"] = {SIN[c]: {"B": float(PB[:, yp == c].mean()), "H01": float(PH[:, yp == c].mean()), "n": int((yp == c).sum())}
                       for c in range(4)}
    # ── artefaktsız (metrics; aynı regex Kaggle'da) + gruplar
    art = lambda X, key: [k["m"][key] for k in X]  # noqa: E731
    O["artefaktsiz_TF"] = es(art(H, "test_aua_textfooler_artefaktsiz"), art(B, "test_aua_textfooler_artefaktsiz"))
    O["artefaktsiz_TF"]["oran"] = O["artefaktsiz_TF"]["ort_fark"] / tf["ort_fark"]
    O["artefaktsiz_TF_H03"] = es(art(F, "test_aua_textfooler_artefaktsiz"), art(B, "test_aua_textfooler_artefaktsiz"))
    O["artefaktsiz_PWWS"] = es(art(H, "test_aua_pwws_artefaktsiz"), art(B, "test_aua_pwws_artefaktsiz"))
    O["artefaktsiz_H02"] = {"tf": E["m"]["test_aua_textfooler_artefaktsiz"], "pwws": E["m"].get("test_aua_pwws_artefaktsiz")}
    # ── H03 / H02
    f = es(SF.mean(1), SB.mean(1))
    f["bootstrap"] = boot(SF.mean(0) - SB.mean(0))
    f["mcnemar_seed"] = [{"H_iyi": int(((SF[i] == 1) & (SB[i] == 0)).sum()), "B_iyi": int(((SF[i] == 0) & (SB[i] == 1)).sum()),
                          "p": mcn(int(((SF[i] == 1) & (SB[i] == 0)).sum()), int(((SF[i] == 0) & (SB[i] == 1)).sum()))} for i in range(3)]
    f["pwws"] = es(PF.mean(1), PB.mean(1))
    f["pwws"]["bootstrap"] = boot(PF.mean(0) - PB.mean(0))
    f["H01_vs_H03"] = es(SH.mean(1), SF.mean(1))
    O["H03"] = f
    se, pe = sag(E["tf"]), sag(E["pw"])
    O["H02"] = {"tf": float(se.mean()), "tf_delta_tekil": float(se.mean() - SB.mean()), "tf_boot": boot(se - SB.mean(0)),
                "tf_delta_tekil_seed": [round(float(se.mean() - SB[i].mean()), 4) for i in range(3)],
                "pwws": float(pe.mean()), "pwws_delta": float(pe.mean() - PB.mean()), "pwws_boot": boot(pe - PB.mean(0)),
                "acc": acc(E), "acc_delta_tekil": acc(E) - float(np.mean([acc(k) for k in B])),
                "ece": E["m"].get("test_ece"), "transfer_b0": E["m"].get("test_aua_tf_transfer_b0"),
                "cikarim_kat": E["m"].get("cikarim_maliyet_kat"), "param": E["m"].get("param_sayisi")}
    # ── transfer (B s0 metinleri) vs uyarlamalı
    tr = lambda X: [k["m"]["test_aua_tf_transfer_b0"] for k in X]  # noqa: E731
    ua = lambda X: [k["m"]["test_aua_textfooler"] for k in X]  # noqa: E731
    O["transfer"] = {
        "B_s0_oz": {"transfer": B[0]["m"]["test_aua_tf_transfer_b0"], "uyarlamali": B[0]["m"]["test_aua_textfooler"]},
        "B_s1s2": {"transfer": float(np.mean(tr(B)[1:])), "uyarlamali": float(np.mean(ua(B)[1:])),
                   "sisme": float(np.mean(tr(B)[1:]) - np.mean(ua(B)[1:]))},
        "H01": {"transfer": tr(H), "uyarlamali": ua(H), "sisme": float(np.mean(tr(H)) - np.mean(ua(H)))},
        "H03": {"transfer": tr(F), "uyarlamali": ua(F), "sisme": float(np.mean(tr(F)) - np.mean(ua(F)))},
        "H02": {"transfer": E["m"]["test_aua_tf_transfer_b0"], "uyarlamali": float(se.mean()),
                "sisme": E["m"]["test_aua_tf_transfer_b0"] - float(se.mean())},
        "H01_vs_B_s1s2_transfer_fark": float(np.mean(tr(H)) - np.mean(tr(B)[1:])),
        "B0_basarili_n": H[0]["m"].get("transfer_b0_n_basarili"),
        "H01_B0_basarili_dogru": [k["m"].get("test_transfer_b0_basarili_dogru_oran") for k in H]}
    # ── yan metrikler
    O["yan"] = {k_: es([k["m"][k_] for k in H], [k["m"][k_] for k in B]) for k_ in
                ("test_ece", "test_nll", "test_macro_f1", "test_asr", "test_sorgu_ort", "test_pert_kelime_pct",
                 "test_asr_pwws", "test_pert_kelime_pct_pwws")}
    O["yan"]["H03_ece"] = es([k["m"]["test_ece"] for k in F], [k["m"]["test_ece"] for k in B])
    # ── val sütunu ve maliyet
    vm = {a: [js(R / r / "metrics.json") for r in rs] for a, rs in VAL.items()}
    O["val"] = {a: {"acc": float(np.mean([m["val_accuracy"] for m in ms])), "acc_std": float(np.std([m["val_accuracy"] for m in ms], ddof=1)),
                    "tf": float(np.mean([m["val_aua_textfooler"] for m in ms])), "tf_std": float(np.std([m["val_aua_textfooler"] for m in ms], ddof=1)),
                    "egitim_sn": float(np.mean([m["egitim_sure_sn"] for m in ms]))} for a, ms in vm.items()}
    pm = {a: [js(R / r / "metrics.json") for r in rs] for a, rs in VAL_PWWS.items()}
    for a, ms in pm.items():
        O["val"][a]["pwws"] = float(np.mean([m["val_aua_pwws"] for m in ms]))
        O["val"][a]["transfer_b0"] = [m.get("val_aua_tf_transfer_b0") for m in ms]
    eb = O["val"]["baseline"]["egitim_sn"]
    ada = js(R / ADA_URETIM / "metrics.json").get("ada_uretim_sure_sn")
    O["maliyet"] = {"baseline_egitim_sn": eb, "H01_egitim_kat": O["val"]["H01"]["egitim_sn"] / eb,
                    "H03_egitim_kat": O["val"]["H03"]["egitim_sn"] / eb, "ADA_uretim_duvar_sn": ada,
                    "ADA_uretim_kat_tek_egitim": ada / eb if ada else None,
                    "H01_toplam_kat_3seed_amortize": (3 * O["val"]["H01"]["egitim_sn"] + ada) / (3 * eb) if ada else None,
                    "H01_toplam_kat_tek_model": (O["val"]["H01"]["egitim_sn"] + ada) / eb if ada else None,
                    "not": "ADA üretimi duvar süresi 2×T4 bölmeli (GPU-sa ≈ 2× duvar); eğitim tek GPU"}
    # ── val→test
    O["val_test"] = {"TF_val_delta": O["val"]["H01"]["tf"] - O["val"]["baseline"]["tf"], "TF_test_delta": tf["ort_fark"],
                     "PWWS_val_delta": O["val"]["H01"]["pwws"] - O["val"]["baseline"]["pwws"], "PWWS_test_delta": pw["ort_fark"],
                     "H03_val_delta": O["val"]["H03"]["tf"] - O["val"]["baseline"]["tf"], "H03_test_delta": f["ort_fark"],
                     "B_val_tf": O["val"]["baseline"]["tf"], "B_test_tf": tf["B_ort"]}
    # ── şef okumasıyla kıyas
    sef = {"B_tf": .1757, "H01_tf": .4630, "dTF": 28.73, "p": .0036, "GA": (26.4, 31.0), "dacc": .25, "art": 28.39,
           "dPWWS": 23.0, "pPWWS": .0014, "H03_tf": 3.6, "pH03": .25, "H03_pw": 2.7, "H02_tf": -1.5, "H02_pw": -1.0,
           "H02_acc": .9487, "B_acc": .9460}
    biz = {"B_tf": tf["B_ort"], "H01_tf": tf["H_ort"], "dTF": 100 * tf["ort_fark"], "p": tf["p"],
           "GA": (100 * tf["bootstrap"][1], 100 * tf["bootstrap"][2]), "dacc": 100 * O["acc7600"]["ort_fark"],
           "art": 100 * O["artefaktsiz_TF"]["ort_fark"], "dPWWS": 100 * pw["ort_fark"], "pPWWS": pw["p"],
           "H03_tf": 100 * f["ort_fark"], "pH03": f["p"], "H03_pw": 100 * f["pwws"]["ort_fark"], "H02_tf": 100 * O["H02"]["tf_delta_tekil"],
           "H02_pw": 100 * O["H02"]["pwws_delta"], "H02_acc": O["H02"]["acc"], "B_acc": O["acc7600"]["B_ort"]}
    O["sef_kiyas"] = {k: {"sef": sef[k], "tahlilci": biz[k]} for k in sef}
    O["uyarilar"] = uyari
    out = WS / "sonuclar" / "k5-tahlil-sayilar.json"
    out.write_text(json.dumps(O, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"uyarılar: {uyari or 'yok'}")
    for k, v in O["sef_kiyas"].items():
        print(f"  {k:8s} şef {v['sef']}  tahlilci {v['tahlilci'] if not isinstance(v['tahlilci'], float) else round(v['tahlilci'], 4)}")
    print(f"yazıldı: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
