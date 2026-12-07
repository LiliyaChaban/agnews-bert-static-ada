#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
kos.py — H03 (kart hipotezler/H03.md, ön-kayıt sha256 702abd38…): FreeLB K=2 eğitimi + val TextFooler saldırısı.

Ebeveynden TEK fark: eğitim adımının kaybı FreeLB (freelb_trainer.py). Bunun dışında her şey scripts/rakip_kos.py'nin kendisidir:
rakip_kos import edilir; yalnız rakip_kos.pin_denetle sarılır — ÖZGÜN denetim (betik sha256, git HEAD, temiz ağaç, transformers
4.57.6) aynen koşar, ARDINDAN alt süreç komutundaki betik yolu run_freelb.py'ye çevrilir (rakip_kos.RAKIP_BETIK). Komutun bütün
argümanları ebeveynle bayt-aynıdır (model/rev, lr 2e-5, 3 epoch, toplam batch 32, warmup 0.1, max_len 128, fp16, en iyi epoch val,
seed, --saldiri-n 1000, --model-sakla 1). Değerlendirme ve saldırı standart köprüden (FreeLB yalnız eğitimde; değerlendirme
model.eval() + input_ids yolu, δ YOK).

Kendi argümanları (kalanı aynen rakip_kos.py'ye):
  --freelb-k 2  --freelb-adv-lr 0.03  --freelb-init 0.05  --freelb-maxnorm 0     (kart: TextDefender varsayılanları, K 5→2)
  --oran-ref-varyant V   (ön-uçuş) aynı kuyruk + aynı seed'de biten V koşumuna (FreeLB kapalı kol) karşı adım süresi oranı,
                         ΔAuA, Δacc, logit özdeşliği; oturum projeksiyonu
  --seed-ref             (duman/ön-uçuş) aynı kuyruk + aynı varyantta seed 0 koşumu varsa val_loss farkı → seed_farkli_kanit
Ek metrics.json alanları: freelb_* (k, adv_lr, init_mag, max_norm, naninf_atlanan, naninf_ilk200(_oran), delta_norm_ort,
yukselis_adim/orani, istatistik_var, k_eslesti), adim_sure_medyan_sn, adim_sure_orani_vs_k3, val_ece/val_nll, marj istatistikleri,
val_aua_artefaktsiz/html/ajans (Z6), val_aua_textfooler_sizintisiz (train_fit'te tam-metin eşi olan val örnekleri hariç),
delta_*_vs_ebeveyn (yalnız tam koşumda; ebeveyn = aynı seed'in K3 baseline'ı).

  python varyantlar/H03_freelb/kos.py --seed 0 --epoch 3 --saldiri-n 1000 --model-sakla 1 --saldiri-bol otomatik \
      --tahmini-dk 200 --out {RUN_DIR}/metrics.json
"""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
WS = Path(__file__).resolve().parents[2]
VAR = Path(__file__).resolve().parent
sys.path.insert(0, str(WS / "scripts"))
import k4_ortak as K  # noqa: E402
import rakip_kos as RK  # noqa: E402

BASLATICI = VAR / "run_freelb.py"
K3_ADIM_EPOCH = 3563            # ceil(114000/32)
BILGI = {}


def argumanlar(argv):
    kendi = {"k": 2, "adv_lr": 0.03, "init": 0.05, "maxnorm": 0.0, "oran_ref": None, "seed_ref": False}
    ad = {"--freelb-k": ("k", int), "--freelb-adv-lr": ("adv_lr", float), "--freelb-init": ("init", float),
          "--freelb-maxnorm": ("maxnorm", float), "--oran-ref-varyant": ("oran_ref", str)}
    kalan, i = [], 0
    while i < len(argv):
        x = argv[i]
        if x in ad:
            kendi[ad[x][0]] = ad[x][1](argv[i + 1])
            i += 2
            continue
        if x == "--seed-ref":
            kendi["seed_ref"] = True
            i += 1
            continue
        kalan.append(x)
        i += 1
    return kendi, kalan


def sarmala(kendi, rd):
    os.environ.update({"FREELB_K": str(kendi["k"]), "FREELB_ADV_LR": str(kendi["adv_lr"]), "FREELB_INIT": str(kendi["init"]),
                       "FREELB_MAXNORM": str(kendi["maxnorm"]), "FREELB_ISTATISTIK": str(rd / "freelb_istatistik.json")})
    orijinal = RK.pin_denetle

    def pin_ve_baslatici(surum_serbest):
        pin = orijinal(surum_serbest)                      # özgün denetim: rakip betik sha256 + HEAD + temiz ağaç + sürüm
        RK.RAKIP_BETIK = BASLATICI                         # yalnız alt süreç komutunun betik yolu (komut[1]) değişir
        pin["h03_baslatici"] = str(BASLATICI.relative_to(WS))
        pin["h03_baslatici_sha256"] = hashlib.sha256(BASLATICI.read_bytes()).hexdigest()
        pin["h03_trainer_sha256"] = hashlib.sha256((VAR / "freelb_trainer.py").read_bytes()).hexdigest()
        BILGI.update({k: pin[k] for k in ("h03_baslatici_sha256", "h03_trainer_sha256")})
        print(f"[h03] pin denetimi geçti; alt süreç betiği → {pin['h03_baslatici']} (FREELB_K={kendi['k']})", flush=True)
        return pin

    RK.pin_denetle = pin_ve_baslatici


def _kuyruk_kosumu(rd, varyant, seed):
    """Aynı kuyruktaki, verilen varyant+seed'in en son başarılı koşumunun dizini (yoksa None)."""
    cfg = json.loads((rd / "config.json").read_text(encoding="utf-8")) if (rd / "config.json").exists() else {}
    kq = cfg.get("kuyruk")
    aday = []
    for d in (WS / "runs").glob("*/"):
        c, dn = d / "config.json", d / ".done"
        if d.resolve() == rd.resolve() or not (c.exists() and dn.exists()):
            continue
        cj, dj = json.loads(c.read_text(encoding="utf-8")), json.loads(dn.read_text(encoding="utf-8"))
        if cj.get("kuyruk") == kq and cj.get("varyant") == varyant and str(cj.get("seed")) == str(seed) and dj.get("rc") == 0:
            aday.append(d)
    return sorted(aday)[-1] if aday else None


def marj(lg):
    import numpy as np
    s = np.sort(np.asarray(lg, dtype=np.float64), 1)
    return s[:, -1] - s[:, -2]


def sonrasi(out, seed, kendi):
    import numpy as np
    if not out.exists():
        return
    rd = out.parent
    m = json.loads(out.read_text(encoding="utf-8"))
    m.update(BILGI)
    # ── FreeLB istatistikleri (eğitim alt sürecinin yazdığı dosya; yoksa alt sınıf devreye GİRMEMİŞ demektir)
    ist_yol = rd / "freelb_istatistik.json"
    ist = json.loads(ist_yol.read_text(encoding="utf-8")) if ist_yol.exists() else {}
    m["freelb_istatistik_var"] = int(bool(ist) and ist.get("adim", 0) > 0 and ist.get("alt_sinif") == "FreeLBTrainer")
    m["freelb_k"] = int(ist.get("k", -1)) if ist else -1
    m["freelb_k_eslesti"] = int(bool(ist) and ist.get("k") == kendi["k"])
    m.update({"freelb_adv_lr": kendi["adv_lr"], "freelb_init_mag": kendi["init"], "freelb_max_norm": kendi["maxnorm"]})
    if ist:
        m.update({"freelb_adim": ist["adim"], "freelb_naninf_atlanan": ist["naninf_atlanan"],
                  "freelb_naninf_ilk200": ist["naninf_ilk200"], "adim_sure_medyan_sn": ist["adim_sure_medyan_sn"],
                  "adim_sure_ort_sn": ist["adim_sure_ort_sn"]})
        if kendi["k"] >= 2:   # yalnız yükseliş adımı olan kolda (K=0 kolunda bu anahtarlar YOK)
            m.update({"freelb_naninf_ilk200_oran": ist["naninf_ilk200_oran"], "freelb_delta_norm_ort": ist["delta_norm_ort"],
                      "freelb_delta0_norm_ort": ist["delta0_norm_ort"], "freelb_yukselis_adim": ist["yukselis_adim"],
                      "freelb_yukselis_orani": ist["yukselis_adim"] / max(1, ist["adim"] * (kendi["k"] - 1))})
    # ── kalibrasyon + marj (mekanizma testi: kart 'medyan marj ebeveynden yüksek olmalı')
    pz = rd / "preds_val.npz"
    eb = K.REF_RUNS.get(str(seed))
    if pz.exists():
        d = np.load(pz)
        m["val_ece"], m["val_nll"] = K.ece_nll(d["logits"], d["label"])
        mj = marj(d["logits"])
        m["val_marj_medyan"] = float(np.median(mj))
        if eb and len(d["idx"]) == K.N_VAL:
            rz = np.load(K.ref_npz(eb))
            if np.array_equal(rz["idx"], d["idx"]):
                m["ebeveyn_marj_medyan"] = float(np.median(marj(rz["logits"])))
                m["delta_marj_medyan_vs_ebeveyn"] = m["val_marj_medyan"] - m["ebeveyn_marj_medyan"]
    # ── saldırı alt kümesi: artefakt (Z6), sızıntısız, marj çeyreği sağ kalımı
    sj = rd / "saldiri_sonuclari.jsonl"
    if sj.exists():
        kay = [json.loads(s) for s in sj.read_text(encoding="utf-8").splitlines() if s.strip()]
        metin, _ = K.metin_sozluk()
        m.update(K.artefakt_aua(kay, metin))
        sp = json.loads(K.SPLIT.read_text(encoding="utf-8"))
        norm = lambda t: " ".join(t.lower().split())  # noqa: E731
        tr_norm = {norm(metin[i]) for i in sp["train_idx"]}
        dis = [r for r in kay if norm(metin[int(r["idx"])]) not in tr_norm]
        m["val_aua_textfooler_sizintisiz"] = sum(r["sonuc"] == "FailedAttackResult" for r in dis) / max(1, len(dis))
        m["val_aua_sizinti_haric_n"] = len(kay) - len(dis)
        if pz.exists():
            d = np.load(pz)
            konum = {int(i): k for k, i in enumerate(d["idx"])}
            if all(int(r["idx"]) in konum for r in kay):
                mj = marj(d["logits"][[konum[int(r["idx"])] for r in kay]])
                sk = K.sagkalim(kay)
                m["val_marj_medyan_saldiri"] = float(np.median(mj))
                q = np.quantile(mj, [0.25, 0.5, 0.75])
                cey = np.digitize(mj, q)
                for c in range(4):
                    sel = cey == c
                    m[f"val_sagkalim_marj_q{c + 1}"] = float(sk[sel].mean()) if sel.any() else float("nan")
    # ── ebeveyn (K3 baseline, aynı seed) karşılaştırması: yalnız tam koşum
    if eb:
        rm = K.ref_metrics(eb)
        m["ebeveyn_run"] = eb
        k3_adim = rm["egitim_sure_sn"] / (3 * K3_ADIM_EPOCH)
        if m.get("adim_sure_medyan_sn") == m.get("adim_sure_medyan_sn") and "adim_sure_medyan_sn" in m:
            m["adim_sure_orani_vs_k3"] = m["adim_sure_medyan_sn"] / k3_adim   # K3 adımı eval payını içerir (≈%1)
        tam = (m.get("n_train") == RK.N_TRAIN_TAM and float(m.get("epoch", 0)) == 3.0 and m.get("saldiri_n") == 1000)
        if tam:
            m["delta_aua_vs_ebeveyn"] = m["val_aua_textfooler"] - rm["val_aua_textfooler"]
            m["delta_acc_vs_ebeveyn"] = m["val_accuracy"] - rm["val_accuracy"]
            m["egitim_sure_orani_vs_ebeveyn"] = m["egitim_sure_sn"] / rm["egitim_sure_sn"]
            rk = K.ref_kayitlar(eb)
            metin, _ = K.metin_sozluk()
            ra = K.artefakt_aua(rk, metin)
            m["ebeveyn_aua_artefaktsiz"] = ra["val_aua_artefaktsiz"]
            if "val_aua_artefaktsiz" in m:
                m["delta_aua_artefaktsiz_vs_ebeveyn"] = m["val_aua_artefaktsiz"] - ra["val_aua_artefaktsiz"]
    # ── ön-uçuş: FreeLB kapalı kola (aynı kuyruk, aynı seed) karşı oran / yön / plasebo
    if kendi["oran_ref"]:
        rr = _kuyruk_kosumu(rd, kendi["oran_ref"], seed)
        m["k0_ref_bulundu"] = int(rr is not None)
        if rr is not None:
            r_m = json.loads((rr / "metrics.json").read_text(encoding="utf-8"))
            m["k0_ref_run"] = rr.name
            if r_m.get("adim_sure_medyan_sn") and m.get("adim_sure_medyan_sn"):
                m["adim_sure_orani_vs_k0"] = m["adim_sure_medyan_sn"] / r_m["adim_sure_medyan_sn"]
            m["egitim_sure_orani_vs_k0"] = m["egitim_sure_sn"] / max(1e-9, r_m["egitim_sure_sn"])
            m["delta_aua_vs_k0"] = m["val_aua_textfooler"] - r_m["val_aua_textfooler"]
            m["delta_acc_vs_k0"] = m["val_accuracy"] - r_m["val_accuracy"]
            if pz.exists() and (rr / "preds_val.npz").exists():
                a_, b_ = np.load(pz)["logits"], np.load(rr / "preds_val.npz")["logits"]
                m["logit_ayni_vs_k0"] = int(a_.shape == b_.shape and bool(np.array_equal(a_, b_)))
            if eb and "adim_sure_orani_vs_k0" in m:   # tam koşum projeksiyonu (K3 ölçümlerinden; saldırı K3 tek süreç süresi)
                rm = K.ref_metrics(eb)
                seed_sa = (m["adim_sure_orani_vs_k0"] * rm["egitim_sure_sn"] + rm.get("saldiri_sure_sn", 1200) + 600) / 3600
                m["h03_tam_seed_projeksiyon_sa"] = seed_sa
                m["h03_oturum_D_projeksiyon_sa"] = 0.5 + 2 * seed_sa     # D = kurulum+eşdeğerlik+duman (0.5) + s1 + s2
    if kendi["seed_ref"] and str(seed) != "0":
        r0 = _kuyruk_kosumu(rd, json.loads((rd / "config.json").read_text(encoding="utf-8")).get("varyant"), "0") \
            if (rd / "config.json").exists() else None
        if r0 is not None:
            v0 = json.loads((r0 / "metrics.json").read_text(encoding="utf-8")).get("val_loss")
            m["seed_farkli_kanit"] = int(v0 is not None and abs(float(v0) - float(m["val_loss"])) > 1e-9)
    assert not any(str(k).startswith("test_") for k in m), "M4: test metriği sızdı"
    RK.atomik_json(out, m)
    kc = rd / "kopru_config.json"
    if kc.exists():
        c = json.loads(kc.read_text(encoding="utf-8"))
        c.update({"h03_kart": "hipotezler/H03.md", "h03_freelb": {k: kendi[k] for k in ("k", "adv_lr", "init", "maxnorm")},
                  **BILGI})
        RK.atomik_json(kc, c)
    print(f"[h03] metrics.json güncellendi: val_acc={m.get('val_accuracy')} AuA={m.get('val_aua_textfooler')} "
          f"FreeLB(k={m.get('freelb_k')}, adım={m.get('freelb_adim')}, naninf={m.get('freelb_naninf_atlanan')}, "
          f"‖δ‖={m.get('freelb_delta_norm_ort')}) adım süresi medyan={m.get('adim_sure_medyan_sn')} "
          f"oran_k0={m.get('adim_sure_orani_vs_k0', '-')} Δ(AuA vs ebeveyn)={m.get('delta_aua_vs_ebeveyn', 'yok (kısaltılmış)')}",
          flush=True)


def main():
    kendi, kalan = argumanlar(sys.argv[1:])
    seed = kalan[kalan.index("--seed") + 1] if "--seed" in kalan else None
    out = Path(kalan[kalan.index("--out") + 1]).resolve() if "--out" in kalan else None
    if out is None:
        print("[h03] HATA: --out zorunlu")
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    sarmala(kendi, out.parent)
    sys.argv = [str(Path(RK.__file__).resolve())] + kalan
    rc = RK.main()
    if rc in (0, 4):
        sonrasi(out, seed, kendi)
    return rc


if __name__ == "__main__":
    sys.exit(main())
