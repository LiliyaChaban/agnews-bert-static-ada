#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
uret_ada.py — H01 (kart hipotezler/H01.md, ön-kayıt sha256 642cbda6…) adım (a): statik çevrimdışı TextFooler ADA üretimi.

KAYNAK (bir kez, yerelde; --kaynak-uret): train_fit'ten (data/splits/ag_news_seed2026.json train_idx) sınıf başına 2 850,
toplam 11 400 örnek (%10). numpy.random.default_rng(2026); sınıflar 0,1,2,3 sırasıyla rng.permutation(artan sıralı sınıf
havuzu)[:2850] (K2 val bölmesiyle aynı yöntem); saldırı sırası sınıf round-robin (her önek sınıf-dengeli: duman/ön-uçuş
önekleri de dengeli). Dosya: data/splits/ag_news_train_ada10_kaynak_seed2026.json (sha256'lar + denetimler):
⊂ train_fit, ∩ val = ∅, ∩ 1 000'lik saldırı alt kümesi = ∅, tekrarsız, 2 850/sınıf; val metinleriyle tam-metin eşleşmesi
sayılır (bilgi); test dosyası AÇILMAZ (M4).

ÜRETİM (kuyruk satırı): hedef model = K3 baseline s0 checkpoint'i (Kaggle K3 çıktısı; k4_ortak.ckpt_bul köken denetimli).
Saldırı kurulumu scripts/saldiri_degerlendir.py ile BİREBİR aynı kod yolu (Y1–Y5, Y9; TextFoolerJin2019; goal batch 64;
set_seed(0)); yalnız örnek listesi --ornek-dosya. Kayıtlar kalıcı dizine yazılır ve --devam ile kaldığı yerden sürer.
Yalnız SuccessfulAttackResult eğitime girer; etiket = ÖZGÜN doğru etiket.
  → <cikti-dizin>/ada_ornekleri.jsonl (kaynak_idx, sira, label, text, ...) + ada_meta.json (sha256, sayımlar, ASR, süre,
    projeksiyon) + ada_ornekleri.sha256
Kart DUR kuralı (bütçe): ölçülen s/örnek ile 11 400 örnek TEK SÜREÇTE > 4.5 sa → rc=3 (kuyruk aşama kapısında durur;
kart kapanmaz, H01b oran %5 yazılır). Projeksiyon = (hazırlık + ort. örnek başı süre × 11 400) / 3600 (bölünmüş koşumda
örnek başı süre çekişmeyle şişer → üst sınır).

  python varyantlar/H01_ada10/uret_ada.py --kaynak-uret                       # yerel, bir kez
  python varyantlar/H01_ada10/uret_ada.py --n 50  --cikti-dizin varyantlar/H01_ada10/uretim_duman  --bol otomatik --out {RUN_DIR}/metrics.json
  python varyantlar/H01_ada10/uret_ada.py --n 200 --cikti-dizin varyantlar/H01_ada10/uretim_onucus --butce-dur 1 --out ...
  python varyantlar/H01_ada10/uret_ada.py --n 11400 --bol otomatik --out {RUN_DIR}/metrics.json   # tam → varyantlar/H01_ada10/
Çıkış: 0 tamam · 1 saldırı hatası · 2 kurulum/denetim · 3 bütçe DUR · 75 süre yetmez · 97 CUDA yok.
"""
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
import k4_ortak as K  # noqa: E402

KAYNAK = WS / "data" / "splits" / "ag_news_train_ada10_kaynak_seed2026.json"
N_SINIF, TOHUM, N_TAM = 2850, 2026, 11400
VAR = WS / "varyantlar" / "H01_ada10"


def _sha_idx(idx, sirali):
    x = sorted(idx) if sirali else idx
    return hashlib.sha256(",".join(str(i) for i in x).encode("ascii")).hexdigest()


def _norm(t):
    return " ".join(t.lower().split())


def kaynak_uret():
    import numpy as np
    sp = json.loads(K.SPLIT.read_text(encoding="utf-8"))
    tr, va = [int(i) for i in sp["train_idx"]], [int(i) for i in sp["val_idx"]]
    metin, lab = K.metin_sozluk()
    rng = np.random.default_rng(TOHUM)
    secim = []
    for c in range(4):
        havuz = np.array(sorted(i for i in tr if int(lab[i]) == c))
        secim.append([int(i) for i in rng.permutation(havuz)[:N_SINIF]])
    idx = [secim[c][j] for j in range(N_SINIF) for c in range(4)]
    sal = json.loads(K.ALT_KUME.read_text(encoding="utf-8"))["idx"]
    val_norm = {_norm(metin[i]) for i in va}
    denetim = {"alt_kume_train_fit": set(idx) <= set(tr), "val_kesisim": len(set(idx) & set(va)),
               "saldiri_alt_kume_kesisim": len(set(idx) & set(sal)), "tekrarsiz": len(set(idx)) == len(idx),
               "sinif_dagilimi": {K.SINIF_AD[c]: sum(int(lab[i]) == c for i in idx) for c in range(4)},
               "val_tam_metin_eslesen_kaynak": sum(_norm(metin[i]) in val_norm for i in idx),
               "test": "test dosyası açılmadı (M4). K2: test×train_fit tam eşleşen 10 örnek (kimlikleri kayıtlı değil) baseline "
                       "eğitiminde de var; kaynaklar train_fit'in alt kümesi olduğundan yeni sızıntı yolu açılmaz"}
    ok = (denetim["alt_kume_train_fit"] and denetim["val_kesisim"] == 0 and denetim["saldiri_alt_kume_kesisim"] == 0
          and denetim["tekrarsiz"] and all(v == N_SINIF for v in denetim["sinif_dagilimi"].values()))
    d = {"aciklama": "H01 ADA kaynakları: train_fit'ten sınıf-katmanlı %10 (2 850/sınıf); default_rng(2026), sınıflar 0..3 "
                     "sırasıyla permutation(artan sıralı havuz)[:2850]; saldırı sırası sınıf round-robin. Kart hipotezler/H01.md.",
         "olusturan": "varyantlar/H01_ada10/uret_ada.py --kaynak-uret", "seed": TOHUM, "n_sinif": N_SINIF, "n": len(idx),
         "split_dosyasi_sha256": K.sha256_dosya(K.SPLIT), "sha256_sirali": _sha_idx(idx, True),
         "sha256_sira": _sha_idx(idx, False), "denetim": denetim, "denetim_gecti": ok, "idx": idx}
    if not ok:
        raise SystemExit(f"HATA: kaynak denetimi geçmedi: {denetim}")
    if KAYNAK.exists():
        eski = json.loads(KAYNAK.read_text(encoding="utf-8"))
        if eski.get("sha256_sira") != d["sha256_sira"]:
            raise SystemExit("HATA: mevcut kaynak dosyası farklı idx içeriyor — üzerine yazılmaz")
        print(f"kaynak dosyası zaten var ve aynı: {KAYNAK}")
        return 0
    KAYNAK.write_text(json.dumps(d, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"yazıldı {KAYNAK} sha256(dosya)={K.sha256_dosya(KAYNAK)} sirali={d['sha256_sirali'][:16]} sira={d['sha256_sira'][:16]} "
          f"denetim={denetim}")
    return 0


def kaynak_denetle():
    d = json.loads(KAYNAK.read_text(encoding="utf-8"))
    idx = [int(i) for i in d["idx"]]
    sp = json.loads(K.SPLIT.read_text(encoding="utf-8"))
    sal = json.loads(K.ALT_KUME.read_text(encoding="utf-8"))["idx"]
    ok = (_sha_idx(idx, True) == d["sha256_sirali"] and _sha_idx(idx, False) == d["sha256_sira"]
          and set(idx) <= set(sp["train_idx"]) and not set(idx) & set(sp["val_idx"]) and not set(idx) & set(sal)
          and len(set(idx)) == len(idx) == N_TAM)
    return ok, d


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kaynak-uret", action="store_true")
    p.add_argument("--n", type=int, default=N_TAM)
    p.add_argument("--hedef", default=K.REF_RUNS["0"], help="saldırılan model: K3 baseline s0")
    p.add_argument("--cikti-dizin", default=str(VAR))
    p.add_argument("--out")
    p.add_argument("--cihaz", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--fp16", type=int, default=1)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--bol", default=None)
    p.add_argument("--parca", default=None)
    p.add_argument("--tahmini-dk", type=float, default=0.0)
    p.add_argument("--projeksiyon-n", type=int, default=N_TAM)
    p.add_argument("--dur-sa", type=float, default=4.5, help="kart DUR eşiği (tek süreç, 11 400 örnek)")
    p.add_argument("--butce-dur", type=int, default=0, help="1: projeksiyon > dur-sa ise rc=3 (ön-uçuş satırı)")
    a = p.parse_args()
    if a.kaynak_uret:
        return kaynak_uret()
    if not a.out:
        p.error("--out zorunlu")
    import saldiri_degerlendir as SD
    out = Path(a.out).resolve()
    rd = out.parent
    rd.mkdir(parents=True, exist_ok=True)
    cikti = Path(a.cikti_dizin)
    if not cikti.is_absolute():
        cikti = WS / cikti
    kayit_dizin = cikti / "kayitlar"
    ck, koken = K.ckpt_bul(a.hedef, sessiz=bool(a.parca))
    sd_ortak = ["--model-dir", str(ck), "--n", str(a.n), "--ornek-dosya", str(KAYNAK), "--jsonl-dizin", str(kayit_dizin),
                "--devam", "--cihaz", a.cihaz, "--fp16", str(a.fp16), "--max-len", str(a.max_len), "--batch", str(a.batch)]
    if a.parca:
        return SD.main(sd_ortak + ["--out", str(out), "--run-dir", str(rd), "--parca", a.parca])

    t0 = time.time()
    import numpy as np
    import torch
    if a.cihaz == "cuda" and not torch.cuda.is_available():
        print("[ada] HATA: CUDA istendi ama yok (sessiz CPU düşüşü yasak)")
        return 97
    K.son_tarih_denetle(a.tahmini_dk, "ada")
    ok, kd = kaynak_denetle()
    if not ok:
        print("[ada] HATA: kaynak dosyası denetimi geçmedi (hash/ayrıklık)")
        return 2
    cikti.mkdir(parents=True, exist_ok=True)
    gb = K.GpuBellek(a.cihaz)
    sd_argv = sd_ortak + ["--out", str(rd / "saldiri_metrics.json"), "--run-dir", str(rd)]
    if a.bol:
        sd_argv += ["--bol", a.bol]
    rc = SD.main(sd_argv)
    sm = rd / "saldiri_metrics.json"
    if rc != 0 or not sm.exists():
        print(f"[ada] SALDIRI BAŞARISIZ rc={rc}")
        return 1
    s = json.loads(sm.read_text(encoding="utf-8"))
    kay = [json.loads(x) for x in (kayit_dizin / "saldiri_sonuclari.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(kay) == a.n and [r["sira"] for r in kay] == list(range(a.n))
    metin, lab = K.metin_sozluk()
    ada, etiket_ok, farkli_ok = [], True, True
    for r in kay:
        if r["sonuc"] != "SuccessfulAttackResult":
            continue
        i = int(r["idx"])
        etiket_ok &= int(r["etiket"]) == int(lab[i]) and int(r["saldiri_tahmin"]) != int(r["etiket"])
        farkli_ok &= r["saldirilmis_metin"] != metin[i]
        ada.append({"kaynak_idx": i, "sira": r["sira"], "label": int(lab[i]), "text": r["saldirilmis_metin"],
                    "kaynak_tahmin": r["orijinal_tahmin"], "saldiri_tahmin": r["saldiri_tahmin"], "sorgu": r["sorgu"],
                    "degisen_kelime": r["degisen_kelime"], "kelime_sayisi": r["kelime_sayisi"]})
    icerik = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in ada)
    sha = hashlib.sha256(icerik.encode("utf-8")).hexdigest()
    (cikti / "ada_ornekleri.jsonl").write_text(icerik, encoding="utf-8", newline="\n")
    (cikti / "ada_ornekleri.sha256").write_text(f"{sha}  ada_ornekleri.jsonl\n", encoding="utf-8", newline="\n")
    n_b, n_f, n_s = s["saldiri_basarili"], s["saldiri_basarisiz"], s["saldiri_atlanan"]
    ort_sn = float(np.mean([r["sure_sn"] for r in kay]))
    hazir = float(s.get("saldiri_hazirlik_sn", 0.0))
    dongu = float(s.get("saldiri_parca_dongu_sn_maks", s["saldiri_sure_sn"] - hazir))
    proj_tek = (hazir + ort_sn * a.projeksiyon_n) / 3600
    proj_duvar = (hazir + dongu / a.n * a.projeksiyon_n) / 3600
    sinif = {c: sum(x["label"] == c for x in ada) for c in range(4)}
    meta = {"kart": "hipotezler/H01.md", "kaynak_dosya": str(KAYNAK.relative_to(WS)), "kaynak_dosya_sha256": K.sha256_dosya(KAYNAK),
            "kaynak_sha256_sira": kd["sha256_sira"], "n_kaynak": a.n, "hedef_run": a.hedef, "hedef_ckpt_koken": koken,
            "ada_ornekleri_sha256": sha, "n_eklenen": len(ada), "basarili": n_b, "basarisiz": n_f, "atlanan": n_s,
            "asr": n_b / max(1, n_b + n_f), "sinif_dagilimi_eklenen": {K.SINIF_AD[c]: v for c, v in sinif.items()},
            "uretim_sure_sn": round(time.time() - t0, 1), "ornek_basi_sn": ort_sn, "projeksiyon_tek_sa": proj_tek,
            "projeksiyon_duvar_sa": proj_duvar, "bolme": s.get("saldiri_bolme", 1), "tarif": "TextFoolerJin2019 (TA 0.3.10)",
            "tarih": time.strftime("%Y-%m-%dT%H:%M:%S")}
    K.atomik_json(cikti / "ada_meta.json", meta)
    for f in ("ada_meta.json", "ada_ornekleri.jsonl", "ada_ornekleri.sha256"):
        shutil.copy2(cikti / f, rd / f)
    dur_butce = int(proj_tek > a.dur_sa)
    m = {"ada_uretim_asr": meta["asr"], "ada_uretim_n_kaynak": a.n, "ada_n_eklenen": len(ada),
         "ada_uretim_basarili": n_b, "ada_uretim_basarisiz": n_f, "ada_uretim_atlanan": n_s,
         "ada_uretim_temiz_acc": (n_b + n_f) / a.n, "ada_uretim_pert_kelime_pct": s["val_pert_kelime_pct"],
         "ada_uretim_sorgu_ort": s["val_sorgu_ort"], "ada_uretim_sure_sn": meta["uretim_sure_sn"],
         "ada_uretim_hazirlik_sn": hazir, "ada_uretim_ornek_basi_sn": ort_sn,
         "ada_uretim_projeksiyon_tek_sa": proj_tek, "ada_uretim_projeksiyon_duvar_sa": proj_duvar, "ada_dur_butce": dur_butce,
         "ada_uretim_bolme": int(s.get("saldiri_bolme", 1)), "ada_etiket_ozgun_ok": int(etiket_ok),
         "ada_metin_farkli_ok": int(farkli_ok), "ada_kaynak_denetim_ok": int(ok), "ada_val_kesisim": kd["denetim"]["val_kesisim"],
         **{f"ada_sinif_eklenen_{c}": v for c, v in sinif.items()},
         "ada_sinif_pay_min": min(sinif.values()) / max(1, len(ada)), "ada_sinif_pay_maks": max(sinif.values()) / max(1, len(ada)),
         "ada_dosya_sha256": sha, "egitim_sure_sn": 0.0, "param_sayisi": int(K.ref_metrics(a.hedef).get("param_sayisi", 0)),
         "m4_testsiz": 1, "cihaz": K.cihaz_str(a.cihaz),
         "alt_grup": {f"asr_sinif_{c}_{K.SINIF_AD[c]}":
                      (sum(r["sonuc"] == "SuccessfulAttackResult" for r in kay if r["etiket"] == c)
                       / max(1, sum(r["sonuc"] != "SkippedAttackResult" for r in kay if r["etiket"] == c))) for c in range(4)}}
    K.atomik_json(out, gb.bitir(m))
    print(f"[ada] {len(ada)} örnek eklendi / {a.n} kaynak · ASR_train={meta['asr']:.4f} · sınıf {meta['sinif_dagilimi_eklenen']} · "
          f"{ort_sn:.2f} sn/örnek → 11 400 tek süreç projeksiyonu {proj_tek:.2f} sa (duvar {proj_duvar:.2f} sa) · sha {sha[:16]}",
          flush=True)
    if a.butce_dur and dur_butce:
        print(f"[ada] DUR rc=3 (kart bütçe kuralı): projeksiyon {proj_tek:.2f} sa > {a.dur_sa} sa → tam üretim BAŞLATILMAZ; "
              "kart kapanmaz, H01b (oran %5) yazılır", flush=True)
        return 3
    if not (etiket_ok and farkli_ok):
        print("[ada] HATA: ADA örnek denetimi (özgün etiket / metin farklı) tutmadı")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
