#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
bolme_esdegerlik.py — K4 altyapı kararı (kullanıcı 2026-10-15): saldırıyı 2 GPU'ya bölmek ancak EŞDEĞERSE.
Baseline s0 checkpoint'i (K3) ile alt kümenin ilk N örneği (vars. 50) iki kez saldırılır:
  (1) TEK süreç  = scripts/saldiri_degerlendir.py'nin K3 varsayılan yolu (bayraksız; K3'te koşan kodun aynısı)
  (2) BÖLÜNMÜŞ   = aynı betik --bol 2 (k%2 konumları iki süreçte, CUDA_VISIBLE_DEVICES=0/1; sira'ya göre birleştirme)
Her ikisi K3 baseline'ın runs/<s0>/saldiri_sonuclari.jsonl ilk N satırıyla ÖRNEK BAŞI karşılaştırılır: sure_sn DIŞINDAKİ
tüm alanlar (sonuç türü, sorgu sayısı, saldırılmış metin, tahminler, değişen kelime, idx, etiket) birebir aynı olmalı.

Karar (WS/env/kaggle/bolme_karari.json; saldiri_degerlendir.py --bol otomatik okur):
  tek = K3 ve bölünmüş = K3 ve döngü oranı (bölünmüş/tek) ≤ 0.90 → gecerli=true (sonraki saldırılar 2 süreçte)
  eşdeğer ama hızlanma yok (oran > 0.90) → gecerli=false (bölmenin tek gerekçesi hız; tek süreç), rc=0
  tek = K3, bölünmüş ≠ K3    → gecerli=false (TEK GPU'ya düşülür; kayda geçer), rc=0
  tek ≠ K3                   → ortam K3'ü yeniden üretmiyor (sürüm/sayısal sapma) → rc=2: kuyruk aşama kapısında DURUR
                               (ΔAuA K3 baseline'ına karşı ölçülecek; sapma ölçülmeden tam koşuma geçilmez). gecerli=false.

  python scripts/bolme_esdegerlik.py --run 20261014-175107_baseline_s0 --n 50 --out {RUN_DIR}/metrics.json
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "scripts"))
import k4_ortak as K  # noqa: E402

ALANLAR_HARIC = {"sure_sn"}


def karsilastir(a_list, b_list):
    ayni, farklar = 0, []
    for x, y in zip(a_list, b_list):
        kx = {k: v for k, v in x.items() if k not in ALANLAR_HARIC}
        ky = {k: v for k, v in y.items() if k not in ALANLAR_HARIC}
        if kx == ky:
            ayni += 1
        else:
            farklar.append({"sira": x.get("sira"), "alanlar": sorted(k for k in set(kx) | set(ky) if kx.get(k) != ky.get(k)),
                            "k4": {k: kx.get(k) for k in kx if kx.get(k) != ky.get(k)},
                            "k3": {k: ky.get(k) for k in ky if kx.get(k) != ky.get(k)}})
    if len(a_list) != len(b_list):
        farklar.append({"uzunluk": [len(a_list), len(b_list)]})
    return ayni, farklar


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default=K.REF_RUNS["0"])
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--out", required=True)
    p.add_argument("--cihaz", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--karar-yaz", default=str(WS / "env" / "kaggle" / "bolme_karari.json"))
    p.add_argument("--hiz-esik", type=float, default=0.90,
                   help="bölünmüş döngü süresi / tek döngü süresi bu değerin üstündeyse bölme kullanılmaz (kazanç yok)")
    a = p.parse_args()
    t0 = time.time()
    out = Path(a.out).resolve()
    rd = out.parent
    rd.mkdir(parents=True, exist_ok=True)
    ck, koken = K.ckpt_bul(a.run)
    ref = K.ref_kayitlar(a.run)
    if len(ref) < a.n:
        print(f"[esd] HATA: K3 kayıtları {len(ref)} < n={a.n}")
        return 2
    ref = ref[:a.n]
    sd = str(WS / "scripts" / "saldiri_degerlendir.py")
    ortak = ["--model-dir", str(ck), "--n", str(a.n), "--cihaz", a.cihaz, "--batch", str(a.batch),
             "--preds-npz", str(K.ref_npz(a.run))]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    sonuc = {}
    for ad, ek in (("tek", []), ("bol", ["--bol", "2"])):
        d = rd / ad
        d.mkdir(exist_ok=True)
        cmd = [sys.executable, sd] + ortak + ["--out", str(d / "saldiri_metrics.json"), "--run-dir", str(d)] + ek
        print(f"[esd] {ad} $ " + " ".join(cmd), flush=True)
        ts = time.time()
        r = subprocess.run(cmd, cwd=str(WS), env=env)
        sm = d / "saldiri_metrics.json"
        if r.returncode != 0 or not sm.exists():
            print(f"[esd] HATA: {ad} saldırısı rc={r.returncode}")
            if ad == "tek":
                return 2
            sonuc[ad] = {"ayni": 0, "farklar": [{"hata": f"bölünmüş yol rc={r.returncode}"}],
                         "duvar_sn": round(time.time() - ts, 1), "m": {}}
            continue
        kay = [json.loads(s) for s in (d / "saldiri_sonuclari.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
        ayni, farklar = karsilastir(kay, ref)
        sonuc[ad] = {"ayni": ayni, "farklar": farklar, "duvar_sn": round(time.time() - ts, 1),
                     "m": json.loads(sm.read_text(encoding="utf-8"))}
        print(f"[esd] {ad}: {ayni}/{a.n} örnek K3 ile birebir aynı; duvar {sonuc[ad]['duvar_sn']}s", flush=True)
    tek_ok = sonuc["tek"]["ayni"] == a.n and not sonuc["tek"]["farklar"]
    bol_ok = sonuc["bol"]["ayni"] == a.n and not sonuc["bol"]["farklar"]
    mt, mb = sonuc["tek"]["m"], sonuc["bol"]["m"]
    dongu_tek = mt["saldiri_sure_sn"] - mt["saldiri_hazirlik_sn"]
    dongu_bol = mb.get("saldiri_parca_dongu_sn_maks", mb.get("saldiri_sure_sn", float("nan")))
    oran = dongu_bol / max(1e-9, dongu_tek)
    hizli = bool(oran == oran and oran <= a.hiz_esik)
    gecerli = bool(tek_ok and bol_ok and hizli)   # eşdeğer DEĞİLSE ya da hızlanma yoksa tek süreç
    n_gpu = 0
    if a.cihaz == "cuda":
        import torch
        n_gpu = torch.cuda.device_count()
    karar = {"gecerli": gecerli, "run_id": rd.name, "k3_run": a.run, "n": a.n, "tek_k3_ayni": tek_ok, "bol_k3_ayni": bol_ok,
             "tarih": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_gpu": n_gpu, "cihaz": a.cihaz,
             "dongu_orani_bol_tek": round(oran, 3), "hiz_esik": a.hiz_esik, "hiz_kazanci": hizli,
             "aciklama": ("2 süreç eşdeğer ve hızlı → --bol otomatik = 2" if gecerli else
                          ("eşdeğer ama hızlanma yok (döngü oranı > eşik) → tek süreç" if (tek_ok and bol_ok) else
                           "eşdeğerlik TUTMADI → --bol otomatik = 1 (tek GPU); kayda geçer"))}
    Path(a.karar_yaz).parent.mkdir(parents=True, exist_ok=True)
    K.atomik_json(Path(a.karar_yaz), karar)
    K.atomik_json(rd / "bolme_karari.json", karar)
    K.atomik_json(rd / "esdegerlik_farklar.json", {ad: sonuc[ad]["farklar"][:20] for ad in sonuc})
    m = {"val_aua_textfooler": mt["val_aua_textfooler"], "esd_n": a.n,
         "esd_tek_ayni_n": sonuc["tek"]["ayni"], "esd_bol_ayni_n": sonuc["bol"]["ayni"],
         "esd_tek_k3_ayni": int(tek_ok), "esd_bol_k3_ayni": int(bol_ok), "esd_bolme_gecerli": int(gecerli),
         "esd_bol_aua": mb.get("val_aua_textfooler", float("nan")), "esd_tek_duvar_sn": sonuc["tek"]["duvar_sn"],
         "esd_bol_duvar_sn": sonuc["bol"]["duvar_sn"], "esd_tek_dongu_sn": round(dongu_tek, 1),
         "esd_bol_dongu_sn": round(dongu_bol, 1), "esd_dongu_orani": karar["dongu_orani_bol_tek"], "esd_hiz_kazanci": int(hizli),
         "esd_tek_temiz_uyum": mt.get("saldiri_temiz_uyum", float("nan")), "esd_n_gpu": n_gpu,
         "toplam_sure_sn": round(time.time() - t0, 1), "m4_testsiz": 1,   # eğitim yok → egitim_sure_sn yazılmaz (kapı kuralı)
         "cihaz": K.cihaz_str(a.cihaz), "k3_run_id": a.run}
    K.atomik_json(out, m)
    print(f"[esd] KARAR: tek=K3 {tek_ok} · bölünmüş=K3 {bol_ok} → bölme {'GEÇERLİ (2 süreç)' if gecerli else 'GEÇERSİZ (tek süreç)'}; "
          f"döngü oranı bol/tek {karar['dongu_orani_bol_tek']}", flush=True)
    if not tek_ok:
        print("[esd] DUR rc=2: TEK süreç K3 kayıtlarını yeniden üretmedi (ortam/sürüm sapması) → şef teşhisi "
              "(esdegerlik_farklar.json)", flush=True)
        return 2
    return 0



if __name__ == "__main__":
    sys.exit(main())
