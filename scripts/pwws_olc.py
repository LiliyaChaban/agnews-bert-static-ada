#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
pwws_olc.py — K4 tur 2 (kullanıcı onayı 2026-10-17): PWWS (Ren+ 2019; TextAttack 0.3.10 `PWWSRen2019`, tarif DEĞİŞMEDEN)
ölçümü, VAL üzerinde, UYARLAMALI (her model kendi kendine saldırılır). Kart değil, değerlendirme ölçümüdür (K5 rezervinden öne
çekildi); seçim için kullanılmaz. Saldırı kodu = scripts/saldiri_degerlendir.py'nin mevcut `--saldiri pwws` yolu (Y10), alt
süreç olarak; bu betik saldırı koduna DOKUNMAZ, yalnız sarar ve son işlem yapar.

Örnekler: data/splits/ag_news_val_saldiri500_pwws_seed2026.json = 1 000'lik TF alt kümesinin (round-robin sınıf sırası) İLK 500'ü
(125/sınıf); `alt-kume --uret` bir kez yazar, `olc` her koşumda doğrular (saldiri_degerlendir.py alt_kume(n)'in önekiyle aynı).

  python scripts/pwws_olc.py alt-kume [--uret]
  python scripts/pwws_olc.py esd --run 20261014-175107_baseline_s0 --n 20 --out {RUN_DIR}/metrics.json
      → aynı ckpt'e tek süreç ve 2 süreç (--bol 2) PWWS; örnek başı kayıtlar (sure_sn hariç) birebir aynı VE döngü oranı ≤ 0.90
        ise env/kaggle/bolme_karari_pwws.json gecerli=true (sonraki `olc --bol otomatik` 2 süreç). Değilse tek süreç (kayda geçer).
        Tek süreç çökerse rc=2. (PWWS için referans kayıt yok: TF'deki "K3 ile birebir" yerine tek ↔ bölünmüş birebirliği.)
  python scripts/pwws_olc.py olc --run <K3 veya H01 run_id> --n 500 --bol otomatik --transfer-kaynak 20261014-175107_baseline_s0 \
      [--pwws-ref-varyant pwws_baseline] --out {RUN_DIR}/metrics.json
Ek metrikler (olc): val_aua_pwws (+ _artefaktsiz/_html/_ajans, _sizintisiz, _sinif_c), val_asr_pwws, val_sorgu_ort_pwws,
val_sorgu_basarili_ort_pwws, val_pert_kelime_pct_pwws; aynı ilk n örnekte tur 1 TF kayıtlarından val_aua_textfooler_ayni_n;
TF transferi (B s0'ın başarılı TF metinleri → bu model, 1 000 örnek): val_aua_tf_transfer_b0, transfer_b0_basarili_dogru_oran
(kaynak modelin kendisinde: transfer_b0_oz_dogru_oran ≈ 0 olmalı — yol sağlaması); H01 satırlarında aynı kuyruktaki aynı
seed'in pwws_baseline koşumuna karşı delta_aua_pwws_vs_ebeveyn, delta_aua_tf_ayni_vs_ebeveyn, pwws_kayit_ayni_oran_vs_ebeveyn
(plasebo yakalayıcı). Test kilitli: test_ anahtarı yazılmaz.
Çıkış: 0 tamam · 2 kurulum/köken/alt küme · 1 saldırı hatası · 75 süre yetmez · 97 CUDA yok.
"""
import argparse
import hashlib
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

ALT500 = WS / "data" / "splits" / "ag_news_val_saldiri500_pwws_seed2026.json"
KARAR = WS / "env" / "kaggle" / "bolme_karari_pwws.json"
SD = WS / "scripts" / "saldiri_degerlendir.py"
N500 = 500


def idx_hash(idx, sirali):
    v = sorted(idx) if sirali else idx
    return hashlib.sha256(",".join(str(int(i)) for i in v).encode("ascii")).hexdigest()


def alt_kume_uret():
    import numpy as np
    d = json.loads(K.ALT_KUME.read_text(encoding="utf-8"))
    idx = [int(i) for i in d["idx"][:N500]]
    _, lab = K.metin_sozluk()
    say = np.bincount([lab[i] for i in idx], minlength=4).tolist()
    return {"aciklama": "PWWS ölçüm alt kümesi (K4 tur 2, kullanıcı onayı 2026-10-17): data/splits/ag_news_val_saldiri1000_seed2026.json "
                        "idx listesinin İLK 500'ü (deterministik önek; kaynak dosya round-robin sınıf sıralı → 125/sınıf). "
                        "TF alt kümesiyle aynı örnekler, aynı sıra: saldiri_degerlendir.py alt_kume(500) bu listeyle aynıdır.",
            "kaynak": "data/splits/ag_news_val_saldiri1000_seed2026.json", "kaynak_idx_sha256_sira": d["idx_sha256_sira"],
            "kaynak_dosya_sha256": K.sha256_dosya(K.ALT_KUME), "yontem": "idx = kaynak['idx'][:500]", "seed": d["seed"],
            "n": N500, "sinif_dagilimi": say, "idx_sha256_sirali": idx_hash(idx, True), "idx_sha256_sira": idx_hash(idx, False),
            "hash_tanimi": d["hash_tanimi"], "idx": idx}


def alt_kume_dogrula(n):
    if not ALT500.exists():
        raise SystemExit(f"HATA: {ALT500.name} yok (pwws_olc.py alt-kume --uret; ws_kod.zip eski sürüm?)")
    d = json.loads(ALT500.read_text(encoding="utf-8"))
    beklenen = alt_kume_uret()
    if d["idx"] != beklenen["idx"] or d["idx_sha256_sira"] != beklenen["idx_sha256_sira"]:
        raise SystemExit("HATA: PWWS alt kümesi kaynak 1 000'lik kümenin ilk 500'üyle aynı değil")
    if not 0 < n <= N500:
        raise SystemExit(f"HATA: n={n} ∉ (0, 500]")
    return d["idx"][:n]


def cmd_alt_kume(a):
    d = alt_kume_uret()
    if a.uret:
        if ALT500.exists() and json.loads(ALT500.read_text(encoding="utf-8"))["idx"] != d["idx"]:
            raise SystemExit("HATA: mevcut dosya farklı — üzerine yazılmaz")
        ALT500.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"yazıldı {ALT500} sınıf {d['sinif_dagilimi']} sha(sıra) {d['idx_sha256_sira'][:16]}…")
    alt_kume_dogrula(N500)
    print(f"DOĞRULANDI: {ALT500.name} = 1000'lik alt kümenin ilk 500'ü; sınıf {d['sinif_dagilimi']}")
    return 0


def sd_kos(ck, n, rd, a, ek, env_ek=None):
    cmd = [sys.executable, str(SD), "--saldiri", "pwws", "--model-dir", str(ck), "--n", str(n),
           "--out", str(rd / "saldiri_metrics.json"), "--run-dir", str(rd), "--cihaz", a.cihaz, "--fp16", str(a.fp16),
           "--max-len", "128", "--batch", str(a.batch)] + ek
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", **(env_ek or {})}
    print("[pwws] $ " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=str(WS), env=env)
    sm = rd / "saldiri_metrics.json"
    if r.returncode != 0 or not sm.exists():
        return r.returncode or 1, None, None
    kay = [json.loads(s) for s in (rd / "saldiri_sonuclari.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    return 0, json.loads(sm.read_text(encoding="utf-8")), kay


def kayit_esit(x, y):
    return {k: v for k, v in x.items() if k != "sure_sn"} == {k: v for k, v in y.items() if k != "sure_sn"}


def cmd_esd(a):
    t0 = time.time()
    out = Path(a.out).resolve()
    rd = out.parent
    rd.mkdir(parents=True, exist_ok=True)
    idx = alt_kume_dogrula(a.n)
    ck, _ = K.ckpt_bul(a.run)
    pz = str(K.ref_npz(a.run))
    sonuc = {}
    for ad, ek in (("tek", []), ("bol", ["--bol", "2"])):
        d = rd / ad
        d.mkdir(exist_ok=True)
        ts = time.time()
        rc, m, kay = sd_kos(ck, a.n, d, a, ek + ["--preds-npz", pz])
        sonuc[ad] = {"rc": rc, "m": m or {}, "kay": kay or [], "duvar": round(time.time() - ts, 1)}
        if rc != 0 and ad == "tek":
            K.atomik_json(out, {"pesd_tek_rc": rc, "saldiri_tamam": 0, "m4_testsiz": 1})
            print(f"[pwws] HATA: tek süreç PWWS rc={rc} → DUR rc=2")
            return 2
    kt, kb = sonuc["tek"]["kay"], sonuc["bol"]["kay"]
    assert [int(r["idx"]) for r in kt] == idx
    ayni = sum(kayit_esit(x, y) for x, y in zip(kt, kb)) if len(kt) == len(kb) else 0
    esit = sonuc["bol"]["rc"] == 0 and ayni == a.n
    mt, mb = sonuc["tek"]["m"], sonuc["bol"]["m"]
    dongu_tek = mt["saldiri_sure_sn"] - mt["saldiri_hazirlik_sn"]
    dongu_bol = mb.get("saldiri_parca_dongu_sn_maks", float("nan"))
    oran = dongu_bol / max(1e-9, dongu_tek)
    hizli = bool(oran == oran and oran <= a.hiz_esik)
    n_gpu = 0
    if a.cihaz == "cuda":
        import torch
        n_gpu = torch.cuda.device_count()
    karar = {"gecerli": bool(esit and hizli), "run_id": rd.name, "kaynak_run": a.run, "n": a.n, "tarif": "pwws",
             "tek_bol_ayni": bool(esit), "ayni_n": ayni, "dongu_orani_bol_tek": round(oran, 3), "hiz_esik": a.hiz_esik,
             "n_gpu": n_gpu, "cihaz": a.cihaz, "tarih": time.strftime("%Y-%m-%dT%H:%M:%S"),
             "aciklama": ("PWWS 2 süreç eşdeğer ve hızlı → --bol otomatik = 2" if esit and hizli else
                          ("eşdeğer ama hızlanma yok → tek süreç" if esit else "tek ↔ bölünmüş TUTMADI → tek süreç; kayda geçer"))}
    kyol = Path(a.karar_yaz)
    kyol.parent.mkdir(parents=True, exist_ok=True)
    K.atomik_json(kyol, karar)
    K.atomik_json(rd / "bolme_karari_pwws.json", karar)
    K.atomik_json(rd / "esdegerlik_farklar.json", [{"sira": x.get("sira"), "tek": x, "bol": y} for x, y in zip(kt, kb)
                                                   if not kayit_esit(x, y)][:20])
    m = {"val_aua_pwws": mt["val_aua_pwws"], "val_asr": mt["val_asr"], "val_sorgu_ort": mt["val_sorgu_ort"],
         "val_pert_kelime_pct": mt["val_pert_kelime_pct"], "saldiri_n": mt["saldiri_n"],
         "saldiri_basarili": mt["saldiri_basarili"], "saldiri_basarisiz": mt["saldiri_basarisiz"],
         "saldiri_atlanan": mt["saldiri_atlanan"], "saldiri_temiz_uyum": mt.get("saldiri_temiz_uyum", float("nan")),
         "saldiri_tamam": 1, "pesd_n": a.n, "pesd_tek_bol_ayni_n": ayni, "pesd_tek_bol_ayni": int(esit),
         "pesd_bolme_gecerli": int(karar["gecerli"]), "pesd_dongu_orani": karar["dongu_orani_bol_tek"],
         "pesd_tek_duvar_sn": sonuc["tek"]["duvar"], "pesd_bol_duvar_sn": sonuc["bol"]["duvar"],
         "pesd_bol_aua": mb.get("val_aua_pwws", float("nan")), "pesd_tek_ornek_basi_sn": mt["saldiri_ornek_basi_sn"],
         "egitim_sure_sn": 0.0, "toplam_sure_sn": round(time.time() - t0, 1), "m4_testsiz": 1, "n_gpu": n_gpu,
         "cihaz": K.cihaz_str(a.cihaz), "olculen_run": a.run}
    assert not any(str(k).startswith("test_") for k in m)
    K.atomik_json(out, m)
    print(f"[pwws] ESD: tek↔bölünmüş {ayni}/{a.n} birebir, döngü oranı {oran:.3f} → "
          f"{'2 süreç' if karar['gecerli'] else 'tek süreç'}; AuA(tek)={mt['val_aua_pwws']:.3f} "
          f"{mt['saldiri_ornek_basi_sn']:.2f} sn/örnek", flush=True)
    return 0


def _kuyruk_kosumu(rd, varyant, seed):
    cfg = json.loads((rd / "config.json").read_text(encoding="utf-8")) if (rd / "config.json").exists() else {}
    aday = []
    for d in (WS / "runs").glob("*/"):
        c, dn = d / "config.json", d / ".done"
        if d.resolve() == rd.resolve() or not (c.exists() and dn.exists()):
            continue
        cj, dj = json.loads(c.read_text(encoding="utf-8")), json.loads(dn.read_text(encoding="utf-8"))
        if (cj.get("kuyruk") == cfg.get("kuyruk") and cj.get("varyant") == varyant and str(cj.get("seed")) == str(seed)
                and dj.get("rc") == 0):
            aday.append(d)
    return sorted(aday)[-1] if aday else None


def cmd_olc(a):
    import numpy as np
    t0 = time.time()
    out = Path(a.out).resolve()
    rd = out.parent
    rd.mkdir(parents=True, exist_ok=True)
    if a.cihaz == "cuda":
        import torch
        if not torch.cuda.is_available():
            print("[pwws] HATA: CUDA istendi ama yok (sessiz CPU düşüşü yasak)")
            return 97
    K.son_tarih_denetle(a.tahmini_dk, "pwws")
    idx = alt_kume_dogrula(a.n)
    ck, koken = K.ckpt_bul(a.run)
    gb = K.GpuBellek(a.cihaz)
    env_ek = {"K4_BOLME_KARARI": str(Path(a.karar))} if a.bol == "otomatik" else {}
    ek = ["--preds-npz", str(K.ref_npz(a.run))] + (["--bol", a.bol] if a.bol else [])
    rc, sm, kay = sd_kos(ck, a.n, rd, a, ek, env_ek)
    if rc != 0:
        K.atomik_json(out, gb.bitir({"saldiri_tamam": 0, "m4_testsiz": 1, "olculen_run": a.run}))
        print(f"[pwws] SALDIRI BAŞARISIZ rc={rc}")
        return 1
    assert [int(r["idx"]) for r in kay] == idx, "kayıt sırası ≠ PWWS alt kümesi"
    m = dict(sm)
    m["saldiri_tamam"] = 1
    m["olculen_run"] = a.run
    m["ckpt_metrics_sha_ayni"] = int(koken["metrics_ayni"])
    rm = K.ref_metrics(a.run)
    metin, lab = K.metin_sozluk()
    # takma adlar (tarif adı açık): TF koşumlarıyla aynı tabloda karışmasın
    for k in ("val_asr", "val_sorgu_ort", "val_pert_kelime_pct"):
        m[f"{k}_pwws"] = m[k]
    for c in range(4):
        m[f"val_aua_pwws_sinif_{c}"] = m[f"val_aua_sinif_{c}"]
    bas = [r for r in kay if r["sonuc"] == "SuccessfulAttackResult"]
    m["val_sorgu_basarili_ort_pwws"] = float(np.mean([r["sorgu"] for r in bas])) if bas else float("nan")
    m["val_sorgu_basarisiz_ort_pwws"] = float(np.mean([r["sorgu"] for r in kay if r["sonuc"] == "FailedAttackResult"]
                                                       or [float("nan")]))
    for k_, v_ in K.artefakt_aua(kay, metin).items():
        m[k_.replace("val_aua_", "val_aua_pwws_")] = v_
    sp = json.loads(K.SPLIT.read_text(encoding="utf-8"))
    norm = lambda t: " ".join(t.lower().split())  # noqa: E731
    tr_norm = {norm(metin[i]) for i in sp["train_idx"]}
    dis = [r for r in kay if norm(metin[int(r["idx"])]) not in tr_norm]
    m["val_aua_pwws_sizintisiz"] = sum(r["sonuc"] == "FailedAttackResult" for r in dis) / max(1, len(dis))
    m["val_aua_pwws_sizinti_haric_n"] = len(kay) - len(dis)
    # aynı ilk n örnekte tur 1 TF (bu modelin kendi uyarlamalı TF kayıtları)
    tf = K.ref_kayitlar(a.run, a.n)
    assert [int(r["idx"]) for r in tf] == idx
    m["val_aua_textfooler_ayni_n"] = sum(r["sonuc"] == "FailedAttackResult" for r in tf) / len(tf)
    m["pwws_tf_ikisi_sagkalim_oran"] = float(np.mean(K.sagkalim(kay) * K.sagkalim(tf)))
    # TF transferi: B s0'ın TF metinleri (başarılıysa saldırılmış, değilse özgün) → bu model; ileri geçiş (yeni saldırı yok)
    if a.transfer_kaynak:
        import rakip_kos as RK
        src = K.ref_kayitlar(a.transfer_kaynak)
        metinler = [r["saldirilmis_metin"] if r["sonuc"] == "SuccessfulAttackResult" else metin[int(r["idx"])] for r in src]
        fp16 = bool(a.fp16) and a.cihaz == "cuda"
        lg = RK.val_tahmin(ck, metinler, a.cihaz, 128, fp16)
        y = np.array([int(r["etiket"]) for r in src])
        dogru = lg.argmax(1) == y
        bmask = np.array([r["sonuc"] == "SuccessfulAttackResult" for r in src])
        m["val_aua_tf_transfer_b0"] = float(dogru.mean())
        m["val_aua_tf_transfer_b0_ilk_n"] = float(dogru[:a.n].mean())
        m["transfer_b0_basarili_dogru_oran"] = float(dogru[bmask].mean()) if bmask.any() else float("nan")
        m["transfer_b0_n"], m["transfer_b0_n_basarili"] = len(src), int(bmask.sum())
        m["transfer_b0_kaynak"] = a.transfer_kaynak
        m["transfer_tamam"] = 1
        if a.run == a.transfer_kaynak:
            m["transfer_b0_oz_dogru_oran"] = m["transfer_b0_basarili_dogru_oran"]   # kendi başarılı metinleri: ≈ 0 olmalı
    # ebeveyn (aynı kuyruk, aynı seed, pwws_baseline koşumu) — yalnız H01 satırlarında
    seed = json.loads((rd / "config.json").read_text(encoding="utf-8")).get("seed") if (rd / "config.json").exists() else None
    if a.pwws_ref_varyant:
        rr = _kuyruk_kosumu(rd, a.pwws_ref_varyant, seed)
        m["pwws_ref_bulundu"] = int(rr is not None)
        if rr is not None:
            rmm = json.loads((rr / "metrics.json").read_text(encoding="utf-8"))
            rk = [json.loads(s) for s in (rr / "saldiri_sonuclari.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
            m["pwws_ref_run"] = rr.name
            m["ebeveyn_aua_pwws"] = rmm["val_aua_pwws"]
            m["delta_aua_pwws_vs_ebeveyn"] = m["val_aua_pwws"] - rmm["val_aua_pwws"]
            m["delta_aua_tf_ayni_vs_ebeveyn"] = m["val_aua_textfooler_ayni_n"] - rmm["val_aua_textfooler_ayni_n"]
            if "val_aua_pwws_artefaktsiz" in rmm:
                m["delta_aua_pwws_artefaktsiz_vs_ebeveyn"] = m["val_aua_pwws_artefaktsiz"] - rmm["val_aua_pwws_artefaktsiz"]
            m["pwws_kayit_ayni_oran_vs_ebeveyn"] = (sum(kayit_esit(x, y) for x, y in zip(kay, rk)) / len(kay)
                                                    if len(rk) == len(kay) else float("nan"))
    m.update({"egitim_sure_sn": 0.0, "param_sayisi": int(rm.get("param_sayisi", 0)), "m4_testsiz": 1,
              "cihaz": K.cihaz_str(a.cihaz), "toplam_sure_sn": round(time.time() - t0, 1),
              "alt_grup": {f"sinif_{c}_{K.SINIF_AD[c]}": m[f"val_aua_sinif_{c}"] for c in range(4)}})
    assert not any(str(k).startswith("test_") for k in m), "M4: test metriği sızdı"
    sira = ["val_aua_pwws", "val_asr_pwws", "val_sorgu_ort_pwws", "val_pert_kelime_pct_pwws", "val_aua_textfooler_ayni_n",
            "delta_aua_pwws_vs_ebeveyn", "val_aua_tf_transfer_b0", "egitim_sure_sn"]
    m = {**{k: m[k] for k in sira if k in m}, **{k: v for k, v in m.items() if k not in sira}}
    K.atomik_json(out, gb.bitir(m))
    print(f"[pwws] {a.run}: AuA_pwws={m['val_aua_pwws']:.4f} (TF aynı {a.n}: {m['val_aua_textfooler_ayni_n']:.4f}) "
          f"ASR={m['val_asr']:.3f} sorgu={m['val_sorgu_ort']:.1f} pert%={m['val_pert_kelime_pct']:.2f} "
          f"Δ_pwws={m.get('delta_aua_pwws_vs_ebeveyn', '-')} transfer_b0={m.get('val_aua_tf_transfer_b0', '-')} "
          f"uyum={m.get('saldiri_temiz_uyum')} süre={m['toplam_sure_sn']}s", flush=True)
    if not (m.get("saldiri_temiz_uyum", 0) >= 0.99):
        print("[pwws] DUR rc=2: saldırı alt kümesinde temiz tahmin uyumu < 0.99 (ckpt/sayısal rejim)")
        return 2
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("alt-kume")
    s.add_argument("--uret", action="store_true")
    for ad in ("esd", "olc"):
        s = sp.add_parser(ad)
        s.add_argument("--run", required=True)
        s.add_argument("--n", type=int, required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--cihaz", choices=["cuda", "cpu"], default="cuda")
        s.add_argument("--fp16", type=int, default=1)
        s.add_argument("--batch", type=int, default=64)
        if ad == "esd":
            s.add_argument("--karar-yaz", default=str(KARAR))
            s.add_argument("--hiz-esik", type=float, default=0.90)
        else:
            s.add_argument("--bol", default=None, help="2 | otomatik (otomatik: env/kaggle/bolme_karari_pwws.json)")
            s.add_argument("--karar", default=str(KARAR))
            s.add_argument("--transfer-kaynak", default=None)
            s.add_argument("--pwws-ref-varyant", default=None)
            s.add_argument("--tahmini-dk", type=float, default=0.0)
    a = p.parse_args()
    return {"alt-kume": cmd_alt_kume, "esd": cmd_esd, "olc": cmd_olc}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
