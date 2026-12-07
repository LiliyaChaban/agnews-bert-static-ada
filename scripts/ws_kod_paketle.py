#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ws_kod_paketle.py — Kaggle Dataset olarak yüklenecek colab/ws_kod.zip'i üretir (WS kökünden; yalnız standart kitaplık).
İçerik: scripts/ (köprü + saldırı + veri doğrulama + kaggle adımları), _sk/ (konudan-makale kosum/kuyruk/kapı betikleri),
data/splits/ (split + saldırı alt kümesi + temiz-test indisleri + K4 H01 ADA kaynak listesi), data/data_manifest.{md,json},
kuyruk/ (k3-baseline + K4 tur1-* jsonl/beklenti), env/requirements-kaggle.lock, env/nltk_paket/ (Y9), rakip/{KURULUM,YAMALAR}.md,
K4: varyantlar/H02_ensemble/, varyantlar/H01_ada10/ (yalnız kod + README), ref_k3/<K3 baseline run_id>/ (metrics/config/
preds_val.npz/saldiri_sonuclari.jsonl — VAL çıktıları, ağırlık YOK; ckpt kökeni ve ΔAuA karşılaştırması için),
KOD_SURUM.json (oluşturma zamanı + içerik özeti; defter birden çok aday görürse en yenisini seçer).
HARİÇ: ham veri (Kaggle'da veri_dogrula.py --indir ile pinli revizyondan iner), test parquet'i, model ağırlıkları, runs/,
rakip/transformers (Kaggle'da seyrek git clone + v4.57.6 commit 753d611 denetimi), H01 ADA ÇIKTILARI (Oturum A üretir).
K4 tur 2 (2026-10-20, YAMALAR.md Y16): + scripts/pwws_olc.py, varyantlar/H03_freelb/ (kod + README), kuyruk/tur2-*,
ref_k4/<H01 run_id>/ (H01 tur 1 koşumlarının val çıktıları; ağırlık YOK — ckpt'ler k4-tur1-B defter çıktısından, köken denetimli).
K5 (2026-10-26, YAMALAR.md Y20): + scripts/k5_test_olc.py, scripts/k5_karar.py, sonuclar/k5-test-plani.md, sonuclar/K5-ONKAYIT.sha256,
kuyruk/k5-test.*, ref_k4/<H03 run_id>/ (val çıktıları; ckpt'ler k4-tur2-C/D çıktısında), ref_k5/<tur 2 PWWS koşumları + H02 ensemble
koşumu>/ (val-mod yeniden üretim kapısının referans kayıtları; ağırlık yok). Kilit açma kaydı (sonuclar/test-kilit-acma*.json) pakete
GİRMEZ (kayıt paketin içerik özetini içerir; defterin ilk hücresinden gelir).
K4 tur 3 / H04 (2026-11-05, YAMALAR.md Y21): + varyantlar/H04_rastgele_ikame/ (kod + README + YEREL CPU'da üretilmiş ADA dosyası
ada_ornekleri.jsonl / ada_meta.json / .sha256 — kart §E: üretim yerelde), varyantlar/H01_ada10/ ADA dosyası + meta (H04 denetim/kandırma
satırları H01 ile hizayı ve plasebo farkını sınar), kuyruk/tur3-h04*, hipotezler/H04.md + ONKAYIT-H04.sha256 (kayıt). Test indis dosyaları
(data/splits/ag_news_test_*.json) bu sürümden itibaren pakete GİRMEZ (K5 kapandı; test ikinci kez açılamaz — yalnız indis olsalar da).
Kod değişince yeniden koşulur ve Kaggle Dataset'e yeni sürüm (New Version) olarak yüklenir.
  python scripts/ws_kod_paketle.py
"""
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
SK = WS.parents[1] / ".claude" / "skills" / "konudan-makale" / "scripts"
SK_DOSYALAR = ["kosum.py", "kuyruk.py", "beklenti_kontrol.py", "ortam_raporu.py", "replikasyon_kapisi.py", "leaderboard.py"]
WS_DOSYALAR = ["scripts/rakip_kos.py", "scripts/saldiri_degerlendir.py", "scripts/saldiri_alt_kume.py",
               "scripts/veri_dogrula.py", "scripts/kaggle_k3.py", "scripts/ws_kod_paketle.py",
               "scripts/kaggle_k4.py", "scripts/kaggle_k4_e.py", "scripts/k4_ortak.py", "scripts/bolme_esdegerlik.py",
               "varyantlar/H02_ensemble/ens_saldiri.py", "varyantlar/H02_ensemble/asama_b_kosul.py",
               "varyantlar/H02_ensemble/README.md",
               "varyantlar/H01_ada10/uret_ada.py", "varyantlar/H01_ada10/kos.py", "varyantlar/H01_ada10/README.md",
               "scripts/pwws_olc.py", "varyantlar/H03_freelb/freelb_trainer.py", "varyantlar/H03_freelb/run_freelb.py",
               "varyantlar/H03_freelb/kos.py", "varyantlar/H03_freelb/README.md",
               "kuyruk/k3-baseline.jsonl", "kuyruk/k3-baseline.beklenti.json",
               "env/requirements-kaggle.lock", "rakip/KURULUM.md", "rakip/YAMALAR.md",
               "data/data_manifest.md", "data/data_manifest.json",
               "scripts/k5_test_olc.py", "scripts/k5_karar.py", "sonuclar/k5-test-plani.md", "sonuclar/K5-ONKAYIT.sha256",
               # K4 tur 3 / H04 (Y21)
               "scripts/h04_karar.py", "varyantlar/H04_rastgele_ikame/uret_rastgele.py",
               "varyantlar/H04_rastgele_ikame/denetim.py", "varyantlar/H04_rastgele_ikame/kandirma.py",
               "varyantlar/H04_rastgele_ikame/pwws_kos.py", "varyantlar/H04_rastgele_ikame/README.md",
               "varyantlar/H04_rastgele_ikame/ada_ornekleri.jsonl", "varyantlar/H04_rastgele_ikame/ada_meta.json",
               "varyantlar/H04_rastgele_ikame/ada_ornekleri.sha256",
               "varyantlar/H01_ada10/ada_ornekleri.jsonl", "varyantlar/H01_ada10/ada_meta.json",
               "varyantlar/H01_ada10/ada_ornekleri.sha256", "hipotezler/H04.md", "hipotezler/ONKAYIT-H04.sha256"]
K4_KUYRUKLAR = ["tur1-h02", "tur1-h01u", "tur1-h01", "tur1-h02b", "tur2-pwws", "tur2-h03", "tur2-h03b", "k5-test",
                "tur3-h04", "tur3-h04p", "tur3-h04-v2", "tur3-h04p-v2"]
H01_RUNS = ["20261016-173414_H01_ada10_s0", "20261016-191512_H01_ada10_s1", "20261016-205539_H01_ada10_s2"]
K3_RUNS = ["20261014-175107_baseline_s0", "20261014-193251_baseline_s1", "20261014-211400_baseline_s2"]
H03_RUNS = ["20261020-163324_H03_freelb_s0", "20261023-144408_H03_freelb_s1", "20261023-173854_H03_freelb_s2"]
K5_REF_RUNS = ["20261020-151108_pwws_baseline_s0", "20261020-152132_pwws_baseline_s1", "20261020-153158_pwws_baseline_s2",
               "20261020-151607_pwws_H01_ada10_s0", "20261020-152633_pwws_H01_ada10_s1", "20261020-153658_pwws_H01_ada10_s2",
               "20261016-112559_H02_ensemble_s0"]
K5_REF_DOSYALAR = ["metrics.json", "config.json", ".done", "saldiri_sonuclari.jsonl", "saldiri_metrics.json", "saldiri_ortam.json"]
REF_DOSYALAR = ["metrics.json", "config.json", ".done", "preds_val.npz", "saldiri_sonuclari.jsonl", "saldiri_metrics.json",
                "saldiri_ortam.json", "egri_val.csv", "kopru_config.json"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    hedef = WS / "colab" / "ws_kod.zip"
    hedef.parent.mkdir(parents=True, exist_ok=True)
    girdiler = []
    for r in WS_DOSYALAR + [f"kuyruk/{k}{u}" for k in K4_KUYRUKLAR for u in (".jsonl", ".beklenti.json")]:
        if not (WS / r).exists():
            raise SystemExit(f"HATA: eksik {r}")
        girdiler.append((WS / r, r))
    for f in sorted((WS / "env" / "nltk_paket").rglob("*")):  # Y9: Kaggle'da NLTK indirmesi proxy'de reddediliyor
        if f.is_file():
            girdiler.append((f, f.relative_to(WS).as_posix()))
    for f in sorted((WS / "data" / "splits").glob("*.json")):
        if f.name.startswith("ag_news_test_"):   # Y21: K5 kapandı; test indisleri pakete girmez
            continue
        girdiler.append((f, f"data/splits/{f.name}"))
    for run in K3_RUNS:   # K3 referansları (yerel runs_k3.zip kopyası; val çıktıları; ağırlık yok)
        for ad in REF_DOSYALAR:
            p = WS / "runs" / run / ad
            if not p.exists():
                raise SystemExit(f"HATA: K3 referans dosyası yok {p} (runs_k3.zip WS köküne açılmalı)")
            girdiler.append((p, f"ref_k3/{run}/{ad}" + (".paket" if ad.endswith(".npz") else "")))   # iç içe arşiv önlemi (Y9)
    for run in H01_RUNS:  # K4 tur 2: H01 referansları (runs_k4t1_B.zip kopyası; val çıktıları; ağırlık yok)
        for ad in REF_DOSYALAR:
            p = WS / "runs" / run / ad
            if not p.exists():
                raise SystemExit(f"HATA: H01 referans dosyası yok {p} (runs_k4t1_B.zip WS köküne açılmalı)")
            girdiler.append((p, f"ref_k4/{run}/{ad}" + (".paket" if ad.endswith(".npz") else "")))
    for run in H03_RUNS:  # K5: H03 referansları (runs_k4t2_C/D.zip kopyası; val çıktıları; ağırlık yok)
        for ad in REF_DOSYALAR:
            p = WS / "runs" / run / ad
            if not p.exists():
                raise SystemExit(f"HATA: H03 referans dosyası yok {p} (runs_k4t2_C/D.zip WS köküne açılmalı)")
            girdiler.append((p, f"ref_k4/{run}/{ad}" + (".paket" if ad.endswith(".npz") else "")))
    for run in K5_REF_RUNS:  # K5 val-mod kapısı referansları (kayıtlar; ağırlık yok)
        for ad in K5_REF_DOSYALAR:
            p = WS / "runs" / run / ad
            if not p.exists():
                raise SystemExit(f"HATA: K5 referans dosyası yok {p}")
            girdiler.append((p, f"ref_k5/{run}/{ad}"))
    for ad in SK_DOSYALAR:
        if not (SK / ad).exists():
            raise SystemExit(f"HATA: SK betiği yok {SK / ad}")
        girdiler.append((SK / ad, f"_sk/{ad}"))
    for p, rel in girdiler:   # test kilidi: pakette test parquet'i veya test metni olmamalı
        if "test_locked" in rel or rel.endswith(".parquet") or "ag_news_test_" in rel:
            raise SystemExit(f"HATA: pakete test/ham veri girmeye çalışıyor: {rel}")
        if "test-kilit-acma" in rel or "preds_test" in rel:
            raise SystemExit(f"HATA: kilit açma kaydı / test çıktısı pakete girmez: {rel}")
    h = hashlib.sha256()
    for p, rel in girdiler:
        h.update(rel.encode())
        h.update(p.read_bytes())
    surum = {"olusturma": time.strftime("%Y-%m-%dT%H:%M:%S"), "olusturma_unix": time.time(), "icerik_ozeti": h.hexdigest()[:16],
             "kuyruklar": K4_KUYRUKLAR, "dosya_sayisi": len(girdiler)}
    with zipfile.ZipFile(hedef, "w", zipfile.ZIP_DEFLATED) as z:
        for p, rel in girdiler:
            z.write(p, rel)
        z.writestr("KOD_SURUM.json", json.dumps(surum, ensure_ascii=False, indent=1))
    print(f"{hedef} ({hedef.stat().st_size / 1e3:.0f} kB, {len(girdiler) + 1} dosya) içerik-özeti {surum['icerik_ozeti']} "
          f"oluşturma {surum['olusturma']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
