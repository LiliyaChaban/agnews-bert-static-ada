#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
kaggle_k4_e.py — (K5 sonrası kopya; donmuş K5 sürümü scripts/kaggle_k4.py, K5-ONKAYIT) K4 tur 1 (H02 ensemble + H01 ADA) Kaggle "GPU T4 x2" defterlerinin adımları (colab/k4_tur1_kaggle_A/B.ipynb).
kaggle_k3.py kalıbı: defter hücreleri yalnız bunu çağırır. ortam/veri adımları kaggle_k3.py'nin AYNISIDIR (import edilir;
Y7 pin/kısıt kurulumu, Y9 NLTK paketi, veri_dogrula --indir, alt küme, model/evaluate/gömme/USE ısıtma).

  python scripts/kaggle_k4.py ortam     # = kaggle_k3 ortam
  python scripts/kaggle_k4.py veri      # = kaggle_k3 veri + K4 dosyaları (kuyruk/tur1-*, ref_k3/, ADA kaynak dosyası)
  python scripts/kaggle_k4.py girdi     # K3 ckpt'leri Input'ta mı (köken denetimli); Oturum B: Oturum A çıktısı (ADA) var mı
  python scripts/kaggle_k4.py kos       # oturumun kuyrukları (K4_OTURUM=A: tur1-h02, tur1-h01u · B: tur1-h01, [tur1-h02b])
  python scripts/kaggle_k4.py paketle   # kosum.py durum + $K4_CIKTI_ZIP (runs/ sonuclar/ kuyruk/ env/kaggle/ + H01 ADA verisi;
                                        #  model ağırlıkları HARİÇ — H01 ckpt'leri Kaggle çıktısında kalır)
Ortam değişkenleri (defterin ilk hücresi): K4_OTURUM (A|B), K4_CIKTI_ZIP, K3_SON_TARIH (oturum başı +11.5 sa; betikler süre
yetmeyecekse yeni koşumu rc=75 ile ERTELER), HF_HOME=/tmp/hf_cache, TA_CACHE_DIR=/tmp/ta_cache.
Çıkış: 0 tamam · 2 ön koşul/kurulum (DUR) · kos: en kötü kuyruk rc'si (0 tamam, 1 bazı koşumlar başarısız/ertelendi,
3 aşama kapısı İHLAL/durdu).

K4 tur 2 eki (2026-10-20; YAMALAR.md Y16) — oturumlar C ve D (A/B davranışı DEĞİŞMEDİ):
  C: tur2-pwws (6 ckpt doğrulama + PWWS duman/ön-uçuş/tam 6×500) → tur2-h03 (TF bölme eşdeğerliği, FreeLB duman/ön-uçuş, s0).
     Input: Dataset (yeni sürüm) + K3 defter çıktısı + k4-tur1-B defter çıktısı (H01 ckpt'leri).
  D: tur2-h03b (TF bölme eşdeğerliği, FreeLB duman s0, s1+s2). Input: Dataset + K3 defter çıktısı (yalnız eşdeğerlik testi için).
  İki kuyruk birbirinden bağımsızdır: tur2-pwws kapıda durursa tur2-h03 yine koşar (rc'ler ayrı raporlanır).

K5 eki (2026-10-26; YAMALAR.md Y20) — oturum K5 (A–D davranışı DEĞİŞMEDİ):
  K5: k5-test (aşama 1 = val-mod yeniden üretim kapıları, test KAPALI; aşama 3 = kilit-ac + test ölçümleri).
     Input: Dataset (yeni sürüm) + K3 + k4-tur1-B + k4-tur2-C + k4-tur2-D defter çıktıları (9 ckpt).
  veri: veri_dogrula --indir --bolumler train (test parquet'i oturum başında İNDİRİLMEZ; varsa silinir — kilit-ac HF'den yeniden
        indirir ve doğrular), alt küme doğrulamaları (val TF/PWWS + test 1000), TextAttack ısıtma. bert-base indirilmez (ckpt'ler yeter).
  girdi: 9 ckpt köken denetimi + sonuclar/test-kilit-acma.json (defterin ilk hücresinden) `k5_test_olc.py kilit-dogrula` → geçmezse DUR.
  paketle: runs_k5_test.zip (runs/ sonuclar/ kuyruk/ env/kaggle/; ağırlık ve *.parquet HARİÇ).

K4 tur 3 / H04 eki (2026-11-05; YAMALAR.md Y21) — oturum E (A–D, K5 davranışı DEĞİŞMEDİ):
  E: tur3-h04 (aşama 1: ADA denetimi, TF bölme eşdeğerliği, B s0 kandırma oranı, H04 duman s0/s1, PWWS bölme eşdeğerliği,
     PWWS duman (H04 duman s0 modeli), plasebo denetimi · aşama 3: H04 s0/s1/s2 tam + TF 1 000) → tur3-h04p (PWWS-500 × 3,
     her H04 seed'i kendi modeline). tur3-h04 aşama kapısında durursa (rc=3) tur3-h04p KOŞULMAZ.
     Input: Dataset (yeni sürüm; H04 ADA dosyası ws_kod.zip içinde, yerelde üretildi) + K3 defter çıktısı (B s0 ckpt'i).
  veri: veri_dogrula --indir --bolumler train (test parquet'i İNDİRİLMEZ; varsa silinir; sonra yoksa denetlenir), alt kümeler
        (TF 1 000 + PWWS 500), bert-base + evaluate ısıtma (eğitim var), TextAttack ısıtma.
  girdi: K3 ckpt köken denetimi + denetim.py ada (H04 ADA sha/hiza/§F eşikleri; tutmazsa DUR, kuyruk başlamaz).
  Kümülatif bütçe (kart §F.5, 6.5 sa): defterin ilk hücresi K3_SON_TARIH = oturum başı + 6.5 sa; betikler (rakip_kos/pwws_olc
        --tahmini-dk × 1.15) bitişi bu sınırı aşacak yeni koşumu rc=75 ile başlatmaz → kalan seed koşulmaz.
  paketle: runs_k4t3_E.zip (runs/ sonuclar/ kuyruk/ env/kaggle/; ağırlık ve *.parquet HARİÇ).
"""
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
WS = Path(__file__).resolve().parents[1]
SK = WS / "_sk"
sys.path.insert(0, str(WS / "scripts"))
OTURUM = os.environ.get("K4_OTURUM", "A").upper()
KUYRUKLAR = {"A": ["tur1-h02", "tur1-h01u"], "B": ["tur1-h01", "tur1-h02b"], "C": ["tur2-pwws", "tur2-h03"], "D": ["tur2-h03b"],
             "K5": ["k5-test"], "E": ["tur3-h04-v2", "tur3-h04p-v2"]}
K5_DOSYALAR = ["scripts/k5_test_olc.py", "scripts/k5_karar.py", "scripts/pwws_olc.py", "scripts/bolme_esdegerlik.py",
               "varyantlar/H02_ensemble/ens_saldiri.py", "data/splits/ag_news_test_saldiri1000_seed2026.json",
               "data/splits/ag_news_test_temiz_idx.json", "data/splits/ag_news_val_saldiri500_pwws_seed2026.json",
               "sonuclar/k5-test-plani.md", "sonuclar/K5-ONKAYIT.sha256", "kuyruk/k5-test.jsonl", "kuyruk/k5-test.beklenti.json"]
K5_KAYIT = "sonuclar/test-kilit-acma.json"
TUR2_DOSYALAR = ["scripts/pwws_olc.py", "data/splits/ag_news_val_saldiri500_pwws_seed2026.json",
                 "varyantlar/H03_freelb/kos.py", "varyantlar/H03_freelb/run_freelb.py", "varyantlar/H03_freelb/freelb_trainer.py"]
ADA = WS / "varyantlar" / "H01_ada10"
H04 = WS / "varyantlar" / "H04_rastgele_ikame"
E_DOSYALAR = ["scripts/pwws_olc.py", "scripts/bolme_esdegerlik.py", "data/splits/ag_news_val_saldiri500_pwws_seed2026.json",
              "varyantlar/H01_ada10/kos.py", "varyantlar/H01_ada10/ada_ornekleri.jsonl", "varyantlar/H01_ada10/ada_meta.json",
              "varyantlar/H04_rastgele_ikame/denetim.py", "varyantlar/H04_rastgele_ikame/kandirma.py",
              "varyantlar/H04_rastgele_ikame/pwws_kos.py", "varyantlar/H04_rastgele_ikame/ada_ornekleri.jsonl",
              "varyantlar/H04_rastgele_ikame/ada_meta.json", "varyantlar/H04_rastgele_ikame/ada_ornekleri.sha256",
              "kuyruk/tur3-h04-v2.jsonl", "kuyruk/tur3-h04-v2.beklenti.json", "kuyruk/tur3-h04p-v2.jsonl", "kuyruk/tur3-h04p-v2.beklenti.json",
              "hipotezler/H04.md", "hipotezler/ONKAYIT-H04.sha256"]
TEST_PARQUET = WS / "data" / "test_locked" / "ag_news" / "data" / "test-00000-of-00001.parquet"


def sh(cmd, check=False):
    print("$ " + (cmd if isinstance(cmd, str) else " ".join(map(str, cmd))), flush=True)
    r = subprocess.run(cmd, shell=isinstance(cmd, str), cwd=str(WS))
    if check and r.returncode != 0:
        raise SystemExit(f"KOMUT BAŞARISIZ rc={r.returncode} → DUR (KAGGLE-TALIMAT.md 'K4 tur 1 · Sorun giderme')")
    return r.returncode


def ortam():
    import kaggle_k3
    return kaggle_k3.ortam()


def veri_k5():
    eksik = [p for p in K5_DOSYALAR + ["scripts/k4_ortak.py", "env/nltk_paket/SHA256SUMS.json"] if not (WS / p).exists()]
    import k4_ortak as K
    for r in [*K.REF_RUNS.values(), *K.H01_RUNS.values(), *K.H03_RUNS.values()]:
        try:
            K.ref_dizin(r)
        except SystemExit:
            eksik.append(f"ref/{r}")
    if eksik:
        raise SystemExit(f"HATA: K5 dosyaları eksik {eksik} → ws_kod.zip eski sürüm (Dataset → New Version)")
    tp = WS / "data" / "test_locked" / "ag_news" / "data" / "test-00000-of-00001.parquet"
    if tp.exists():   # oturum başında test dosyası BULUNMAZ; kilit-ac yeniden indirip doğrular
        tp.unlink()
        print(f"[kaggle_k4] UYARI: {tp} vardı → silindi (test yalnız aşama 1 kapısı + kilit kaydı sonrası iner)")
    r = subprocess.run([sys.executable, "scripts/veri_dogrula.py", "--ws", ".", "--indir", "--bolumler", "train"], cwd=str(WS),
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(r.stdout[-4000:], r.stderr[-2000:])
    if r.returncode != 0 or "SONUÇ: GEÇTİ" not in r.stdout:
        raise SystemExit("HATA: veri_dogrula.py (train) GEÇMEDİ → DUR")
    if tp.exists():
        raise SystemExit("HATA: test parquet'i aşama 1'den önce indi (--bolumler train çalışmadı) → DUR")
    for cmd in (["scripts/saldiri_alt_kume.py", "--ws", "."], ["scripts/pwws_olc.py", "alt-kume"], ["scripts/k5_test_olc.py", "alt-kume"],
                ["scripts/k5_test_olc.py", "onkayit"]):
        if sh([sys.executable] + cmd) != 0:
            raise SystemExit(f"HATA: {' '.join(cmd)} doğrulanamadı → DUR")
    sh([sys.executable, "scripts/saldiri_degerlendir.py", "--isit"], check=True)
    return 0


def veri_e():
    """Oturum E (H04): test parquet'i hiçbir adımda inmez (kart §F.4, §G); eğitim olduğu için model/evaluate ısıtılır."""
    eksik = [p for p in E_DOSYALAR + ["scripts/k4_ortak.py", "env/nltk_paket/SHA256SUMS.json"] if not (WS / p).exists()]
    import k4_ortak as K
    for r in K.REF_RUNS.values():
        try:
            K.ref_dizin(r)
        except SystemExit:
            eksik.append(f"ref_k3/{r}")
    if eksik:
        raise SystemExit(f"HATA: oturum E dosyaları eksik {eksik} → ws_kod.zip eski sürüm (Dataset → New Version)")
    if TEST_PARQUET.exists():
        TEST_PARQUET.unlink()
        print(f"[kaggle_k4] UYARI: {TEST_PARQUET} vardı → silindi (H04 test kullanmaz)")
    r = subprocess.run([sys.executable, "scripts/veri_dogrula.py", "--ws", ".", "--indir", "--bolumler", "train"], cwd=str(WS),
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(r.stdout[-4000:], r.stderr[-2000:])
    if r.returncode != 0 or "SONUÇ: GEÇTİ" not in r.stdout:
        raise SystemExit("HATA: veri_dogrula.py (train) GEÇMEDİ → DUR. Eğitim başlatılmaz.")
    if TEST_PARQUET.exists():
        raise SystemExit("HATA: test parquet'i indi (--bolumler train çalışmadı) → DUR")
    for cmd in (["scripts/saldiri_alt_kume.py", "--ws", "."], ["scripts/pwws_olc.py", "alt-kume"]):
        if sh([sys.executable] + cmd) != 0:
            raise SystemExit(f"HATA: {' '.join(cmd)} doğrulanamadı → DUR")
    import kaggle_k3
    kod = (f"from huggingface_hub import snapshot_download; print(snapshot_download('{kaggle_k3.MODEL}', "
           f"revision='{kaggle_k3.MODEL_REV}', allow_patterns=['config.json','model.safetensors','tokenizer.json',"
           "'tokenizer_config.json','vocab.txt']))")
    sh([sys.executable, "-c", kod], check=True)
    sh([sys.executable, "-c", "import evaluate; evaluate.load('accuracy'); print('evaluate accuracy hazır')"], check=True)
    sh([sys.executable, "scripts/saldiri_degerlendir.py", "--isit"], check=True)
    return 0


def veri():
    if OTURUM == "K5":
        return veri_k5()
    if OTURUM == "E":
        return veri_e()
    if OTURUM in ("C", "D"):
        gerekli = [f"kuyruk/{k}{u}" for k in KUYRUKLAR[OTURUM] for u in (".jsonl", ".beklenti.json")] + TUR2_DOSYALAR
    else:
        gerekli = ([f"kuyruk/{k}{u}" for ks in (KUYRUKLAR["A"], KUYRUKLAR["B"]) for k in ks for u in (".jsonl", ".beklenti.json")]
                   + ["data/splits/ag_news_train_ada10_kaynak_seed2026.json", "varyantlar/H02_ensemble/ens_saldiri.py",
                      "varyantlar/H01_ada10/uret_ada.py", "varyantlar/H01_ada10/kos.py"])
    eksik = [p for p in gerekli + ["scripts/k4_ortak.py"] if not (WS / p).exists()]
    import k4_ortak as K
    for r in list(K.REF_RUNS.values()) + (list(K.H01_RUNS.values()) if OTURUM == "C" else []):
        try:
            K.ref_dizin(r)
        except SystemExit:
            eksik.append(f"ref_k3/{r}")
    if eksik:
        raise SystemExit(f"HATA: K4 dosyaları eksik {eksik} → ws_kod.zip eski sürüm (Dataset → New Version)")
    import kaggle_k3
    rc = kaggle_k3.veri()
    if OTURUM in ("C", "D") and sh([sys.executable, "scripts/pwws_olc.py", "alt-kume"]) != 0:
        raise SystemExit("HATA: PWWS 500 alt kümesi doğrulanamadı → DUR")
    return rc


def girdi_k5():
    import k4_ortak as K
    sorun = []
    for aile, runs in (("baseline", K.REF_RUNS), ("H01", K.H01_RUNS), ("H03", K.H03_RUNS)):
        for s, r in runs.items():
            try:
                ck, k = K.ckpt_bul(r)
                print(f"  {aile} s{s}: {ck}  (metrics.json sha256 = ws_kod kopyası: {k['metrics_ayni']})")
            except SystemExit as e:
                sorun.append(f"{aile} s{s}: {str(e)[:220]}")
    if sorun:
        raise SystemExit("HATA: checkpoint'ler bulunamadı → Add Input → Notebook Output Files → k3-baseline, k4-tur1-B, k4-tur2-C, "
                         "k4-tur2-D. " + " | ".join(sorun))
    if sh([sys.executable, "scripts/k5_test_olc.py", "kilit-dogrula", "--test-kilidi-ac", K5_KAYIT]) != 0:
        raise SystemExit(f"HATA: kilit açma kaydı ({K5_KAYIT}) geçersiz/yok → DUR (defterin ilk hücresindeki K5_KILIT_KAYDI; şef)")
    return 0


def girdi():
    if OTURUM == "K5":
        return girdi_k5()
    if OTURUM == "E":
        rc = _girdi_k3()
        out = Path("/tmp/h04_ada_denetim/metrics.json") if Path("/kaggle").exists() else WS / "runs" / "_h04_ada_denetim.json"
        if sh([sys.executable, "varyantlar/H04_rastgele_ikame/denetim.py", "ada", "--out", str(out)]) != 0:
            raise SystemExit("HATA: H04 ADA denetimi (kart §F.1–§F.4) TUTMADI → DUR (kuyruk başlamaz; şef)")
        m = json.loads((H04 / "ada_meta.json").read_text(encoding="utf-8"))
        print(f"  H04 ADA: {m['n_eklenen']} satır, sorgu {m['sorgu_sayaci']}, eşleşme {m['eslesme_orani']:.4f}, eksik "
              f"{m['eksik_satir']}, sha {m['ada_ornekleri_sha256'][:16]}…")
        return rc
    return _girdi_k3()


def _girdi_k3():
    import k4_ortak as K
    sorun = []
    for s, r in K.REF_RUNS.items():
        try:
            ck, k = K.ckpt_bul(r)
            print(f"  s{s}: {ck}  (metrics.json sha256 = yerel K3 kopyası: {k['metrics_ayni']})")
        except SystemExit as e:
            sorun.append(f"s{s}: {str(e)[:200]}")
    if sorun:
        raise SystemExit("HATA: K3 checkpoint'leri bulunamadı → Add Input → Notebook Output Files → K3 defteri "
                         "(sürüm 'k3-baseline'). " + " | ".join(sorun))
    if OTURUM == "C":
        for s, r in K.H01_RUNS.items():
            try:
                ck, k = K.ckpt_bul(r)
                print(f"  H01 s{s}: {ck}  (metrics.json sha256 = yerel kopya: {k['metrics_ayni']})")
            except SystemExit as e:
                sorun.append(f"H01 s{s}: {str(e)[:200]}")
        if sorun:
            raise SystemExit("HATA: H01 checkpoint'leri bulunamadı → Add Input → Notebook Output Files → K4 Oturum B defteri "
                             "(sürüm 'k4-tur1-B'). " + " | ".join(sorun))
    if OTURUM == "B":
        meta = ADA / "ada_meta.json"
        if not (ADA / "ada_ornekleri.jsonl").exists() or not meta.exists():
            print("UYARI: Oturum A çıktısı (varyantlar/H01_ada10/ada_ornekleri.jsonl) YOK → tur1-h01 koşmayacak. "
                  "Add Input → Notebook Output Files → K4 Oturum A defteri (runs_k4t1_A.zip). H01 üretimi DUR'a takıldıysa bu beklenir.")
        else:
            m = json.loads(meta.read_text(encoding="utf-8"))
            print(f"  ADA: {m['n_eklenen']} örnek / {m['n_kaynak']} kaynak, ASR_train {m['asr']:.4f}, sha {m['ada_ornekleri_sha256'][:16]}…")
    return 0


# ───────────────────────── kos ─────────────────────────
def _done(ad):
    p = WS / "runs" / "kuyruklar" / f"{ad}.KUYRUK.done"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _satirlar(ad):
    return [json.loads(x) for x in (WS / "kuyruk" / f"{ad}.jsonl").read_text(encoding="utf-8").splitlines()
            if x.strip() and not x.startswith("#")]


def _basarili(ad):
    out = set()
    for d in (WS / "runs").glob("*/"):
        c, dn = d / "config.json", d / ".done"
        if not (c.exists() and dn.exists()):
            continue
        cj, dj = json.loads(c.read_text(encoding="utf-8")), json.loads(dn.read_text(encoding="utf-8"))
        kq = str(cj.get("kuyruk", ""))
        if (kq == ad or kq.startswith(ad + "-")) and dj.get("rc") == 0 and dj.get("metrics_var"):   # tur1-h01 ≠ tur1-h01u
            out.add((cj.get("varyant"), str(cj.get("seed")), int(cj.get("asama", 3))))
    return out


def _yeni_ad(onek):
    i = 1
    while (WS / "kuyruk" / f"{onek}{i}.jsonl").exists():
        i += 1
    return f"{onek}{i}"


def _kos(ad, kademeli):
    rc = sh([sys.executable, str(SK / "kuyruk.py"), "--kok", str(WS), "kos", ad] + (["--kademeli"] if kademeli else []))
    print(f"[kaggle_k4] kuyruk {ad} rc={rc} (0 tamam · 1 bazı koşumlar başarısız/ertelendi · 3 aşama kapısı İHLAL)", flush=True)
    return rc


def kuyruk_kos(ad):
    """kaggle_k3.kos ile aynı devam mantığı, kuyruk adına göre genelleştirilmiş."""
    ana = _done(ad)
    baslat = WS / "runs" / "kuyruklar" / f"{ad}.baslat.json"
    if ana is None and not baslat.exists():
        return _kos(ad, kademeli=True)
    if ana is None:  # önceki oturum damga yazamadan öldü: aynı ad yeniden koşulmaz (kosum-izleme.md §2)
        yeni = _yeni_ad(f"{ad}-r")
        for uz in (".jsonl", ".beklenti.json"):
            shutil.copy2(WS / "kuyruk" / f"{ad}{uz}", WS / "kuyruk" / f"{yeni}{uz}")
        print(f"[kaggle_k4] {ad} damgasız kalmış → {yeni} (kademeli, duman'dan; H01 üretimi kalıcı kayıtlardan devam eder)")
        return _kos(yeni, kademeli=True)
    if ana.get("durduruldu_asama") is not None:
        print(f"[kaggle_k4] {ad} aşama {ana['durduruldu_asama']} beklenti kapısında DURMUŞ → devam yok "
              f"(sonuclar/beklenti-{ad}-asama{ana['durduruldu_asama']}.md; şef teşhis eder)")
        return 3
    tamam = _basarili(ad)
    satir = _satirlar(ad)
    son_asama = max(int(j.get("asama", 3)) for j in satir)
    kalan = [j for j in satir if (j["varyant"], str(j["seed"]), int(j.get("asama", 3))) not in tamam]
    if not kalan:
        print(f"[kaggle_k4] {ad}: tüm satırlar başarılı → koşulacak bir şey yok")
        return 0
    if any(int(j.get("asama", 3)) != son_asama for j in kalan):
        print(f"[kaggle_k4] {ad}: son aşama dışında başarısız satır var {[(j['varyant'], j['seed']) for j in kalan]} → devam yok (şef)")
        return 3
    yeni = _yeni_ad(f"{ad}-devam")
    with open(WS / "kuyruk" / f"{yeni}.jsonl", "w", encoding="utf-8") as f:
        for j in kalan:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    print(f"[kaggle_k4] devam: {ad} kalan {[(j['varyant'], j['seed']) for j in kalan]} → {yeni} (satırlar birebir; "
          f"önceki aşama kapıları {ad}'da geçildi)")
    return _kos(yeni, kademeli=False)


def kos():
    if not os.environ.get("K3_SON_TARIH"):
        os.environ["K3_SON_TARIH"] = str(time.time() + (6.3 if OTURUM == "E" else 11.0) * 3600)
    print(f"[kaggle_k4] oturum {OTURUM} · kuyruklar {KUYRUKLAR[OTURUM]} · son tarih {time.ctime(float(os.environ['K3_SON_TARIH']))}")
    rcs = {}
    for ad in KUYRUKLAR[OTURUM]:
        if ad == "tur1-h01" and not (ADA / "ada_ornekleri.jsonl").exists():
            print("[kaggle_k4] tur1-h01 ATLANDI: ADA dosyası yok (Oturum A çıktısı Input'ta değil veya üretim DUR'a takıldı)")
            rcs[ad] = 2
            continue
        if ad == "tur1-h02b":
            k = sh([sys.executable, "varyantlar/H02_ensemble/asama_b_kosul.py"])
            if k != 0:
                print(f"[kaggle_k4] tur1-h02b KOŞULMADI: H02 Aşama A ön koşulu sağlanmadı (rc={k}; sonuclar/h02-asama-b-kosul.json)."
                      " Bu bir hata değildir (kart: ΔAuA < +2.0 → Aşama B yok).")
                rcs[ad] = f"atlandı (koşul rc={k})"
                continue
        if ad == "tur3-h04p-v2" and rcs.get("tur3-h04-v2") == 3:
            print("[kaggle_k4] tur3-h04p KOŞULMADI: tur3-h04 aşama kapısında durdu (H04 modelleri yok); şef teşhis eder")
            rcs[ad] = "atlandı (tur3-h04-v2 rc=3)"
            continue
        rcs[ad] = kuyruk_kos(ad)
    print(f"[kaggle_k4] kuyruk rc: {rcs}", flush=True)
    sayisal = [v for v in rcs.values() if isinstance(v, int)]
    return max(sayisal) if sayisal else 0


# ───────────────────────── paketle ─────────────────────────
def paketle():
    sh([sys.executable, str(SK / "kosum.py"), "--kok", str(WS), "durum", "--yetim-damgala"])
    sh([sys.executable, str(SK / "kuyruk.py"), "--kok", str(WS), "liste"])
    varsayilan = ("/kaggle/working/runs_k5_test.zip" if OTURUM == "K5" else "/kaggle/working/runs_k4t3_E.zip" if OTURUM == "E" else
                  f"/kaggle/working/runs_k4t{2 if OTURUM in ('C', 'D') else 1}_{OTURUM}.zip")
    hedef = Path(os.environ.get("K4_CIKTI_ZIP", varsayilan))
    hedef.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(hedef, "w", zipfile.ZIP_DEFLATED) as z:
        for kok in ("runs", "sonuclar", "kuyruk", "env/kaggle") + (("varyantlar/H01_ada10",) if OTURUM in ("A", "B") else ()):
            for p in sorted((WS / kok).rglob("*")) if (WS / kok).exists() else []:
                rel = p.relative_to(WS).as_posix()
                if p.is_dir() or "/ckpt/" in f"/{rel}/" or p.suffix in (".safetensors", ".bin", ".pt", ".parquet"):
                    continue
                if rel.startswith("varyantlar/") and (p.suffix == ".py" or p.name == "README.md" or "__pycache__" in rel):
                    continue
                z.write(p, rel)
                n += 1
    print(f"[kaggle_k4] {hedef} ({hedef.stat().st_size / 1e6:.1f} MB, {n} dosya) → yerelde WS KÖKÜNE açılır.")
    ck = sorted((WS / "runs").glob("*/ckpt/model.safetensors"))
    print(f"[kaggle_k4] Kaggle çıktısında kalan model ağırlıkları (zip'te YOK): {[p.parent.parent.name for p in ck]} "
          f"({sum(p.stat().st_size for p in ck) / 1e9:.2f} GB)")
    return 0


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("ortam", "veri", "girdi", "kos", "paketle"):
        print(__doc__)
        return 2
    return {"ortam": ortam, "veri": veri, "girdi": girdi, "kos": kos, "paketle": paketle}[sys.argv[1]]() or 0


if __name__ == "__main__":
    sys.exit(main())
