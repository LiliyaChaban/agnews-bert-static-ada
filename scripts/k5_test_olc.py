#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
k5_test_olc.py — K5 test protokolü (sonuclar/k5-test-plani.md, kullanıcı onayı 2026-10-25) için CHECKPOINT'TEN YALNIZ
DEĞERLENDİRME. Eğitim YOK. Saldırı kodu = scripts/saldiri_degerlendir.py'nin mevcut K4 yolu (genis_ana / bolunmus_kos; TA 0.3.10
TextFoolerJin2019 ve PWWSRen2019 DEĞİŞMEDEN), alt süreç olarak; bu betik saldırı koduna DOKUNMAZ (YAMALAR.md Y19).
H02 ensemble sarmalayıcısı varyantlar/H02_ensemble/ens_saldiri.py'den (aynı fonksiyonlar).

İKİ MOD (--bolum):
  val  (bayraksız; test dosyasına hiç dokunmaz) — AŞAMA 1 KAPISI: aynı kod yolu val'de çalıştırılır ve mevcut val koşumlarını
       BİREBİR üretmelidir: 6 000 val doğru sayısı (tek model: K3/H01/H03 köprü val_accuracy_kopru; ensemble: K3 preds_val
       logit-ortalaması), TF kayıtlarının ilk N'i (sure_sn hariç alan alan), PWWS kayıtlarının ilk N'i (referans PWWS koşumu olan
       ailelerde: baseline, H01), B s0 TF transferi (val_aua_tf_transfer_b0, referans varsa). Tutmazsa rc=2 → kuyruk durur, test AÇILMAZ.
  test (yalnız --test-kilidi-ac <kayıt.json> ile; kayıt yoksa/geçersizse rc=2) — temiz test acc (7 600 + temiz 7 550), TF-1000
       uyarlamalı, PWWS-500 uyarlamalı (test saldırı alt kümesi data/splits/ag_news_test_saldiri1000_seed2026.json; PWWS = ilk 500),
       B s0 test TF metinlerinin transferi, artefaktsız/HTML/ajans alt grupları, post-hoc ρmax 0.3/0.2. Anahtarlar test_* önekli;
       koşum varyant adı '-test' ile bitmeli (kosum.py config.json'u). Test metni/etiketi yalnız burada ve kilit açıkken okunur.

Kilit açma kaydı (sonuclar/test-kilit-acma.json; ŞEF yazar, kullanıcı onayıyla, oturumdan hemen önce; şablon
sonuclar/test-kilit-acma.SABLON.json): tur, zaman_utc, gecerlilik_bitis_utc (≤ 48 sa), acan, onaylayan, onay_kaynagi,
plan_sha256 (= sha256 sonuclar/k5-test-plani.md), onkayit_sha256 (= sha256 sonuclar/K5-ONKAYIT.sha256), test_parquet_sha256,
hf_revizyon, kuyruk = k5-test, ws_kod_icerik_ozeti (KOD_SURUM.json varsa eşit olmalı), kosumlar, beyan, duman=false.
Doğrulayıcı ayrıca K5-ONKAYIT.sha256'daki HER satırı yeniden hesaplar (sha256sum -c eşdeğeri) ve zorunlu üyeleri arar.

Alt komutlar:
  alt-kume [--uret]                       test saldırı alt kümesi (yalnız ag_news_test_temiz_idx.json indisleri; test parquet AÇILMAZ)
  onkayit [--yaz]                         sonuclar/K5-ONKAYIT.sha256 yaz / doğrula
  kilit-dogrula --test-kilidi-ac K        kaydı doğrula (test verisine dokunmaz) → 0 geçerli · 2 red
  kilit-sablon [--acan ..] [--onaylayan ..] [--saat 24]   şef için dolu taslak (stdout'a; dosya YAZMAZ)
  kilit-ac --test-kilidi-ac K --out {RUN_DIR}/metrics.json   (kuyruk aşama 3 ilk satırı) kaydı doğrula → test parquet'i HF pinli
                                          revizyondan indir → bayt/sha256/içerik sha/n/sınıf doğrula
  olc --aile {baseline,H01_ada10,H03_freelb,H02_ens3} --seed S --bolum {val,test} [--test-kilidi-ac K] --tf-n N --pwws-n N
      [--bol otomatik] --out {RUN_DIR}/metrics.json
  saldiri ...                             (iç) tek saldırı; saldiri_degerlendir.main'i çağırır; --bol bölmesinde alt süreçler bunu
                                          yeniden çağırır (sys.argv[0])
CPU duman kancası: K5_SAHTE_TEST_PARQUET=<parquet> yalnız --cihaz cpu + kayıtta "duman": true + çıktı dizini WS DIŞINDA iken
kabul edilir (gerçek test yerelde açılmaz); metrics'te k5_sahte_test=1.
Çıkış: 0 tamam · 2 kilit/köken/yeniden üretim/kurulum (DUR) · 1 saldırı hatası · 75 süre yetmez · 97 CUDA yok.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "scripts"))
sys.path.insert(0, str(WS / "varyantlar" / "H02_ensemble"))
import k4_ortak as K  # noqa: E402

BETIK = Path(__file__).resolve()
TEMIZ = WS / "data" / "splits" / "ag_news_test_temiz_idx.json"
TEMIZ_IDX_SHA = "6cf6f5d86f2cad8723a869717bbf4638749ccc2b9495fc45c8b55c48b0bfb028"
TEST_ALT = WS / "data" / "splits" / "ag_news_test_saldiri1000_seed2026.json"
# alt-kume --uret ile bir kez üretildi (2026-10-25); her koşumda bu sabitlere karşı denetlenir (numpy sürümünden bağımsız)
TEST_ALT_SHA = {"sirali": "512cb48952163ba0d44c20aecf1f3fc15e75e4a5ee13c45b2600c14f27dd344d",
                "sira": "04aa866d6cfc2971224cb6b29c8de8ca566f41f28256eb78302a8c7d608e4364"}
TEST_ALT_DOSYA_SHA = "c66245fb7df23d4118f260b0a2cc34602e3138bd68191fd916eb64d13ec02e12"   # numpy 2.5.4 ve 2.4.4 aynı idx'i üretti
TEST_PARQUET = WS / "data" / "test_locked" / "ag_news" / "data" / "test-00000-of-00001.parquet"
TEST_SHA = "71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb"
TEST_BYTES = 1234829
TEST_ICERIK_SHA = "8e15073022edc0b748e5720f5ad6026817b5734ab18475aa2887c95aeae499ad"
TEST_N, TEST_SINIF = 7600, [1900, 1900, 1900, 1900]
HF_REPO, HF_REV, HF_YOL = "fancyzhx/ag_news", "eb185aade064a813bc0b7f42de02595523103ca4", "data/test-00000-of-00001.parquet"
PLAN = WS / "sonuclar" / "k5-test-plani.md"
ONKAYIT = WS / "sonuclar" / "K5-ONKAYIT.sha256"
ONKAYIT_LISTE = ["sonuclar/k5-test-plani.md", "data/splits/ag_news_test_saldiri1000_seed2026.json",
                 "data/splits/ag_news_test_temiz_idx.json", "data/splits/ag_news_val_saldiri1000_seed2026.json",
                 "data/splits/ag_news_val_saldiri500_pwws_seed2026.json", "data/splits/ag_news_seed2026.json",
                 "scripts/k5_test_olc.py", "scripts/k5_karar.py", "scripts/saldiri_degerlendir.py", "scripts/k4_ortak.py",
                 "scripts/rakip_kos.py", "scripts/bolme_esdegerlik.py", "scripts/pwws_olc.py", "scripts/veri_dogrula.py",
                 "scripts/kaggle_k4.py", "varyantlar/H02_ensemble/ens_saldiri.py",
                 "kuyruk/k5-test.beklenti.json", "kuyruk/k5-test.jsonl"]
KILIT_TUR = "K5-test-kilit-acma"
KUYRUK_AD = "k5-test"
N_TF, N_PWWS, N_VAL_KAYIT = 1000, 500, 50
TF_KARAR = WS / "env" / "kaggle" / "bolme_karari.json"
PWWS_KARAR = WS / "env" / "kaggle" / "bolme_karari_pwws.json"

AILE_RUN = {"baseline": K.REF_RUNS, "H01_ada10": K.H01_RUNS, "H03_freelb": K.H03_RUNS}
PWWS_REF = {"baseline": {"0": "20261020-151108_pwws_baseline_s0", "1": "20261020-152132_pwws_baseline_s1",
                         "2": "20261020-153158_pwws_baseline_s2"},
            "H01_ada10": {"0": "20261020-151607_pwws_H01_ada10_s0", "1": "20261020-152633_pwws_H01_ada10_s1",
                          "2": "20261020-153658_pwws_H01_ada10_s2"}}
H02_REF = "20261016-112559_H02_ensemble_s0"
B0_TEST_VARYANT = "k5_test_baseline-test"


class KilitRed(Exception):
    pass


def sha(p):
    return K.sha256_dosya(p)


def idx_hash(idx, sirali):
    v = sorted(int(i) for i in idx) if sirali else [int(i) for i in idx]
    return hashlib.sha256(",".join(str(i) for i in v).encode("ascii")).hexdigest()


def ws_icinde(p):
    try:
        Path(p).resolve().relative_to(WS.resolve())
        return True
    except ValueError:
        return False


def utc(s):
    return datetime.fromisoformat(str(s).replace("Z", "+00:00")).astimezone(timezone.utc)


def progress(rd, d):
    try:
        K.atomik_json(Path(rd) / "progress.json", d)
    except OSError:
        pass


# ───────────────────────── alt küme (yalnız indis) ─────────────────────────
def temiz_idx():
    d = json.loads(TEMIZ.read_text(encoding="utf-8"))
    t = [int(i) for i in d["test_idx"]]
    if idx_hash(t, True) != TEMIZ_IDX_SHA or len(t) != 7550 or len(set(t)) != 7550:
        raise SystemExit("HATA: ag_news_test_temiz_idx.json hash/n tutmuyor")
    return t


def alt_kume_uret():
    import numpy as np
    t = temiz_idx()
    rng = np.random.default_rng(2026)
    idx = [int(i) for i in rng.permutation(np.array(sorted(t), dtype=np.int64))[:N_TF]]
    return {"aciklama": "K5 test saldırı alt kümesi (sonuclar/k5-test-plani.md §2.2 tasarım A; kullanıcı onayı 2026-10-25). "
                        "YALNIZ indis dosyasından üretildi: test parquet'i, test metni ve etiketi OKUNMADI. Kaynak temiz-test 7 550 "
                        "(train ile tam/yakın kopya 50 örnek çıkarılmış). TF-1000 = idx; PWWS-500 = idx[:500] (val'deki önek kuralı). "
                        "Sınıf dengesi garanti değil (beklenen 250 ± 14/sınıf); sınıf sayıları kilit açıldıktan sonra raporlanır.",
            "kaynak": "data/splits/ag_news_test_temiz_idx.json", "kaynak_dosya_sha256": sha(TEMIZ),
            "kaynak_temiz_idx_sha256": TEMIZ_IDX_SHA,
            "yontem": "rng = numpy.random.default_rng(2026); perm = rng.permutation(sorted(test_idx)); idx = perm[:1000]",
            "numpy_surum": np.__version__, "seed": 2026, "n": N_TF, "pwws_n": N_PWWS,
            "idx_sha256_sirali": idx_hash(idx, True), "idx_sha256_sira": idx_hash(idx, False),
            "pwws500_idx_sha256_sira": idx_hash(idx[:N_PWWS], False),
            "hash_tanimi": "sha256(ascii(','.join(str(i) for i in idx))) — 'sirali': sorted(idx), 'sira': kayıtlı sıra",
            "idx": idx}


def alt_kume_dogrula(n):
    if not TEST_ALT.exists():
        raise SystemExit(f"HATA: {TEST_ALT.name} yok (alt-kume --uret; ws_kod.zip eski sürüm?)")
    d = json.loads(TEST_ALT.read_text(encoding="utf-8"))
    idx = [int(i) for i in d["idx"]]
    h = {"sirali": idx_hash(idx, True), "sira": idx_hash(idx, False)}
    if h != TEST_ALT_SHA or (d["idx_sha256_sirali"], d["idx_sha256_sira"]) != (h["sirali"], h["sira"]):
        raise SystemExit(f"HATA: test saldırı alt kümesi hash'i tutmuyor ({h['sirali'][:12]}/{h['sira'][:12]})")
    if sha(TEST_ALT) != TEST_ALT_DOSYA_SHA:
        raise SystemExit("HATA: test saldırı alt kümesi DOSYA sha256'sı ön-kayıtlı değerle aynı değil")
    if len(idx) != N_TF or len(set(idx)) != N_TF or not set(idx) <= set(temiz_idx()):
        raise SystemExit("HATA: test saldırı alt kümesi n≠1000 / tekrar / temiz-test ⊄")
    if not 0 < n <= N_TF:
        raise SystemExit(f"HATA: n={n} ∉ (0, {N_TF}]")
    return idx[:n]


def cmd_alt_kume(a):
    d = alt_kume_uret()
    if a.uret:
        if TEST_ALT.exists() and json.loads(TEST_ALT.read_text(encoding="utf-8"))["idx"] != d["idx"]:
            raise SystemExit("HATA: mevcut dosya farklı — üzerine yazılmaz (ön-kayıt)")
        if not TEST_ALT.exists():
            TEST_ALT.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"yazıldı {TEST_ALT}")
        print(f"sha256 sirali={d['idx_sha256_sirali']} sira={d['idx_sha256_sira']} dosya={sha(TEST_ALT)}")
        return 0
    try:
        alt_kume_dogrula(N_TF)
    except SystemExit as e:
        print(e)
        return 2
    kayitli = json.loads(TEST_ALT.read_text(encoding="utf-8"))["idx"]
    print(f"DOĞRULANDI: {TEST_ALT.name} (n={N_TF}, PWWS ilk {N_PWWS}; ⊂ temiz-test 7 550; sha sira {TEST_ALT_SHA['sira'][:16]}…); "
          f"bu numpy ile yeniden üretim {'AYNI' if d['idx'] == kayitli else 'FARKLI (bilgi: kayıtlı dosya geçerli)'}")
    return 0


# ───────────────────────── ön-kayıt ─────────────────────────
def onkayit_satirlari():
    return [f"{sha(WS / r)}  {r}" for r in ONKAYIT_LISTE]


def onkayit_dogrula():
    """sha256sum -c eşdeğeri; → (ok, mesajlar)."""
    if not ONKAYIT.exists():
        return False, [f"{ONKAYIT.name} yok"]
    msj, yollar = [], set()
    for sat in ONKAYIT.read_text(encoding="utf-8").splitlines():
        if not sat.strip():
            continue
        h, _, r = sat.partition("  ")
        r = r.lstrip("*").strip()
        yollar.add(r)
        p = WS / r
        if not p.exists():
            msj.append(f"{r}: YOK")
        elif sha(p) != h.strip():
            msj.append(f"{r}: sha256 FARKLI")
    eksik = [r for r in ONKAYIT_LISTE if r not in yollar]
    if eksik:
        msj.append(f"zorunlu üye eksik: {eksik}")
    return not msj, msj


def cmd_onkayit(a):
    if a.yaz:
        eksik = [r for r in ONKAYIT_LISTE if not (WS / r).exists()]
        if eksik:
            raise SystemExit(f"HATA: ön-kayıt üyeleri yok: {eksik}")
        ONKAYIT.write_text("\n".join(onkayit_satirlari()) + "\n", encoding="utf-8", newline="\n")
        print(f"yazıldı {ONKAYIT} ({len(ONKAYIT_LISTE)} satır) sha256 {sha(ONKAYIT)}")
    ok, msj = onkayit_dogrula()
    print("ONKAYIT " + ("GEÇTİ" if ok else "TUTMADI: " + "; ".join(msj)))
    return 0 if ok else 2


# ───────────────────────── kilit ─────────────────────────
ZORUNLU_ALAN = ["tur", "zaman_utc", "gecerlilik_bitis_utc", "acan", "onaylayan", "onay_kaynagi", "plan_sha256", "onkayit_sha256",
                "test_parquet_sha256", "hf_revizyon", "kuyruk", "beyan"]


def kilit_dogrula(yol, sahte=False):
    """→ kayıt sözlüğü (+ kayit_sha256). Her ihlal KilitRed."""
    if not yol:
        raise KilitRed("--test-kilidi-ac <kilit-acma-kaydi.json> verilmedi")
    p = Path(yol)
    if not p.is_absolute():
        p = WS / p
    if not p.exists():
        raise KilitRed(f"kilit açma kaydı yok: {p}")
    try:
        k = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise KilitRed(f"kayıt JSON değil: {e}")
    eksik = [f for f in ZORUNLU_ALAN if not str(k.get(f, "")).strip() or "DOLDUR" in str(k.get(f, ""))]
    if eksik:
        raise KilitRed(f"kayıtta eksik/doldurulmamış alan: {eksik}")
    if k["tur"] != KILIT_TUR:
        raise KilitRed(f"tur {k['tur']!r} ≠ {KILIT_TUR!r}")
    try:
        z, bitis = utc(k["zaman_utc"]), utc(k["gecerlilik_bitis_utc"])
    except ValueError as e:
        raise KilitRed(f"zaman biçimi (ISO-8601 UTC, örn. 2026-10-26T08:00:00Z): {e}")
    simdi = datetime.now(timezone.utc)
    if z > simdi + timedelta(minutes=10):
        raise KilitRed(f"kayıt zamanı gelecekte ({k['zaman_utc']})")
    if not z < bitis <= z + timedelta(hours=48):
        raise KilitRed("gecerlilik_bitis_utc, zaman_utc'den sonra ve en çok 48 sa içinde olmalı")
    if simdi > bitis:
        raise KilitRed(f"kaydın geçerliliği bitmiş ({k['gecerlilik_bitis_utc']}) — yeni açılış = yeni kayıt (D1 beyanı)")
    if k["plan_sha256"] != sha(PLAN):
        raise KilitRed("plan_sha256 ≠ sha256(sonuclar/k5-test-plani.md)")
    if not ONKAYIT.exists() or k["onkayit_sha256"] != sha(ONKAYIT):
        raise KilitRed("onkayit_sha256 ≠ sha256(sonuclar/K5-ONKAYIT.sha256)")
    ok, msj = onkayit_dogrula()
    if not ok:
        raise KilitRed("K5-ONKAYIT doğrulanmadı: " + "; ".join(msj))
    if k["test_parquet_sha256"] != TEST_SHA or k["hf_revizyon"] != HF_REV:
        raise KilitRed("test_parquet_sha256 / hf_revizyon data_manifest ile aynı değil")
    if k["kuyruk"] != KUYRUK_AD:
        raise KilitRed(f"kuyruk {k['kuyruk']!r} ≠ {KUYRUK_AD!r}")
    ks = WS / "KOD_SURUM.json"
    if ks.exists():
        oz = json.loads(ks.read_text(encoding="utf-8")).get("icerik_ozeti")
        if k.get("ws_kod_icerik_ozeti") != oz:
            raise KilitRed(f"ws_kod_icerik_ozeti {k.get('ws_kod_icerik_ozeti')} ≠ KOD_SURUM.json {oz} (Dataset sürümü farklı)")
    if bool(k.get("duman")) != bool(sahte):
        raise KilitRed("duman kaydı yalnız sahte test verisiyle (CPU duman), gerçek kayıt yalnız gerçek veriyle geçerli")
    return {**k, "kayit_sha256": sha(p), "kayit_yol": str(p)}


def sahte_mod(a, cikti):
    """CPU duman kancası. → True/False; koşulsuz kullanım KilitRed."""
    s = os.environ.get("K5_SAHTE_TEST_PARQUET")
    if not s:
        return False
    if getattr(a, "cihaz", "cuda") != "cpu":
        raise KilitRed("K5_SAHTE_TEST_PARQUET yalnız --cihaz cpu ile")
    if cikti is None or ws_icinde(cikti):
        raise KilitRed("sahte test verisiyle çıktı WS içine yazılmaz (M4 grep'ini kirletmesin)")
    if not Path(s).exists():
        raise KilitRed(f"sahte parquet yok: {s}")
    return True


def kapi(a, rd, varyant_denetle=True):
    """Test erişim kapısı. → (kayıt|None, sahte). İhlalde KilitRed."""
    if a.bolum == "val":
        if a.test_kilidi_ac:
            raise KilitRed("val modunda --test-kilidi-ac verilmez")
        if os.environ.get("K5_SAHTE_TEST_PARQUET"):
            raise KilitRed("val modunda K5_SAHTE_TEST_PARQUET tanımlı olamaz")
        return None, False
    sahte = sahte_mod(a, rd)
    kayit = kilit_dogrula(a.test_kilidi_ac, sahte)
    if varyant_denetle:
        cfg = Path(rd) / "config.json"
        if cfg.exists():
            v = str(json.loads(cfg.read_text(encoding="utf-8")).get("varyant", ""))
            if not v.endswith("-test"):
                raise KilitRed(f"test yalnız '-test' son ekli varyantta (K5); bu koşum '{v}'")
        elif not sahte:
            raise KilitRed("config.json yok (kosum.py dışı koşum) → test açılmaz")
    return kayit, sahte


def test_verisi(sahte):
    import numpy as np
    import pyarrow.parquet as pq
    p = Path(os.environ["K5_SAHTE_TEST_PARQUET"]) if sahte else TEST_PARQUET
    if not p.exists():
        raise KilitRed(f"test parquet yok: {p} (kuyruğun kilit-ac satırı koşmadı/başarısız?)")
    if not sahte and (p.stat().st_size != TEST_BYTES or sha(p) != TEST_SHA):
        raise KilitRed("test parquet bayt/sha256 data_manifest ile aynı değil")
    t = pq.read_table(p)
    x, y = t.column("text").to_pylist(), np.array([int(v) for v in t.column("label").to_pylist()])
    if len(x) != TEST_N:
        raise KilitRed(f"test n={len(x)} ≠ {TEST_N}")
    return x, y


def icerik_hash(texts, labels):
    h = hashlib.sha256()
    for t, l in zip(texts, labels):
        h.update(f"{int(l)}\t{t}\n".encode("utf-8"))
    return h.hexdigest()


def cmd_kilit_dogrula(a):
    try:
        k = kilit_dogrula(a.test_kilidi_ac, sahte=bool(os.environ.get("K5_SAHTE_TEST_PARQUET")))
    except KilitRed as e:
        print(f"[k5] KİLİT REDDİ rc=2: {e}")
        return 2
    print(f"[k5] kilit açma kaydı GEÇERLİ: {k['kayit_yol']} sha {k['kayit_sha256'][:16]}… zaman {k['zaman_utc']} "
          f"bitiş {k['gecerlilik_bitis_utc']} açan {k['acan']} onay {k['onaylayan']}")
    return 0


def cmd_kilit_sablon(a):
    z = datetime.now(timezone.utc).replace(microsecond=0)
    oz = None
    zp = WS / "colab" / "ws_kod.zip"
    if zp.exists():
        import zipfile
        try:
            oz = json.loads(zipfile.ZipFile(zp).read("KOD_SURUM.json")).get("icerik_ozeti")
        except KeyError:
            oz = None
    d = {"tur": KILIT_TUR, "zaman_utc": z.isoformat().replace("+00:00", "Z"),
         "gecerlilik_bitis_utc": (z + timedelta(hours=a.saat)).isoformat().replace("+00:00", "Z"),
         "acan": a.acan, "onaylayan": a.onaylayan, "onay_kaynagi": a.onay_kaynagi,
         "plan_sha256": sha(PLAN), "onkayit_sha256": sha(ONKAYIT) if ONKAYIT.exists() else "DOLDUR",
         "test_parquet_sha256": TEST_SHA, "hf_revizyon": HF_REV, "kuyruk": KUYRUK_AD, "ws_kod_icerik_ozeti": oz or "DOLDUR",
         "kaggle_oturum": "DOLDUR (defter sürüm adı k5-test)",
         "kosumlar": "kuyruk/k5-test.jsonl aşama 3 satırları (kilit-ac + baseline×3, H01×3, H02 ens3, H03×3)",
         "ckpt_kaynaklari": {"baseline": "k3-baseline", "H01_ada10": "k4-tur1-B", "H03_freelb s0": "k4-tur2-C",
                             "H03_freelb s1,s2": "k4-tur2-D"},
         "beyan": "Bu kayıttan sonra test kümesi üzerinde arama/seçim yapılmaz; teknik çöküşte aynı komut aynı ayarla yeniden "
                  "koşulur ve nedeni kayda yazılır; herhangi bir ayar değişikliği ikinci açılıştır ve makalede beyan edilir (D1).",
         "duman": False}
    print(json.dumps(d, ensure_ascii=False, indent=1))
    return 0


def cmd_kilit_ac(a):
    t0 = time.time()
    out = Path(a.out).resolve()
    rd = out.parent
    a.bolum = "test"
    try:
        kayit, sahte = kapi(a, rd)
        rd.mkdir(parents=True, exist_ok=True)
        if sahte:
            texts, labels = test_verisi(True)
            sha_ok = 1
        else:
            if not TEST_PARQUET.exists():
                from huggingface_hub import hf_hub_download
                p = Path(hf_hub_download(HF_REPO, HF_YOL, repo_type="dataset", revision=HF_REV,
                                         local_dir=str(WS / "data" / "test_locked" / "ag_news")))
                print(f"[k5] indirildi: {p}")
            sha_ok = int(TEST_PARQUET.stat().st_size == TEST_BYTES and sha(TEST_PARQUET) == TEST_SHA)
            if not sha_ok:
                raise KilitRed("indirilen test parquet bayt/sha256 tutmuyor")
            texts, labels = test_verisi(False)
    except KilitRed as e:
        print(f"[k5] KİLİT REDDİ rc=2: {e}")
        return 2
    import numpy as np
    ic = icerik_hash(texts, labels)
    sinif = np.bincount(labels, minlength=4).tolist()
    ic_ok = int(sahte or ic == TEST_ICERIK_SHA)
    sinif_ok = int(sahte or sinif == TEST_SINIF)
    alt = alt_kume_dogrula(N_TF)
    alt_sinif = np.bincount(labels[alt], minlength=4).tolist()
    m = {"k5_olcum_tamam": int(sha_ok and ic_ok and sinif_ok), "k5_kilit_kaydi_gecerli": 1, "k5_test_parquet_sha_ok": sha_ok,
         "k5_test_icerik_sha_ok": ic_ok, "k5_test_sinif_ok": sinif_ok, "k5_test_n": len(labels),
         "k5_test_alt1000_sinif": alt_sinif, "k5_test_alt500_sinif": np.bincount(labels[alt[:N_PWWS]], minlength=4).tolist(),
         "test_kilidi_acik": 1, "k5_sahte_test": int(sahte), "m4_testsiz": 0, "egitim_sure_sn": 0.0,
         "toplam_sure_sn": round(time.time() - t0, 1), "cihaz": "cpu (indirme/doğrulama)",
         "k5_kilit_kaydi_sha256": kayit["kayit_sha256"], "k5_acilis_utc": datetime.now(timezone.utc).isoformat()}
    K.atomik_json(out, m)
    kanit = (rd if sahte else WS / "sonuclar") / "test-kilit-acilis-kaniti.json"
    gecmis = json.loads(kanit.read_text(encoding="utf-8")) if kanit.exists() else []
    gecmis.append({"run_dir": str(rd), "acilis_utc": m["k5_acilis_utc"], "kayit_sha256": kayit["kayit_sha256"],
                   "test_parquet_sha256": TEST_SHA if not sahte else "SAHTE", "icerik_ok": ic_ok, "sahte": int(sahte)})
    K.atomik_json(kanit, gecmis)
    print(f"[k5] TEST KİLİDİ AÇILDI (kayıt {kayit['kayit_sha256'][:12]}…): n={len(labels)} sınıf={sinif} içerik_sha_ok={ic_ok}; "
          f"saldırı alt kümesi sınıf (1000) {alt_sinif} · açılış sayısı (bu kanıt dosyasında) {len(gecmis)}")
    return 0 if m["k5_olcum_tamam"] else 2


# ───────────────────────── saldırı (iç) ─────────────────────────
def cmd_saldiri(a):
    """Tek saldırı (TF veya PWWS); saldiri_degerlendir.main'i çağırır. --bol bölmesinde SD alt süreçleri sys.argv[0] = bu betikle
    yeniden çağırır (aynı argümanlar + --parca i/K --out); kapı ve test yükleyicisi alt süreçte de kurulur."""
    import saldiri_degerlendir as SD
    rd = Path(a.run_dir)
    try:
        kayit, sahte = kapi(a, rd, varyant_denetle=False)
    except KilitRed as e:
        print(f"[k5-saldiri] KİLİT REDDİ rc=2: {e}")
        return 2
    if a.bolum == "test":
        idx = alt_kume_dogrula(a.n)
        try:
            texts, labels = test_verisi(sahte)
        except KilitRed as e:
            print(f"[k5-saldiri] RED rc=2: {e}")
            return 2

        def ornekler_test(aa):
            if aa.ornek_dosya or int(aa.n) != len(idx):
                raise SystemExit("HATA: test yolunda ornek_dosya/n uyuşmazlığı")
            return list(idx), [texts[i] for i in idx], [int(labels[i]) for i in idx]

        def yasak(_n):
            raise SystemExit("HATA: test modunda val alt kümesi istendi (yanlış yol)")
        SD.ornekler = ornekler_test          # genis_ana / bolunmus_kos bu modül-global adı çağırır
        SD.alt_kume = yasak
        SD.ALT_KUME = TEST_ALT               # saldiri_ortam.json kaydı doğru alt kümeyi yazsın
        SD.ALT_KUME_SHA = dict(TEST_ALT_SHA)
    kur = None
    if a.uyeler:
        import ens_saldiri as E
        ckler = [K.ckpt_bul(r, sessiz=True)[0] for r in a.uyeler]
        kur = E.sarmalayici_fabrikasi(ckler, a.max_len)
        model_dir = ckler[0]
    else:
        model_dir = K.ckpt_bul(a.model_run, sessiz=True)[0]
    argv = ["--model-dir", str(model_dir), "--n", str(a.n), "--out", str(a.out), "--run-dir", str(rd), "--cihaz", a.cihaz,
            "--fp16", str(a.fp16), "--max-len", str(a.max_len), "--batch", str(a.batch), "--saldiri", a.tarif,
            "--adim-taban", str(a.adim_taban)]
    if a.parca:
        argv += ["--parca", a.parca]
    else:
        argv += ["--bol", a.bol or "1"]      # her zaman K4 yolu (genis_ana); '1' = tek süreç
        if a.preds_npz:
            argv += ["--preds-npz", a.preds_npz]
    return SD.main(argv, sarmalayici_kur=kur)


def kayit_esit(x, y):
    return {k: v for k, v in x.items() if k != "sure_sn"} == {k: v for k, v in y.items() if k != "sure_sn"}


def aua_cap(kay, cap):
    n = 0
    for x in kay:
        if x["sonuc"] == "FailedAttackResult":
            n += 1
        elif x["sonuc"] == "SuccessfulAttackResult" and x["degisen_kelime"] / max(1, x["kelime_sayisi"]) > cap:
            n += 1
    return n / len(kay)


def saldiri_kos(a, rd, tarif, n, ust, preds_npz, adim_taban, etiket):
    """saldiri alt komutunu alt süreç olarak koşar; ilerlemeyi rd/progress.json'a yansıtır. → (rc, ham metrik, kayıtlar)."""
    import numpy as np  # noqa: F401
    sd = rd / tarif
    sd.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(BETIK), "saldiri", "--bolum", a.bolum, "--tarif", tarif, "--n", str(n),
           "--out", str(sd / "sd_ham.json"), "--run-dir", str(sd), "--cihaz", a.cihaz, "--fp16", str(a.fp16),
           "--max-len", str(a.max_len), "--batch", str(a.batch), "--adim-taban", str(adim_taban)]
    cmd += ["--uyeler", *ust["uyeler"]] if ust.get("uyeler") else ["--model-run", ust["model_run"]]
    if a.test_kilidi_ac:
        cmd += ["--test-kilidi-ac", str(a.test_kilidi_ac)]
    if a.bol:
        cmd += ["--bol", a.bol]
    if preds_npz:
        cmd += ["--preds-npz", str(preds_npz)]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    if a.bol == "otomatik":
        env["K4_BOLME_KARARI"] = str(TF_KARAR if tarif == "textfooler" else PWWS_KARAR)
    print(f"[k5] {etiket} $ " + " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=str(WS), env=env)
    son = None
    while p.poll() is None:
        sp = sd / "progress.json"
        if sp.exists() and sp.stat().st_mtime != son:
            son = sp.stat().st_mtime
            try:
                d = json.loads(sp.read_text(encoding="utf-8"))
                progress(rd, {**d, "asama": f"saldiri_{tarif}", "k5_bolum": a.bolum})
            except (OSError, json.JSONDecodeError):
                pass
        time.sleep(5)
    if p.returncode != 0 or not (sd / "sd_ham.json").exists():
        return p.returncode or 1, None, None
    ham = json.loads((sd / "sd_ham.json").read_text(encoding="utf-8"))
    kay = [json.loads(s) for s in (sd / "saldiri_sonuclari.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    if a.bolum == "test":   # test verisinden hesaplanan sayılar val_ adıyla dosyada kalmasın
        ham = {(("test_" + k[4:]) if k.startswith("val_") else k): v for k, v in ham.items()}
        (sd / "sd_ham.json").write_text(json.dumps(ham, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0, ham, kay


def saldiri_metrikleri(P, tarif, ham, kay, metin_of):
    """Ham SD metriklerini K5 adlarına çevirir. P = 'val'|'test'."""
    ek = "" if tarif == "textfooler" else "_pwws"
    aua_ham = f"{P}_aua_textfooler" if tarif == "textfooler" else f"{P}_aua_pwws"
    on = "" if tarif == "textfooler" else "pwws_"
    m = {aua_ham: ham[aua_ham], f"{P}_asr{ek}": ham[f"{P}_asr"], f"{P}_pert_kelime_pct{ek}": ham[f"{P}_pert_kelime_pct"],
         f"{P}_sorgu_ort{ek}": ham[f"{P}_sorgu_ort"], f"{P}_saldiri_temiz_acc{ek}": ham[f"{P}_saldiri_temiz_acc"]}
    ad = "textfooler" if tarif == "textfooler" else "pwws"
    for c in range(4):
        m[f"{P}_aua_{ad}_sinif_{c}"] = ham[f"{P}_aua_sinif_{c}"]
    for k in ("saldiri_n", "saldiri_basarili", "saldiri_basarisiz", "saldiri_atlanan", "saldiri_temiz_uyum",
              "saldiri_temiz_uyum_n", "saldiri_sure_sn", "saldiri_ornek_basi_sn", "saldiri_bolme", "saldiri_fp16",
              "saldiri_model_batch", "saldiri_max_len", "saldiri_ort_kelime", "saldiri_editdistance_dolgu"):
        if k in ham:
            m[on + k] = ham[k]
    for g, gad in (("yok", "artefaktsiz"), ("html_isaretleme", "html"), ("ajans_etiketi", "ajans")):
        sel = [r for r in kay if K.artefakt(metin_of(int(r["idx"]))) == g]
        m[f"{P}_aua_{ad}_{gad}"] = (sum(r["sonuc"] == "FailedAttackResult" for r in sel) / len(sel)) if sel else float("nan")
        m[f"{P}_aua_{ad}_{gad}_n"] = len(sel)
    for cap, cad in ((0.3, "rho03"), (0.2, "rho02")):
        m[f"{P}_aua_{ad}_{cad}"] = aua_cap(kay, cap)
    return m


def tahminci(ust, cihaz, fp16, max_len):
    """→ f(metinler) → logits (np.float32). Tek model: rakip_kos.val_tahmin (K3 köprüsü); ensemble: ens_saldiri sarmalayıcısı."""
    if ust.get("uyeler"):
        import ens_saldiri as E
        ckler = [K.ckpt_bul(r, sessiz=True)[0] for r in ust["uyeler"]]

        def f(metinler):
            import torch
            tok, modeller = E.modelleri_yukle(ckler, cihaz, max_len)
            lg = E.toplu_tahmin(modeller, tok, metinler, fp16)
            del modeller
            if cihaz == "cuda":
                torch.cuda.empty_cache()
            return lg
        return f
    import rakip_kos as RK
    ck = K.ckpt_bul(ust["model_run"], sessiz=True)[0]
    return lambda metinler: RK.val_tahmin(ck, metinler, cihaz, max_len, fp16)


def model_tanimi(a):
    if a.aile == "H02_ens3":
        return {"uyeler": a.uyeler or [K.REF_RUNS["0"], K.REF_RUNS["1"], K.REF_RUNS["2"]],
                "tf_ref": a.tf_ref if a.tf_ref is not None else H02_REF, "pwws_ref": a.pwws_ref,
                "transfer_ref": a.transfer_ref}
    if a.model_run:
        r = a.model_run
    else:
        if a.aile not in AILE_RUN or a.seed is None:
            raise SystemExit("HATA: --aile {baseline,H01_ada10,H03_freelb,H02_ens3} + --seed ya da --model-run")
        r = AILE_RUN[a.aile][str(a.seed)]
    pr = a.pwws_ref if a.pwws_ref is not None else PWWS_REF.get(a.aile, {}).get(str(a.seed))
    tr = a.transfer_ref if a.transfer_ref is not None else pr
    return {"model_run": r, "tf_ref": a.tf_ref if a.tf_ref is not None else r, "pwws_ref": pr, "transfer_ref": tr}


def b0_test_kayitlari(a, rd):
    """B s0'ın TEST TF kayıtları: kendi koşumu ya da aynı kuyruk ailesindeki k5_test_baseline-test s0 (rc=0)."""
    if a.transfer_kaynak_dizin:
        p = Path(a.transfer_kaynak_dizin) / "saldiri_sonuclari.jsonl"
        return (p if p.exists() else None)
    cfg = rd / "config.json"
    kq = json.loads(cfg.read_text(encoding="utf-8")).get("kuyruk") if cfg.exists() else None
    aday = []
    for d in (WS / "runs").glob("*/"):
        c, dn = d / "config.json", d / ".done"
        if not (c.exists() and dn.exists()):
            continue
        cj, dj = json.loads(c.read_text(encoding="utf-8")), json.loads(dn.read_text(encoding="utf-8"))
        if (cj.get("varyant") == B0_TEST_VARYANT and str(cj.get("seed")) == "0" and dj.get("rc") == 0
                and str(cj.get("kuyruk", "")).startswith(KUYRUK_AD) and (kq is None or str(kq).startswith(KUYRUK_AD))
                and (d / "textfooler" / "saldiri_sonuclari.jsonl").exists()):
            aday.append(d)
    return (sorted(aday)[-1] / "textfooler" / "saldiri_sonuclari.jsonl") if aday else None


# ───────────────────────── olc ─────────────────────────
def cmd_olc(a):
    import numpy as np
    from sklearn.metrics import f1_score
    t0 = time.time()
    out = Path(a.out).resolve()
    rd = out.parent
    P = a.bolum
    try:
        kayit, sahte = kapi(a, rd)
    except KilitRed as e:
        print(f"[k5] KİLİT REDDİ rc=2: {e}")
        if rd.exists():   # kosum.py koşumu: damgada görünsün (dizin yoksa yaratılmaz)
            K.atomik_json(out, {"k5_olcum_tamam": 0, "k5_kilit_reddi": 1, "m4_testsiz": 1, "egitim_sure_sn": 0.0})
        return 2
    rd.mkdir(parents=True, exist_ok=True)
    progress(rd, {"adim": 0, "asama": "basladi", "k5_bolum": P})
    if a.cihaz == "cuda":
        import torch
        if not torch.cuda.is_available():
            print("[k5] HATA: CUDA istendi ama yok (sessiz CPU düşüşü yasak)")
            return 97
    K.son_tarih_denetle(a.tahmini_dk, "k5")
    ust = model_tanimi(a)
    fp16 = bool(a.fp16) and a.cihaz == "cuda"
    runlar = ust["uyeler"] if ust.get("uyeler") else [ust["model_run"]]
    koken = [K.ckpt_bul(r)[1] for r in runlar]
    m = {"k5_bolum": P, "k5_aile": a.aile or "", "k5_olculen_runlar": ",".join(runlar),
         "ckpt_metrics_sha_ayni": int(all(k["metrics_ayni"] for k in koken)), "ckpt_kok": ";".join(k["ckpt"] for k in koken)}
    if P == "test":
        m.update({"test_kilidi_acik": 1, "k5_sahte_test": int(sahte), "k5_kilit_kaydi_sha256": kayit["kayit_sha256"],
                  "k5_alt_kume_sha_sira": TEST_ALT_SHA["sira"]})
    gb = K.GpuBellek(a.cihaz)
    tahmin = tahminci(ust, a.cihaz, fp16, a.max_len)
    yeniden = []   # val kapısı: (ad, ok)

    # ── 1. temiz doğruluk
    progress(rd, {"adim": 1, "asama": "temiz", "k5_bolum": P})
    ts = time.time()
    if P == "val":
        idx_all, metin, y = K.val_verisi()
        tr_metin, _ = K.metin_sozluk()
        metin_of = lambda i: tr_metin[i]  # noqa: E731
    else:
        metin, y = test_verisi(sahte)
        idx_all = list(range(len(y)))
        metin_of = lambda i: metin[i]  # noqa: E731
    lg = tahmin(metin)
    pred = lg.argmax(1)
    npz = rd / f"preds_{P}.npz"
    np.savez_compressed(npz, idx=np.array(idx_all, dtype=np.int64), label=y.astype(np.int64), logits=lg, pred=pred.astype(np.int64))
    ece, nll = K.ece_nll(lg, y)
    n_dogru = int((pred == y).sum())
    m.update({f"{P}_accuracy": n_dogru / len(y), f"{P}_macro_f1": float(f1_score(y, pred, average="macro")),
              f"{P}_ece": ece, f"{P}_nll": nll, f"k5_{P}_n": int(len(y)), f"k5_{P}_n_dogru": n_dogru,
              "k5_temiz_sure_sn": round(time.time() - ts, 1)})
    for c in range(4):
        m[f"{P}_acc_sinif_{c}"] = float((pred[y == c] == c).mean())
    m["alt_grup"] = {f"sinif_{c}_{K.SINIF_AD[c]}": m[f"{P}_acc_sinif_{c}"] for c in range(4)}
    if P == "test":
        tz = temiz_idx()
        m["test_accuracy_temiz7550"] = float((pred[tz] == y[tz]).mean())
        m["k5_test_temiz_n"] = len(tz)
        alt = alt_kume_dogrula(N_TF)
        m["test_accuracy_saldiri1000"] = float((pred[alt] == y[alt]).mean())
        if ust.get("uyeler"):   # bilgi: aynı kuyruktaki baseline test logitlerinin ortalamasıyla tutarlılık
            L = []
            for s in ("0", "1", "2"):
                for d in sorted((WS / "runs").glob("*/")):
                    c = d / "config.json"
                    if c.exists() and (d / "preds_test.npz").exists():
                        cj = json.loads(c.read_text(encoding="utf-8"))
                        if cj.get("varyant") == B0_TEST_VARYANT and str(cj.get("seed")) == s:
                            L.append(np.load(d / "preds_test.npz")["logits"].astype(np.float64))
                            break
            if len(L) == 3:
                m["ens_test_logit_ort_acc"] = float((np.stack(L).mean(0).argmax(1) == y).mean())
                m["ens_test_logit_ort_fark"] = m["test_accuracy"] - m["ens_test_logit_ort_acc"]
    else:
        if ust.get("uyeler"):
            Lr = []
            for r in ust["uyeler"]:
                pz = np.load(K.ref_npz(r))
                assert np.array_equal(pz["idx"], np.array(idx_all)) and np.array_equal(pz["label"], y)
                Lr.append(pz["logits"].astype(np.float64))
            ref_pred = np.stack(Lr).mean(0).argmax(1)
            ref_n = int((ref_pred == y).sum())
        else:
            pz = np.load(K.ref_npz(ust["model_run"]))
            assert np.array_equal(pz["idx"], np.array(idx_all)) and np.array_equal(pz["label"], y)
            ref_pred = pz["pred"]
            ref_n = int(round(K.ref_metrics(ust["model_run"])["val_accuracy_kopru"] * len(y)))
        m["k5_val_acc_ref_n_dogru"] = ref_n
        m["k5_val_acc_fark_ornek"] = n_dogru - ref_n
        m["k5_val_pred_uyum"] = float((pred == ref_pred).mean())
        yeniden.append(("val_acc", abs(n_dogru - ref_n) <= a.val_acc_tol_ornek))
    print(f"[k5] temiz {P}: acc={m[f'{P}_accuracy']:.5f} ({n_dogru}/{len(y)})"
          + (f" ref {m['k5_val_acc_ref_n_dogru']} fark {m['k5_val_acc_fark_ornek']} uyum {m['k5_val_pred_uyum']:.5f}"
             if P == "val" else f" temiz7550={m['test_accuracy_temiz7550']:.5f}"), flush=True)

    # ── 2./3. saldırılar
    adim = 2
    kay_tf = None
    for tarif, n in (("textfooler", a.tf_n), ("pwws", a.pwws_n)):
        if n <= 0:
            continue
        rc, ham, kay = saldiri_kos(a, rd, tarif, n, ust, npz, adim, f"{tarif} {P} n={n}")
        if rc != 0:
            m.update({"k5_olcum_tamam": 0, "saldiri_tamam": 0, "k5_basarisiz_tarif": tarif, "egitim_sure_sn": 0.0,
                      "m4_testsiz": int(P == "val"), "toplam_sure_sn": round(time.time() - t0, 1)})
            K.atomik_json(out, gb.bitir(m))
            print(f"[k5] SALDIRI BAŞARISIZ ({tarif}) rc={rc}")
            return 1
        adim += n
        m.update(saldiri_metrikleri(P, tarif, ham, kay, metin_of))
        ad = "textfooler" if tarif == "textfooler" else "pwws"
        if tarif == "textfooler":
            kay_tf = kay
            if n >= N_PWWS:
                m[f"{P}_aua_textfooler_ilk500"] = sum(r["sonuc"] == "FailedAttackResult" for r in kay[:N_PWWS]) / N_PWWS
        ref = ust["tf_ref"] if tarif == "textfooler" else ust.get("pwws_ref")
        if P == "val":
            if ref:
                rk = K.ref_kayitlar(ref)
                k_n = min(n, a.val_kayit_n, len(rk))
                esit = sum(kayit_esit(x, z) for x, z in zip(kay[:k_n], rk[:k_n]))
                m[f"k5_val_{ad}_ref_run"] = ref
                m[f"k5_val_{ad}_karsilastirilan_n"] = k_n
                m[f"k5_val_{ad}_esit_n"] = esit
                m[f"k5_val_{ad}_esit_oran"] = esit / max(1, k_n)
                yeniden.append((f"{ad}_kayit", esit == k_n and k_n > 0))
                if esit != k_n:
                    fark = [{"sira": x["sira"], "yeni": x, "ref": z} for x, z in zip(kay[:k_n], rk[:k_n]) if not kayit_esit(x, z)]
                    K.atomik_json(rd / f"k5_val_{ad}_farklar.json", fark[:20])
            else:
                m[f"k5_val_{ad}_ref_yok"] = 1     # duman yalnız (referans val koşumu yok)
        on = "" if tarif == "textfooler" else "pwws_"
        print(f"[k5] {tarif} {P}: AuA={m[f'{P}_aua_{ad}']:.4f} n={m[on + 'saldiri_n']} uyum={m.get(on + 'saldiri_temiz_uyum')}"
              + (f" val-kayıt eşit {m.get(f'k5_val_{ad}_esit_n')}/{m.get(f'k5_val_{ad}_karsilastirilan_n')}" if P == "val" else ""),
              flush=True)

    # ── 4. transfer: B s0'ın TF metinleri (başarılıysa saldırılmış, değilse özgün) → bu model, ileri geçiş
    progress(rd, {"adim": adim + 1, "asama": "transfer", "k5_bolum": P})
    b0 = a.transfer_kaynak_run or K.REF_RUNS["0"]
    oz = (not ust.get("uyeler")) and ust["model_run"] == b0
    m["transfer_b0_kaynak_run"] = b0
    if P == "val":
        src = K.ref_kayitlar(b0)
        src_metin = tr_metin
    else:
        if oz:
            src = kay_tf
        else:
            yol = b0_test_kayitlari(a, rd)
            src = [json.loads(s) for s in yol.read_text(encoding="utf-8").splitlines() if s.strip()] if yol else None
            m["transfer_b0_kaynak_yol"] = str(yol) if yol else ""
        src_metin = metin
        if src is not None and (not src or [int(r["idx"]) for r in src] != alt_kume_dogrula(len(src))):
            print("[k5] UYARI: B s0 test kayıtları test alt kümesiyle aynı sırada değil → transfer yok")
            src = None
    if src:
        tm = [r["saldirilmis_metin"] if r["sonuc"] == "SuccessfulAttackResult" else src_metin[int(r["idx"])] for r in src]
        tl = tahmin(tm)
        ty = np.array([int(r["etiket"]) for r in src])
        dogru = tl.argmax(1) == ty
        bm = np.array([r["sonuc"] == "SuccessfulAttackResult" for r in src])
        m[f"{P}_aua_tf_transfer_b0"] = float(dogru.mean())
        m[f"{P}_transfer_b0_basarili_dogru_oran"] = float(dogru[bm].mean()) if bm.any() else float("nan")
        m.update({"transfer_b0_n": len(src), "transfer_b0_n_basarili": int(bm.sum()), "transfer_tamam": 1})
        if oz:
            m[f"{P}_transfer_b0_oz_dogru_oran"] = m[f"{P}_transfer_b0_basarili_dogru_oran"]
        if P == "val" and ust.get("transfer_ref"):
            rv = K.ref_metrics(ust["transfer_ref"]).get("val_aua_tf_transfer_b0")
            if rv is not None:
                m["k5_val_transfer_ref"] = rv
                m["k5_val_transfer_fark"] = abs(m["val_aua_tf_transfer_b0"] - rv)
                yeniden.append(("transfer", m["k5_val_transfer_fark"] <= a.transfer_tol + 1e-12))
    else:
        m["transfer_tamam"] = 0

    # ── 5. kapanış
    uyum_ok = all(m.get(k, 1.0) >= 0.99 for k in ("saldiri_temiz_uyum", "pwws_saldiri_temiz_uyum"))
    if P == "val":
        yeniden.append(("ckpt_koken", m["ckpt_metrics_sha_ayni"] == 1))
        yeniden.append(("temiz_uyum", uyum_ok))
        m["k5_val_yeniden_uretim_gecti"] = int(all(ok for _, ok in yeniden))
        m["k5_val_kontroller"] = ",".join(f"{ad}={'OK' if ok else 'TUTMADI'}" for ad, ok in yeniden)
        m["m4_testsiz"] = 1
    else:
        m["m4_testsiz"] = 0
    m["k5_olcum_tamam"] = 1
    m["saldiri_tamam"] = 1
    pm = [K.ref_metrics(r).get("param_sayisi", 0) for r in runlar]
    m.update({"egitim_sure_sn": 0.0, "param_sayisi": int(sum(pm)), "cikarim_maliyet_kat": len(runlar), "cihaz": K.cihaz_str(a.cihaz),
              "fp16": int(fp16), "toplam_sure_sn": round(time.time() - t0, 1)})
    if P == "val":
        assert not any(str(k).startswith("test_") for k in m), "M4: val modunda test anahtarı"
    else:
        assert not any(str(k).startswith("val_") for k in m), "test modunda val_ anahtarı (karışıklık)"
    ana = [f"{P}_aua_textfooler", f"{P}_accuracy", f"{P}_aua_pwws", f"{P}_accuracy_temiz7550", f"{P}_aua_tf_transfer_b0",
           "k5_olcum_tamam", "egitim_sure_sn"]
    m = {**{k: m[k] for k in ana if k in m}, **{k: v for k, v in m.items() if k not in ana}}
    K.atomik_json(out, gb.bitir(m))
    progress(rd, {"adim": adim + 2, "asama": "bitti", "k5_bolum": P})
    print(f"[k5] metrics.json ({P}): " + " ".join(f"{k}={m[k]:.4f}" for k in ana[:5] if k in m and isinstance(m[k], float))
          + (f" · yeniden üretim {m['k5_val_kontroller']}" if P == "val" else "") + f" · süre {m['toplam_sure_sn']}s", flush=True)
    if P == "val" and not m["k5_val_yeniden_uretim_gecti"]:
        print("[k5] DUR rc=2: val-mod yeniden üretim kapısı TUTMADI → test AÇILMAZ (kuyruk aşama 1'de durur)")
        return 2
    if not uyum_ok:
        print("[k5] DUR rc=2: saldırı alt kümesinde temiz tahmin uyumu < 0.99 (ckpt/sayısal rejim)")
        return 2
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("alt-kume")
    s.add_argument("--uret", action="store_true")
    s = sp.add_parser("onkayit")
    s.add_argument("--yaz", action="store_true")
    s = sp.add_parser("kilit-dogrula")
    s.add_argument("--test-kilidi-ac", default=None)
    s = sp.add_parser("kilit-sablon")
    s.add_argument("--acan", default="DOLDUR (şef)")
    s.add_argument("--onaylayan", default="DOLDUR (kullanıcı)")
    s.add_argument("--onay-kaynagi", default="DOLDUR (orkestrasyon_durumu.md Kararlar satırı / AskUserQuestion yanıtı)")
    s.add_argument("--saat", type=float, default=24.0)
    s = sp.add_parser("kilit-ac")
    s.add_argument("--test-kilidi-ac", default=None)
    s.add_argument("--out", required=True)
    s.add_argument("--cihaz", choices=["cuda", "cpu"], default="cpu")
    for ad in ("olc", "saldiri"):
        s = sp.add_parser(ad)
        s.add_argument("--bolum", choices=["val", "test"], required=True)
        s.add_argument("--test-kilidi-ac", default=None)
        s.add_argument("--out", required=True)
        s.add_argument("--cihaz", choices=["cuda", "cpu"], default="cuda")
        s.add_argument("--fp16", type=int, default=1)
        s.add_argument("--max-len", type=int, default=128)
        s.add_argument("--batch", type=int, default=64)
        s.add_argument("--bol", default=None, help="2 | 1 | otomatik (env/kaggle/bolme_karari[_pwws].json)")
        s.add_argument("--model-run", default=None)
        s.add_argument("--uyeler", nargs="+", default=None)
        if ad == "olc":
            s.add_argument("--aile", default=None, help="baseline | H01_ada10 | H03_freelb | H02_ens3")
            s.add_argument("--seed", default=None)
            s.add_argument("--tf-n", type=int, default=N_TF)
            s.add_argument("--pwws-n", type=int, default=N_PWWS)
            s.add_argument("--tf-ref", default=None)
            s.add_argument("--pwws-ref", default=None)
            s.add_argument("--transfer-ref", default=None)
            s.add_argument("--transfer-kaynak-dizin", default=None, help="(duman) B s0 test TF kayıt dizini")
            s.add_argument("--transfer-kaynak-run", default=None, help="transfer kaynağı run (vars. K3 baseline s0)")
            s.add_argument("--val-kayit-n", type=int, default=N_VAL_KAYIT)
            s.add_argument("--val-acc-tol-ornek", type=int, default=0, help="val doğru sayısı toleransı (vars. 0 = birebir)")
            s.add_argument("--transfer-tol", type=float, default=0.0)
            s.add_argument("--tahmini-dk", type=float, default=0.0)
        else:
            s.add_argument("--tarif", choices=["textfooler", "pwws"], required=True)
            s.add_argument("--n", type=int, required=True)
            s.add_argument("--run-dir", required=True)
            s.add_argument("--parca", default=None)
            s.add_argument("--preds-npz", default=None)
            s.add_argument("--adim-taban", type=int, default=0)
    a = p.parse_args()
    return {"alt-kume": cmd_alt_kume, "onkayit": cmd_onkayit, "kilit-dogrula": cmd_kilit_dogrula,
            "kilit-sablon": cmd_kilit_sablon, "kilit-ac": cmd_kilit_ac, "olc": cmd_olc, "saldiri": cmd_saldiri}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
