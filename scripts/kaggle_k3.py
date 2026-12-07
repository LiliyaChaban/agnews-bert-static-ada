#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
kaggle_k3.py — K3 baseline (BERT-base-uncased AG News + TextFooler) Kaggle "GPU T4 x2" defterinin adımları.
Defter hücreleri yalnız bunu çağırır; mantık burada olduğu için yerelde de okunup sınanabilir. WS kökünden çalışır.

  python scripts/kaggle_k3.py ortam     # GPU doğrula; pinli paketler (imaj kısıtlarıyla); import/pin denetimi; rapor; pip freeze
  python scripts/kaggle_k3.py veri      # veri_dogrula.py --indir → "SONUÇ: GEÇTİ" ŞART; saldırı alt kümesi; model/USE/gömme ısıtma
  python scripts/kaggle_k3.py kos       # kuyruk $K3_KUYRUK --kademeli; önceki oturumdan devamsa kalan aşama-3 seed'leri
  python scripts/kaggle_k3.py paketle   # kosum.py durum + $K3_CIKTI_ZIP (runs/ sonuclar/ kuyruk/ env/kaggle/; model ağırlıkları HARİÇ)

Ortam değişkenleri (defterin ilk hücresi ayarlar): K3_KUYRUK (vars. k3-baseline), K3_SON_TARIH (unix sn; oturum başı +11.5 sa;
rakip_kos.py yeni koşumu süre yetmeyecekse rc=75 ile ERTELER), K3_CIKTI_ZIP (vars. /kaggle/working/runs_k3.zip),
HF_HOME (/tmp/hf_cache), TA_CACHE_DIR (/tmp/ta_cache) — büyük önbellekler Kaggle çıktısına girmez.
Çıkış: 0 tamam · 2 ön koşul/kurulum hatası (DUR) · kos: kuyruk rc'si (0 tamam, 1 bazı koşumlar başarısız/ertelendi, 3 aşama kapısı İHLAL).
"""
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from importlib import metadata
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
WS = Path(__file__).resolve().parents[1]
SK = WS / "_sk"
KUYRUK = os.environ.get("K3_KUYRUK", "k3-baseline")
SEEDLER = ["0", "1", "2"]
KISITLANAN = ["torch", "torchvision", "torchaudio", "tensorflow", "keras", "tf-keras", "numpy", "protobuf", "jax", "jaxlib"]
PIN_DENETIM = {"transformers": "4.57.6", "textattack": "0.3.10", "tokenizers": "0.22.2", "tensorflow-hub": "0.16.1",
               "datasets": "5.0.1", "accelerate": "1.15.0", "evaluate": "0.4.6", "nltk": "3.10.3"}
MODEL, MODEL_REV = "google-bert/bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594"


def sh(cmd, check=False, **kw):
    print("$ " + (cmd if isinstance(cmd, str) else " ".join(map(str, cmd))), flush=True)
    r = subprocess.run(cmd, shell=isinstance(cmd, str), cwd=str(WS), **kw)
    if check and r.returncode != 0:
        raise SystemExit(f"KOMUT BAŞARISIZ rc={r.returncode} → DUR (KAGGLE-TALIMAT.md 'Sorun giderme')")
    return r.returncode


def surum(paket):
    try:
        return metadata.version(paket)
    except metadata.PackageNotFoundError:
        return None


# ───────────────────────── ortam ─────────────────────────
def ortam():
    kd = WS / "env" / "kaggle"
    kd.mkdir(parents=True, exist_ok=True)
    sh("nvidia-smi")
    sh("nvidia-smi --query-compute-apps=pid,used_memory --format=csv")
    import torch
    n = torch.cuda.device_count()
    print(f"torch {torch.__version__} cuda {torch.version.cuda} gpu_sayisi={n} "
          f"{[torch.cuda.get_device_name(i) for i in range(n)]}")
    if n == 0:
        raise SystemExit("HATA: GPU yok. Accelerator 'GPU T4 x2' seçilmeli (sessiz CPU düşüşü yasak).")
    if n != 2:
        print(f"UYARI: {n} GPU (beklenen 2). Protokol değişmez (toplam batch 32 = {n}×{32 // n}); süre tahmini ×{2 / n:.1f}.")
    torch_once = torch.__version__
    # 1) imaj kısıtları: CUDA'ya bağlı/ortak çekirdek paketler imajdaki sürümde kalır
    kis = [f"{p}=={surum(p)}" for p in KISITLANAN if surum(p)]
    (kd / "kisitlar-imaj.txt").write_text("\n".join(kis) + "\n", encoding="utf-8")
    print("imaj kısıtları:", kis)
    ek = [] if surum("tensorflow") else ["tensorflow==2.20.0"]  # USE kısıtı TF ister; imajda yoksa yerelde sınanan sürüm
    if ek:
        print("UYARI: imajda tensorflow yok → tensorflow==2.20.0 kurulacak (yalnız CPU'da USE için kullanılır)")
    sh([sys.executable, "-m", "pip", "install", "-q", "-c", str(kd / "kisitlar-imaj.txt"),
        "-r", "env/requirements-kaggle.lock"] + ek, check=True)
    sh([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "textattack==0.3.10"], check=True)
    rc_ed = sh([sys.executable, "-m", "pip", "install", "-q", "-c", str(kd / "kisitlar-imaj.txt"), "editdistance==0.8.1"])
    print("editdistance:", "kuruldu (kaynaktan)" if rc_ed == 0 else "KURULAMADI → saf-Python dolgu (YAMALAR.md Y3; tarifte kullanılmaz)")
    # 2) pin ve import denetimi (yeni süreçte: import edilmiş eski sürümler karışmasın)
    kod = ("import os; os.environ['USE_TF']='0'; import torch, transformers, datasets, evaluate, accelerate, tensorflow as tf, "
           "tensorflow_hub, nltk, sklearn; print('import tamam', torch.__version__, transformers.__version__, tf.__version__)")
    sh([sys.executable, "-c", kod], check=True)
    hatali = {p: (surum(p), v) for p, v in PIN_DENETIM.items() if surum(p) != v}
    torch_sonra = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"],
                                 capture_output=True, text=True).stdout.strip()
    if torch_sonra != torch_once:
        raise SystemExit(f"HATA: torch değişti {torch_once} → {torch_sonra} (kısıt çalışmadı) → DUR")
    if hatali:
        raise SystemExit(f"HATA: pin tutmuyor {hatali} → DUR")
    print("pinler tamam:", {p: surum(p) for p in PIN_DENETIM}, "| editdistance:", surum("editdistance"))
    sh([sys.executable, str(SK / "ortam_raporu.py"), "--cikti", "env/kaggle/ortam-kaggle.md",
        "--json", "env/kaggle/ortam-kaggle.json"])
    with open(kd / "pip-freeze-kaggle.txt", "w", encoding="utf-8") as f:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f, cwd=str(WS))
    r = subprocess.run(["git", "-C", "rakip/transformers", "rev-parse", "HEAD"], cwd=str(WS), capture_output=True, text=True)
    print("rakip (transformers örneği) commit:", r.stdout.strip() or r.stderr.strip())


# ───────────────────────── veri ─────────────────────────
def veri():
    r = subprocess.run([sys.executable, "scripts/veri_dogrula.py", "--ws", ".", "--indir"], cwd=str(WS),
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(r.stdout[-4000:], r.stderr[-2000:])
    if r.returncode != 0 or "SONUÇ: GEÇTİ" not in r.stdout:
        raise SystemExit("HATA: veri_dogrula.py GEÇMEDİ (hash/split) → DUR. Eğitim başlatılmaz.")
    if sh([sys.executable, "scripts/saldiri_alt_kume.py", "--ws", "."]) != 0:
        raise SystemExit("HATA: saldırı alt kümesi doğrulanamadı → DUR")
    # ısıtma: indirmeler koşum süresine karışmasın
    kod = (f"from huggingface_hub import snapshot_download; print(snapshot_download('{MODEL}', revision='{MODEL_REV}', "
           "allow_patterns=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','vocab.txt']))")
    sh([sys.executable, "-c", kod], check=True)
    sh([sys.executable, "-c", "import evaluate; evaluate.load('accuracy'); print('evaluate accuracy hazır')"], check=True)
    if not (WS / "env" / "nltk_paket" / "SHA256SUMS.json").exists():  # Y9
        raise SystemExit("HATA: env/nltk_paket yok → ws_kod.zip eski sürüm (Dataset'i yeni zip ile güncelle: New Version)")
    sh([sys.executable, "scripts/saldiri_degerlendir.py", "--isit"], check=True)


# ───────────────────────── kos ─────────────────────────
def _done(ad):
    p = WS / "runs" / "kuyruklar" / f"{ad}.KUYRUK.done"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _basarili_seedler():
    out = set()
    for d in (WS / "runs").glob("*/"):
        c, dn = d / "config.json", d / ".done"
        if not (c.exists() and dn.exists()):
            continue
        cj, dj = json.loads(c.read_text(encoding="utf-8")), json.loads(dn.read_text(encoding="utf-8"))
        m = dj.get("metrics") or {}
        if (str(cj.get("kuyruk", "")).startswith(KUYRUK) and cj.get("varyant") == "baseline" and dj.get("rc") == 0
                and "val_accuracy" in m and "val_aua_textfooler" in m):
            out.add(str(cj.get("seed")))
    return out


def _yeni_ad(onek):
    i = 1
    while (WS / "kuyruk" / f"{onek}{i}.jsonl").exists():
        i += 1
    return f"{onek}{i}"


def _kos(ad, kademeli):
    rc = sh([sys.executable, str(SK / "kuyruk.py"), "--kok", str(WS), "kos", ad] + (["--kademeli"] if kademeli else []))
    print(f"[kaggle_k3] kuyruk {ad} rc={rc} (0 tamam · 1 bazı koşumlar başarısız/ertelendi · 3 aşama kapısı İHLAL)")
    return rc


def kos():
    for uz in (".jsonl", ".beklenti.json"):
        if not (WS / "kuyruk" / f"{KUYRUK}{uz}").exists():
            raise SystemExit(f"HATA: kuyruk/{KUYRUK}{uz} yok → ws_kod.zip eski sürüm (Dataset'i yeni zip ile güncelle)")
    if not os.environ.get("K3_SON_TARIH"):
        os.environ["K3_SON_TARIH"] = str(time.time() + 11.0 * 3600)
    print(f"[kaggle_k3] kuyruk {KUYRUK} · son tarih {time.ctime(float(os.environ['K3_SON_TARIH']))}")
    ana = _done(KUYRUK)
    baslat = WS / "runs" / "kuyruklar" / f"{KUYRUK}.baslat.json"
    if ana is None and not baslat.exists():
        return _kos(KUYRUK, kademeli=True)
    if ana is None:  # önceki oturum damga yazamadan öldü: aynı ad yeniden koşulmaz (kosum-izleme.md §2)
        ad = _yeni_ad(f"{KUYRUK}-r")
        for uz in (".jsonl", ".beklenti.json"):  # aynı satırlar, AYNI ön-kayıtlı beklenti (bayt-bayt)
            shutil.copy2(WS / "kuyruk" / f"{KUYRUK}{uz}", WS / "kuyruk" / f"{ad}{uz}")
        print(f"[kaggle_k3] {KUYRUK} damgasız kalmış → {ad} (kademeli, duman'dan)")
        return _kos(ad, kademeli=True)
    if ana.get("durduruldu_asama") is not None:
        print(f"[kaggle_k3] {KUYRUK} aşama {ana['durduruldu_asama']} beklenti kapısında DURMUŞ → tam koşum yok. "
              f"Şef teşhis eder (sonuclar/beklenti-{KUYRUK}-asama{ana['durduruldu_asama']}.md); yeni kuyruk şefin işi.")
        return 3
    kapilar = {k["asama"]: k["rc"] for k in ana.get("kapi_raporlari", [])}
    if not (kapilar.get(1) in (0, 1) and kapilar.get(2) in (0, 1)):
        print(f"[kaggle_k3] aşama 1/2 kapısı geçilmiş görünmüyor ({kapilar}) → devam edilmez")
        return 3
    kalan = [s for s in SEEDLER if s not in _basarili_seedler()]
    if not kalan:
        print("[kaggle_k3] 3 seed'in tamamı başarılı → koşulacak bir şey yok")
        return 0
    satirlar = [json.loads(x) for x in (WS / "kuyruk" / f"{KUYRUK}.jsonl").read_text(encoding="utf-8").splitlines()
                if x.strip() and not x.startswith("#")]
    sec = [j for j in satirlar if int(j.get("asama", 3)) == 3 and str(j["seed"]) in kalan]
    ad = _yeni_ad(f"{KUYRUK}-devam")
    with open(WS / "kuyruk" / f"{ad}.jsonl", "w", encoding="utf-8") as f:
        for j in sec:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    print(f"[kaggle_k3] devam: kalan seed'ler {kalan} → {ad} (aşama-3 satırları {KUYRUK}.jsonl'dan birebir; "
          f"aşama 1-2 kapıları {KUYRUK}'ta geçildi)")
    return _kos(ad, kademeli=False)


# ───────────────────────── paketle ─────────────────────────
def paketle():
    sh([sys.executable, str(SK / "kosum.py"), "--kok", str(WS), "durum", "--yetim-damgala"])
    sh([sys.executable, str(SK / "kuyruk.py"), "--kok", str(WS), "liste"])
    hedef = Path(os.environ.get("K3_CIKTI_ZIP", "/kaggle/working/runs_k3.zip"))
    hedef.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(hedef, "w", zipfile.ZIP_DEFLATED) as z:
        for kok in ("runs", "sonuclar", "kuyruk", "env/kaggle"):
            for p in sorted((WS / kok).rglob("*")) if (WS / kok).exists() else []:
                rel = p.relative_to(WS).as_posix()
                if p.is_dir() or "/ckpt/" in f"/{rel}/" or p.suffix in (".safetensors", ".bin", ".pt"):
                    continue
                z.write(p, rel)
                n += 1
    print(f"[kaggle_k3] {hedef} ({hedef.stat().st_size / 1e6:.1f} MB, {n} dosya) → yerelde WS KÖKÜNE açılır.")
    ck = sorted((WS / "runs").glob("*/ckpt/model.safetensors"))
    print(f"[kaggle_k3] Kaggle çıktısında kalan model ağırlıkları (K5 test için; zip'te YOK): "
          f"{[p.parent.parent.name for p in ck]} ({sum(p.stat().st_size for p in ck) / 1e9:.2f} GB)")


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("ortam", "veri", "kos", "paketle"):
        print(__doc__)
        return 2
    return {"ortam": ortam, "veri": veri, "kos": kos, "paketle": paketle}[sys.argv[1]]() or 0


if __name__ == "__main__":
    sys.exit(main())
