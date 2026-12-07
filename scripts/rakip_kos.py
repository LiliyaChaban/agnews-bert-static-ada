#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
rakip_kos.py — K3 metrik köprüsü. Rakip = HF transformers resmî text-classification örneği
`examples/pytorch/text-classification/run_classification.py` @ v4.57.6 (commit 753d61104116eefc8ffc977327b441ee0c8d599f;
rakip/transformers = seyrek pinli klon, DEĞİŞTİRİLMEZ — R2). Betik subprocess ile koşturulur; çıktıları
(stdout log sözlükleri, eval_results.json, train_results.json, trainer_state.json, kaydedilen model) ayrıştırılır ve
{RUN_DIR}/metrics.json'a deney-sözleşmesi standart düz sözlüğü yazılır.

  python scripts/rakip_kos.py --seed 0 --out {RUN_DIR}/metrics.json --saldiri-n 1000            # tam (aşama 3)
  python scripts/rakip_kos.py --seed 0 --out {RUN_DIR}/metrics.json --epoch 1 --saldiri-n 100   # ön-uçuş (aşama 2)
  python scripts/rakip_kos.py --seed 0 --out ... --n-train 4096 --n-val 1000 --epoch 1 --saldiri-n 20  # duman (aşama 1)
  python scripts/rakip_kos.py --seed 0 --out ... --cihaz cpu --n-train 256 --n-val 256 --epoch 1 --saldiri-n 5  # yerel CPU duman

Protokol (rakip/KURULUM.md "Protokol"): google-bert/bert-base-uncased @86b5e09, max_seq_length 128 (pad_to_max_length,
betik varsayılanı), toplam batch 32 (2 GPU varsa DataParallel 2×16), lr 2e-5, 3 epoch, AdamW (Trainer varsayılanı,
wd 0), lineer çizelge + warmup_ratio 0.1, fp16 (CUDA'da), seed → set_seed (başlık ağırlıkları + veri sırası),
her epoch sonunda val değerlendirmesi, en iyi epoch val accuracy ile seçilir (load_best_model_at_end).
Eğitim = data/splits/ag_news_seed2026.json train_idx (114 000), seçim/raporlama = val_idx (6 000).

TEST KİLİTLİ (M4): test dosyasına yalnız --test-kilidi-ac ile ve yalnız varyant adı '-test' ile bitiyorsa (K5) dokunulur.
Bayraksız koşumda test yolu hiç kurulmaz; metrics.json'da test_ anahtarı bulunmaz (yazmadan önce assert).

Çıktılar ({RUN_DIR}): metrics.json · progress.json (canlı: adim/loss/val_accuracy — kosum.py --kural okur) ·
preds_val.npz (idx, label, logits, pred; K3.5) · egri_val.csv (epoch başı val) · ortam.json (sürümler, pinler) ·
rakip_cikti/ (eval/train/all_results.json, trainer_state.json) · saldiri_sonuclari.jsonl (saldırı varsa) ·
ckpt/ (en iyi model; --model-sakla 0 ise silinir; checkpoint-* ara klasörleri her durumda silinir).
Çıkış kodları: 0 tamam · 2 kurulum/pin/kilit ihlali · 3 rakip betik hatası · 4 saldırı hatası (eğitim metrikleri yazılır) ·
75 süre yetmez (son tarih; metrics yazılmaz) · 97 CUDA istendi ama yok (sessiz CPU düşüşü YOK).
"""
import argparse
import ast
import csv
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

WS = Path(__file__).resolve().parents[1]
RAKIP_DIZIN = WS / "rakip" / "transformers"
RAKIP_BETIK = RAKIP_DIZIN / "examples" / "pytorch" / "text-classification" / "run_classification.py"
RAKIP_COMMIT = "753d61104116eefc8ffc977327b441ee0c8d599f"          # transformers tag v4.57.6
RAKIP_BETIK_SHA = "489c1ebd5bb503d15a749e04627c2bcf987cb4803d21c3d6506f67f804dada14"
TRANSFORMERS_SURUM = "4.57.6"
MODEL = "google-bert/bert-base-uncased"
MODEL_REV = "86b5e0934494bd15c9632b12f734a8a67f723594"
SPLIT = WS / "data" / "splits" / "ag_news_seed2026.json"
TRAIN_PARQUET = WS / "data" / "ag_news" / "data" / "train-00000-of-00001.parquet"
TRAIN_SHA = "fc508d6d9868594e3da960a8cfeb63ab5a4746598b93428c224397080c1f52ee"
SINIF_AD = ["World", "Sports", "Business", "SciTech"]
N_TRAIN_TAM, N_VAL_TAM = 114000, 6000


def sha256_dosya(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomik_json(p: Path, d):
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def dur(rc, mesaj):
    print(f"[rakip_kos] DUR rc={rc}: {mesaj}", flush=True)
    sys.exit(rc)


# ───────────────────────── pin / ortam denetimi ─────────────────────────
def pin_denetle(surum_serbest: bool):
    if not RAKIP_BETIK.exists():
        dur(2, f"rakip betik yok: {RAKIP_BETIK} (rakip/KURULUM.md §1 seyrek klon)")
    sha = sha256_dosya(RAKIP_BETIK)
    if sha != RAKIP_BETIK_SHA:
        dur(2, f"run_classification.py sha256 {sha[:16]}… ≠ pin {RAKIP_BETIK_SHA[:16]}… (R2: rakip kodu değişmiş)")
    git_head = None
    if (RAKIP_DIZIN / ".git").exists():
        r = subprocess.run(["git", "-C", str(RAKIP_DIZIN), "rev-parse", "HEAD"], capture_output=True, text=True)
        git_head = r.stdout.strip()
        if git_head != RAKIP_COMMIT:
            dur(2, f"rakip/transformers HEAD {git_head} ≠ {RAKIP_COMMIT}")
        st = subprocess.run(["git", "-C", str(RAKIP_DIZIN), "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        if st:
            dur(2, f"rakip/transformers çalışma ağacı temiz değil (R2):\n{st}")
    import transformers
    if transformers.__version__ != TRANSFORMERS_SURUM and not surum_serbest:
        dur(2, f"transformers {transformers.__version__} ≠ pin {TRANSFORMERS_SURUM} (rakip/KURULUM.md; --surum-serbest yalnız teşhis)")
    return {"rakip_betik_sha256": sha, "rakip_git_head": git_head or "(git yok; dosya sha256 denetlendi)",
            "transformers": transformers.__version__}


def ortam_bilgisi(cihaz):
    import torch
    d = {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
         "torch_cuda": torch.version.cuda, "makine": platform.node()}
    for paket in ("transformers", "datasets", "accelerate", "evaluate", "tokenizers", "numpy", "sklearn"):
        try:
            d[paket] = __import__(paket).__version__
        except Exception as e:  # noqa: BLE001
            d[paket] = f"YOK ({type(e).__name__})"
    if cihaz == "cuda":
        d["gpu"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return d


# ───────────────────────── veri ─────────────────────────
def veri_hazirla(n_train: int, n_val: int):
    """train_fit / val JSON-satır dosyaları (run_classification.py --train_file/--validation_file).
    Tam: split dosyasındaki sırayla. Alt küme (duman): default_rng(2026).permutation(...)[:n] (sınıflar karışık)."""
    import numpy as np
    import pyarrow.parquet as pq
    if sha256_dosya(TRAIN_PARQUET) != TRAIN_SHA:
        dur(2, "train parquet sha256 tutmuyor → önce scripts/veri_dogrula.py --ws . --indir (SONUÇ: GEÇTİ)")
    sp = json.loads(SPLIT.read_text(encoding="utf-8"))
    tr, va = list(sp["train_idx"]), list(sp["val_idx"])
    if (len(tr), len(va)) != (N_TRAIN_TAM, N_VAL_TAM) or set(tr) & set(va):
        dur(2, "split dosyası beklenen 114000/6000 ayrık yapıda değil")
    rng = np.random.default_rng(2026)
    if n_train and n_train < len(tr):
        tr = [int(i) for i in rng.permutation(np.array(tr))[:n_train]]
    if n_val and n_val < len(va):
        va = [int(i) for i in rng.permutation(np.array(va))[:n_val]]
    t = pq.read_table(TRAIN_PARQUET)
    text, lab = t.column("text").to_pylist(), t.column("label").to_pylist()
    od = WS / "onbellek" / "agnews_json"
    od.mkdir(parents=True, exist_ok=True)
    yollar = {}
    for ad, idx in (("train", tr), ("val", va)):
        p = od / f"{ad}_n{len(idx)}.json"
        icerik = "".join(json.dumps({"text": text[i], "label": int(lab[i])}, ensure_ascii=False) + "\n" for i in idx)
        h = hashlib.sha256(icerik.encode("utf-8")).hexdigest()
        if not p.exists() or sha256_dosya(p) != h:
            p.write_text(icerik, encoding="utf-8")
        yollar[ad] = (p, h)
    return yollar, tr, va, [text[i] for i in va], np.array([lab[i] for i in va])


# ───────────────────────── canlı izleme ─────────────────────────
class GpuBellek(threading.Thread):
    """nvidia-smi ile GPU başına tepe bellek (MiB); eğitim alt süreçte olduğu için torch sayaçları erişilemez."""
    def __init__(self):
        super().__init__(daemon=True)
        self.tepe, self.dur_ = {}, threading.Event()

    def run(self):
        while not self.dur_.wait(5):
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=20).stdout
                for satir in out.strip().splitlines():
                    i, m = [x.strip() for x in satir.split(",")]
                    self.tepe[i] = max(self.tepe.get(i, 0), int(m))
            except Exception:  # noqa: BLE001
                pass


NP_RE = re.compile(r"np\.(?:float|int)\d*\(([^()]*)\)")


def log_sozluk(satir: str):
    s = satir.strip()
    if not (s.startswith("{") and s.endswith("}") and ("'loss'" in s or "'eval_" in s or "'train_runtime'" in s)):
        return None
    try:
        return ast.literal_eval(NP_RE.sub(r"\1", s))
    except Exception:  # noqa: BLE001
        return None


def progress_yaz(rd: Path, d: dict):
    try:
        atomik_json(rd / "progress.json", d)
    except OSError:
        pass


# ───────────────────────── değerlendirme (köprü) ─────────────────────────
def val_tahmin(model_dir: Path, metinler, cihaz, max_len, fp16):
    import numpy as np
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(cihaz).eval()
    out = []
    bs = 128 if cihaz == "cuda" else 32
    with torch.no_grad():
        for i in range(0, len(metinler), bs):
            enc = tok(metinler[i:i + bs], padding="max_length", max_length=max_len, truncation=True, return_tensors="pt").to(cihaz)
            if cihaz == "cuda" and fp16:
                with torch.autocast("cuda", dtype=torch.float16):
                    lg = model(**enc).logits
            else:
                lg = model(**enc).logits
            out.append(lg.float().cpu().numpy())
    del model
    if cihaz == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(out).astype(np.float32)


def siniflama_metrikleri(logits, y):
    import numpy as np
    from sklearn.metrics import f1_score
    pred = logits.argmax(1)
    z = logits - logits.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    m = {"val_accuracy_kopru": float((pred == y).mean()),
         "val_macro_f1": float(f1_score(y, pred, average="macro")),
         "val_loss_kopru": float(-logp[np.arange(len(y)), y].mean())}
    alt = {}
    for c in range(4):
        sel = y == c
        if sel.any():
            alt[f"sinif_{c}_{SINIF_AD[c]}"] = float((pred[sel] == c).mean())
    return m, alt, pred


# ───────────────────────── ana akış ─────────────────────────
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True, help="{RUN_DIR}/metrics.json")
    p.add_argument("--epoch", type=float, default=3.0)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--toplam-batch", type=int, default=32)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--n-train", type=int, default=0, help="0 = tam 114000 (duman için alt küme)")
    p.add_argument("--n-val", type=int, default=0, help="0 = tam 6000")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--model-rev", default=MODEL_REV)
    p.add_argument("--cihaz", choices=["cuda", "cpu"], default="cuda",
                   help="cuda istenir ve yoksa rc=97 (sessiz CPU düşüşü yok). cpu yalnız yerel duman (varyant duman-cpu).")
    p.add_argument("--fp16", type=int, default=1, help="CUDA'da 1 (protokol); CPU'da yok sayılır")
    p.add_argument("--saldiri-n", type=int, default=0, help="TextFooler örnek sayısı (alt kümenin ilk N'i); 0 = yok")
    p.add_argument("--saldiri-batch", type=int, default=64)
    p.add_argument("--model-sakla", type=int, default=1, help="1: en iyi model {RUN_DIR}/ckpt'te kalır (K5 test için)")
    p.add_argument("--son-tarih", type=float, default=float(os.environ.get("K3_SON_TARIH", "0") or 0))
    p.add_argument("--tahmini-dk", type=float, default=0.0, help="son tarih denetimi için koşum süresi tahmini")
    p.add_argument("--surum-serbest", action="store_true", help="TEŞHİS: transformers sürüm pinini zorlama")
    p.add_argument("--test-kilidi-ac", action="store_true", help="K5: yalnız varyant '-test' ile biterse test değerlendirilir")
    p.add_argument("--saldiri-bol", default=None,
                   help="K4 (varsayılan YOK = K3 ile bayt-aynı alt süreç komutu): saldırı alt sürecine '--bol <değer>' "
                        "(2 | otomatik) eklenir; rakip/YAMALAR.md Y11")
    a = p.parse_args()

    out = Path(a.out).resolve()
    rd = out.parent
    rd.mkdir(parents=True, exist_ok=True)
    t_bas = time.time()

    if a.son_tarih and a.tahmini_dk and time.time() + a.tahmini_dk * 60 * 1.15 > a.son_tarih:
        dur(75, f"son tarihe {(a.son_tarih - time.time())/60:.0f} dk var, koşum ~{a.tahmini_dk:.0f} dk (×1.15) → ERTELENDİ")

    if a.test_kilidi_ac:  # kilit ön koşulu en başta; eğitimden önce reddedilir
        cfg = rd / "config.json"
        var = json.loads(cfg.read_text(encoding="utf-8")).get("varyant", "") if cfg.exists() else ""
        if not str(var).endswith("-test"):
            dur(2, f"--test-kilidi-ac yalnız '-test' varyantında (K5); bu koşum varyantı '{var}'")

    os.environ.setdefault("USE_TF", "0")           # transformers TF yolunu açmasın (Kaggle'da TF kurulu)
    os.environ.setdefault("HF_HOME", str(WS / "data" / "hf_cache"))   # Kaggle defteri /tmp/hf_cache verir
    os.environ.setdefault("USE_TORCH", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    import numpy as np
    import torch

    if a.cihaz == "cuda" and not torch.cuda.is_available():
        dur(97, "CUDA istendi ama torch.cuda.is_available()=False (sessiz CPU düşüşü yasak)")
    n_gpu = torch.cuda.device_count() if a.cihaz == "cuda" else 0
    bolen = max(1, n_gpu)
    if a.toplam_batch % bolen:
        dur(2, f"toplam batch {a.toplam_batch} GPU sayısına ({n_gpu}) bölünmüyor")
    per_dev = a.toplam_batch // bolen
    fp16 = bool(a.fp16) and a.cihaz == "cuda"
    cihaz_str = (f"cuda x{n_gpu} / {torch.cuda.get_device_name(0)}" if a.cihaz == "cuda"
                 else f"cpu / {platform.processor() or platform.machine()}")
    print(f"[rakip_kos] cihaz={cihaz_str} n_gpu={n_gpu} per_device_batch={per_dev} toplam={a.toplam_batch} fp16={fp16}")

    pin = pin_denetle(a.surum_serbest)
    ortam = {**ortam_bilgisi(a.cihaz), **pin, "model": a.model, "model_rev": a.model_rev, "cihaz": cihaz_str}
    atomik_json(rd / "ortam.json", ortam)

    yollar, tr_idx, va_idx, val_text, val_y = veri_hazirla(a.n_train, a.n_val)
    n_tr, n_va = len(tr_idx), len(va_idx)
    adim_epoch = math.ceil(n_tr / a.toplam_batch)
    toplam_adim = math.ceil(adim_epoch * a.epoch)
    log_adim = max(1, min(50, adim_epoch // 4))
    ckpt = rd / "ckpt"
    komut = [sys.executable, str(RAKIP_BETIK),
             "--model_name_or_path", a.model, "--model_revision", a.model_rev,
             "--train_file", str(yollar["train"][0]), "--validation_file", str(yollar["val"][0]),
             "--text_column_names", "text", "--label_column_name", "label",
             "--shuffle_train_dataset", "--metric_name", "accuracy",
             "--do_train", "--do_eval",
             "--max_seq_length", str(a.max_len),
             "--per_device_train_batch_size", str(per_dev), "--per_device_eval_batch_size", str(max(8, 128 // bolen)),
             "--learning_rate", str(a.lr), "--num_train_epochs", str(a.epoch), "--warmup_ratio", str(a.warmup_ratio),
             "--seed", str(a.seed),
             "--output_dir", str(ckpt), "--overwrite_output_dir",
             "--eval_strategy", "epoch", "--save_strategy", "epoch",
             "--load_best_model_at_end", "--metric_for_best_model", "accuracy", "--greater_is_better", "True",
             "--save_total_limit", "1", "--save_only_model",
             "--logging_strategy", "steps", "--logging_steps", str(log_adim),
             "--report_to", "none", "--disable_tqdm", "True"]
    if fp16:
        komut.append("--fp16")
    if a.cihaz == "cpu":
        komut.append("--use_cpu")
    config = {"seed": a.seed, "epoch": a.epoch, "lr": a.lr, "toplam_batch": a.toplam_batch, "per_device_batch": per_dev,
              "n_gpu": n_gpu, "max_len": a.max_len, "warmup_ratio": a.warmup_ratio, "fp16": fp16, "n_train": n_tr,
              "n_val": n_va, "train_dosya_sha256": yollar["train"][1], "val_dosya_sha256": yollar["val"][1],
              "adim_epoch": adim_epoch, "toplam_adim": toplam_adim, "saldiri_n": a.saldiri_n, "komut": komut,
              "test_kilidi_ac": bool(a.test_kilidi_ac)}
    atomik_json(rd / "kopru_config.json", config)
    print("[rakip_kos] $ " + " ".join(komut), flush=True)

    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "WANDB_DISABLED": "true"}  # print() tamponu: canlı progress
    gb = GpuBellek() if a.cihaz == "cuda" and shutil.which("nvidia-smi") else None
    if gb:
        gb.start()
    kayiplar, egri, epoch_bitis = [], [], []
    son_val = None
    t_egitim = time.time()
    progress_yaz(rd, {"adim": 0, "asama": "egitim-basliyor"})
    proc = subprocess.Popen(komut, cwd=str(WS), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                            text=True, encoding="utf-8", errors="replace", bufsize=1)
    for satir in proc.stdout:
        sys.stdout.write(satir)
        d = log_sozluk(satir)
        if not d:
            continue
        ep = float(d.get("epoch", 0) or 0)
        if "loss" in d:
            kayiplar.append((ep, float(d["loss"])))
            pr = {"adim": int(round(ep * adim_epoch)), "epoch": ep, "loss": float(d["loss"]), "asama": "egitim"}
            if son_val is not None:
                pr["val_accuracy"] = son_val
            progress_yaz(rd, pr)
        elif "eval_accuracy" in d:
            son_val = float(d["eval_accuracy"])
            epoch_bitis.append(time.time())
            egri.append({"epoch": ep, "val_accuracy": son_val, "val_loss": float(d.get("eval_loss", float("nan"))),
                         "zaman_sn": round(time.time() - t_egitim, 1)})
            progress_yaz(rd, {"adim": int(round(ep * adim_epoch)), "epoch": ep, "val_accuracy": son_val,
                              "loss": kayiplar[-1][1] if kayiplar else float("nan"), "asama": "egitim-eval"})
    rc = proc.wait()
    if gb:
        gb.dur_.set()
    if rc != 0:
        dur(3, f"run_classification.py rc={rc} (yukarıdaki log)")
    sure_egitim_duvar = time.time() - t_egitim

    # ── rakip çıktılarını ayrıştır
    def oku(ad):
        f = ckpt / ad
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    ev, trn, st = oku("eval_results.json"), oku("train_results.json"), oku("trainer_state.json")
    (rd / "rakip_cikti").mkdir(exist_ok=True)
    for ad in ("eval_results.json", "train_results.json", "all_results.json", "trainer_state.json"):
        if (ckpt / ad).exists():
            shutil.copy2(ckpt / ad, rd / "rakip_cikti" / ad)
    if "eval_accuracy" not in ev:
        dur(3, "eval_results.json'da eval_accuracy yok")
    # trainer_state'ten epoch eğrisi (stdout ayrıştırmasının yedeği/denetimi)
    egri_st = [{"epoch": float(h["epoch"]), "val_accuracy": float(h["eval_accuracy"]), "val_loss": float(h["eval_loss"])}
               for h in st.get("log_history", []) if "eval_accuracy" in h]
    if egri_st:
        for i, e in enumerate(egri_st):
            if i < len(egri):
                e["zaman_sn"] = egri[i].get("zaman_sn")
        egri = egri_st
    with open(rd / "egri_val.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "val_accuracy", "val_loss", "zaman_sn"])
        w.writeheader()
        for e in egri:
            w.writerow(e)
    en_iyi = max(egri, key=lambda e: e["val_accuracy"]) if egri else None

    # ── köprü değerlendirmesi: en iyi model (load_best_model_at_end + save_model) ile val logit'leri
    for alt in ckpt.glob("checkpoint-*"):
        shutil.rmtree(alt, ignore_errors=True)
    progress_yaz(rd, {"adim": toplam_adim, "val_accuracy": float(ev["eval_accuracy"]), "asama": "val-tahmin"})
    logits = val_tahmin(ckpt, val_text, a.cihaz, a.max_len, fp16)
    km, alt_grup, pred = siniflama_metrikleri(logits, val_y)
    np.savez_compressed(rd / "preds_val.npz", idx=np.array(va_idx, dtype=np.int64), label=val_y.astype(np.int64),
                        logits=logits, pred=pred.astype(np.int64))

    ucte = max(1, len(kayiplar) // 3)          # ilk/son üçte bir (log satırı azsa örtüşmesin)
    ilk = [x for _, x in kayiplar[:ucte]] if len(kayiplar) >= 2 else []
    son = [x for _, x in kayiplar[-ucte:]] if len(kayiplar) >= 2 else []
    m = {
        "val_accuracy": float(ev["eval_accuracy"]),            # rakip betiğin kendi değerlendirmesi (en iyi epoch modeli)
        "val_macro_f1": km["val_macro_f1"],
        "val_loss": float(ev.get("eval_loss", km["val_loss_kopru"])),
        "val_accuracy_kopru": km["val_accuracy_kopru"],        # köprünün logit'lerinden; rakip ile uyum denetimi
        "kopru_uyum_fark": abs(km["val_accuracy_kopru"] - float(ev["eval_accuracy"])),
        "val_accuracy_son_epoch": egri[-1]["val_accuracy"] if egri else float("nan"),
        "en_iyi_epoch": en_iyi["epoch"] if en_iyi else float("nan"),
    }
    for c, (k, v) in enumerate(alt_grup.items()):
        m[f"val_acc_sinif_{c}"] = v
    for e in egri:
        m[f"val_acc_epoch{int(round(e['epoch']))}"] = e["val_accuracy"]
        m[f"val_loss_epoch{int(round(e['epoch']))}"] = e["val_loss"]
    onceki = 0.0
    for i, e in enumerate(egri):
        if e.get("zaman_sn") is not None:
            m[f"epoch_sure_sn_{i + 1}"] = round(e["zaman_sn"] - onceki, 1)
            onceki = e["zaman_sn"]
    m.update({
        "egitim_sure_sn": float(trn.get("train_runtime", sure_egitim_duvar)),
        "egitim_duvar_sure_sn": round(sure_egitim_duvar, 1),
        "egitim_ornek_sn": float(trn.get("train_samples_per_second", 0.0)),
        "kayip_ilk": float(np.mean(ilk)) if ilk else float("nan"),
        "kayip_son": float(np.mean(son)) if son else float("nan"),
        "kayip_dustu": int(bool(ilk and son and np.mean(son) < np.mean(ilk))),
        "kayip_log_sayisi": len(kayiplar),
        "param_sayisi": 0,
        "n_train": n_tr, "n_val": n_va, "seed": a.seed, "epoch": a.epoch, "lr": a.lr, "toplam_batch": a.toplam_batch,
        "per_device_batch": per_dev, "n_gpu": n_gpu, "fp16": int(fp16), "max_len": a.max_len, "warmup_ratio": a.warmup_ratio,
        "m4_testsiz": 1,
        "cihaz": cihaz_str,
        "alt_grup": alt_grup,
    })
    try:
        from transformers import AutoConfig
        cfg_m = AutoConfig.from_pretrained(ckpt)
        from transformers import AutoModelForSequenceClassification
        with torch.device("meta"):
            mm = AutoModelForSequenceClassification.from_config(cfg_m)
        m["param_sayisi"] = int(sum(x.numel() for x in mm.parameters()))
    except Exception:  # noqa: BLE001
        pass
    if gb:
        for i, v in sorted(gb.tepe.items()):
            m[f"gpu_tepe_bellek_mib_gpu{i}"] = v

    # ── saldırı (ayrı süreç: TensorFlow/USE eğitim sürecinden yalıtılır)
    rc_son = 0
    if a.saldiri_n > 0:
        sk = [sys.executable, str(WS / "scripts" / "saldiri_degerlendir.py"), "--model-dir", str(ckpt),
              "--n", str(a.saldiri_n), "--out", str(rd / "saldiri_metrics.json"), "--run-dir", str(rd),
              "--cihaz", a.cihaz, "--fp16", str(int(fp16)), "--max-len", str(a.max_len),
              "--batch", str(a.saldiri_batch), "--preds-npz", str(rd / "preds_val.npz"),
              "--adim-taban", str(toplam_adim), "--val-accuracy", str(m["val_accuracy"])]
        if a.saldiri_bol is not None:   # K4 eki; bayraksız koşumda liste K3 ile birebir aynı
            sk += ["--bol", str(a.saldiri_bol)]
        print("[rakip_kos] saldırı $ " + " ".join(sk), flush=True)
        r = subprocess.run(sk, cwd=str(WS), env=env)
        sm = rd / "saldiri_metrics.json"
        if r.returncode == 0 and sm.exists():
            m.update(json.loads(sm.read_text(encoding="utf-8")))
            m["saldiri_tamam"] = 1
        else:
            m["saldiri_tamam"] = 0
            rc_son = 4
            print(f"[rakip_kos] SALDIRI BAŞARISIZ rc={r.returncode} — eğitim metrikleri yazılıyor, koşum rc=4", flush=True)

    # ── K5 yolu (kilitli): yalnız --test-kilidi-ac + '-test' varyantı
    if a.test_kilidi_ac:
        tm = test_degerlendir(ckpt, a.cihaz, a.max_len, fp16, rd)
        atomik_json(rd / "test_kilitli.json", tm)
        m.update(tm)
        m["m4_testsiz"] = 0
    else:
        assert not any(str(k).startswith("test_") for k in m), "M4: test metriği metrics.json'a sızdı"

    m["toplam_sure_sn"] = round(time.time() - t_bas, 1)
    sira = ["val_accuracy", "val_macro_f1", "val_loss", "val_aua_textfooler", "val_asr", "val_pert_kelime_pct",
            "val_sorgu_ort", "egitim_sure_sn"]
    m = {**{k: m[k] for k in sira if k in m}, **{k: v for k, v in m.items() if k not in sira}}
    atomik_json(out, m)
    progress_yaz(rd, {"adim": toplam_adim + max(0, a.saldiri_n), "val_accuracy": m["val_accuracy"], "asama": "bitti"})
    if not a.model_sakla:
        shutil.rmtree(ckpt, ignore_errors=True)
    print(f"[rakip_kos] metrics.json yazıldı: val_accuracy={m['val_accuracy']:.4f} macro_f1={m['val_macro_f1']:.4f} "
          f"uyum_fark={m['kopru_uyum_fark']:.5f} süre={m['toplam_sure_sn']}s rc={rc_son}", flush=True)
    return rc_son


def test_degerlendir(model_dir: Path, cihaz, max_len, fp16, rd: Path):
    """K5 — KİLİTLİ YOL. Yalnız main() içinde --test-kilidi-ac ve '-test' varyantı doğrulandıktan sonra çağrılır."""
    import numpy as np
    import pyarrow.parquet as pq
    from sklearn.metrics import f1_score
    yol = WS / "data" / "test_locked" / "ag_news" / "data" / "test-00000-of-00001.parquet"
    if sha256_dosya(yol) != "71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb":
        dur(2, "test parquet sha256 tutmuyor")
    t = pq.read_table(yol)
    x, y = t.column("text").to_pylist(), np.array(t.column("label").to_pylist())
    lg = val_tahmin(model_dir, x, cihaz, max_len, fp16)
    pred = lg.argmax(1)
    temiz = json.loads((WS / "data" / "splits" / "ag_news_test_temiz_idx.json").read_text(encoding="utf-8"))["test_idx"]
    np.savez_compressed(rd / "preds_test.npz", label=y, logits=lg, pred=pred)
    return {"test_accuracy": float((pred == y).mean()), "test_macro_f1": float(f1_score(y, pred, average="macro")),
            "test_accuracy_temiz7550": float((pred[temiz] == y[temiz]).mean()), "test_n": int(len(y))}


if __name__ == "__main__":
    sys.exit(main())
