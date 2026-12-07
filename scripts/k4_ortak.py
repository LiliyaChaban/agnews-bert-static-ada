#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
k4_ortak.py — K4 tur 1 ortak yardımcıları (H02 ensemble, H01 ADA). Rakip koduna ve K3 köprüsüne DOKUNMAZ; yalnız okur.

  K3 baseline koşumları (ebeveyn): REF_RUNS. Referans dosyaları (metrics.json, preds_val.npz, saldiri_sonuclari.jsonl, ...):
    yerelde  WS/runs/<run_id>/            (runs_k3.zip'ten)
    Kaggle'da WS/ref_k3/<run_id>/         (ws_kod_paketle.py bu dosyaları ws_kod.zip'e koyar; model ağırlığı YOK)
  Checkpoint'ler YEREL DEĞİL: Kaggle'da K3 defter sürümünün çıktısı "Add Input → Notebook Output Files" ile eklenir
  (/kaggle/input/**/runs/<run_id>/ckpt/). ckpt_bul() glob ile bulur ve kökenini denetler: yanındaki config.json'un run_id'si
  ve metrics.json'un sha256'sı referansla aynı olmalı. Ek arama kökleri: K4_CKPT_KOKLERI (os.pathsep ile ayrılmış).

CLI (kuyruk satırı; kısa, GPU):
  python scripts/k4_ortak.py ckpt-dogrula --run 20261014-175107_baseline_s0 --out {RUN_DIR}/metrics.json
      → 6 000 val'de logit'leri K3 köprüsünün AYNI fonksiyonuyla (rakip_kos.val_tahmin, fp16, bs 128) yeniden hesaplar;
        doğru sayısı K3 metrics.json'daki val_accuracy_kopru ve val_accuracy ile ±1 örnek, tahmin uyumu preds_val.npz ile
        ≥ 0.999 olmalı. Tutmazsa rc=2 (DUR; kuyruk aşama kapısında durur).
  python scripts/k4_ortak.py ckpt-liste      # bulunan ckpt'ler + köken

K4 tur 2 eki (2026-10-17, YAMALAR.md Y14): H01 koşumları (H01_RUNS; ckpt'ler Oturum B `k4-tur1-B` defter çıktısında) aynı
köken denetimiyle bulunur. Referans dosyaları (ağırlıksız) yerelde WS/runs/<run_id>/ (runs_k4t1_B.zip), Kaggle'da
WS/ref_k4/<run_id>/ (ws_kod_paketle.py koyar). K3 run'ları için davranış DEĞİŞMEDİ (ref_k3/ önce aranır, ref_k4 yalnız ek).

K5 eki (2026-10-25, YAMALAR.md Y17): H03 koşumları (H03_RUNS; s0 ckpt'i Oturum C `k4-tur2-C`, s1/s2 Oturum D `k4-tur2-D` defter
çıktısında) aynı köken denetimiyle; ref_dizin() aramasının SONUNA ref_k5/<run_id> eklendi (K5 val-mod yeniden üretim kapısının
referansları: tur 2 PWWS koşumları ve H02 ensemble koşumu — ağırlıksız kayıtlar). Mevcut run'lar için arama sırası ve sonuç aynı.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
WS = Path(__file__).resolve().parents[1]
SPLIT = WS / "data" / "splits" / "ag_news_seed2026.json"
TRAIN_PARQUET = WS / "data" / "ag_news" / "data" / "train-00000-of-00001.parquet"
ALT_KUME = WS / "data" / "splits" / "ag_news_val_saldiri1000_seed2026.json"
REF_RUNS = {"0": "20261014-175107_baseline_s0", "1": "20261014-193251_baseline_s1", "2": "20261014-211400_baseline_s2"}
H01_RUNS = {"0": "20261016-173414_H01_ada10_s0", "1": "20261016-191512_H01_ada10_s1", "2": "20261016-205539_H01_ada10_s2"}
H03_RUNS = {"0": "20261020-163324_H03_freelb_s0", "1": "20261023-144408_H03_freelb_s1", "2": "20261023-173854_H03_freelb_s2"}
SINIF_AD = ["World", "Sports", "Business", "SciTech"]
N_VAL = 6000


def sha256_dosya(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomik_json(p, d):
    p = Path(p)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, p)


def ref_dizin(run_id):
    """K3 koşumunun referans dosyaları (ağırlıksız)."""
    for d in (WS / "runs" / run_id, WS / "ref_k3" / run_id, WS / "ref_k4" / run_id, WS / "ref_k5" / run_id):
        if (d / "metrics.json").exists():
            return d
    raise SystemExit(f"HATA: referans dizini yok: runs/{run_id}, ref_k3/{run_id}, ref_k4/{run_id} veya ref_k5/{run_id} "
                     f"(ws_kod.zip eski sürüm?)")


def ref_npz(run_id):
    """preds_val.npz; ws_kod.zip'te '.npz.paket' adıyla taşınır (Kaggle Dataset iç içe arşivleri açmasın — Y9 ile aynı önlem).
    np.load uzantıya değil içeriğe bakar."""
    d = ref_dizin(run_id)
    for ad in ("preds_val.npz", "preds_val.npz.paket"):
        if (d / ad).exists():
            return d / ad
    raise SystemExit(f"HATA: {d}/preds_val.npz(.paket) yok")


def ref_metrics(run_id):
    return json.loads((ref_dizin(run_id) / "metrics.json").read_text(encoding="utf-8"))


def ref_kayitlar(run_id, n=None):
    """K3 saldiri_sonuclari.jsonl (sira sırasıyla); n verilirse ilk n."""
    satirlar = (ref_dizin(run_id) / "saldiri_sonuclari.jsonl").read_text(encoding="utf-8").splitlines()
    k = [json.loads(s) for s in satirlar if s.strip()]
    assert [r["sira"] for r in k] == list(range(len(k)))
    return k[:n] if n else k


def _agirlik_var(ck):
    return (ck / "config.json").exists() and ((ck / "model.safetensors").exists() or (ck / "pytorch_model.bin").exists())


def ckpt_bul(run_id, sessiz=False):
    """→ (ckpt Path, köken sözlüğü). Köken: run_id (config.json) ve metrics.json sha256'sı referansla aynı olmalı."""
    ref = ref_dizin(run_id)
    ref_sha = sha256_dosya(ref / "metrics.json")
    adaylar = [] if os.environ.get("K4_CKPT_YEREL_ATLA") else [WS / "runs" / run_id / "ckpt"]   # (duman testi kancası)
    kokler = [k for k in os.environ.get("K4_CKPT_KOKLERI", "").split(os.pathsep) if k]
    if Path("/kaggle/input").exists():
        kokler.append("/kaggle/input")
    for kok in kokler:
        adaylar += [Path(p).parent for p in sorted(glob.glob(f"{kok}/**/runs/{run_id}/ckpt/config.json", recursive=True))]
    red = []
    for ck in adaylar:
        if not _agirlik_var(ck):
            continue
        rd = ck.parent
        cfg = json.loads((rd / "config.json").read_text(encoding="utf-8")) if (rd / "config.json").exists() else {}
        m_sha = sha256_dosya(rd / "metrics.json") if (rd / "metrics.json").exists() else None
        koken = {"ckpt": str(ck), "config_run_id": cfg.get("run_id"), "metrics_sha256": m_sha,
                 "ref_metrics_sha256": ref_sha, "metrics_ayni": m_sha == ref_sha,
                 "ref_dizin": str(ref), "agirlik": "model.safetensors" if (ck / "model.safetensors").exists()
                 else "pytorch_model.bin"}
        if cfg.get("run_id") == run_id and m_sha == ref_sha:
            if not sessiz:
                print(f"[k4] ckpt {run_id} → {ck} (config run_id ✓, metrics.json sha ✓)", flush=True)
            return ck, koken
        red.append(koken)
    if run_id in H01_RUNS.values():
        defter = "K4 Oturum B defteri (k4-tur1-B sürümü)"
    elif run_id == H03_RUNS["0"]:
        defter = "K4 Oturum C defteri (k4-tur2-C sürümü)"
    elif run_id in H03_RUNS.values():
        defter = "K4 Oturum D defteri (k4-tur2-D sürümü)"
    else:
        defter = "K3 defteri (k3-baseline sürümü)"
    raise SystemExit(f"HATA: {run_id} checkpoint'i bulunamadı/doğrulanamadı. Kaggle: Add Input → Notebook Output Files → "
                     f"{defter}. Reddedilen adaylar: {red}")


def tokenizer_ozet(ck):
    h = {}
    for ad in ("tokenizer.json", "vocab.txt", "tokenizer_config.json", "special_tokens_map.json"):
        if (Path(ck) / ad).exists():
            h[ad] = sha256_dosya(Path(ck) / ad)
    return h


def val_verisi():
    """6 000 val metni/etiketi; split dosyasındaki sırayla (rakip_kos.veri_hazirla(n_val=0) ile aynı sıra)."""
    import numpy as np
    import pyarrow.parquet as pq
    sp = json.loads(SPLIT.read_text(encoding="utf-8"))
    va = [int(i) for i in sp["val_idx"]]
    assert len(va) == N_VAL
    t = pq.read_table(TRAIN_PARQUET)
    text, lab = t.column("text").to_pylist(), t.column("label").to_pylist()
    return va, [text[i] for i in va], np.array([int(lab[i]) for i in va])


def metin_sozluk():
    import pyarrow.parquet as pq
    t = pq.read_table(TRAIN_PARQUET)
    return t.column("text").to_pylist(), t.column("label").to_pylist()


def ece_nll(logits, y, n_bin=15):
    """K3.5 (k35_hata_analizi.py) ile aynı tanım: 15 eşit genişlikli kutu, ilk kutu kapalı."""
    import numpy as np
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    conf, pred = p.max(1), p.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bin + 1)
    e = 0.0
    for b in range(n_bin):
        m = (conf > edges[b]) & (conf <= edges[b + 1]) if b > 0 else (conf >= edges[b]) & (conf <= edges[b + 1])
        if m.sum():
            e += m.sum() / len(y) * abs(acc[m].mean() - conf[m].mean())
    nll = float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())
    return float(e), nll


def artefakt(t):
    """K3.5 (k35_hata_analizi.py) ile aynı kaynak-şablon artefakt sınıflaması (Z6)."""
    tl = t.lower()
    if "&lt;" in tl or "href" in tl:
        return "html_isaretleme"
    if re.search(r"\((reuters|ap|afp|ap photo)\)|reuters -|\bap -|afp -", tl):
        return "ajans_etiketi"
    return "yok"


def artefakt_aua(kayitlar, metinler):
    """Saldırı kayıtlarından alt küme AuA'ları (Z6, kartlarda zorunlu satır). metinler: idx → metin."""
    out = {}
    for g, ad in (("yok", "artefaktsiz"), ("html_isaretleme", "html"), ("ajans_etiketi", "ajans")):
        sel = [r for r in kayitlar if artefakt(metinler[int(r["idx"])]) == g]
        out[f"val_aua_{ad}"] = (sum(r["sonuc"] == "FailedAttackResult" for r in sel) / len(sel)) if sel else float("nan")
        out[f"val_aua_{ad}_n"] = len(sel)
    return out


def sagkalim(kayitlar):
    import numpy as np
    return np.array([1.0 if r["sonuc"] == "FailedAttackResult" else 0.0 for r in kayitlar])


def eslesmis_bootstrap(fark, B=10000, tohum=2026):
    """Örnek düzeyinde eşleştirilmiş bootstrap (H02 kartı: B=10 000, birim = örnek başı fark). → (ort, ga_alt, ga_ust)."""
    import numpy as np
    fark = np.asarray(fark, dtype=np.float64)
    rng = np.random.default_rng(tohum)
    n = len(fark)
    ort = np.empty(B)
    for b in range(0, B, 1000):
        k = min(1000, B - b)
        ort[b:b + k] = fark[rng.integers(0, n, size=(k, n))].mean(1)
    return float(fark.mean()), float(np.quantile(ort, 0.025)), float(np.quantile(ort, 0.975))


def son_tarih_denetle(tahmini_dk, ad):
    st = float(os.environ.get("K3_SON_TARIH", "0") or 0)
    if st and tahmini_dk and time.time() + tahmini_dk * 60 * 1.15 > st:
        print(f"[{ad}] DUR rc=75: son tarihe {(st - time.time()) / 60:.0f} dk var, koşum ~{tahmini_dk:.0f} dk (×1.15) → ERTELENDİ",
              flush=True)
        sys.exit(75)


class GpuBellek:
    """rakip_kos.GpuBellek sarmalayıcısı (nvidia-smi yoksa sessiz)."""
    def __init__(self, cihaz):
        self.gb = None
        import shutil
        if cihaz == "cuda" and shutil.which("nvidia-smi"):
            sys.path.insert(0, str(WS / "scripts"))
            import rakip_kos
            self.gb = rakip_kos.GpuBellek()
            self.gb.start()

    def bitir(self, m):
        if self.gb:
            self.gb.dur_.set()
            for i, v in sorted(self.gb.tepe.items()):
                m[f"gpu_tepe_bellek_mib_gpu{i}"] = v
        return m


def cihaz_str(cihaz):
    import platform
    import torch
    if cihaz == "cuda":
        return f"cuda x{torch.cuda.device_count()} / {torch.cuda.get_device_name(0)}"
    return f"cpu / {platform.processor() or platform.machine()}"


# ───────────────────────── CLI: ckpt-dogrula ─────────────────────────
def ckpt_dogrula(a):
    import numpy as np
    import torch
    t0 = time.time()
    out = Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.cihaz == "cuda" and not torch.cuda.is_available():
        print("[k4] HATA: CUDA istendi ama yok (sessiz CPU düşüşü yasak)")
        return 97
    os.environ.setdefault("USE_TF", "0")
    sys.path.insert(0, str(WS / "scripts"))
    import rakip_kos
    ck, koken = ckpt_bul(a.run)
    ref = ref_dizin(a.run)
    rm = ref_metrics(a.run)
    pz = np.load(ref_npz(a.run))
    va, metin, y = val_verisi()
    if not (np.array_equal(pz["idx"], np.array(va)) and np.array_equal(pz["label"], y)):
        print("[k4] HATA: referans preds_val.npz idx/etiket sırası val ile aynı değil")
        return 2
    fp16 = bool(a.fp16) and a.cihaz == "cuda"
    lg = rakip_kos.val_tahmin(ck, metin, a.cihaz, a.max_len, fp16)     # K3 köprüsüyle AYNI fonksiyon
    pred = lg.argmax(1)
    n_dogru = int((pred == y).sum())
    n_kopru = int(round(rm["val_accuracy_kopru"] * N_VAL))
    n_trainer = int(round(rm["val_accuracy"] * N_VAL))
    uyum = float((pred == pz["pred"]).mean())
    maks_fark = float(np.abs(lg - pz["logits"]).max())
    ok = abs(n_dogru - n_kopru) <= 1 and abs(n_dogru - n_trainer) <= 1 and uyum >= 0.999
    ece, nll = ece_nll(lg, y)
    m = {"val_accuracy": n_dogru / N_VAL, "ckpt_n_dogru": n_dogru, "ckpt_ref_n_dogru_kopru": n_kopru,
         "ckpt_ref_n_dogru_trainer": n_trainer, "ckpt_fark_kopru_ornek": n_dogru - n_kopru,
         "ckpt_fark_trainer_ornek": n_dogru - n_trainer, "ckpt_pred_uyum": uyum, "ckpt_logit_maks_fark": maks_fark,
         "ckpt_dogrulandi": int(ok), "ckpt_metrics_sha_ayni": int(koken["metrics_ayni"]),
         "val_ece": ece, "val_nll": nll, "egitim_sure_sn": 0.0, "dogrulama_sure_sn": round(time.time() - t0, 1),
         "param_sayisi": int(rm.get("param_sayisi", 0)), "m4_testsiz": 1, "cihaz": cihaz_str(a.cihaz), "fp16": int(fp16),
         "ckpt_kok": koken["ckpt"], "k3_run_id": a.run,
         "alt_grup": {f"sinif_{c}_{SINIF_AD[c]}": float((pred[y == c] == c).mean()) for c in range(4)}}
    atomik_json(out, m)
    atomik_json(out.parent / "ckpt_koken.json", {**koken, "tokenizer_sha256": tokenizer_ozet(ck)})
    print(f"[k4] ckpt-dogrula {a.run}: n_dogru={n_dogru} (K3 köprü {n_kopru}, trainer {n_trainer}) uyum={uyum:.5f} "
          f"maks|Δlogit|={maks_fark:.2e} → {'GEÇTİ' if ok else 'TUTMADI → DUR'}", flush=True)
    return 0 if ok else 2


def ckpt_liste(_a):
    for s, r in [*REF_RUNS.items(), *(("H01-" + k, v) for k, v in H01_RUNS.items()),
                 *(("H03-" + k, v) for k, v in H03_RUNS.items())]:
        try:
            ck, k = ckpt_bul(r, sessiz=True)
            print(f"s{s} {r}: {ck} metrics_ayni={k['metrics_ayni']} tokenizer={list(tokenizer_ozet(ck))}")
        except SystemExit as e:
            print(f"s{s} {r}: YOK — {str(e)[:160]}")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("ckpt-dogrula")
    d.add_argument("--run", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--cihaz", choices=["cuda", "cpu"], default="cuda")
    d.add_argument("--fp16", type=int, default=1)
    d.add_argument("--max-len", type=int, default=128)
    sp.add_parser("ckpt-liste")
    a = p.parse_args()
    return {"ckpt-dogrula": ckpt_dogrula, "ckpt-liste": ckpt_liste}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
