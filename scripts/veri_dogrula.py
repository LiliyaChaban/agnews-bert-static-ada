"""AG News veri doğrulama — yerel / Kaggle / Colab'da aynı denetimi koşar (K2, V2/V3).

Kullanım:
  # WS düzeninde (veri_indir.py sonrası):
  python scripts/veri_dogrula.py --ws .
  # Kaggle/Colab: parquet'leri HF'den aynı revizyonla indir + doğrula
  python scripts/veri_dogrula.py --ws . --indir
  # Kaggle: datasets.load_dataset(revision=...) ile yüklenen içeriği doğrula (dosya biçiminden bağımsız)
  python scripts/veri_dogrula.py --ws . --datasets
  # Ek: split'i seed'den yeniden üretip kayıtlı dosyayla karşılaştır (bilgi amaçlı; numpy sürümüne bağlı)
  python scripts/veri_dogrula.py --ws . --yeniden-uret
  # K5 (YAMALAR.md Y18): Kaggle K5 oturumunda test parquet'i oturum başında İNDİRİLMEZ; yalnız train (test, aşama 1 kapısından
  # sonra scripts/k5_test_olc.py kilit-ac ile, kilit açma kaydı doğrulanınca iner). Varsayılan "train,test" = önceki davranış.
  python scripts/veri_dogrula.py --ws . --indir --bolumler train

Gereken: pyarrow (veya --datasets için `datasets`), numpy. Çıkış kodu 0 = tüm denetimler geçti, 1 = hata.
Koşumlar split'i ASLA yeniden üretmez; data/splits/ag_news_seed2026.json dosyasını okur.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = "fancyzhx/ag_news"
REV = "eb185aade064a813bc0b7f42de02595523103ca4"
BEKLENEN = {
    "train": {"hf_path": "data/train-00000-of-00001.parquet", "yerel": "data/ag_news/data/train-00000-of-00001.parquet",
              "sha256": "fc508d6d9868594e3da960a8cfeb63ab5a4746598b93428c224397080c1f52ee", "bytes": 18585438,
              "n": 120000, "sinif": [30000, 30000, 30000, 30000],
              "icerik_sha256": "972a3fe594047be7b9c8e166dc6865cfbb63fd93384ee2c43dd382b5714335d2"},
    "test": {"hf_path": "data/test-00000-of-00001.parquet", "yerel": "data/test_locked/ag_news/data/test-00000-of-00001.parquet",
             "sha256": "71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb", "bytes": 1234829,
             "n": 7600, "sinif": [1900, 1900, 1900, 1900],
             "icerik_sha256": "8e15073022edc0b748e5720f5ad6026817b5734ab18475aa2887c95aeae499ad"},
}
SPLIT = {"dosya": "data/splits/ag_news_seed2026.json", "seed": 2026, "val_per_class": 1500,
         "n_train": 114000, "n_val": 6000,
         "train_idx_sha256": "6cf5f453b24b13a4c6825d45d62d6e0660f4ad4fd3ace7f17ee403610096d4d4",
         "val_idx_sha256": "a38ab134ecbb0e2f7547969d81a0a0163d6bd9514bc5c8da4c1fa343f5d52f0a"}
TEMIZ = {"dosya": "data/splits/ag_news_test_temiz_idx.json", "n": 7550,
         "sha256": "6cf6f5d86f2cad8723a869717bbf4638749ccc2b9495fc45c8b55c48b0bfb028"}

HATA = []


def kontrol(ad, kosul, detay=""):
    print(f"[{'OK ' if kosul else 'HATA'}] {ad} {detay}")
    if not kosul:
        HATA.append(ad)


def sha256_dosya(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def idx_hash(idx):
    return hashlib.sha256(",".join(str(int(i)) for i in sorted(idx)).encode("ascii")).hexdigest()


def icerik_hash(texts, labels):
    """Satır sırasıyla sha256( '<label>\\t<text>\\n' ... ) — parquet/Arrow/CSV biçiminden bağımsız."""
    h = hashlib.sha256()
    for t, l in zip(texts, labels):
        h.update(f"{int(l)}\t{t}\n".encode("utf-8"))
    return h.hexdigest()


def yukle_parquet(p):
    import pyarrow.parquet as pq
    t = pq.read_table(p)
    return t.column("text").to_pylist(), t.column("label").to_pylist()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", default=".")
    ap.add_argument("--indir", action="store_true", help="parquet'leri HF'den pinli revizyonla indir")
    ap.add_argument("--datasets", action="store_true", help="datasets.load_dataset(revision=REV) içeriğini doğrula")
    ap.add_argument("--yeniden-uret", action="store_true", help="split'i seed'den yeniden üretip karşılaştır")
    ap.add_argument("--bolumler", default="train,test",
                    help="K5 (Y18): denetlenecek/indirilecek bölümler; vars. 'train,test' (önceki davranış). K5 oturumu: 'train'")
    a = ap.parse_args()
    bolumler = [b.strip() for b in a.bolumler.split(",") if b.strip()]
    if not bolumler or any(b not in BEKLENEN for b in bolumler) or "train" not in bolumler:
        raise SystemExit(f"HATA: --bolumler {a.bolumler!r} (train zorunlu; train,test)")
    if a.datasets and bolumler != ["train", "test"]:
        raise SystemExit("HATA: --datasets yalnız varsayılan bölümlerle (load_dataset iki bölümü birlikte yükler)")
    ws = Path(a.ws).resolve()
    os.environ.setdefault("HF_HOME", str(ws / "data" / "hf_cache"))

    veri = {}
    if a.datasets:
        from datasets import load_dataset
        ds = load_dataset(REPO, revision=REV)
        for s in ("train", "test"):
            veri[s] = (ds[s]["text"], ds[s]["label"])
            print(f"{s}: datasets.load_dataset({REPO}, revision={REV[:12]}) -> {len(ds[s])} satır")
    else:
        for s, b in BEKLENEN.items():
            if s not in bolumler:
                print(f"[BILGI] {s} bölümü bu çağrıda denetlenmiyor/indirilmiyor (--bolumler {a.bolumler})")
                continue
            p = ws / b["yerel"]
            if a.indir:
                from huggingface_hub import hf_hub_download
                sub = "ag_news" if s == "train" else "test_locked/ag_news"
                p = Path(hf_hub_download(REPO, b["hf_path"], repo_type="dataset", revision=REV,
                                         local_dir=ws / "data" / sub))
            kontrol(f"{s} dosya var", p.exists(), str(p))
            if not p.exists():
                continue
            kontrol(f"{s} boyut", p.stat().st_size == b["bytes"], f"{p.stat().st_size} B")
            kontrol(f"{s} sha256 (HF LFS resmî)", sha256_dosya(p) == b["sha256"], b["sha256"][:16] + "…")
            veri[s] = yukle_parquet(p)

    for s, (texts, labels) in veri.items():
        b = BEKLENEN[s]
        kontrol(f"{s} satır sayısı", len(texts) == b["n"], str(len(texts)))
        sinif = [sum(1 for l in labels if l == k) for k in range(4)]
        kontrol(f"{s} sınıf dağılımı", sinif == b["sinif"], str(sinif))
        if not b["icerik_sha256"].startswith("@"):
            ih = icerik_hash(texts, labels)
            kontrol(f"{s} içerik sha256", ih == b["icerik_sha256"], ih[:16] + "…")
        else:
            print(f"[BILGI] {s} içerik sha256 = {icerik_hash(texts, labels)}")

    # split dosyası
    sp = ws / SPLIT["dosya"]
    kontrol("split dosyası var", sp.exists(), str(sp))
    if sp.exists():
        d = json.loads(sp.read_text(encoding="utf-8"))
        tr, va = d["train_idx"], d["val_idx"]
        kontrol("split seed", d["seed"] == SPLIT["seed"], str(d["seed"]))
        kontrol("n_train / n_val", (len(tr), len(va)) == (SPLIT["n_train"], SPLIT["n_val"]), f"{len(tr)}/{len(va)}")
        kontrol("train_idx sha256", idx_hash(tr) == SPLIT["train_idx_sha256"], SPLIT["train_idx_sha256"][:16] + "…")
        kontrol("val_idx sha256", idx_hash(va) == SPLIT["val_idx_sha256"], SPLIT["val_idx_sha256"][:16] + "…")
        kontrol("train∩val = ∅", not (set(tr) & set(va)))
        kontrol("train∪val = HF train (0..119999)", set(tr) | set(va) == set(range(120000)))
        if "train" in veri:
            lab = veri["train"][1]
            vs = [sum(1 for i in va if lab[i] == k) for k in range(4)]
            kontrol("val sınıf başına 1500", vs == [1500] * 4, str(vs))
        if a.yeniden_uret and "train" in veri:
            import numpy as np
            lab = np.array(veri["train"][1])
            rng = np.random.default_rng(SPLIT["seed"])
            v = []
            for k in range(4):
                v.extend(rng.permutation(np.flatnonzero(lab == k))[:SPLIT["val_per_class"]].tolist())
            esit = idx_hash(v) == SPLIT["val_idx_sha256"]
            print(f"[{'OK ' if esit else 'UYARI'}] seed'den yeniden üretim (numpy {np.__version__}) "
                  f"{'kayıtlı split ile aynı' if esit else 'FARKLI — kayıtlı dosyayı kullanın'}")

    tp = ws / TEMIZ["dosya"]
    if tp.exists():
        d = json.loads(tp.read_text(encoding="utf-8"))
        kontrol("temiz-test idx sha256", idx_hash(d["test_idx"]) == TEMIZ["sha256"] and len(d["test_idx"]) == TEMIZ["n"],
                f"n={len(d['test_idx'])}")
    else:
        print(f"[BILGI] {TEMIZ['dosya']} yok (opsiyonel)")

    print("SONUÇ:", "GEÇTİ" if not HATA else f"BAŞARISIZ ({len(HATA)}): {HATA}")
    sys.exit(0 if not HATA else 1)


if __name__ == "__main__":
    main()
