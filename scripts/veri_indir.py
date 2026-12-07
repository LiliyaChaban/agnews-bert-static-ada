"""AG News'i HF Hub'dan pinli revizyonla programatik indirir (K2 / V1).

Kullanım (WS kökünden):
    HF_HOME=data/hf_cache python scripts/veri_indir.py --ws .

- train  -> data/ag_news/data/train-00000-of-00001.parquet
- test   -> data/test_locked/ag_news/data/test-00000-of-00001.parquet   (KİLİTLİ; yalnız istatistik + nihai değerlendirme)
- tokenizer (bert-base-uncased, yalnız uzunluk ölçümü için) -> data/tokenizer/bert-base-uncased/tokenizer.json
Her dosyanın SHA256'sı HF LFS kaydındaki resmî oid ile karşılaştırılır.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = "fancyzhx/ag_news"
REV = "eb185aade064a813bc0b7f42de02595523103ca4"  # HF dataset commit (lastModified 2024-03-07)
FILES = {
    "train": ("data/train-00000-of-00001.parquet", "ag_news",
              "fc508d6d9868594e3da960a8cfeb63ab5a4746598b93428c224397080c1f52ee", 18585438),
    "test": ("data/test-00000-of-00001.parquet", "test_locked/ag_news",
             "71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb", 1234829),
}
TOK_REPO = "google-bert/bert-base-uncased"
TOK_REV = "86b5e0934494bd15c9632b12f734a8a67f723594"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", default=".")
    ap.add_argument("--tokenizer", action="store_true", help="bert-base-uncased tokenizer.json da indir")
    a = ap.parse_args()
    ws = Path(a.ws).resolve()
    os.environ.setdefault("HF_HOME", str(ws / "data" / "hf_cache"))
    from huggingface_hub import hf_hub_download

    ok = True
    out = {}
    for split, (fn, sub, official, size) in FILES.items():
        p = hf_hub_download(REPO, fn, repo_type="dataset", revision=REV, local_dir=ws / "data" / sub)
        s = sha256(p)
        n = os.path.getsize(p)
        match = (s == official and n == size)
        ok &= match
        out[split] = {"path": str(Path(p).relative_to(ws)).replace("\\", "/"), "sha256": s,
                      "sha256_resmi": official, "bytes": n, "eslesme": match}
        print(f"{split}: {p} {n} B sha256={s} resmi_eslesme={match}")
    if a.tokenizer:
        p = hf_hub_download(TOK_REPO, "tokenizer.json", revision=TOK_REV,
                            local_dir=ws / "data" / "tokenizer" / "bert-base-uncased")
        out["tokenizer"] = {"path": str(Path(p).relative_to(ws)).replace("\\", "/"),
                            "sha256": sha256(p), "bytes": os.path.getsize(p), "repo": TOK_REPO, "rev": TOK_REV}
        print(f"tokenizer: {p} sha256={out['tokenizer']['sha256']}")
    print(json.dumps(out, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
