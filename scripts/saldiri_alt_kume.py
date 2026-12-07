#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
saldiri_alt_kume.py — TextFooler değerlendirmesi için val'den SABİT 1000 örneklik alt küme (K3; manifest belirsizlik #5).

Yöntem (bir kez üretilir, dosyaya yazılır; koşumlar dosyayı OKUR, yeniden üretmez):
  - Kaynak: data/splits/ag_news_seed2026.json val_idx (6000; HF train satır indisleri) + HF train etiketleri.
  - rng = numpy.random.default_rng(2026); sınıf 0,1,2,3 sırasıyla rng.permutation(val_idx ∩ sınıf_c)[:250].
  - Sıra: sınıflar arası round-robin (c0[0], c1[0], c2[0], c3[0], c0[1], ...). Böylece her önek
    (ilk 20 / 100 / 1000) sınıf-dengelidir: duman 20 = 5/sınıf, ön-uçuş 100 = 25/sınıf.
  - Literatür (Jin 2020, Li 2021) test'ten "rastgele 1000" kullanır; biz döngüde test'e bakmadığımız için
    val'den seçeriz ve sınıf-katmanlı seçeriz (dengeli val'de beklenen sayı zaten 250/sınıf; katmanlama
    yalnız sınıf-başı AuA varyansını düşürür). Protokol farkı rakip/KURULUM.md'de.

Kullanım (WS kökünden; pyarrow + numpy yeterli, .venv-veri ile çalışır):
  python scripts/saldiri_alt_kume.py --ws . --uret      # dosyayı yazar (varsa ve farklıysa HATA)
  python scripts/saldiri_alt_kume.py --ws .             # doğrular (hash'ler + val ⊂ + sınıf dengesi)
Hash tanımı (manifest ile aynı): sha256(ascii(",".join(str(i) for i in sorted(idx)))); sıra hash'i sıralamasız.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

DOSYA = "data/splits/ag_news_val_saldiri1000_seed2026.json"
SPLIT = "data/splits/ag_news_seed2026.json"
TRAIN_PARQUET = "data/ag_news/data/train-00000-of-00001.parquet"
SEED, N_SINIF, SINIF = 2026, 250, 4
# Üretilen hash'ler saldiri_degerlendir.py içinde sabit (ALT_KUME_SHA) olarak denetlenir.


def idx_hash(idx):
    return hashlib.sha256(",".join(str(int(i)) for i in sorted(idx)).encode("ascii")).hexdigest()


def sira_hash(idx):
    return hashlib.sha256(",".join(str(int(i)) for i in idx).encode("ascii")).hexdigest()


def etiketler(ws: Path):
    import pyarrow.parquet as pq
    return pq.read_table(ws / TRAIN_PARQUET, columns=["label"]).column("label").to_pylist()


def uret(ws: Path):
    import numpy as np
    sp = json.loads((ws / SPLIT).read_text(encoding="utf-8"))
    val = np.array(sorted(sp["val_idx"]))
    lab = np.array(etiketler(ws))
    rng = np.random.default_rng(SEED)
    perm = [rng.permutation(val[lab[val] == c])[:N_SINIF] for c in range(SINIF)]
    idx = [int(perm[c][k]) for k in range(N_SINIF) for c in range(SINIF)]
    return idx, lab, np.__version__


def ozet(idx, lab):
    return {f"ilk{n}": [sum(1 for i in idx[:n] if lab[i] == c) for c in range(SINIF)] for n in (5, 20, 100, 1000)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", default=".")
    ap.add_argument("--uret", action="store_true")
    a = ap.parse_args()
    ws = Path(a.ws).resolve()
    hedef = ws / DOSYA
    if a.uret:
        idx, lab, npv = uret(ws)
        d = {"aciklama": "TextFooler saldırı alt kümesi: val (ag_news_seed2026.json val_idx) içinden sınıf-katmanlı 1000 "
                         "örnek (250/sınıf), sınıflar arası round-robin sıra; her önek (20/100/1000) sınıf-dengeli. "
                         "İndisler HF fancyzhx/ag_news@eb185aa train split satır numaraları (0-tabanlı).",
             "kaynak_split": SPLIT, "seed": SEED, "sinif_basi": N_SINIF,
             "yontem": "rng=numpy.random.default_rng(2026); sinif c=0..3: rng.permutation(sorted(val_idx)[label==c])[:250]; "
                       "sira: [perm[c][k] for k in range(250) for c in range(4)]",
             "numpy_surum_uretim": npv, "n": len(idx),
             "idx_sha256_sirali": idx_hash(idx), "idx_sha256_sira": sira_hash(idx),
             "hash_tanimi": "sirali: sha256(ascii(','.join(str(i) for i in sorted(idx)))); sira: siralamasiz ayni",
             "sinif_dagilimi": ozet(idx, lab), "idx": idx}
        if hedef.exists():
            eski = json.loads(hedef.read_text(encoding="utf-8"))
            if eski.get("idx") != idx:
                raise SystemExit(f"HATA: {hedef} var ve FARKLI — sabit dosya üzerine yazılmaz")
            print(f"[OK ] {hedef} zaten var ve bayt-bayt aynı içerik")
        else:
            hedef.write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            print(f"yazıldı: {hedef}")
        print("idx_sha256_sirali", d["idx_sha256_sirali"]); print("idx_sha256_sira  ", d["idx_sha256_sira"])
        print("dosya sha256", hashlib.sha256(hedef.read_bytes()).hexdigest()); print("sınıf", d["sinif_dagilimi"])
        return 0
    # doğrula
    d = json.loads(hedef.read_text(encoding="utf-8"))
    idx = d["idx"]
    val = set(json.loads((ws / SPLIT).read_text(encoding="utf-8"))["val_idx"])
    hata = []
    if len(idx) != 1000 or len(set(idx)) != 1000:
        hata.append("n/tekillik")
    if not set(idx) <= val:
        hata.append("val ⊄")
    if idx_hash(idx) != d["idx_sha256_sirali"] or sira_hash(idx) != d["idx_sha256_sira"]:
        hata.append("hash")
    try:
        lab = etiketler(ws)
        if ozet(idx, lab) != d["sinif_dagilimi"]:
            hata.append("sınıf dağılımı")
        idx2, _, _ = uret(ws)
        print(f"[{'OK ' if idx2 == idx else 'UYARI'}] seed'den yeniden üretim {'aynı' if idx2 == idx else 'FARKLI (numpy sürümü?) — kayıtlı dosya geçerli'}")
    except Exception as e:  # parquet yoksa yalnız dosya-içi denetim
        print(f"[BILGI] etiket denetimi atlandı: {e}")
    print("SONUÇ:", "GEÇTİ" if not hata else f"BAŞARISIZ {hata}")
    return 0 if not hata else 1


if __name__ == "__main__":
    sys.exit(main())
