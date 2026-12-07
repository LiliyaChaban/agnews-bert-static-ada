#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_freelb.py — H03 başlatıcısı: rakip betiği run_classification.py'yi (v4.57.6, sha256 denetimli, DEĞİŞTİRİLMEDEN) aynı
süreçte `runpy` ile koşar; öncesinde `transformers.Trainer` adı FreeLBTrainer'a bağlanır. Betik `from transformers import
(..., Trainer, ...)` satırını import anında çözdüğü için `trainer = Trainer(...)` alt sınıfı kurar. FreeLB parametreleri ortam
değişkeniyle gelir (freelb_trainer.py); FREELB_K=0 (veya yok) iken alt sınıf ebeveyn training_step'i aynen çağırır.

  python varyantlar/H03_freelb/run_freelb.py <run_classification.py argümanları — rakip_kos.py'nin kurduğu komutun aynısı>
"""
import hashlib
import runpy
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
BETIK = WS / "rakip" / "transformers" / "examples" / "pytorch" / "text-classification" / "run_classification.py"
BETIK_SHA = "489c1ebd5bb503d15a749e04627c2bcf987cb4803d21c3d6506f67f804dada14"   # = rakip_kos.RAKIP_BETIK_SHA
RAKIP_ADLAR = ["AutoConfig", "AutoModelForSequenceClassification", "AutoTokenizer", "DataCollatorWithPadding",
               "EvalPrediction", "HfArgumentParser", "Trainer", "TrainingArguments", "default_data_collator", "set_seed"]


def main():
    sha = hashlib.sha256(BETIK.read_bytes()).hexdigest()
    if sha != BETIK_SHA:
        print(f"[run_freelb] DUR: run_classification.py sha256 {sha[:16]}… ≠ pin {BETIK_SHA[:16]}… (R2)", flush=True)
        return 2
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import importlib
    import transformers  # noqa: F401
    # transformers 4.57 _LazyModule: tembel bir adın ilk erişimi sys.modules["transformers"]'i YENİ bir modül nesnesiyle
    # değiştirebiliyor (sınıf kimlikleri korunur). Bu yüzden (1) rakip betiğin import ettiği bütün adlar ÖNCE yüklenir,
    # (2) yama sys.modules'taki GÜNCEL nesnelere yapılır, (3) betiğin kendi import biçimiyle doğrulanır (YAMALAR.md Y13).
    for ad in RAKIP_ADLAR:
        getattr(sys.modules["transformers"], ad)
    import transformers.trainer_utils, transformers.utils, transformers.utils.versions  # noqa: E401,F401
    from freelb_trainer import FreeLBTrainer
    ebeveyn = sys.modules["transformers.trainer"].Trainer
    if FreeLBTrainer.__mro__[1] is not ebeveyn:
        print("[run_freelb] DUR: FreeLBTrainer'ın tabanı güncel transformers.trainer.Trainer değil", flush=True)
        return 2
    sys.modules["transformers"].Trainer = FreeLBTrainer
    sys.modules["transformers.trainer"].Trainer = FreeLBTrainer
    T = getattr(importlib.import_module("transformers"), "Trainer")
    exec("from transformers import Trainer as _T", (g := {}))
    if not (T is FreeLBTrainer and g["_T"] is FreeLBTrainer):
        print(f"[run_freelb] DUR: yama tutmadı (from transformers import Trainer → {g['_T']})", flush=True)
        return 2
    sys.argv = [str(BETIK)] + sys.argv[1:]
    print(f"[run_freelb] transformers {sys.modules['transformers'].__version__}: Trainer → FreeLBTrainer (doğrulandı); "
          f"rakip betik {BETIK.name} sha256 ✓", flush=True)
    runpy.run_path(str(BETIK), run_name="__main__")
    if FreeLBTrainer.ornek_sayisi < 1:
        print("[run_freelb] DUR rc=2: rakip betik FreeLBTrainer KURMADI (yama etkisiz) → koşum geçersiz", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
