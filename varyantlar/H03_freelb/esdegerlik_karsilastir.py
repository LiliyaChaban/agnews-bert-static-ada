#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""esdegerlik_karsilastir.py — iki koşum dizinini (ebeveyn rakip_kos.py ↔ H03 kos.py --freelb-k 0) karşılaştırır:
preds_val.npz (idx/label/logits/pred BİT-AYNI), trainer_state log_history (zaman alanları hariç), egri_val.csv (zaman hariç),
saldiri_sonuclari.jsonl (sure_sn hariç), metrics.json (zaman/süre/yol ve h03 ek anahtarları hariç ortak anahtarlar),
rakip komutu (betik yolu hariç argümanlar aynı). Çıkış 0 = eşdeğer.
  python varyantlar/H03_freelb/esdegerlik_karsilastir.py runs/<ebeveyn> runs/<k0> [--out f.json]"""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ZAMAN = ("sure", "zaman", "runtime", "per_second", "duvar", "hazirlik", "ornek_basi", "_sn")


def zamanli(k):
    return any(z in k for z in ZAMAN)


def main():
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    r = {"ebeveyn": a.name, "k0": b.name}
    pa, pb = np.load(a / "preds_val.npz"), np.load(b / "preds_val.npz")
    r["preds_val_bit_ayni"] = int(all(np.array_equal(pa[k], pb[k]) for k in ("idx", "label", "logits", "pred")))
    r["logit_maks_fark"] = float(np.abs(pa["logits"] - pb["logits"]).max())
    ha = json.loads((a / "rakip_cikti" / "trainer_state.json").read_text(encoding="utf-8"))["log_history"]
    hb = json.loads((b / "rakip_cikti" / "trainer_state.json").read_text(encoding="utf-8"))["log_history"]
    temiz = lambda h: [{k: v for k, v in x.items() if not zamanli(k)} for x in h]  # noqa: E731
    r["log_history_ayni"] = int(temiz(ha) == temiz(hb))
    r["log_history_n"] = len(ha)
    ka = [json.loads(s) for s in (a / "saldiri_sonuclari.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    kb = [json.loads(s) for s in (b / "saldiri_sonuclari.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    r["saldiri_kayit_ayni"] = int([{k: v for k, v in x.items() if k != "sure_sn"} for x in ka]
                                  == [{k: v for k, v in x.items() if k != "sure_sn"} for x in kb])
    ma, mb = (json.loads((d / "metrics.json").read_text(encoding="utf-8")) for d in (a, b))
    ortak = [k for k in ma if k in mb and not zamanli(k) and k not in ("cihaz",)]
    fark = {k: (ma[k], mb[k]) for k in ortak if ma[k] != mb[k]}
    r["metrics_ortak_n"], r["metrics_fark"] = len(ortak), fark
    r["metrics_ebeveynde_olup_k0da_olmayan"] = [k for k in ma if k not in mb]
    ca, cb = (json.loads((d / "kopru_config.json").read_text(encoding="utf-8")) for d in (a, b))
    r["komut_betik"] = [ca["komut"][1], cb["komut"][1]]
    norm = lambda c, d: [x.replace(str(d.resolve()), "{RUN_DIR}") for x in c["komut"][2:]]  # noqa: E731
    r["komut_argumanlar_ayni"] = int(norm(ca, a) == norm(cb, b))   # betik yolu ve run dizini dışında bayt-aynı
    r["egitim_dosyasi_ayni"] = int(ca["train_dosya_sha256"] == cb["train_dosya_sha256"] and ca["val_dosya_sha256"] == cb["val_dosya_sha256"])
    ist = b / "freelb_istatistik.json"
    r["k0_freelb_istatistik"] = json.loads(ist.read_text(encoding="utf-8")) if ist.exists() else None
    r["esdeger"] = int(r["preds_val_bit_ayni"] and r["log_history_ayni"] and r["saldiri_kayit_ayni"] and not fark
                       and r["komut_argumanlar_ayni"] and r["egitim_dosyasi_ayni"] and r["k0_freelb_istatistik"] is not None
                       and r["k0_freelb_istatistik"]["alt_sinif"] == "FreeLBTrainer")
    txt = json.dumps(r, ensure_ascii=False, indent=1)
    print(txt)
    if out:
        Path(out).write_text(txt, encoding="utf-8")
    return 0 if r["esdeger"] else 1


if __name__ == "__main__":
    sys.exit(main())
