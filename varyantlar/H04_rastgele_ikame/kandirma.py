#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
kandirma.py — H04 kart uygulama notu 4 (tanı, üretimde KULLANILMAZ): B s0 checkpoint'inin (K3 baseline s0,
20261014-175107_baseline_s0; k4_ortak.ckpt_bul köken denetimli) H04 ve H01 ADA metinleri ile aynı kaynakların özgün metinleri
üzerinde ileri geçişi (rakip_kos.val_tahmin — K3 köprüsüyle aynı fonksiyon/sayısal rejim: fp16, len 128, bs 128).
  kandirma_orani_* = tahmin ≠ özgün etiket oranı; kayip_ort_* = ortalama çapraz entropi (özgün etiket).
Ön-kayıtlı beklenti (kart uygulama notu 5): H04 kandırma oranı ∈ [0.03, 0.40] (öngörü 0.05 … 0.35); H01'de tanım gereği ≈ 1.0
(saldırı B s0'a karşı başarılıydı; sayısal rejim farkı payı → ≥ 0.95 yol sağlaması); özgün metinlerde doğru oranı ≥ 0.95
(saldırılan örnekler başlangıçta doğru sınıflanıyordu). Tutmazsa rc=2 (kuyruk aşama kapısı).

  python varyantlar/H04_rastgele_ikame/kandirma.py --out {RUN_DIR}/metrics.json
  (CPU duman: --run <tiny run> --cihaz cpu --n 40 --aralik 0,1 --h01-alt 0 --ozgun-alt 0)
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
import k4_ortak as K  # noqa: E402

VAR = WS / "varyantlar" / "H04_rastgele_ikame"
H01_ADA = WS / "varyantlar" / "H01_ada10" / "ada_ornekleri.jsonl"


def oku(p):
    return [json.loads(s) for s in Path(p).read_text(encoding="utf-8").splitlines() if s.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default=K.REF_RUNS["0"])
    p.add_argument("--out", required=True)
    p.add_argument("--ada-dosya", default=str(VAR / "ada_ornekleri.jsonl"))
    p.add_argument("--n", type=int, default=0, help="0 = tüm satırlar")
    p.add_argument("--cihaz", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--fp16", type=int, default=1)
    p.add_argument("--aralik", default="0.03,0.40", help="H04 kandırma oranı ön-kayıtlı aralığı")
    p.add_argument("--h01-alt", type=float, default=0.95)
    p.add_argument("--ozgun-alt", type=float, default=0.95)
    p.add_argument("--yalniz-tani", type=int, default=0,
                   help="1 = aralık dışı sonucu kaydet (kandirma_beklenti_ok=0) ama rc=0 dön; kart §E.4 'yalnız tanı' (tur3-h04-v2, Y23)")
    a = p.parse_args()
    t0 = time.time()
    out = Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import torch
    if a.cihaz == "cuda" and not torch.cuda.is_available():
        print("[h04-kandirma] HATA: CUDA istendi ama yok (sessiz CPU düşüşü yasak)")
        return 97
    import os
    os.environ.setdefault("USE_TF", "0")
    import rakip_kos as RK
    ck, koken = K.ckpt_bul(a.run)
    h04, h01 = oku(a.ada_dosya), oku(H01_ADA)
    if a.n:
        h04, h01 = h04[:a.n], h01[:a.n]
    assert [x["kaynak_idx"] for x in h04] == [x["kaynak_idx"] for x in h01], "H04/H01 satırları hizalı değil"
    metin, _ = K.metin_sozluk()
    y = np.array([int(x["label"]) for x in h01])
    fp16 = bool(a.fp16) and a.cihaz == "cuda"
    m = {}
    for ad, metinler in (("h04", [x["text"] for x in h04]), ("h01", [x["text"] for x in h01]),
                         ("ozgun", [metin[int(x["kaynak_idx"])] for x in h01])):
        lg = RK.val_tahmin(ck, metinler, a.cihaz, 128, fp16).astype(np.float64)
        z = lg - lg.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        kayip = -lp[np.arange(len(y)), y]
        hata = lg.argmax(1) != y
        m[f"kandirma_orani_{ad}"] = float(hata.mean())
        m[f"kayip_ort_{ad}"] = float(kayip.mean())
        for c in range(4):
            m[f"kandirma_orani_{ad}_sinif_{c}"] = float(hata[y == c].mean()) if (y == c).any() else float("nan")
    m["ozgun_dogru_oran"] = 1.0 - m.pop("kandirma_orani_ozgun")
    alt, ust = (float(v) for v in a.aralik.split(","))
    ok = (alt <= m["kandirma_orani_h04"] <= ust and m["kandirma_orani_h01"] >= a.h01_alt and m["ozgun_dogru_oran"] >= a.ozgun_alt)
    m.update({"kandirma_n": len(y), "kandirma_aralik_alt": alt, "kandirma_aralik_ust": ust, "kandirma_beklenti_ok": int(ok),
              "kandirma_kaynak_run": a.run, "kandirma_tani_modu": int(a.yalniz_tani), "ckpt_metrics_sha_ayni": int(koken["metrics_ayni"]), "egitim_sure_sn": 0.0,
              "sure_sn": round(time.time() - t0, 1), "param_sayisi": int(K.ref_metrics(a.run).get("param_sayisi", 0)),
              "m4_testsiz": 1, "cihaz": K.cihaz_str(a.cihaz), "fp16": int(fp16),
              "alt_grup": {f"kandirma_h04_sinif_{c}_{K.SINIF_AD[c]}": m[f"kandirma_orani_h04_sinif_{c}"] for c in range(4)}})
    assert not any(str(k).startswith("test_") for k in m)
    K.atomik_json(out, m)
    print(f"[h04-kandirma] B s0 ({a.run}) n={len(y)}: kandırma H04 {m['kandirma_orani_h04']:.4f} (beklenti [{alt}, {ust}]) · "
          f"H01 {m['kandirma_orani_h01']:.4f} · özgün doğru {m['ozgun_dogru_oran']:.4f} · kayıp H04 {m['kayip_ort_h04']:.3f} "
          f"H01 {m['kayip_ort_h01']:.3f} özgün {m['kayip_ort_ozgun']:.3f} → {'GEÇTİ' if ok else ('TUTMADI (yalnız tanı, kuyruk sürer)' if a.yalniz_tani else 'DUR rc=2')}", flush=True)
    return 0 if (ok or a.yalniz_tani) else 2


if __name__ == "__main__":
    sys.exit(main())
