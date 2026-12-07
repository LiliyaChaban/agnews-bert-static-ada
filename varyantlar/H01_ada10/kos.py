#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
kos.py — H01 (kart hipotezler/H01.md, ön-kayıt sha256 642cbda6…) adım (b): train_fit + ADA örnekleriyle eğitim + val saldırısı.

Ebeveynden TEK fark: eğitim dosyası = rakip_kos.veri_hazirla()'nın yazdığı train JSON satırları (aynen, aynı sıra) + sonuna
ada_ornekleri.jsonl'daki başarılı adversaryal metinler ÖZGÜN etiketle ({"text","label"}; satır biçimi aynı). Karıştırmayı
rakip betiğin --shuffle_train_dataset'i (seed'li) yapar. Bunun dışında her şey scripts/rakip_kos.py'nin kendisidir: rakip_kos
import edilir, yalnız rakip_kos.veri_hazirla sarılır (monkeypatch), sonra rakip_kos.main() aynı komut satırıyla koşar
(model/rev, lr 2e-5, 3 epoch, toplam batch 32, warmup 0.1, max_len 128, fp16, en iyi epoch val'de, seed, saldırı tarifi,
--saldiri-n 1000, --model-sakla 1). rakip/transformers'a dokunulmaz (rakip_kos sha256 denetimi çalışmaya devam eder).

Kendi argümanları (kalanı aynen rakip_kos.py'ye):
  --ada-dosya F     (vars. varyantlar/H01_ada10/ada_ornekleri.jsonl; sha256 ada_meta.json ile denetlenir)
  --ada-orantili    n_train < 114 000 ise (duman/ön-uçuş) ADA'nın ilk round(n_ada·n_train/114000) satırı (kart: "orantılı ek")
Ek metrics.json alanları: ada_n_eklenen, ada_dosya_sha256, ada_kaynak_sha, ada_uretim_asr, ada_uretim_sure_sn, n_train_ozgun,
val_ece/val_nll (K3.5 tanımı), val_aua_artefaktsiz/html/ajans (Z6), val_aua_textfooler_sizintisiz (ADA kaynağıyla tam-metin
eşi olan val örnekleri hariç; duyarlılık), delta_*_vs_ebeveyn (yalnız tam koşumda; ebeveyn = aynı seed'in K3 baseline'ı).

  python varyantlar/H01_ada10/kos.py --seed 0 --epoch 3 --saldiri-n 1000 --model-sakla 1 --saldiri-bol otomatik \
      --tahmini-dk 115 --out {RUN_DIR}/metrics.json
"""
import hashlib
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
import k4_ortak as K  # noqa: E402
import rakip_kos as RK  # noqa: E402

VAR = WS / "varyantlar" / "H01_ada10"
BILGI = {}


def argumanlar(argv):
    kendi = {"ada_dosya": str(VAR / "ada_ornekleri.jsonl"), "ada_orantili": False}
    kalan, i = [], 0
    while i < len(argv):
        x = argv[i]
        if x == "--ada-dosya":
            kendi["ada_dosya"] = argv[i + 1]
            i += 2
            continue
        if x == "--ada-orantili":
            kendi["ada_orantili"] = True
            i += 1
            continue
        kalan.append(x)
        i += 1
    return kendi, kalan


def ada_oku(yol):
    yol = Path(yol)
    if not yol.is_absolute():
        yol = WS / yol
    if not yol.exists():
        RK.dur(2, f"ADA dosyası yok: {yol} (Oturum A çıktısı Input olarak eklenmedi mi? KAGGLE-TALIMAT.md K4)")
    ham = yol.read_text(encoding="utf-8")
    sha = hashlib.sha256(ham.encode("utf-8")).hexdigest()
    meta_yol = yol.parent / "ada_meta.json"
    meta = json.loads(meta_yol.read_text(encoding="utf-8")) if meta_yol.exists() else {}
    if meta.get("ada_ornekleri_sha256") != sha:
        RK.dur(2, f"ADA dosyası sha256 {sha[:16]}… ≠ ada_meta.json {str(meta.get('ada_ornekleri_sha256'))[:16]}…")
    kay = [json.loads(s) for s in ham.splitlines() if s.strip()]
    return kay, sha, meta


def sarmala(kendi):
    orijinal = RK.veri_hazirla

    def ada_veri_hazirla(n_train, n_val):
        yollar, tr, va, val_text, val_y = orijinal(n_train, n_val)
        ada, sha, meta = ada_oku(kendi["ada_dosya"])
        n_ada = len(ada)
        if kendi["ada_orantili"] and len(tr) < RK.N_TRAIN_TAM:
            n_ada = int(round(len(ada) * len(tr) / RK.N_TRAIN_TAM))
        sec = ada[:n_ada]
        if any(int(x["label"]) not in (0, 1, 2, 3) or not isinstance(x["text"], str) or not x["text"] for x in sec):
            RK.dur(2, "ADA satırlarında geçersiz etiket/metin")
        val_set = set(int(i) for i in va)
        if any(int(x["kaynak_idx"]) in val_set for x in sec):
            RK.dur(2, "ADA kaynak idx ∩ val ≠ ∅ (sızıntı)")
        taban_yol, _ = yollar["train"]
        icerik = taban_yol.read_text(encoding="utf-8") + "".join(
            json.dumps({"text": x["text"], "label": int(x["label"])}, ensure_ascii=False) + "\n" for x in sec)
        h = hashlib.sha256(icerik.encode("utf-8")).hexdigest()
        p = taban_yol.parent / f"train_n{len(tr)}_ada{n_ada}.json"
        if not p.exists() or RK.sha256_dosya(p) != h:
            p.write_text(icerik, encoding="utf-8", newline="\n")
        BILGI.update({"ada_n_eklenen": n_ada, "ada_n_dosya": len(ada), "ada_dosya_sha256": sha, "n_train_ozgun": len(tr),
                      "ada_kaynak_sha": meta.get("kaynak_sha256_sira"), "ada_uretim_asr": meta.get("asr"),
                      "ada_uretim_sure_sn": meta.get("uretim_sure_sn"), "ada_uretim_bolme": meta.get("bolme"),
                      "train_ada_dosya_sha256": h, "ada_kaynak_idx": [int(x["kaynak_idx"]) for x in sec]})
        print(f"[h01] eğitim dosyası = train {len(tr)} + ADA {n_ada} (dosyada {len(ada)}; sha {sha[:16]}…) → {p.name}", flush=True)
        return {"train": (p, h), "val": yollar["val"]}, list(tr) + [-1] * n_ada, va, val_text, val_y

    RK.veri_hazirla = ada_veri_hazirla


def sonrasi(out, seed):
    import numpy as np
    if not out.exists():
        return
    rd = out.parent
    m = json.loads(out.read_text(encoding="utf-8"))
    m.update({k: v for k, v in BILGI.items() if k != "ada_kaynak_idx"})
    pz = rd / "preds_val.npz"
    if pz.exists():
        d = np.load(pz)
        m["val_ece"], m["val_nll"] = K.ece_nll(d["logits"], d["label"])
    sj = rd / "saldiri_sonuclari.jsonl"
    if sj.exists():
        kay = [json.loads(s) for s in sj.read_text(encoding="utf-8").splitlines() if s.strip()]
        metin, _ = K.metin_sozluk()
        m.update(K.artefakt_aua(kay, metin))
        ada_norm = {" ".join(metin[i].lower().split()) for i in BILGI.get("ada_kaynak_idx", [])}
        dis = [r for r in kay if " ".join(metin[int(r["idx"])].lower().split()) not in ada_norm]
        m["val_aua_textfooler_sizintisiz"] = sum(r["sonuc"] == "FailedAttackResult" for r in dis) / max(1, len(dis))
        m["val_aua_sizinti_haric_n"] = len(kay) - len(dis)
    eb = K.REF_RUNS.get(str(seed))
    if eb:
        rm = K.ref_metrics(eb)
        m["ebeveyn_run"] = eb
        tam = (m.get("n_train_ozgun") == RK.N_TRAIN_TAM and float(m.get("epoch", 0)) == 3.0 and m.get("saldiri_n") == 1000)
        if tam:
            m["delta_aua_vs_ebeveyn"] = m["val_aua_textfooler"] - rm["val_aua_textfooler"]
            m["delta_acc_vs_ebeveyn"] = m["val_accuracy"] - rm["val_accuracy"]
            m["egitim_sure_orani_vs_ebeveyn"] = m["egitim_sure_sn"] / rm["egitim_sure_sn"]
    assert not any(str(k).startswith("test_") for k in m), "M4: test metriği sızdı"
    RK.atomik_json(out, m)
    kc = rd / "kopru_config.json"
    if kc.exists():
        c = json.loads(kc.read_text(encoding="utf-8"))
        c.update({"h01_ada_dosya_sha256": BILGI.get("ada_dosya_sha256"), "h01_ada_n_eklenen": BILGI.get("ada_n_eklenen"),
                  "h01_train_ada_dosya_sha256": BILGI.get("train_ada_dosya_sha256"), "h01_kart": "hipotezler/H01.md"})
        RK.atomik_json(kc, c)
    print(f"[h01] metrics.json güncellendi: val_acc={m.get('val_accuracy')} AuA={m.get('val_aua_textfooler')} "
          f"Δ(AuA vs ebeveyn)={m.get('delta_aua_vs_ebeveyn', 'yok (kısaltılmış koşum)')} ADA={m.get('ada_n_eklenen')}", flush=True)


def main():
    kendi, kalan = argumanlar(sys.argv[1:])
    sarmala(kendi)
    seed = kalan[kalan.index("--seed") + 1] if "--seed" in kalan else None
    out = Path(kalan[kalan.index("--out") + 1]).resolve() if "--out" in kalan else None
    sys.argv = [str(Path(RK.__file__).resolve())] + kalan
    rc = RK.main()
    if out is not None and rc in (0, 4):
        sonrasi(out, seed)
    return rc


if __name__ == "__main__":
    sys.exit(main())
