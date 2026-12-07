#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ens_saldiri.py — H02 (kart hipotezler/H02.md, ön-kayıt sha256 5f7c7630…): baseline seed checkpoint'lerinin LOGİT ORTALAMASI
ensemble'ı, TextFooler'ın ensemble'ın KENDİSİNE saldırdığı uyarlamalı değerlendirme. Eğitim YOK.
Ebeveynden tek fark: tahmin = üyelerin logit'lerinin aritmetik ortalaması (eşit ağırlık, sıcaklık yok); her sorgu tüm üyelere
gider. Tokenizer, max_len 128 (Y4), fp16 autocast (Y5), tarif TextFoolerJin2019 (TA 0.3.10), goal batch 64, set_seed(0),
aynı 1 000 val alt kümesi — hepsi scripts/saldiri_degerlendir.py'nin aynı kod yolundan (main(argv, sarmalayici_kur=...)).

Akış (ana süreç):
  1. Üye ckpt'leri bulunur ve kökeni denetlenir (k4_ortak.ckpt_bul); tokenizer dosyalarının sha256'ları eşit olmalı.
  2. DOĞRULUK DENETİMİ (kart: "önce"): 6 000 val'de ensemble temiz acc'si, K3 preds_val.npz logit ortalamasından hesaplanan
     değerden ±0.0005 içinde olmalı (3 üye: 0.95217). Tutmazsa metrics yazılır, rc=2, saldırı BAŞLAMAZ (İNCELE).
  3. Uyarlamalı TextFooler (alt kümenin ilk N'i; --bol otomatik → eşdeğerlik geçtiyse 2 süreç).
     Saldırı alt kümesinde temiz tahmin uyumu (ensemble ↔ K3 logit-ortalaması tahmini) ≥ 0.99 olmalı; değilse rc=2.
  4. Transfer okuması (yeni saldırı YOK): her üyenin K3 saldiri_sonuclari.jsonl'ındaki ilk N kaydı; başarılı saldırı metinleri
     ensemble'a ileri geçişle verilir. Kart tanımı: val_aua_transfer_ens_s<k> = (başarısız + transferde doğru kalan başarılı)/N.
  5. Karşılaştırma (aynı ilk N örnek, K3 kayıtları): ref_tekil_aua_ort, delta_aua_vs_tekil (= ΔAuA, kart ana karşılaştırması),
     örnek düzeyi eşleştirilmiş bootstrap B=10 000 (birim: ens sağ kalımı − üyelerin sağ kalım ortalaması), sorgu oranı,
     plasebo yakalayıcı (ens kayıtlarının bir üyenin K3 kaydıyla birebir aynı oranı).

  python varyantlar/H02_ensemble/ens_saldiri.py --n 1000 --bol otomatik --out {RUN_DIR}/metrics.json
  python varyantlar/H02_ensemble/ens_saldiri.py --uyeler <s0_run> <s1_run> --n 1000 ...   # Aşama B (2'li)
Çıkış: 0 tamam · 2 doğruluk denetimi/uyum/kurulum (İNCELE) · 1 saldırı hatası · 75 süre yetmez · 97 CUDA yok.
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

VARSAYILAN_UYELER = [K.REF_RUNS["0"], K.REF_RUNS["1"], K.REF_RUNS["2"]]


def seed_etiketi(run_id):
    return run_id.rsplit("_", 1)[-1]          # ..._baseline_s0 → s0


def modelleri_yukle(ckler, cihaz, max_len):
    import torch
    import transformers
    tok = transformers.AutoTokenizer.from_pretrained(ckler[0])
    tok.model_max_length = max_len           # Y4 (sarmalayıcı model_max_length'e doldurur; eğitimle aynı 128)
    modeller = [transformers.AutoModelForSequenceClassification.from_pretrained(c).to(torch.device(cihaz)).eval()
                for c in ckler]
    return tok, modeller


def ens_logits(modeller, tok, metinler, fp16):
    """Sarmalayıcının ileri geçişi. Tokenizasyon BİR kez, HuggingFaceModelWrapper ile aynı rejim
    (add_special_tokens, padding='max_length', max_length=tok.model_max_length, truncation); her üye fp16 autocast altında
    (Y5); dönüş üye logit'lerinin fp32 aritmetik ortalaması. (K3.5'teki ensemble de fp32 logit'lerin ortalamasıdır.)"""
    import torch
    max_length = 512 if tok.model_max_length == int(1e30) else tok.model_max_length
    enc = tok(metinler, add_special_tokens=True, padding="max_length", max_length=max_length, truncation=True,
              return_tensors="pt")
    cihaz = next(modeller[0].parameters()).device
    enc = enc.to(cihaz)
    cikti = []
    with torch.no_grad():
        for m in modeller:
            if fp16:
                with torch.autocast("cuda", dtype=torch.float16):
                    lg = m(**enc).logits
            else:
                lg = m(**enc).logits
            cikti.append(lg.float())
    return torch.stack(cikti).mean(0).float()


def sarmalayici_fabrikasi(ckler, max_len):
    def kur(a_sd, cihaz, fp16):
        from textattack.models.wrappers import ModelWrapper   # TextAttack, saldiri_degerlendir Y1 (TF CPU) sonrası

        class EnsembleSarmalayici(ModelWrapper):
            """TextAttack ModelWrapper: her sorgu tüm üyelere; çıktı logit ortalaması (toplamı 1 değil → goal function softmax
            uygular; logit ortalaması → softmax = K3.5 'logit ortalaması' ensemble'ı). get_grad gerekmez (WIR=delete)."""
            def __init__(self, modeller, tokenizer, fp16_):
                self.modeller = modeller
                self.model = modeller[0]          # TextAttack doğrulayıcısı model sınıfına bakar (BertForSequenceClassification)
                self.tokenizer = tokenizer
                self.fp16 = fp16_

            def __call__(self, text_input_list):
                return ens_logits(self.modeller, self.tokenizer, text_input_list, self.fp16)

        tok, modeller = modelleri_yukle(ckler, a_sd.cihaz, max_len)
        print(f"[ens] EnsembleSarmalayici: {len(modeller)} üye, fp16={fp16}, max_len={tok.model_max_length}", flush=True)
        return EnsembleSarmalayici(modeller, tok, fp16)
    return kur


def toplu_tahmin(modeller, tok, metinler, fp16, bs=128):
    import numpy as np
    out = []
    for i in range(0, len(metinler), bs):
        out.append(ens_logits(modeller, tok, metinler[i:i + bs], fp16).cpu().numpy())
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 4), np.float32)


def kayit_metrikleri(kayitlar):
    """Sorgu/ASR (TextAttack formülleriyle aynı) — K3 kayıtlarının ilk N'inden referans hesabı için."""
    import numpy as np
    b = sum(r["sonuc"] == "SuccessfulAttackResult" for r in kayitlar)
    f = sum(r["sonuc"] == "FailedAttackResult" for r in kayitlar)
    s = np.array([r["sorgu"] for r in kayitlar if r["sonuc"] != "SkippedAttackResult"])
    return {"aua": f / len(kayitlar), "asr": b / max(1, b + f), "sorgu": float(round(s.mean(), 2)) if len(s) else float("nan")}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--uyeler", nargs="+", default=VARSAYILAN_UYELER, help="K3 baseline run id'leri (2 veya 3)")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cihaz", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--fp16", type=int, default=1)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--bol", default=None, help="2 | otomatik (saldiri_degerlendir.py --bol)")
    p.add_argument("--parca", default=None, help="(iç) alt süreç")
    p.add_argument("--dogrula-val", type=int, default=1)
    p.add_argument("--dogrulama-tol", type=float, default=0.0005, help="kart: ±0.0005")
    p.add_argument("--transfer", type=int, default=1)
    p.add_argument("--tahmini-dk", type=float, default=0.0)
    a = p.parse_args()
    out = Path(a.out).resolve()
    rd = out.parent
    rd.mkdir(parents=True, exist_ok=True)
    import saldiri_degerlendir as SD

    ckler = [K.ckpt_bul(r, sessiz=bool(a.parca))[0] for r in a.uyeler]
    sd_ortak = ["--model-dir", str(ckler[0]), "--n", str(a.n), "--cihaz", a.cihaz, "--fp16", str(a.fp16),
                "--max-len", str(a.max_len), "--batch", str(a.batch)]
    kur = sarmalayici_fabrikasi(ckler, a.max_len)
    if a.parca:   # alt süreç: yalnız saldırı (ana süreç doğrulama/transfer/birleştirmeyi yapar)
        return SD.main(sd_ortak + ["--out", str(out), "--run-dir", str(rd), "--parca", a.parca], sarmalayici_kur=kur)

    import numpy as np
    import torch
    t0 = time.time()
    if a.cihaz == "cuda" and not torch.cuda.is_available():
        print("[ens] HATA: CUDA istendi ama yok (sessiz CPU düşüşü yasak)")
        return 97
    K.son_tarih_denetle(a.tahmini_dk, "ens")
    if not 2 <= len(a.uyeler) <= 3:
        print("[ens] HATA: 2 veya 3 üye")
        return 2
    toks = [K.tokenizer_ozet(c) for c in ckler]
    tok_ayni = all(t == toks[0] for t in toks) and bool(toks[0])
    if not tok_ayni:
        print(f"[ens] HATA: üye tokenizer dosyaları farklı {toks}")
        return 2
    gb = K.GpuBellek(a.cihaz)
    fp16 = bool(a.fp16) and a.cihaz == "cuda"

    # ── referans: K3 preds_val.npz logit ortalaması (K3.5 ile aynı hesap)
    va, val_metin, val_y = K.val_verisi()
    L = []
    for r in a.uyeler:
        pz = np.load(K.ref_npz(r))
        assert np.array_equal(pz["idx"], np.array(va)) and np.array_equal(pz["label"], val_y)
        L.append(pz["logits"].astype(np.float64))
    ref_ort = np.stack(L).mean(0)
    ref_pred = ref_ort.argmax(1)
    ref_acc = float((ref_pred == val_y).mean())
    np.savez_compressed(rd / "preds_val_ens_ref.npz", idx=np.array(va, dtype=np.int64), label=val_y.astype(np.int64),
                        logits=ref_ort.astype(np.float32), pred=ref_pred.astype(np.int64))
    m = {"ens_k": len(a.uyeler), "ens_uyeler": ",".join(seed_etiketi(r) for r in a.uyeler), "ens_uye_runlar": ",".join(a.uyeler),
         "ens_tokenizer_ayni": int(tok_ayni), "ens_ref_val_accuracy": ref_acc}

    # ── 2. doğruluk denetimi (sarmalayıcının ileri geçişi, 6 000 val)
    tok, modeller = modelleri_yukle(ckler, a.cihaz, a.max_len)
    ts = time.time()
    ens_lg = toplu_tahmin(modeller, tok, val_metin, fp16)
    ens_pred = ens_lg.argmax(1)
    acc = float((ens_pred == val_y).mean())
    fark = acc - ref_acc
    ece, nll = K.ece_nll(ens_lg, val_y)
    uye_acc = {}
    for r, md in zip(a.uyeler, modeller):
        lg1 = toplu_tahmin([md], tok, val_metin, fp16)
        uye_acc[f"ens_uye_val_acc_{seed_etiketi(r)}"] = float((lg1.argmax(1) == val_y).mean())
    dogru_ok = abs(fark) <= a.dogrulama_tol + 1e-12
    m.update({"val_accuracy": acc, "ens_dogrulama_fark": fark, "ens_val_dogrulama_ok": int(dogru_ok),
              "ens_pred_uyum_ref": float((ens_pred == ref_pred).mean()), "val_ece": ece, "val_nll": nll,
              "ens_val_sure_sn": round(time.time() - ts, 1), **uye_acc,
              "alt_grup": {f"sinif_{c}_{K.SINIF_AD[c]}": float((ens_pred[val_y == c] == c).mean()) for c in range(4)}})
    print(f"[ens] doğruluk denetimi: ens val acc {acc:.5f} (K3 logit-ort. {ref_acc:.5f}, fark {fark:+.5f}, tol ±{a.dogrulama_tol}) "
          f"→ {'GEÇTİ' if dogru_ok else 'TUTMADI'}; üyeler {uye_acc}", flush=True)
    del modeller
    if a.cihaz == "cuda":
        torch.cuda.empty_cache()
    ortak_m = {"egitim_sure_sn": 0.0, "param_sayisi": int(sum(K.ref_metrics(r).get("param_sayisi", 0) for r in a.uyeler)),
               "cikarim_maliyet_kat": len(a.uyeler), "m4_testsiz": 1, "cihaz": K.cihaz_str(a.cihaz), "fp16": int(fp16)}
    if a.dogrula_val and not dogru_ok:
        K.atomik_json(out, gb.bitir({**m, **ortak_m, "saldiri_tamam": 0, "toplam_sure_sn": round(time.time() - t0, 1)}))
        print("[ens] DUR rc=2: sarmalayıcı doğruluk denetimi tutmadı (kart: İNCELE; metrik kullanılmaz; saldırı başlatılmadı)")
        return 2

    # ── 3. uyarlamalı saldırı
    sd_argv = sd_ortak + ["--out", str(rd / "saldiri_metrics.json"), "--run-dir", str(rd),
                          "--preds-npz", str(rd / "preds_val_ens_ref.npz")]
    if a.bol:
        sd_argv += ["--bol", a.bol]
    rc = SD.main(sd_argv, sarmalayici_kur=kur)
    sm = rd / "saldiri_metrics.json"
    if rc != 0 or not sm.exists():
        K.atomik_json(out, gb.bitir({**m, **ortak_m, "saldiri_tamam": 0, "toplam_sure_sn": round(time.time() - t0, 1)}))
        print(f"[ens] SALDIRI BAŞARISIZ rc={rc}")
        return 1
    m.update(json.loads(sm.read_text(encoding="utf-8")))
    m["saldiri_tamam"] = 1
    kay = [json.loads(s) for s in (rd / "saldiri_sonuclari.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    metinler, _ = K.metin_sozluk()
    m.update(K.artefakt_aua(kay, metinler))

    # ── 5. aynı ilk N örnekte üyelerle karşılaştırma (K3 kayıtları)
    ens_s = K.sagkalim(kay)
    uye_s, uye_km = [], []
    for r in a.uyeler:
        rk = K.ref_kayitlar(r, a.n)
        assert [x["idx"] for x in rk] == [x["idx"] for x in kay], "K3 kayıt sırası ≠ alt küme"
        uye_s.append(K.sagkalim(rk))
        km = kayit_metrikleri(rk)
        uye_km.append(km)
        m[f"ref_tekil_aua_{seed_etiketi(r)}"] = km["aua"]
        ayni = sum({k: v for k, v in x.items() if k != "sure_sn"} == {k: v for k, v in y.items() if k != "sure_sn"}
                   for x, y in zip(kay, rk))
        m[f"ens_tekil_ayni_oran_{seed_etiketi(r)}"] = ayni / len(kay)
    ref_aua = float(np.mean([k_["aua"] for k_ in uye_km]))
    fark_ornek = ens_s - np.mean(np.stack(uye_s), 0)
    d_ort, ga_alt, ga_ust = K.eslesmis_bootstrap(fark_ornek)
    ref_sorgu = float(np.mean([k_["sorgu"] for k_ in uye_km]))
    ref_asr = float(np.mean([k_["asr"] for k_ in uye_km]))
    sorgu_orani = m["val_sorgu_ort"] / max(1e-9, ref_sorgu)
    m.update({"ref_tekil_aua_ort": ref_aua, "delta_aua_vs_tekil": m["val_aua_textfooler"] - ref_aua,
              "delta_aua_bootstrap_ort": d_ort, "delta_aua_bootstrap_ga_alt": ga_alt, "delta_aua_bootstrap_ga_ust": ga_ust,
              "ref_tekil_sorgu_ort": ref_sorgu, "ref_tekil_asr_ort": ref_asr, "sorgu_orani_vs_tekil": sorgu_orani,
              "supheli_sorgu_asr": int(sorgu_orani < 0.8 and m["val_asr"] < ref_asr - 0.05),
              "ens_tekil_ayni_oran_maks": max(m[f"ens_tekil_ayni_oran_{seed_etiketi(r)}"] for r in a.uyeler),
              "sagkalim_3te3_oran": float((np.stack(uye_s).min(0) == 1).mean())})

    # ── 4. transfer okuması (ileri geçiş; yeni saldırı yok)
    if a.transfer:
        tok, modeller = modelleri_yukle(ckler, a.cihaz, a.max_len)
        konum = {int(i): k for k, i in enumerate(va)}
        tr_vals, tr_tutarli = [], []
        for r in a.uyeler:
            rk = K.ref_kayitlar(r, a.n)
            bas = [x for x in rk if x["sonuc"] == "SuccessfulAttackResult"]
            lg = toplu_tahmin(modeller, tok, [x["saldirilmis_metin"] for x in bas], fp16, bs=64)
            dogru = (lg.argmax(1) == np.array([x["etiket"] for x in bas])) if bas else np.zeros(0, bool)
            n_f = sum(x["sonuc"] == "FailedAttackResult" for x in rk)
            aua_tr = (n_f + int(dogru.sum())) / len(rk)
            # ek (bilgi): ensemble'ın kendi temiz tahmini de doğru olmalı (başarısız/atlanan örneklerde)
            temiz_dogru = {x["idx"]: bool(ens_pred[konum[int(x["idx"])]] == x["etiket"]) for x in rk}
            n_tut = sum(temiz_dogru[x["idx"]] for x in rk if x["sonuc"] != "SuccessfulAttackResult") + int(dogru.sum())
            s = seed_etiketi(r)
            m[f"val_aua_transfer_ens_{s}"] = aua_tr
            m[f"val_aua_transfer_ens_tutarli_{s}"] = n_tut / len(rk)
            m[f"transfer_basarili_ens_dogru_oran_{s}"] = float(dogru.mean()) if len(dogru) else float("nan")
            tr_vals.append(aua_tr)
            tr_tutarli.append(n_tut / len(rk))
        m.update({"val_aua_transfer_ens": float(np.mean(tr_vals)), "val_aua_transfer_ens_tutarli": float(np.mean(tr_tutarli)),
                  "transfer_eksi_uyarlamali": float(np.mean(tr_vals)) - m["val_aua_textfooler"], "transfer_tamam": 1})
        del modeller
    m.update(ortak_m)
    m["toplam_sure_sn"] = round(time.time() - t0, 1)
    assert not any(str(k).startswith("test_") for k in m), "M4: test metriği sızdı"
    sira = ["val_aua_textfooler", "val_accuracy", "delta_aua_vs_tekil", "ref_tekil_aua_ort", "val_asr", "val_pert_kelime_pct",
            "val_sorgu_ort", "val_aua_transfer_ens", "egitim_sure_sn"]
    m = {**{k: m[k] for k in sira if k in m}, **{k: v for k, v in m.items() if k not in sira}}
    K.atomik_json(out, gb.bitir(m))
    uyum = m.get("saldiri_temiz_uyum", float("nan"))
    print(f"[ens] metrics.json: AuA={m['val_aua_textfooler']:.4f} (tekil ort {ref_aua:.4f}, Δ {m['delta_aua_vs_tekil']:+.4f} "
          f"GA95 [{ga_alt:+.4f}, {ga_ust:+.4f}]) transfer={m.get('val_aua_transfer_ens', float('nan')):.4f} "
          f"val_acc={acc:.5f} uyum={uyum} süre={m['toplam_sure_sn']}s", flush=True)
    if not (uyum == uyum and uyum >= 0.99):
        print("[ens] DUR rc=2: saldırı alt kümesinde temiz tahmin uyumu < 0.99 (kart: İNCELE)")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
