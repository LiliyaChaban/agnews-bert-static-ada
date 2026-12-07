#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
birim_test.py — FreeLBTrainer adım düzeyi testleri (CPU, bert-tiny @6f75de8; ÖLÇÜM DEĞİL, kod yolu). Kart uygulama notu 4
("K=0 yolunda tek adım kaybı standart Trainer.training_step ile ≤1e-3 aynı") ve fp16/GradScaler etkileşimi için:
  T1  K=0: FreeLBTrainer.training_step ≡ Trainer.training_step (kayıp ve TÜM parametre gradyanları BİT-AYNI)
  T2  K=1, init_mag=0 (δ≡0): FreeLB yolu (inputs_embeds) ≡ ebeveyn (input_ids) — kayıp ve gradyanlar (≤1e-6)
  T3  K=2: parametre gradyanları = elle hesaplanan ∇[(L(e+δ0) + L(e+δ1))/2], δ1 = δ0 + lr·g/‖g‖ (dropout 0, aynı δ0) (≤1e-5)
  T4  δ güncellemesi kayıp ölçeğinden bağımsız: g ve 65536·g aynı δ (GradScaler ölçeği) (göreli ≤1e-6)
  T5  sonlu olmayan g → δ aynen kalır, güncellendi=False (sayaç training_step'te)
  T6  yükseliş: L(e+δ1) > L(e+δ0) (batch ortalaması; gradyan-yükseliş yönü doğru)
  T7  init: ‖δ0‖₂ örnek başı ≈ init_mag·sqrt(1/3) (U(−1,1) varyansı), dolgu konumlarında δ0 = 0
Çıkış 0 = hepsi geçti. Sonuç JSON: --out (vars. stdout).
  env/.venv-cpu/Scripts/python.exe varyantlar/H03_freelb/birim_test.py --out <dosya>
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(WS / "data" / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("USE_TF", "0")
sys.path.insert(0, str(Path(__file__).resolve().parent))
MODEL, REV = "prajjwal1/bert-tiny", "6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=None)
    a = p.parse_args()
    import tempfile
    import torch
    import transformers
    from freelb_trainer import FreeLBTrainer
    sonuc = {}

    tok = transformers.AutoTokenizer.from_pretrained(MODEL, revision=REV)
    metin = ["Stocks rallied on Wall Street as oil prices fell sharply today.",
             "The team won the championship after a dramatic overtime goal.",
             "New chip from Intel promises faster laptops and longer battery life for users.",
             "UN envoy meets rebel leaders in Darfur to discuss ceasefire."]
    enc = tok(metin, padding="max_length", max_length=32, truncation=True, return_tensors="pt")
    girdi = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
             "token_type_ids": enc["token_type_ids"], "labels": torch.tensor([2, 1, 3, 0])}

    def model_kur(dropout0):
        torch.manual_seed(0)
        cfg = transformers.AutoConfig.from_pretrained(MODEL, revision=REV, num_labels=4)
        if dropout0:
            cfg.hidden_dropout_prob = 0.0
            cfg.attention_probs_dropout_prob = 0.0
        return transformers.AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REV, config=cfg)

    def trainer_kur(cls, model, td, k, init=0.05):
        os.environ.update({"FREELB_K": str(k), "FREELB_ADV_LR": "0.03", "FREELB_INIT": str(init), "FREELB_MAXNORM": "0",
                           "FREELB_ISTATISTIK": str(Path(td) / f"ist_{k}.json")})
        args = transformers.TrainingArguments(output_dir=td, per_device_train_batch_size=4, use_cpu=True, report_to="none",
                                              seed=0)
        t = cls(model=model, args=args)
        t.current_gradient_accumulation_steps = 1
        return t

    def adim(trainer, model, seed=123):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(seed)
        loss = trainer.training_step(model, {k: v.clone() for k, v in girdi.items()})
        return float(loss), {n: (p_.grad.detach().clone() if p_.grad is not None else None) for n, p_ in model.named_parameters()}

    def maks_fark(g1, g2):
        m = 0.0
        for n in g1:
            if (g1[n] is None) != (g2[n] is None):
                return float("inf")
            if g1[n] is not None:
                m = max(m, float((g1[n] - g2[n]).abs().max()))
        return m

    with tempfile.TemporaryDirectory() as td:
        # T1 — K=0 ≡ ebeveyn (dropout AÇIK; aynı RNG tohumu)
        m1 = model_kur(False)
        l_e, g_e = adim(trainer_kur(transformers.Trainer, m1, td, 0), m1)
        m2 = model_kur(False)
        l_f, g_f = adim(trainer_kur(FreeLBTrainer, m2, td, 0), m2)
        sonuc["T1_k0_kayip_ebeveyn"], sonuc["T1_k0_kayip_freelb"] = l_e, l_f
        sonuc["T1_k0_grad_maks_fark"] = maks_fark(g_e, g_f)
        sonuc["T1_gecti"] = int(l_e == l_f and sonuc["T1_k0_grad_maks_fark"] == 0.0)

        # T2 — K=1, init 0 → FreeLB yolu ≡ ebeveyn (dropout 0: iki yol RNG'yi farklı tüketse de sonuç aynı olmalı)
        m1 = model_kur(True)
        l_e, g_e = adim(trainer_kur(transformers.Trainer, m1, td, 0), m1)
        m2 = model_kur(True)
        l_f, g_f = adim(trainer_kur(FreeLBTrainer, m2, td, 1, init=0.0), m2)
        sonuc["T2_k1_kayip_fark"] = abs(l_e - l_f)
        sonuc["T2_k1_grad_maks_fark"] = maks_fark(g_e, g_f)
        sonuc["T2_gecti"] = int(sonuc["T2_k1_kayip_fark"] <= 1e-6 and sonuc["T2_k1_grad_maks_fark"] <= 1e-6)

        # T3 — K=2 gradyanları elle hesapla (dropout 0; δ0 aynı RNG ile)
        m2 = model_kur(True)
        tr = trainer_kur(FreeLBTrainer, m2, td, 2)
        l_f, g_f = adim(tr, m2, seed=7)
        m3 = model_kur(True)
        m3.train()
        e0 = m3.get_input_embeddings()(girdi["input_ids"])
        torch.manual_seed(7)
        d0 = tr.delta_baslat(e0.detach(), girdi["attention_mask"]).requires_grad_()
        kw = {k: v for k, v in girdi.items() if k != "input_ids"}
        L0 = m3(inputs_embeds=e0 + d0, **kw).loss / 2
        L0.backward()
        d1, _ = tr.delta_guncelle(d0.detach(), d0.grad.detach())
        e1 = m3.get_input_embeddings()(girdi["input_ids"])
        L1 = m3(inputs_embeds=e1 + d1.requires_grad_(), **kw).loss / 2
        L1.backward()
        g_el = {n: (p_.grad.detach().clone() if p_.grad is not None else None) for n, p_ in m3.named_parameters()}
        sonuc["T3_k2_kayip_freelb"], sonuc["T3_k2_kayip_elle"] = l_f, float(L0 + L1)
        sonuc["T3_k2_grad_maks_fark"] = maks_fark(g_f, g_el)
        gw = g_f["bert.embeddings.word_embeddings.weight"]
        sonuc["T3_gomme_grad_norm"] = float(gw.norm()) if gw is not None else 0.0
        sonuc["T3_gecti"] = int(abs(l_f - float(L0 + L1)) <= 1e-5 and sonuc["T3_k2_grad_maks_fark"] <= 1e-5
                                and sonuc["T3_gomme_grad_norm"] > 0)

        # T4 — ölçek bağımsızlığı (GradScaler: δ.grad = S·∇δL)
        torch.manual_seed(3)
        dlt = torch.randn(4, 32, 128) * 1e-3
        g = torch.randn(4, 32, 128)
        y1, _ = tr.delta_guncelle(dlt, g)
        y2, _ = tr.delta_guncelle(dlt, g * 65536.0)
        sonuc["T4_olcek_goreli_fark"] = float(((y1 - y2).norm() / y1.norm()))
        sonuc["T4_adim_normu"] = float(torch.norm((y1 - dlt).reshape(4, -1), dim=1).mean())   # = adv_lr (0.03)
        sonuc["T4_gecti"] = int(sonuc["T4_olcek_goreli_fark"] <= 1e-6 and abs(sonuc["T4_adim_normu"] - 0.03) <= 1e-6)

        # T5 — inf/NaN
        g_inf = g.clone()
        g_inf[0, 0, 0] = float("inf")
        y3, ok = tr.delta_guncelle(dlt, g_inf)
        g_nan = g.clone()
        g_nan[1, 2, 3] = float("nan")
        y4, ok2 = tr.delta_guncelle(dlt, g_nan)
        sonuc["T5_gecti"] = int((not ok) and (not ok2) and torch.equal(y3, dlt) and torch.equal(y4, dlt))

        # T6 — yükseliş yönü (dropout 0, eval)
        m3.eval()
        with torch.no_grad():
            e = m3.get_input_embeddings()(girdi["input_ids"])
            La = float(m3(inputs_embeds=e + d0.detach(), **kw).loss)
            Lb = float(m3(inputs_embeds=e + d1.detach(), **kw).loss)
        sonuc["T6_L_delta0"], sonuc["T6_L_delta1"] = La, Lb
        sonuc["T6_gecti"] = int(Lb > La)

        # T7 — başlatma büyüklüğü ve dolgu maskesi
        torch.manual_seed(11)
        e = torch.zeros(4, 32, 128)
        d = tr.delta_baslat(e, girdi["attention_mask"])
        n = torch.norm(d.reshape(4, -1), dim=1)
        sonuc["T7_delta0_norm_ort"] = float(n.mean())
        sonuc["T7_beklenen"] = 0.05 * math.sqrt(1 / 3)
        pad = girdi["attention_mask"] == 0
        sonuc["T7_dolgu_maks"] = float(d[pad].abs().max()) if pad.any() else 0.0
        sonuc["T7_gecti"] = int(abs(sonuc["T7_delta0_norm_ort"] / sonuc["T7_beklenen"] - 1) < 0.15 and sonuc["T7_dolgu_maks"] == 0.0)

        ist = json.loads((Path(td) / "ist_2.json").read_text(encoding="utf-8")) if (Path(td) / "ist_2.json").exists() else None
        if ist is None:
            tr._istatistik_yaz()
            ist = json.loads((Path(td) / "ist_2.json").read_text(encoding="utf-8"))
        sonuc["istatistik_k2"] = {k: ist[k] for k in ("k", "adim", "yukselis_adim", "naninf_atlanan", "delta_norm_ort",
                                                       "delta0_norm_ort")}
    sonuc["torch"] = torch.__version__
    sonuc["transformers"] = transformers.__version__
    sonuc["hepsi_gecti"] = int(all(v for k, v in sonuc.items() if k.endswith("_gecti")))
    txt = json.dumps(sonuc, ensure_ascii=False, indent=1)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt, encoding="utf-8")
    return 0 if sonuc["hepsi_gecti"] else 1


if __name__ == "__main__":
    sys.exit(main())
