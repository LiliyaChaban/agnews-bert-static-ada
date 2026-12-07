#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
freelb_trainer.py — H03 (kart hipotezler/H03.md, ön-kayıt sha256 702abd38…): FreeLB (Zhu+ 2020) gömme-uzayı adversaryal eğitim
için transformers 4.57.6 `Trainer` alt sınıfı. Rakip kodu (run_classification.py) DEĞİŞMEZ; bağlama noktası run_freelb.py'deki
`transformers.Trainer = FreeLBTrainer` atamasıdır (betik `from transformers import Trainer`'ı import anında çözer).

Parametreler ortam değişkeniyle (HfArgumentParser bilinmeyen CLI argümanını reddeder):
  FREELB_K (vars. 0)         iç adım sayısı. 0 → training_step = Trainer.training_step (AYNEN; FreeLB kapalı, ebeveyn yolu)
  FREELB_ADV_LR (0.03)       adv_learning_rate     (TextDefender trainer/freelb.py varsayılanı)
  FREELB_INIT (0.05)         adv_init_mag          (TextDefender varsayılanı)
  FREELB_MAXNORM (0.0)       adv_max_norm (0 = sınırsız; TextDefender varsayılanı)
  FREELB_ISTATISTIK          istatistik JSON yolu (vars. <output_dir>/../freelb_istatistik.json)

Akış (K ≥ 1; kart "Uygulama notu 1"):
  emb_0 = E(input_ids) (kelime gömmesi; fp32 ağırlık → fp32 çıktı, autocast embedding'i dönüştürmez)
  δ_0   = U(−1,1)·mask · init_mag / sqrt(L_eff·d)   (L2; L_eff örnek başı maskeli token sayısı)    [init_mag > 0]
  k = 0..K−1:  emb_k = E(input_ids) (her adımda YENİDEN; gömme ağırlıklarına gradyan akar)
               L_k = compute_loss(model, inputs_embeds = emb_k + δ_k) [n_gpu>1: .mean(); GA normalizasyonu ebeveynle aynı] / K
               accelerator.backward(L_k)          (fp16'da GradScaler: scaler.scale(L_k).backward())
               k < K−1: g = δ_k.grad; sonlu değilse güncelleme ATLANIR (sayaç); değilse
                        δ_{k+1} = δ_k + adv_lr · g / ‖g‖₂(örnek başı)  [max_norm > 0 ise L2 izdüşüm]
  dönüş Σ_k L_k (detach).
fp16 / GradScaler: K geri yayılımın hepsi AYNI ölçek S ile ölçeklenir (S yalnız scaler.update()'te, optimizer adımından sonra
değişir) → parametre gradyanları Σ_k S·∇L_k; clip/step öncesi unscale_ tek kez S'ye böler → doğru. δ.grad = S·∇_δ L_0 olduğundan
normalize güncelleme g/‖g‖ S'den bağımsızdır; taşma (inf/NaN) olursa δ güncellemesi atlanır, aynı adımda scaler optimizer adımını
da atlar. δ fp32 yaprak tensördür ve gömme toplamı + LayerNorm autocast altında fp32 kalır → δ fp16'ya yuvarlanmadan girer.
"""
import json
import math
import os
import statistics
import time
from pathlib import Path

import torch
import transformers
from accelerate.utils import DistributedType
from transformers.training_args import OptimizerNames
from transformers.utils import is_sagemaker_mp_enabled

import sys  # noqa: E402

_EbeveynTrainer = (sys.modules["transformers.trainer"].Trainer if "transformers.trainer" in sys.modules
                   else transformers.Trainer)   # yamadan ÖNCE çözülür → asıl Trainer (run_freelb.py tabanı denetler)


def _env_float(ad, vars_):
    v = os.environ.get(ad)
    return float(v) if v not in (None, "") else vars_


class FreeLBTrainer(_EbeveynTrainer):
    ornek_sayisi = 0          # run_freelb.py: betik bu sınıfı gerçekten kurdu mu (plasebo yakalayıcı)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        FreeLBTrainer.ornek_sayisi += 1
        self.freelb_k = int(_env_float("FREELB_K", 0))
        self.freelb_adv_lr = _env_float("FREELB_ADV_LR", 0.03)
        self.freelb_init = _env_float("FREELB_INIT", 0.05)
        self.freelb_maxnorm = _env_float("FREELB_MAXNORM", 0.0)
        self._fl = {"adim": 0, "yukselis": 0, "naninf": 0, "naninf_ilk200": 0, "dn_top": 0.0, "dn_n": 0,
                    "dn0_top": 0.0, "son_t": None, "araliklar": []}
        print(f"[freelb] FreeLBTrainer etkin: K={self.freelb_k} adv_lr={self.freelb_adv_lr} init_mag={self.freelb_init} "
              f"max_norm={self.freelb_maxnorm} (K=0 → ebeveyn training_step aynen)", flush=True)

    # ── istatistik ───────────────────────────────────────────────────────────
    def _istatistik_yolu(self):
        y = os.environ.get("FREELB_ISTATISTIK")
        return Path(y) if y else Path(self.args.output_dir).resolve().parent / "freelb_istatistik.json"

    def freelb_istatistik(self):
        f = self._fl
        ara = f["araliklar"][10:] if len(f["araliklar"]) > 20 else f["araliklar"]   # ilk 10 aralık (ısınma) hariç
        ilk200 = min(f["adim"], 200)
        return {"alt_sinif": type(self).__name__, "k": self.freelb_k, "adv_lr": self.freelb_adv_lr,
                "init_mag": self.freelb_init, "max_norm": self.freelb_maxnorm, "norm_type": "l2",
                "adim": f["adim"], "yukselis_adim": f["yukselis"], "naninf_atlanan": f["naninf"],
                "naninf_ilk200": f["naninf_ilk200"], "ilk200_adim": ilk200,
                "naninf_ilk200_oran": (f["naninf_ilk200"] / ilk200) if ilk200 else float("nan"),
                "delta_norm_ort": (f["dn_top"] / f["dn_n"]) if f["dn_n"] else float("nan"),
                "delta0_norm_ort": (f["dn0_top"] / f["dn_n"]) if f["dn_n"] else float("nan"),
                "adim_sure_medyan_sn": statistics.median(ara) if ara else float("nan"),
                "adim_sure_ort_sn": (sum(ara) / len(ara)) if ara else float("nan"), "adim_sure_n": len(ara),
                "n_gpu": self.args.n_gpu, "fp16": bool(self.args.fp16)}

    def _istatistik_yaz(self):
        try:
            p = self._istatistik_yolu()
            tmp = p.with_suffix(p.suffix + ".tmp")
            tmp.write_text(json.dumps(self.freelb_istatistik(), ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, p)
        except OSError as e:  # noqa: BLE001
            print(f"[freelb] UYARI: istatistik yazılamadı: {e}", flush=True)

    def train(self, *args, **kwargs):
        try:
            return super().train(*args, **kwargs)
        finally:
            self._istatistik_yaz()

    def _zaman(self):
        t = time.perf_counter()
        if self._fl["son_t"] is not None:
            self._fl["araliklar"].append(t - self._fl["son_t"])   # ardışık training_step girişleri arası = tam iterasyon
        self._fl["son_t"] = t
        self._fl["adim"] += 1
        if self._fl["adim"] % 100 == 0:
            self._istatistik_yaz()

    # ── δ güncellemesi (birim testte ayrıca sınanır) ─────────────────────────
    def delta_guncelle(self, delta, g):
        """→ (yeni δ (detach), güncellendi mi). g sonlu değilse δ aynen döner (sayaç training_step'te)."""
        if not bool(torch.isfinite(g).all()):
            return delta.detach(), False
        B = g.size(0)
        denorm = torch.norm(g.reshape(B, -1), dim=1).clamp_min(1e-8).view(-1, 1, 1)
        yeni = (delta + self.freelb_adv_lr * g / denorm).detach()
        if self.freelb_maxnorm > 0:
            dn = torch.norm(yeni.reshape(B, -1), dim=1).view(-1, 1, 1)
            asan = (dn > self.freelb_maxnorm).to(yeni)
            yeni = (yeni * (self.freelb_maxnorm / dn.clamp_min(1e-12) * asan + (1 - asan))).detach()
        return yeni, True

    def delta_baslat(self, emb, mask):
        if self.freelb_init > 0:
            m = mask.to(emb.dtype).unsqueeze(2)
            L_eff = mask.to(emb.dtype).sum(1).clamp_min(1.0)
            delta = torch.zeros_like(emb).uniform_(-1, 1) * m
            mag = self.freelb_init / torch.sqrt(L_eff * emb.size(-1))
            return (delta * mag.view(-1, 1, 1)).detach()
        return torch.zeros_like(emb)

    # ── eğitim adımı ─────────────────────────────────────────────────────────
    def training_step(self, model, inputs, num_items_in_batch=None):
        self._zaman()
        if self.freelb_k <= 0:
            return super().training_step(model, inputs, num_items_in_batch)    # FreeLB KAPALI: ebeveyn yolu, aynen
        if is_sagemaker_mp_enabled() or self.use_apex or self.args.optim in [OptimizerNames.LOMO, OptimizerNames.ADALOMO]:
            raise RuntimeError("FreeLBTrainer: sagemaker-mp / apex / LOMO yolu desteklenmiyor (protokolde yok)")
        K = self.freelb_k
        cp_context, inputs = self._prepare_context_parallel_inputs(model, inputs)
        with cp_context():
            model.train()
            if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
                self.optimizer.train()
            inputs = self._prepare_inputs(inputs)
            taban = self.accelerator.unwrap_model(model)
            gomme = taban.get_input_embeddings()
            input_ids = inputs["input_ids"]
            mask = inputs["attention_mask"]
            geri_kalan = {k: v for k, v in inputs.items() if k != "input_ids"}
            with self.compute_loss_context_manager():
                emb = gomme(input_ids)
            delta = self.delta_baslat(emb, mask)
            ilk_dn = float(torch.norm(delta.detach().float().reshape(delta.size(0), -1), dim=1).mean())
            toplam = None
            for k in range(K):
                delta.requires_grad_()
                if k > 0:
                    with self.compute_loss_context_manager():
                        emb = gomme(input_ids)            # yeniden: önceki çizge geri yayılımda serbest kaldı
                girdi = {**geri_kalan, "inputs_embeds": emb + delta}
                with self.compute_loss_context_manager():
                    loss = self.compute_loss(model, girdi, num_items_in_batch=num_items_in_batch)
                if self.args.n_gpu > 1:
                    loss = loss.mean()
                if (not self.model_accepts_loss_kwargs or num_items_in_batch is None) and self.compute_loss_func is None:
                    loss = loss / self.current_gradient_accumulation_steps
                loss = loss / K
                kwargs = {}
                if self.accelerator.distributed_type == DistributedType.DEEPSPEED:
                    kwargs["scale_wrt_gas"] = False
                self.accelerator.backward(loss, **kwargs)
                toplam = loss.detach() if toplam is None else toplam + loss.detach()
                if k == K - 1:
                    break
                g = delta.grad.detach()
                delta, ok = self.delta_guncelle(delta.detach(), g)
                if ok:
                    self._fl["yukselis"] += 1
                else:
                    self._fl["naninf"] += 1
                    if self._fl["adim"] <= 200:
                        self._fl["naninf_ilk200"] += 1
            dn = float(torch.norm(delta.detach().float().reshape(delta.size(0), -1), dim=1).mean())
            if math.isfinite(dn):
                self._fl["dn_top"] += dn
                self._fl["dn0_top"] += ilk_dn
                self._fl["dn_n"] += 1
            del inputs, geri_kalan, girdi, emb, delta
            if (self.args.torch_empty_cache_steps is not None
                    and self.state.global_step % self.args.torch_empty_cache_steps == 0 and torch.cuda.is_available()):
                torch.cuda.empty_cache()
            return toplam
