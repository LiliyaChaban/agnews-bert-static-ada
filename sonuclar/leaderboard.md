# Ana tablo (val, makaleye girenler) — şef özeti, 2026-11-07
TF-1000 ve PWWS-500 uyarlamalı (her seed kendi modeline). Fark ve p baseline'a göre, seed eşleştirmeli (n = 3).

| varyant | n | val_acc | TF-AuA | Δ TF (puan) | p | PWWS-AuA | durum |
|---|---|---|---|---|---|---|---|
| baseline (K3) | 3 | 0.9506 | 0.1580 | — | — | 0.3567 | rakip |
| H01 TF-ADA %8.2 | 3 | 0.9509 | **0.4423** | **+28.43** | 0.002 | **0.6173** | TUT (kazanan) |
| H04 rastgele ikame (mekanizma kontrolü) | 3 | 0.9498 | 0.2217 | +6.37 | 0.14 | 0.4127 | K1 (seçim baskın) |
| H03 FreeLB | 3 | 0.9529 | 0.1823 | +2.43 | 0.42 | — | ÖLDÜR |
| H02 ensemble ×3 (uyarlamalı) | 1 ens.¹ | 0.9522 | 0.1440 | −1.40 | — | — | ÖLDÜR |

¹ Tek bir ensemble (üyeler = baseline s0/s1/s2); seed tekrarı tanım gereği yok. Karar kartın ön-kayıtlı kuralıyla (bootstrap GA) verildi.
Aşağıdaki ham tablo duman ve ön-uçuş varyantlarını da içerir (YETERSİZ SEED satırları makaleye girmez).

---

# Leaderboard — metrik `val_aua_textfooler` (yüksek iyi), baseline `baseline`

| # | varyant | n seed | ort ± std | min / max | Δ vs baseline | p (eşleştirilmiş) | durum |
|---|---|---|---|---|---|---|---|
| 1 | k5_test_valkapi_H01_ada10 | 1 | 0.5 ± 0 | 0.5 / 0.5 | +0.342 | p=— (n=0) | YETERSİZ SEED (<3) |
| 2 | H01_ada10 | 3 | 0.4423 ± 0.00321 | 0.44 / 0.446 | +0.2843 | p=0.00198 (n=3) | OK |
| 3 | baseline_duman | 2 | 0.275 ± 0.106 | 0.2 / 0.35 | +0.117 | p=0.349 (n=2) | YETERSİZ SEED (<3) |
| 4 | H01_ada10_duman | 2 | 0.275 ± 0.0354 | 0.25 / 0.3 | +0.117 | p=0.106 (n=2) | YETERSİZ SEED (<3) |
| 5 | H01_ada10_onucus | 1 | 0.25 ± 0 | 0.25 / 0.25 | +0.092 | p=— (n=1) | YETERSİZ SEED (<3) |
| 6 | H03_freelb_duman | 2 | 0.225 ± 0.0354 | 0.2 / 0.25 | +0.067 | p=0.222 (n=2) | YETERSİZ SEED (<3) |
| 7 | H04_rastgele_ikame | 3 | 0.2217 ± 0.0266 | 0.191 / 0.237 | +0.06367 | p=0.142 (n=3) | OK |
| 8 | H03_freelb | 3 | 0.1823 ± 0.0219 | 0.157 / 0.195 | +0.02433 | p=0.421 (n=3) | OK |
| 9 | H04_rastgele_ikame_duman | 2 | 0.175 ± 0.0354 | 0.15 / 0.2 | +0.017 | p=0.5 (n=2) | YETERSİZ SEED (<3) |
| 10 | baseline | 3 | 0.158 ± 0.0202 | 0.143 / 0.181 | +0 | p=— (n=3) | BASELINE |
| 11 | H02_ensemble | 1 | 0.144 ± 0 | 0.144 / 0.144 | -0.014 | p=— (n=0) | YETERSİZ SEED (<3) |
| 12 | H03_freelb_k0_onucus | 2 | 0.14 ± 0.0283 | 0.12 / 0.16 | -0.018 | p=0.828 (n=2) | YETERSİZ SEED (<3) |
| 13 | k5_test_valkapi_H03_freelb | 1 | 0.14 ± 0 | 0.14 / 0.14 | -0.018 | p=— (n=0) | YETERSİZ SEED (<3) |
| 14 | k5_test_valkapi_H02_ens3 | 1 | 0.14 ± 0 | 0.14 / 0.14 | -0.018 | p=— (n=0) | YETERSİZ SEED (<3) |
| 15 | H03_freelb_onucus | 2 | 0.13 ± 0.0141 | 0.12 / 0.14 | -0.028 | p=0.239 (n=2) | YETERSİZ SEED (<3) |
| 16 | bolme_esdegerlik | 1 | 0.12 ± 0 | 0.12 / 0.12 | -0.038 | p=— (n=0) | YETERSİZ SEED (<3) |
| 17 | k5_test_valkapi_bolme_esdegerlik | 1 | 0.12 ± 0 | 0.12 / 0.12 | -0.038 | p=— (n=0) | YETERSİZ SEED (<3) |
| 18 | k5_test_valkapi_baseline | 1 | 0.12 ± 0 | 0.12 / 0.12 | -0.038 | p=— (n=0) | YETERSİZ SEED (<3) |
| 19 | H02_ensemble_onucus | 1 | 0.1 ± 0 | 0.1 / 0.1 | -0.058 | p=— (n=0) | YETERSİZ SEED (<3) |
| 20 | baseline_onucus | 1 | 0.09 ± 0 | 0.09 / 0.09 | -0.068 | p=— (n=1) | YETERSİZ SEED (<3) |
| 21 | H02_ensemble_duman | 1 | 0.05 ± 0 | 0.05 / 0.05 | -0.108 | p=— (n=0) | YETERSİZ SEED (<3) |
| 22 | duman-cpu | 2 | 0 ± 0 | 0 / 0 | -0.158 | p=0.0743 (n=2) | YETERSİZ SEED (<3) |
| 23 | duman-cpu-k4reg-eski | 1 | 0 ± 0 | 0 / 0 | -0.158 | p=— (n=1) | YETERSİZ SEED (<3) |
| 24 | duman-cpu-k4reg-yeni | 1 | 0 ± 0 | 0 / 0 | -0.158 | p=— (n=1) | YETERSİZ SEED (<3) |
| 25 | duman-cpu-tiny | 3 | 0 ± 0 | 0 / 0 | -0.158 | p=0.00542 (n=3) | OK |
| 26 | duman-cpu-k4-esd | 2 | 0 ± 0 | 0 / 0 | -0.158 | p=— (n=0) | YETERSİZ SEED (<3) |
| 27 | duman-cpu-h02-bol | 1 | 0 ± 0 | 0 / 0 | -0.158 | p=— (n=0) | YETERSİZ SEED (<3) |
| 28 | duman-cpu-h02-tek | 1 | 0 ± 0 | 0 / 0 | -0.158 | p=— (n=0) | YETERSİZ SEED (<3) |
| 29 | duman-cpu-h01-egitim | 1 | 0 ± 0 | 0 / 0 | -0.158 | p=— (n=1) | YETERSİZ SEED (<3) |
| 30 | duman-cpu-h02-otomatik | 1 | 0 ± 0 | 0 / 0 | -0.158 | p=— (n=0) | YETERSİZ SEED (<3) |
| 31 | duman-cpu-h03-esd-baseline | 1 | 0 ± 0 | 0 / 0 | -0.158 | p=— (n=1) | YETERSİZ SEED (<3) |
| 32 | duman-cpu-h03-esd-k0 | 1 | 0 ± 0 | 0 / 0 | -0.158 | p=— (n=1) | YETERSİZ SEED (<3) |
| 33 | duman-cpu-h03-k2 | 1 | 0 ± 0 | 0 / 0 | -0.158 | p=— (n=1) | YETERSİZ SEED (<3) |
| 34 | duman-cpu-k5-val-tek | 1 | 0 ± 0 | 0 / 0 | -0.158 | p=— (n=0) | YETERSİZ SEED (<3) |
| 35 | duman-cpu-k5-val-ens | 1 | 0 ± 0 | 0 / 0 | -0.158 | p=— (n=0) | YETERSİZ SEED (<3) |

_Yalnız damgalı (rc=0, metrics var) koşumlar sayıldı. n<3 varyant makaleye giremez._
