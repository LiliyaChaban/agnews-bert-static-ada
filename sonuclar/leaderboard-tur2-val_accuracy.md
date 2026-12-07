# Leaderboard — metrik `val_accuracy` (yüksek iyi), baseline `baseline`

| # | varyant | n seed | ort ± std | min / max | Δ vs baseline | p (eşleştirilmiş) | durum |
|---|---|---|---|---|---|---|---|
| 1 | H03_freelb | 3 | 0.9526 ± 0.00167 | 0.9507 / 0.9538 | +0.002 | p=0.0202 (n=3) | OK |
| 2 | H02_ensemble_duman | 1 | 0.9522 ± 0 | 0.9522 / 0.9522 | +0.001611 | p=— (n=0) | YETERSİZ SEED (<3) |
| 3 | H02_ensemble_onucus | 1 | 0.9522 ± 0 | 0.9522 / 0.9522 | +0.001611 | p=— (n=0) | YETERSİZ SEED (<3) |
| 4 | H02_ensemble | 1 | 0.9522 ± 0 | 0.9522 / 0.9522 | +0.001611 | p=— (n=0) | YETERSİZ SEED (<3) |
| 5 | H01_ada10 | 3 | 0.9509 ± 0.00204 | 0.9492 / 0.9532 | +0.0003889 | p=0.655 (n=3) | OK |
| 6 | h01ckpt_dogrula | 3 | 0.9509 ± 0.00204 | 0.9492 / 0.9532 | +0.0003889 | p=— (n=0) | OK |
| 7 | baseline | 3 | 0.9506 ± 0.00121 | 0.9492 / 0.9513 | +0 | p=— (n=3) | BASELINE |
| 8 | k3ckpt_dogrula | 3 | 0.9505 ± 0.00117 | 0.9492 / 0.9513 | -5.556e-05 | p=— (n=0) | OK |
| 9 | baseline_onucus | 1 | 0.9442 ± 0 | 0.9442 / 0.9442 | -0.006389 | p=— (n=1) | YETERSİZ SEED (<3) |
| 10 | H03_freelb_onucus | 2 | 0.9277 ± 0.00141 | 0.9267 / 0.9287 | -0.02289 | p=0.0247 (n=2) | YETERSİZ SEED (<3) |
| 11 | H03_freelb_k0_onucus | 2 | 0.9268 ± 0.000471 | 0.9265 / 0.9272 | -0.02372 | p=0.0109 (n=2) | YETERSİZ SEED (<3) |
| 12 | H01_ada10_onucus | 1 | 0.9243 ± 0 | 0.9243 / 0.9243 | -0.02622 | p=— (n=1) | YETERSİZ SEED (<3) |
| 13 | H03_freelb_duman | 2 | 0.918 ± 0.00141 | 0.917 / 0.919 | -0.03256 | p=0.0175 (n=2) | YETERSİZ SEED (<3) |
| 14 | baseline_duman | 2 | 0.9145 ± 0.00212 | 0.913 / 0.916 | -0.03606 | p=0.0245 (n=2) | YETERSİZ SEED (<3) |
| 15 | H01_ada10_duman | 2 | 0.9135 ± 0.00354 | 0.911 / 0.916 | -0.03706 | p=0.0407 (n=2) | YETERSİZ SEED (<3) |
| 16 | duman-cpu-h02-otomatik | 1 | 0.88 ± 0 | 0.88 / 0.88 | -0.07056 | p=— (n=0) | YETERSİZ SEED (<3) |
| 17 | duman-cpu-h02-bol | 1 | 0.8767 ± 0 | 0.8767 / 0.8767 | -0.07389 | p=— (n=0) | YETERSİZ SEED (<3) |
| 18 | duman-cpu-h02-tek | 1 | 0.8767 ± 0 | 0.8767 / 0.8767 | -0.07389 | p=— (n=0) | YETERSİZ SEED (<3) |
| 19 | duman-cpu-k4-ckpt | 2 | 0.8749 ± 0.000118 | 0.8748 / 0.875 | -0.07564 | p=— (n=0) | YETERSİZ SEED (<3) |
| 20 | duman-cpu-tiny | 3 | 0.8729 ± 0.00351 | 0.8688 / 0.875 | -0.07767 | p=0.000295 (n=3) | OK |
| 21 | duman-cpu-h01-egitim | 1 | 0.865 ± 0 | 0.865 / 0.865 | -0.08556 | p=— (n=1) | YETERSİZ SEED (<3) |
| 22 | duman-cpu-h03-esd-baseline | 1 | 0.8538 ± 0 | 0.8538 / 0.8538 | -0.09672 | p=— (n=1) | YETERSİZ SEED (<3) |
| 23 | duman-cpu-h03-esd-k0 | 1 | 0.8538 ± 0 | 0.8538 / 0.8538 | -0.09672 | p=— (n=1) | YETERSİZ SEED (<3) |
| 24 | duman-cpu-h03-k2 | 1 | 0.8218 ± 0 | 0.8218 / 0.8218 | -0.1287 | p=— (n=1) | YETERSİZ SEED (<3) |
| 25 | duman-cpu | 3 | 0.3784 ± 0.0301 | 0.3438 / 0.397 | -0.5721 | p=0.000955 (n=3) | OK |
| 26 | duman-cpu-k4reg-eski | 1 | 0.259 ± 0 | 0.259 / 0.259 | -0.6916 | p=— (n=1) | YETERSİZ SEED (<3) |
| 27 | duman-cpu-k4reg-yeni | 1 | 0.259 ± 0 | 0.259 / 0.259 | -0.6916 | p=— (n=1) | YETERSİZ SEED (<3) |

_Yalnız damgalı (rc=0, metrics var) koşumlar sayıldı. n<3 varyant makaleye giremez._
