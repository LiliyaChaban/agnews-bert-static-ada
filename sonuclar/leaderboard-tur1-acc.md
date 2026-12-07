# Leaderboard — metrik `val_accuracy` (yüksek iyi), baseline `baseline`

| # | varyant | n seed | ort ± std | min / max | Δ vs baseline | p (eşleştirilmiş) | durum |
|---|---|---|---|---|---|---|---|
| 1 | H02_ensemble_duman | 1 | 0.9522 ± 0 | 0.9522 / 0.9522 | +0.001611 | p=— (n=0) | YETERSİZ SEED (<3) |
| 2 | H02_ensemble_onucus | 1 | 0.9522 ± 0 | 0.9522 / 0.9522 | +0.001611 | p=— (n=0) | YETERSİZ SEED (<3) |
| 3 | H02_ensemble | 1 | 0.9522 ± 0 | 0.9522 / 0.9522 | +0.001611 | p=— (n=0) | YETERSİZ SEED (<3) |
| 4 | H01_ada10 | 3 | 0.9509 ± 0.00204 | 0.9492 / 0.9532 | +0.0003889 | p=0.655 (n=3) | OK |
| 5 | baseline | 3 | 0.9506 ± 0.00121 | 0.9492 / 0.9513 | +0 | p=— (n=3) | BASELINE |
| 6 | k3ckpt_dogrula | 3 | 0.9505 ± 0.00117 | 0.9492 / 0.9513 | -5.556e-05 | p=— (n=0) | OK |
| 7 | baseline_onucus | 1 | 0.9442 ± 0 | 0.9442 / 0.9442 | -0.006389 | p=— (n=1) | YETERSİZ SEED (<3) |
| 8 | H01_ada10_onucus | 1 | 0.9243 ± 0 | 0.9243 / 0.9243 | -0.02622 | p=— (n=1) | YETERSİZ SEED (<3) |
| 9 | baseline_duman | 2 | 0.9145 ± 0.00212 | 0.913 / 0.916 | -0.03606 | p=0.0245 (n=2) | YETERSİZ SEED (<3) |
| 10 | H01_ada10_duman | 2 | 0.9135 ± 0.00354 | 0.911 / 0.916 | -0.03706 | p=0.0407 (n=2) | YETERSİZ SEED (<3) |
| 11 | duman-cpu-h02-otomatik | 1 | 0.88 ± 0 | 0.88 / 0.88 | -0.07056 | p=— (n=0) | YETERSİZ SEED (<3) |
| 12 | duman-cpu-h02-bol | 1 | 0.8767 ± 0 | 0.8767 / 0.8767 | -0.07389 | p=— (n=0) | YETERSİZ SEED (<3) |
| 13 | duman-cpu-h02-tek | 1 | 0.8767 ± 0 | 0.8767 / 0.8767 | -0.07389 | p=— (n=0) | YETERSİZ SEED (<3) |
| 14 | duman-cpu-k4-ckpt | 2 | 0.8749 ± 0.000118 | 0.8748 / 0.875 | -0.07564 | p=— (n=0) | YETERSİZ SEED (<3) |
| 15 | duman-cpu-tiny | 3 | 0.8729 ± 0.00351 | 0.8688 / 0.875 | -0.07767 | p=0.000295 (n=3) | OK |
| 16 | duman-cpu-h01-egitim | 1 | 0.865 ± 0 | 0.865 / 0.865 | -0.08556 | p=— (n=1) | YETERSİZ SEED (<3) |
| 17 | duman-cpu | 3 | 0.3784 ± 0.0301 | 0.3438 / 0.397 | -0.5721 | p=0.000955 (n=3) | OK |
| 18 | duman-cpu-k4reg-eski | 1 | 0.259 ± 0 | 0.259 / 0.259 | -0.6916 | p=— (n=1) | YETERSİZ SEED (<3) |
| 19 | duman-cpu-k4reg-yeni | 1 | 0.259 ± 0 | 0.259 / 0.259 | -0.6916 | p=— (n=1) | YETERSİZ SEED (<3) |

_Yalnız damgalı (rc=0, metrics var) koşumlar sayıldı. n<3 varyant makaleye giremez._
