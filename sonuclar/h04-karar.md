# H04 mekanizma sınıfı — **K1**

*2026-11-07T18:26:15 · scripts/h04_karar.py · kart §C + §F (mekanik) · keşif niteliğinde (n = 3)*

**Gerekçe:** R 0.224 ≤ 0.35, GA_D alt +20.07 > 0, pD 0.0041 < 0.05

## TextFooler (birincil)
| büyüklük | değer | GA %95 / p | seed |
|---|---|---|---|
| Δ4 = H04 − B (puan) | +6.37 | [+5.00, +7.73] · p4 0.1416 | +8.70, +9.40, +1.00 |
| D = H01 − H04 (puan) | +22.07 | [+20.07, +24.07] · pD 0.0041 | +20.90, +20.40, +24.90 |
| Δ1 = H01 − B (puan) | +28.43 | [+26.23, +30.63] | +29.60, +29.80, +25.90 |
| R = Δ4/Δ1 | 0.224 | [0.181, 0.267] | |
| AuA B / H01 / H04 | 0.1580 / 0.4423 / 0.2217 | | |

## PWWS (tutarlılık)
| büyüklük | değer | GA %95 / p | seed |
|---|---|---|---|
| Δ4 = H04 − B (puan) | +5.60 | [+3.47, +7.80] · p4 0.0691 | +7.80, +6.40, +2.60 |
| D = H01 − H04 (puan) | +20.47 | [+17.67, +23.40] · pD 0.0005 | +20.80, +19.60, +21.00 |
| Δ1 = H01 − B (puan) | +26.07 | [+23.00, +29.20] | +28.60, +26.00, +23.60 |
| R = Δ4/Δ1 | 0.215 | [0.139, 0.288] | |
| AuA B / H01 / H04 | 0.3567 / 0.6173 / 0.4127 | | |

- val_acc Δ (H04 − B): -0.07 puan (p 0.359); artefaktsız Δ4 +6.48 (n 792)
- ρmax post-hoc: ρ0.5: Δ4 +6.23, Δ1 +27.90, R 0.223; ρ0.3: Δ4 +4.30, Δ1 +19.80, R 0.217; ρ0.2: Δ4 +3.83, Δ1 +14.17, R 0.271
- baseline'a karşı TUT koşulları (yalnız rapor): {'D4_ge_8.9_veya_p4_lt_0.05': False, 'dacc_ge_-1.0': True, 'artefaktsiz_ge_0.5x': True, 'hepsi': False}
- transfer (B s0 TF metinleri, ek sütun, karar girdisi değil): {'0': 0.743, '1': 0.669, '2': 0.643}

**PWWS tutarlılığı:** iki tarifte tutarlı

**§D cümlesi:** Test kümesi açıldıktan sonra yalnız validation'da, ön-kayıtlı olarak koşulan keşif niteliğinde bir mekanizma kontrolü (H04; 3 seed, test'te koşulmadı): Aynı kaynak örneklerde, örnek başına aynı sayıda kelimenin aynı aday uzayından modelden bağımsız rastgele ikamesi, TextFooler-ADA'nın val kazancının yalnız %22'ini verdi (Δ +6.4 ve +28.4; fark +22.1 [+20.1, +24.1]). Kazancın çoğu, ikamelerin modele karşı adversaryal seçilmesine bağlıdır. Rastgele ikamenin payı ρmax 0.3 okumasında 0.217, ρmax'sızda 0.224'dir (ön-kayıtlı öngörü R_ρ0.3 < R_yok tuttu).

*Güç notu:* n = 3, df = 2; örnek-bootstrap eldeki modellere koşulludur, eğitim varyansını içermez; ADA tek üretim → sınıflar 'keşif niteliğinde' (§C güç notu)
