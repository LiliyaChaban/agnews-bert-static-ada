# H04 — Sonuç (kart `H04.md` ön-kayıtlı, hash `ONKAYIT-H04.sha256`; bu dosya kart dışıdır)

**Sınıf: K1 — adversaryal seçim baskın** (mekanik, `scripts/h04_karar.py`, `sonuclar/h04-karar.md|json`, 2026-11-07). Keşif niteliğinde, n = 3, yalnız val, test-sonrası.

## Koşumlar
- H04 TF (uyarlamalı, 1 000 val): `20261106-210826_H04_rastgele_ikame_s0`, `20261106-224630_…_s1`, `20261107-002407_…_s2` (kuyruk `tur3-h04-v2`).
- H04 PWWS-500 (uyarlamalı, kendi modeli): `20261107-020223/-020714/-021204_pwws_H04_rastgele_ikame_s{0,1,2}` (`tur3-h04p-v2`).
- Referanslar (§F.4, yeniden koşulmadı): B ve H01 TF/PWWS koşumları kartta listelenenlerle aynı. Alt küme sha, sıra ve seed eşleşmesi denetlendi, K0 nedeni yok.
- ADA sha 6fbf7671… (≠ H01 47583f91…), sorgu 0, eğitim dosyası sha 8f83b3e2 (üç seed'de aynı).

## Ana sonuçlar
| | TextFooler (birincil) | PWWS (tutarlılık) |
|---|---|---|
| AuA B / H01 / H04 | 0.158 / 0.442 / 0.222 | 0.357 / 0.617 / 0.413 |
| Δ4 = H04 − B | +6.37 [+5.00, +7.73], seed +8.7/+9.4/+1.0, p4 = 0.14 | +5.60 [+3.47, +7.80], p4 = 0.07 |
| D = H01 − H04 | **+22.07 [+20.07, +24.07], pD = 0.004** | +20.47 [+17.67, +23.40], pD = 0.0005 |
| R = Δ4/Δ1 | **0.224 [0.181, 0.267]** (Δ1 = +28.43) | 0.215 [0.139, 0.288] (Δ1 = +26.07, §F.1) |

- PWWS tutarlılığı: iki tarifte de K1; makale cümlesine nitelik eklenmez (§F.2).
- val_acc Δ −0.07 (p = 0.36), bedel bayrağı yok. Artefaktsız Δ4 +6.48 (n = 792).
- ρmax okuması: R 0.223 (ρ0.5), 0.217 (ρ0.3), 0.271 (ρ0.2). Ön-kayıtlı "R_ρ0.3 < R_yok" mekanik olarak tuttu (0.217 < 0.224), ama fark ihmal edilebilir; makalede "rastgele payı pertürbasyon düzeyinden büyük ölçüde bağımsız" diye yazılır.
- Transfer (B s0 TF metinleri, karar girdisi değil): 0.743 / 0.669 / 0.643.

## Ön-kayıtlı öngörülerle karşılaştırma
| Öngörü | Gerçekleşen | Durum |
|---|---|---|
| Tasarımcı önceli Δ4 ≈ +12 (%80 bandı +5 … +22), R ≈ 0.42 | Δ4 +6.4, R 0.22 | Bandın alt ucunda |
| Hs: Δ4 ≤ +10 ve D ≥ +18 | +6.4 ve +22.1 | Tuttu |
| Ha: Δ4 ≥ +23 ve D < +5 | — | Tutmadı |
| PWWS Δ4 +4 … +20 | +5.6 | Tuttu |
| Δval_acc −0.3 … +0.3 | −0.07 | Tuttu |
| B s0 kandırma oranı 0.05 … 0.35 (aşama aralığı 0.03 … 0.40) | **0.0099** | **Tutmadı** (teşhis: `sonuclar/beklenti-ihlali-tur3-h04.md`, Y23) |

## Sapmalar / açıklama zorunlulukları
1. İlk oturum (`tur3-h04`) kandırma kapısında durdu. Aralık değiştirilmedi; v2'de satır yalnız tanı olarak koştu (kullanıcı onayı, Y23).
2. Seed s2'de Δ4 yalnız +1.0 (s0/s1 +8.7/+9.4); seed varyansı yüksek, p4 = 0.14. "Rastgele ikame B'yi anlamlı iyileştirir" denemez; yalnız "en çok küçük bir kazanç" denebilir.
3. GPU: ilk oturum ≈0.35 sa + v2 ≈5.5 sa ≈ 5.85 sa (kümülatif sınır 6.5 içinde).

## §D makale cümlesi (betik çıktısı)
Test kümesi açıldıktan sonra yalnız validation'da, ön-kayıtlı olarak koşulan keşif niteliğinde bir mekanizma kontrolü (H04; 3 seed, test'te koşulmadı): Aynı kaynak örneklerde, örnek başına aynı sayıda kelimenin aynı aday uzayından modelden bağımsız rastgele ikamesi, TextFooler-ADA'nın val kazancının yalnız %22'sini verdi (Δ +6.4 ve +28.4; fark +22.1 [+20.1, +24.1]). Kazancın çoğu, ikamelerin modele karşı adversaryal seçilmesine bağlıdır.

Destekleyici tanı: rastgele ikameli metinler B s0'ı yalnız %1 oranında kandırıyor, H01 metinleri ise tanım gereği ≈%100.
