# H01 — Sonuç (kartın "Sonuç" bölümü; ön-kayıtlı kart `H01.md` hash kapsamında olduğu için ayrı dosya)

*deney-tahlilci · 2026-10-17 · K4c tur 1. Ayrıntı: `sonuclar/tahlil-tur1.md` §2, sayılar `sonuclar/tahlil-tur1-sayilar.json`
(`scripts/tahlil_tur1.py`, CPU). Kart üstü (`H01.md`, sha256 `642cbda6…`) değiştirilmedi.*

- **Koşumlar:** `20261016-173414_H01_ada10_s0`, `20261016-191512_H01_ada10_s1`, `20261016-205539_H01_ada10_s2`
  (ebeveyn: `20261014-175107_baseline_s0`, `20261014-193251_baseline_s1`, `20261014-211400_baseline_s2`); ADA üretimi
  `20261016-115354_H01_ada10_uretim_s0` (11 400 kaynak → 9 386 başarılı, ASR_train 0.844, sha `47583f91…`).
- **Ölçülen (n=3, seed eşleştirilmiş, val):**
  - `val_aua_textfooler` **0.4423 ± 0.0032** (0.446 / 0.441 / 0.440) ve baseline 0.158 ± 0.020 → **Δ +28.43 puan**
    (seed Δ'ları +29.6 / +29.8 / +25.9), eşleştirilmiş t p = 0.0020. Örnek-bootstrap (B=10 000) GA95 **[+26.2, +30.6]**.
    Seed başına McNemar p < 1e-60. Geçiş: H01 sağ kalıp baseline düşen 305/308/277, ters yönde 9/10/18.
  - `val_accuracy` 0.9509 ± 0.0020 → Δ **+0.04 puan**, p = 0.655 (bedel yok).
  - Artefaktsız AuA (792/seed) 0.4322 ± 0.0015 ve baseline 0.1540 → **Δ +27.8 puan** (p = 0.0017; GA95 [+25.3, +30.3]).
    Bu, genel Δ'nın 0.98 katı (eşik ≥ 0.5×) → koşul tutuyor.
  - Sızıntısız AuA 0.4454 / 0.4404 / 0.4394. ECE 0.0275 (baseline 0.0275), NLL 0.175 (0.174): kalibrasyon değişmedi.
  - ASR 0.533 (baseline 0.833). Başarılı saldırıda ortalama sorgu 309 (baseline 277). Başarısız saldırıda ortalama sorgu ≈580
    (baseline ≈570); arama sonuna kadar gidiyor. Değişen kelime %26.4 (baseline %24.8). Eğitim süresi ebeveynin 1.046 katı.
  - Sınıf ΔAuA: World +30.9, Sports +38.7, Business +22.0, Sci/Tech +22.1 (ortalama +28.4). Ön-kayıtlı sınıf iddiası
    **kısmen tutmadı**: World ortalamanın üstünde, Sci/Tech altında.
- **Karar: TUT** (öneri; kural gereği). ΔAuA ≥ +8.9 ve p < 0.05, Δval_acc ≥ −1.0 ve artefaktsız Δ ≥ 0.5× genel koşullarının
  üçü de sağlandı. İNCELE eşiği (Δ > +35 veya AuA > 0.60) aşılmadı; sızıntı, maskeleme ve s0-özgüllüğü kontrollerinin hepsi temiz.
  **Kayıtlı uyarılar (TUT'u kaldırmaz, makale gizlemez):**
  - (i) Δ ön-kayıtlı bandın (+8…+20) üstünde ve ρmax'a duyarlı. Post-hoc ρmax 0.3'te Δ +19.8, 0.2'de +14.2 puan. Kazancın
    ≈8.6 puanı, %30'dan fazla kelime değiştiren (çoğu etiket-koruyucu olmayan) saldırıların başarısız kalmasından geliyor.
  - (ii) Eğitimde ve ölçümde aynı tarif ve aynı aday uzayı kullanıldı. Transfer (PWWS) ölçülmeden "genel dayanıklılık" denemez.
  - (iii) Ön-kayıtlı Sci/Tech iddiası tutmadı.
  - (iv) Üç seed aynı ADA kümesini paylaşıyor. Seed std'si (0.32 puan) ADA üretim varyansını içermiyor.
- **Öğrenilen:** Baseline s0'a karşı bir kez üretilmiş TextFooler örnekleriyle (%8.2 ek veri) yapılan statik ADA, uyarlamalı
  TextFooler altında doğruluğu 15.8'den 44.2'ye çıkarıyor (+28.4 puan, temiz bedel yok). Ancak kazancın yaklaşık üçte biri,
  ρmax'sız protokolün ağır pertürbasyon bölgesinde. Literatür tarzı ρmax 0.3 ile post-hoc okuma Δ'yı +19.8'e indiriyor.
  Tarife özgü pay K5'teki PWWS transferiyle ayrılacak.
