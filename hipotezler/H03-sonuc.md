# H03 — Sonuç (kartın "Sonuç" bölümü; ön-kayıtlı kart `H03.md` hash kapsamında olduğu için ayrı dosya)

*deney-tahlilci · 2026-10-25 · K4c tur 2. Ayrıntı: `sonuclar/tahlil-tur2.md` §2, sayılar `sonuclar/tahlil-tur2-sayilar.json`
(`scripts/tahlil_tur2.py`, CPU). Kart üstü (`H03.md`, sha256 `702abd38…`) değiştirilmedi; `sha256sum -c ONKAYIT.sha256` 4/4 OK.*

- **Koşumlar:** `20261020-163324_H03_freelb_s0` (Oturum C), `20261023-144408_H03_freelb_s1`, `20261023-173854_H03_freelb_s2`
  (Oturum D). Ebeveyn: `20261014-175107_baseline_s0`, `20261014-193251_baseline_s1`, `20261014-211400_baseline_s2` (metrics
  `ebeveyn_run` ile eşleşti). Duman/ön-uçuş: `20261020-154457/154826_H03_freelb_duman_s0|s1`, `20261023-144050_H03_freelb_duman_s0`,
  ön-uçuş K=2 `20261020-160002|162048_H03_freelb_onucus_s0|s1`, K=0 kolu `20261020-155153|161244_H03_freelb_k0_onucus_s0|s1`.
- **FreeLB devrede (plasebo değil):** 3/3 koşumda `freelb_k=2`, 10 689 yükseliş adımı (oran 1.0), inf/NaN 0, ‖δ‖₂ ortalaması
  0.0416 (başlangıç 0.0289), adım süresi K3'ün 1.95–1.96 katı (DUR eşiği 2.6 değil).
- **Ölçülen (n=3, seed-eşleştirilmiş, val):**
  - `val_aua_textfooler` **0.1823 ± 0.0219** (0.195 / 0.195 / 0.157), baseline 0.158 ± 0.020 → **Δ +2.43 puan** (seed Δ'ları
    +4.5 / +5.2 / −2.4; fark std'si 4.2), eşleştirilmiş t **p = 0.421** (Welch p = 0.23). Örnek-bootstrap (seed ortalaması, B=10 000;
    model koşullu, eğitim varyansını içermez) GA95 [+1.2, +3.6]. Seed başına McNemar: s0 85/40 (p = 1e-4), s1 86/34 (p < 1e-4),
    **s2 41/65 (p = 0.025, H03 aleyhine)**.
  - `val_accuracy` 0.9526 ± 0.0017 → **Δ +0.19 puan** (+0.20 / +0.25 / +0.15), p = 0.020; örnek-bootstrap [+0.04, +0.39];
    seed başına McNemar p = 0.23 / 0.08 / 0.34. MDE₃ (0.51) altında; yön 3/3 tutarlı.
  - Artefaktsız AuA (792/seed) 0.194 / 0.196 / 0.154 → 0.181 vs 0.154, Δ +2.7 (p = 0.40), genel Δ'nın 1.13 katı.
  - ECE 0.0268 (baseline 0.0275), NLL 0.167 (0.174): değişmedi. Eğitim süresi ×1.97, GPU0 tepe belleği ×1.20.
  - Post-hoc ρmax 0.3: Δ +4.1 (p = 0.24); 0.2: +4.0 (p = 0.09).
  - Lider H01'e göre: AuA −26.0 puan (p = 0.002), val_acc +0.16 (p = 0.11).
- **Karar: ÖLDÜR** (ön-kayıtlı kural (a): ort ΔAuA +2.43 < +3.0). (b) tetiklenmedi (Δacc +0.19 ≥ −0.5). TUT koşulu (Δ ≥ +8.9 veya
  p < 0.05) sağlanmadı. BELİRSİZ bandına (+3.0 ≤ Δ < +8.9) 0.57 puan uzakta; kural nokta tahmini üzerinde yazıldığı için uygulanır
  (M9). İNCELE gerekmiyor: yön beklenen, büyüklük kart bandının (+4…+10) altında. Mekanizma: etki seed varyansı ölçeğinde
  (baseline seed std 2.0, H03 2.2 puan) ve K=2'de tek yükseliş adımıyla pertürbasyon küçük kalıyor. Marj artışı tutarsız:
  medyan marj 7.31 / 7.31 / 7.30, ebeveyn 6.56 / 7.22 / 7.26.
- **s2'nin baseline'ın altına düşmesi:** eğitim seed varyansı, arıza değil. Baseline s2 (0.181), baseline seed'lerinin en yükseği
  (diğerleri 0.150 / 0.143; seed'ler arası fark 3.8 puan). H03 s2 (0.157), baseline s0 ve s1'in üstünde kalıyor (+0.7 / +1.4).
  9 çapraz H03–baseline çiftinin 8'i pozitif, ortalaması yine +2.43. Seed eşleştirmesi varyansı düşürmüyor; baseline ve H03 seed
  değerleri ters yönde ilişkili. Yani Δ, seed'den seed'e değişen eğitim gürültüsüyle aynı büyüklükte.
- **Öğrenilen (başarısız denemeler tablosu cümlesi):** "FreeLB gömme-uzayı adversaryal eğitimi (K=2 iç adım, 3 epoch, TextDefender
  adım ayarları), eğitim maliyetini 1.97 katına çıkarırken uyarlamalı TextFooler altındaki doğruluğu 15.8'den 18.2'ye taşıdı
  (Δ +2.4 puan, p = 0.42, seed Δ'ları +4.5 / +5.2 / −2.4). Bu artış ön-kayıtlı öldürme eşiğinin (+3.0) ve literatürdeki FreeLB
  kazancının (+12.5; K=5, 10 epoch) altında kalıyor. Temiz doğrulukta küçük ve tutarlı bir artış (+0.19 puan, p = 0.02, MDE altında)
  ile kalibrasyon değişmedi. Etki, seed'ler arası eğitim varyansıyla (2.0 puan) aynı ölçekte. Ön-uçuşta (20 000 örnek, 1 epoch,
  100 saldırı) K=2 ile FreeLB'siz kol ayırt edilemedi (AuA 0.13'e karşı 0.14)."
