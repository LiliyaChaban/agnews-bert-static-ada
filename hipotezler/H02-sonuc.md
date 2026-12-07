# H02 — Sonuç (kartın "Sonuç" bölümü; ön-kayıtlı kart `H02.md` hash kapsamında olduğu için ayrı dosya)

*deney-tahlilci · 2026-10-17 · K4c tur 1. Ayrıntı: `sonuclar/tahlil-tur1.md` §3, sayılar `sonuclar/tahlil-tur1-sayilar.json`.
Kart üstü (`H02.md`, sha256 `5f7c7630…`) değiştirilmedi.*

- **Koşumlar:** `20261016-112559_H02_ensemble_s0` (Aşama A, ens3 = baseline s0+s1+s2, uyarlamalı TF, 1 000 val).
  Duman/ön-uçuş: `20261016-112002_H02_ensemble_duman_s0`, `20261016-112211_H02_ensemble_onucus_s0`.
  Aşama B (`tur1-h02b`) **koşulmadı**: `asama_b_kosul.py` rc=1 (`sonuclar/h02-asama-b-kosul.json`), ön-kayıtlı kural.
- **Doğruluk denetimi (önce):** ensemble'ın 6 000 val'deki acc'si 0.95217, referansla fark 0, ±0.0005 içinde. Alt kümede temiz
  tahmin uyumu 0.999 (≥ 0.99). İkisi de geçti; metrik geçerli.
- **Ölçülen:** uyarlamalı AuA **0.144**. Tekil ortalama 0.158 (0.150 / 0.143 / 0.181) → **ΔAuA −1.4 puan**. Örnek düzeyinde
  eşleştirilmiş bootstrap GA95 [−2.9, +0.07] (kuyruk). Tahlilcinin bağımsız yeniden hesabı [−2.83, +0.03] (B=10 000, farklı
  tohum; aynı sonuç).
  - Artefaktsız AuA 0.131 (tekil ortalama 0.154). Sınıf Δ: World −0.5, Sports −3.2, Business −0.7, Sci/Tech −1.2.
  - ASR 0.848. Başarılı saldırıda sorgu 283 (tekil ≈277); `sorgu_orani_vs_tekil` 1.005. Değişen kelime %25.7. ECE 0.0267.
  - Transfer AuA (üç baseline'ın başarılı metinleri ensemble'a ileri geçişle) ortalama **0.651** (0.528 / 0.704 / 0.721). Fark
    transfer − uyarlamalı = **+50.7 puan**; A12 ön-kaydı (≥ +10) tuttu. Çıkarım maliyeti ve parametre 3 kat (328 M).
- **Karar: ÖLDÜR** (ön-kayıtlı kural). Aşama A'da ΔAuA −1.4 < +2.0 ve GA alt sınırı ≤ 0. Yön beklenen bandın (0…+5) altında
  ama mekanizma açıklanabiliyor (ortak kırılgan yönler; He 2017), bu yüzden İNCELE gerekmiyor.
- **Öğrenilen (başarısız denemeler tablosu cümlesi):** "Üç baseline seed'inin logit-ortalaması ensemble'ı, kendisine uyarlanmış
  TextFooler altında tekil modellerden daha dayanıklı değildir (AuA 14.4 ve 15.8; Δ −1.4 puan, GA95 [−2.9, +0.1]). Aynı
  ensemble'ı tekil modellerin adversaryal metinleriyle (transfer) ölçmek ise AuA'yı 65.1'e çıkarır. Yani transfer
  değerlendirmesi, sıfır olan ensemble kazancını +50.7 puan abartır. Değerlendirme 3× çıkarım maliyetiyle yapılmıştır."
