# Replikasyon Kapısı — YEŞİL
*2026-10-15 10:39* · metrik `val_aua_textfooler` (yüksek iyi)

| | değer |
|---|---|
| Literatür değeri/aralığı | 0.125 – 0.191 |
| Kaynak | BERT-base AG TextFooler altı acc: Jin+ AAAI'20 Tablo 3 (12.5, orijinal kod, 1000 test örneği); Li+ EMNLP'21 Tablo 2 (19.1, TextAttack tarifi + kısıtlar). Bizim: TextAttack 0.3.10 TextFoolerJin2019, val'den 1000 sınıf-katmanlı örnek |
| Tolerans (mutlak) | ±0.025 → kabul aralığı [0.1, 0.216] |
| Bizim baseline (baseline) | **0.158 ± 0.0202** (n=3 seed: 0, 1, 2) |
| Seed değerleri | 0.15, 0.143, 0.181 |

**Karar:** YEŞİL — Baseline literatür aralığını tolerans içinde tekrarlıyor. Manipülasyon fazı açılabilir.

Bu tablo makalenin Deneysel Kurulum bölümüne "baseline replikasyonu" olarak girer
(literatür değeri `kaynak: literatur` etiketiyle evidence.json'a alınır).
