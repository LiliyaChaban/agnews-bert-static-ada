# Ablasyon (val, 3 seed, seed-eşleştirmeli; fark = ablasyon − tam model, puan)

| kod | ablasyon | metrik | ort ± std | fark vs A0 | p |
|---|---|---|---|---|---|
| A0 | tam model (H01: train + 9 386 TF-ADA) | val_aua_textfooler | 0.4423 ± 0.0032 | +0.00 |  |
| A0 | tam model (H01: train + 9 386 TF-ADA) | val_aua_pwws | 0.6173 ± 0.0181 | +0.00 |  |
| A0 | tam model (H01: train + 9 386 TF-ADA) | val_accuracy | 0.9509 ± 0.0020 | +0.00 |  |
| A1 | ADA satırları çıkarıldı (= baseline) | val_aua_textfooler | 0.1580 ± 0.0202 | -28.43 | 0.002 |
| A1 | ADA satırları çıkarıldı (= baseline) | val_aua_pwws | 0.3567 ± 0.0155 | -26.07 | 0.0031 |
| A1 | ADA satırları çıkarıldı (= baseline) | val_accuracy | 0.9506 ± 0.0012 | -0.04 | 0.6547 |
| A2 | ADA seçimi rastgele (H04: aynı kaynak/k_i/aday uzayı, sorgusuz) | val_aua_textfooler | 0.2217 ± 0.0266 | -22.07 | 0.0041 |
| A2 | ADA seçimi rastgele (H04: aynı kaynak/k_i/aday uzayı, sorgusuz) | val_aua_pwws | 0.4127 ± 0.0155 | -20.47 | 0.0005 |
| A2 | ADA seçimi rastgele (H04: aynı kaynak/k_i/aday uzayı, sorgusuz) | val_accuracy | 0.9498 ± 0.0002 | -0.11 | 0.4123 |

Not: n = 3, df = 2. H04 kartı (§C) için örnek-bootstrap GA'ları `sonuclar/h04-karar.md`'dedir. PWWS 500 örnek, TF 1 000 örnek, accuracy 6 000 val örneği; tümü uyarlamalı.
