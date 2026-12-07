# Replikasyon Kapısı — YEŞİL
*2026-10-15 10:39* · metrik `val_accuracy` (yüksek iyi)

| | değer |
|---|---|
| Literatür değeri/aralığı | 0.9443 – 0.9514 |
| Kaynak | BERT-base-uncased AG News test acc aralığı: Jin+ AAAI'20 Tablo 2 (94.6, doi:10.1609/aaai.v34i05.6311); Li+ EMNLP'21 Tablo 2 (94.5, doi:10.18653/v1/2021.emnlp-main.251); Sun+ CCL'19 Tablo 6 (94.75, doi:10.1007/978-3-030-32381-3_16); TextAttack bert-base-uncased-ag-news kartı (95.14); Valdes Gonzalez arXiv:2602.06370 Tablo 4 (94.43±0.10, 3 seed). Bizim: val-proxy (6K, train'den seed2026), 114K eğitim, max_len 128 |
| Tolerans (mutlak) | ±0.003 → kabul aralığı [0.9413, 0.9544] |
| Bizim baseline (baseline) | **0.9506 ± 0.00121** (n=3 seed: 0, 1, 2) |
| Seed değerleri | 0.9512, 0.9513, 0.9492 |

**Karar:** YEŞİL — Baseline literatür aralığını tolerans içinde tekrarlıyor. Manipülasyon fazı açılabilir.

Bu tablo makalenin Deneysel Kurulum bölümüne "baseline replikasyonu" olarak girer
(literatür değeri `kaynak: literatur` etiketiyle evidence.json'a alınır).
