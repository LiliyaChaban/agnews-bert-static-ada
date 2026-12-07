# Beklenti Kapısı — kuyruk `tur2-pwws` aşama 1 → **GEÇTİ**
*2026-10-20 15:06* · metrik `val_aua_pwws` (max) · beklenti: `tur2-pwws.beklenti.json` · 8 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| pwws_H01_ada10_duman | 1 | 0.7 | 0.7 | 51.8 |
| pwws_bolme_esdegerlik | 1 | 0.35 | 0.35 | 80.5 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
| 🟢 OK | aralik | pwws_bolme_esdegerlik: ort 0.35 ∈ [0.0, 0.8] (notlar/literatur-cipa.md'de PWWS x AG News x BERT-base değeri YOK (2026-10-20 kontrolü: PWWS yalnız 'ikincil saldırı önerisi' ve Li'21 ADA'nın PWWS ile üretilmiş olabileceği notu olarak geçiyor) -> literatür çıpası değil, MEKANİK geniş aralık; 0.80 üstü (temiz ~0.95) = saldırı fiilen çalışmıyor (WordNet/NLTK yüklenmedi)) |
| 🟢 OK | aralik | pwws_H01_ada10_duman: ort 0.7 ∈ [0.0, 0.95] (mekanik: n=10; 0.95 üstü = hiçbir saldırı başarılamadı/denenmedi) |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_duman/s0 saldiri_basarili=2 ∈ [1,20] |
| 🟢 OK | ikincil_aralik | pwws_bolme_esdegerlik/s0 saldiri_basarili=12 ∈ [1,20] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_duman/s0 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | pwws_bolme_esdegerlik/s0 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | pwws_bolme_esdegerlik/s0 pesd_n=20 ∈ [20,20] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_duman/s0 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_bolme_esdegerlik/s0 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_duman/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_bolme_esdegerlik/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_duman/s0 transfer_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_duman/s0 transfer_b0_n=1000 ∈ [1000,1000] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_duman/s0 ckpt_metrics_sha_ayni=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_duman/s0 val_pert_kelime_pct=3.6 ∈ [1.0,60.0] |
| 🟢 OK | ikincil_aralik | pwws_bolme_esdegerlik/s0 val_pert_kelime_pct=18.68 ∈ [1.0,60.0] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_duman/s0 val_sorgu_ort=334.9 ∈ [20,5000] |
| 🟢 OK | ikincil_aralik | pwws_bolme_esdegerlik/s0 val_sorgu_ort=336.5 ∈ [20,5000] |
