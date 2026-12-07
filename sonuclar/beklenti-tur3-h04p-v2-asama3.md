# Beklenti Kapısı — kuyruk `tur3-h04p-v2` aşama 3 → **GEÇTİ**
*2026-11-07 18:25* · metrik `val_aua_pwws` (max) · beklenti: `tur3-h04p-v2.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| pwws_H04_rastgele_ikame | 3 | 0.4127 | 0.43, 0.408, 0.4 | 285.2 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
| 🟢 OK | aralik | pwws_H04_rastgele_ikame: ort 0.4127 ∈ [0.33, 0.66] (kart Uygulama notu 5: val_aua_pwws ∈ [0.33, 0.66] (B 0.357 … H01 0.617 + pay)) |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s0 saldiri_n=500 ∈ [500,500] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s1 saldiri_n=500 ∈ [500,500] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s2 saldiri_n=500 ∈ [500,500] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s0 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s1 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s2 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s0 saldiri_temiz_uyum=0.998 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s1 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s2 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s0 ckpt_metrics_sha_ayni=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s1 ckpt_metrics_sha_ayni=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s2 ckpt_metrics_sha_ayni=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s0 pwws_egitim_run_bulundu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s1 pwws_egitim_run_bulundu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s2 pwws_egitim_run_bulundu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s0 transfer_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s1 transfer_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s2 transfer_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s0 transfer_b0_n=1000 ∈ [1000,1000] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s1 transfer_b0_n=1000 ∈ [1000,1000] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s2 transfer_b0_n=1000 ∈ [1000,1000] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s1 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s2 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s0 val_pert_kelime_pct=20.89 ∈ [1.0,60.0] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s1 val_pert_kelime_pct=17.83 ∈ [1.0,60.0] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s2 val_pert_kelime_pct=18.84 ∈ [1.0,60.0] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s0 val_sorgu_ort=352.6 ∈ [20,5000] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s1 val_sorgu_ort=344.9 ∈ [20,5000] |
| 🟢 OK | ikincil_aralik | pwws_H04_rastgele_ikame/s2 val_sorgu_ort=346.1 ∈ [20,5000] |
