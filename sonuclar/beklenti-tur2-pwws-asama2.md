# Beklenti Kapısı — kuyruk `tur2-pwws` aşama 2 → **GEÇTİ**
*2026-10-20 15:11* · metrik `val_aua_pwws` (max) · beklenti: `tur2-pwws.beklenti.json` · 4 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| pwws_H01_ada10_onucus | 2 | 0.67 | 0.62, 0.72 | 76.3 |
| pwws_baseline_onucus | 2 | 0.44 | 0.46, 0.42 | 71.5 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 4 başarılı koşum (en az 4) |
| 🟢 OK | aralik | pwws_baseline_onucus: ort 0.44 ∈ [0.0, 0.7] (notlar/literatur-cipa.md'de PWWS x AG News x BERT-base değeri YOK (2026-10-20 kontrolü: PWWS yalnız 'ikincil saldırı önerisi' ve Li'21 ADA'nın PWWS ile üretilmiş olabileceği notu olarak geçiyor) -> literatür çıpası değil, MEKANİK geniş aralık; baseline TF-AuA 0.158 iken PWWS-AuA'nın temiz acc'nin ~3/4'ünü aşması saldırının çalışmadığını gösterir) |
| 🟢 OK | aralik | pwws_H01_ada10_onucus: ort 0.67 ∈ [0.0, 0.9] (mekanik (H01 TF-AuA 0.442; temiz 0.95)) |
| 🟢 OK | yon_vs | pwws_H01_ada10_onucus vs pwws_baseline_onucus: yönlü fark +0.23, beklenen + (en az -0.2) |
| 🟢 OK | tavan | pwws_H01_ada10_onucus vs pwws_baseline_onucus: kazanç +0.23 ≤ tavan 0.35  |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_onucus/s1 pwws_ref_bulundu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_onucus/s0 pwws_ref_bulundu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_onucus/s1 pwws_kayit_ayni_oran_vs_ebeveyn=0.44 ∈ [0.0,0.9] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_onucus/s0 pwws_kayit_ayni_oran_vs_ebeveyn=0.5 ∈ [0.0,0.9] |
| 🟢 OK | ikincil_aralik | pwws_baseline_onucus/s0 transfer_b0_oz_dogru_oran=0.001255 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_onucus/s1 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | pwws_baseline_onucus/s0 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | pwws_baseline_onucus/s1 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_onucus/s0 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_onucus/s1 saldiri_n=50 ∈ [50,50] |
| 🟢 OK | ikincil_aralik | pwws_baseline_onucus/s0 saldiri_n=50 ∈ [50,50] |
| 🟢 OK | ikincil_aralik | pwws_baseline_onucus/s1 saldiri_n=50 ∈ [50,50] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_onucus/s0 saldiri_n=50 ∈ [50,50] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_onucus/s1 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_baseline_onucus/s0 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_baseline_onucus/s1 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_onucus/s0 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_onucus/s1 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_baseline_onucus/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_baseline_onucus/s1 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_onucus/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_onucus/s1 transfer_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_baseline_onucus/s0 transfer_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_baseline_onucus/s1 transfer_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_onucus/s0 transfer_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_onucus/s1 ckpt_metrics_sha_ayni=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_baseline_onucus/s0 ckpt_metrics_sha_ayni=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_baseline_onucus/s1 ckpt_metrics_sha_ayni=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_onucus/s0 ckpt_metrics_sha_ayni=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_onucus/s1 val_pert_kelime_pct=15.45 ∈ [1.0,60.0] |
| 🟢 OK | ikincil_aralik | pwws_baseline_onucus/s0 val_pert_kelime_pct=21.62 ∈ [1.0,60.0] |
| 🟢 OK | ikincil_aralik | pwws_baseline_onucus/s1 val_pert_kelime_pct=20.38 ∈ [1.0,60.0] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_onucus/s0 val_pert_kelime_pct=7.03 ∈ [1.0,60.0] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_onucus/s1 val_sorgu_ort=384.9 ∈ [20,5000] |
| 🟢 OK | ikincil_aralik | pwws_baseline_onucus/s0 val_sorgu_ort=379.7 ∈ [20,5000] |
| 🟢 OK | ikincil_aralik | pwws_baseline_onucus/s1 val_sorgu_ort=369.1 ∈ [20,5000] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_onucus/s0 val_sorgu_ort=386.8 ∈ [20,5000] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_onucus/s1 saldiri_sure_sn=57.3 ∈ [10,1800] |
| 🟢 OK | ikincil_aralik | pwws_baseline_onucus/s0 saldiri_sure_sn=52.3 ∈ [10,1800] |
| 🟢 OK | ikincil_aralik | pwws_baseline_onucus/s1 saldiri_sure_sn=52.3 ∈ [10,1800] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_onucus/s0 saldiri_sure_sn=57.3 ∈ [10,1800] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_onucus/s1 gpu_tepe_bellek_mib_gpu0=1203 ∈ [300,15000] |
| 🟢 OK | ikincil_aralik | pwws_baseline_onucus/s0 gpu_tepe_bellek_mib_gpu0=1203 ∈ [300,15000] |
| 🟢 OK | ikincil_aralik | pwws_baseline_onucus/s1 gpu_tepe_bellek_mib_gpu0=1203 ∈ [300,15000] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10_onucus/s0 gpu_tepe_bellek_mib_gpu0=1203 ∈ [300,15000] |
