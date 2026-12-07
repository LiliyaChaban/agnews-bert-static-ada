# Beklenti Kapısı — kuyruk `tur2-pwws` aşama 3 → **GEÇTİ**
*2026-10-21 19:56* · metrik `val_aua_pwws` (max) · beklenti: `tur2-pwws.beklenti.json` · 6 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| pwws_baseline | 3 | 0.3567 | 0.352, 0.344, 0.374 | 297.2 |
| pwws_H01_ada10 | 3 | 0.6173 | 0.638, 0.604, 0.61 | 321.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 6 başarılı koşum (en az 6) |
| 🟢 OK | farkli_seedler_farkli | pwws_baseline: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | pwws_H01_ada10: seed'ler farklı |
| 🟢 OK | aralik | pwws_baseline: ort 0.3567 ∈ [0.0, 0.7] (notlar/literatur-cipa.md'de PWWS x AG News x BERT-base değeri YOK (2026-10-20 kontrolü: PWWS yalnız 'ikincil saldırı önerisi' ve Li'21 ADA'nın PWWS ile üretilmiş olabileceği notu olarak geçiyor) -> literatür çıpası değil, MEKANİK geniş aralık) |
| 🟢 OK | aralik | pwws_H01_ada10: ort 0.6173 ∈ [0.0, 0.9] (mekanik) |
| 🟢 OK | yon_vs | pwws_H01_ada10 vs pwws_baseline: yönlü fark +0.2607, beklenen + (en az -0.2) |
| 🟢 OK | tavan | pwws_H01_ada10 vs pwws_baseline: kazanç +0.2607 ≤ tavan 0.35  |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s0 delta_aua_pwws_vs_ebeveyn=0.286 ∈ [-0.2,0.35] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s1 delta_aua_pwws_vs_ebeveyn=0.26 ∈ [-0.2,0.35] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s2 delta_aua_pwws_vs_ebeveyn=0.236 ∈ [-0.2,0.35] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s0 pwws_ref_bulundu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s1 pwws_ref_bulundu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s2 pwws_ref_bulundu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s0 pwws_kayit_ayni_oran_vs_ebeveyn=0.4 ∈ [0.0,0.9] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s1 pwws_kayit_ayni_oran_vs_ebeveyn=0.388 ∈ [0.0,0.9] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s2 pwws_kayit_ayni_oran_vs_ebeveyn=0.404 ∈ [0.0,0.9] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s0 transfer_b0_oz_dogru_oran=0.001255 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s0 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s0 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s1 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s1 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s2 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s2 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s0 saldiri_n=500 ∈ [500,500] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s0 saldiri_n=500 ∈ [500,500] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s1 saldiri_n=500 ∈ [500,500] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s1 saldiri_n=500 ∈ [500,500] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s2 saldiri_n=500 ∈ [500,500] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s2 saldiri_n=500 ∈ [500,500] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s0 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s0 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s1 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s1 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s2 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s2 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s1 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s1 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s2 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s2 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s0 transfer_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s0 transfer_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s1 transfer_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s1 transfer_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s2 transfer_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s2 transfer_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s0 ckpt_metrics_sha_ayni=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s0 ckpt_metrics_sha_ayni=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s1 ckpt_metrics_sha_ayni=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s1 ckpt_metrics_sha_ayni=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s2 ckpt_metrics_sha_ayni=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s2 ckpt_metrics_sha_ayni=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s0 val_aua_pwws_sizinti_haric_n=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s0 val_aua_pwws_sizinti_haric_n=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s1 val_aua_pwws_sizinti_haric_n=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s1 val_aua_pwws_sizinti_haric_n=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s2 val_aua_pwws_sizinti_haric_n=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s2 val_aua_pwws_sizinti_haric_n=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s0 val_pert_kelime_pct=20.45 ∈ [1.0,60.0] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s0 val_pert_kelime_pct=18.39 ∈ [1.0,60.0] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s1 val_pert_kelime_pct=18.56 ∈ [1.0,60.0] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s1 val_pert_kelime_pct=18.44 ∈ [1.0,60.0] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s2 val_pert_kelime_pct=17.13 ∈ [1.0,60.0] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s2 val_pert_kelime_pct=19.03 ∈ [1.0,60.0] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s0 val_sorgu_ort=343.9 ∈ [20,5000] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s0 val_sorgu_ort=372.2 ∈ [20,5000] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s1 val_sorgu_ort=341.3 ∈ [20,5000] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s1 val_sorgu_ort=369 ∈ [20,5000] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s2 val_sorgu_ort=339.8 ∈ [20,5000] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s2 val_sorgu_ort=370.1 ∈ [20,5000] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s0 saldiri_sure_sn=277.8 ∈ [30,5400] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s0 saldiri_sure_sn=302.8 ∈ [30,5400] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s1 saldiri_sure_sn=277.8 ∈ [30,5400] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s1 saldiri_sure_sn=302.7 ∈ [30,5400] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s2 saldiri_sure_sn=277.6 ∈ [30,5400] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s2 saldiri_sure_sn=297.6 ∈ [30,5400] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s0 gpu_tepe_bellek_mib_gpu0=1299 ∈ [300,15000] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s0 gpu_tepe_bellek_mib_gpu0=1299 ∈ [300,15000] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s1 gpu_tepe_bellek_mib_gpu0=1299 ∈ [300,15000] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s1 gpu_tepe_bellek_mib_gpu0=1299 ∈ [300,15000] |
| 🟢 OK | ikincil_aralik | pwws_baseline/s2 gpu_tepe_bellek_mib_gpu0=1299 ∈ [300,15000] |
| 🟢 OK | ikincil_aralik | pwws_H01_ada10/s2 gpu_tepe_bellek_mib_gpu0=1299 ∈ [300,15000] |
