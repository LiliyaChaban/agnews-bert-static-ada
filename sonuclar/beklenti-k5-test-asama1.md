# Beklenti Kapısı — kuyruk `k5-test` aşama 1 → **GEÇTİ**
*2026-10-28 16:28* · metrik `k5_olcum_tamam` (max) · beklenti: `k5-test.beklenti.json` · 6 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| k5_test_valkapi_baseline | 1 | 1 | 1 | 151.5 |
| k5_test_valkapi_H01_ada10 | 1 | 1 | 1 | 174.7 |
| k5_test_valkapi_H02_ens3 | 1 | 1 | 1 | 210.2 |
| k5_test_valkapi_H03_freelb | 1 | 1 | 1 | 139.3 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 4 başarılı koşum (en az 4) |
| 🟢 OK | aralik | k5_test_valkapi_baseline: ort 1 ∈ [1, 1] (mekanik: ölçüm tamamlandı bayrağı) |
| 🟢 OK | aralik | k5_test_valkapi_H01_ada10: ort 1 ∈ [1, 1] (mekanik: ölçüm tamamlandı bayrağı) |
| 🟢 OK | aralik | k5_test_valkapi_H02_ens3: ort 1 ∈ [1, 1] (mekanik: ölçüm tamamlandı bayrağı) |
| 🟢 OK | aralik | k5_test_valkapi_H03_freelb: ort 1 ∈ [1, 1] (mekanik: ölçüm tamamlandı bayrağı) |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_baseline/s0 k5_val_yeniden_uretim_gecti=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H01_ada10/s0 k5_val_yeniden_uretim_gecti=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H02_ens3/s0 k5_val_yeniden_uretim_gecti=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H03_freelb/s0 k5_val_yeniden_uretim_gecti=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_baseline/s0 k5_val_acc_fark_ornek=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H01_ada10/s0 k5_val_acc_fark_ornek=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H02_ens3/s0 k5_val_acc_fark_ornek=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H03_freelb/s0 k5_val_acc_fark_ornek=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_baseline/s0 k5_val_pred_uyum=1 ∈ [0.999,1.0] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H01_ada10/s0 k5_val_pred_uyum=1 ∈ [0.999,1.0] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H02_ens3/s0 k5_val_pred_uyum=1 ∈ [0.999,1.0] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H03_freelb/s0 k5_val_pred_uyum=1 ∈ [0.999,1.0] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_baseline/s0 k5_val_textfooler_esit_oran=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H01_ada10/s0 k5_val_textfooler_esit_oran=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H02_ens3/s0 k5_val_textfooler_esit_oran=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H03_freelb/s0 k5_val_textfooler_esit_oran=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_baseline/s0 k5_val_pwws_esit_oran=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H01_ada10/s0 k5_val_pwws_esit_oran=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_baseline/s0 k5_val_transfer_fark=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H01_ada10/s0 k5_val_transfer_fark=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_baseline/s0 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H01_ada10/s0 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H02_ens3/s0 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H03_freelb/s0 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_baseline/s0 pwws_saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H01_ada10/s0 pwws_saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H02_ens3/s0 pwws_saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H03_freelb/s0 pwws_saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_baseline/s0 ckpt_metrics_sha_ayni=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H01_ada10/s0 ckpt_metrics_sha_ayni=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H02_ens3/s0 ckpt_metrics_sha_ayni=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H03_freelb/s0 ckpt_metrics_sha_ayni=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_baseline/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H01_ada10/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H02_ens3/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H03_freelb/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_baseline/s0 saldiri_n=50 ∈ [50,50] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H01_ada10/s0 saldiri_n=50 ∈ [50,50] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H02_ens3/s0 saldiri_n=50 ∈ [50,50] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H03_freelb/s0 saldiri_n=50 ∈ [50,50] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_baseline/s0 transfer_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H01_ada10/s0 transfer_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H02_ens3/s0 transfer_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H03_freelb/s0 transfer_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_baseline/s0 transfer_b0_n=1000 ∈ [1000,1000] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H01_ada10/s0 transfer_b0_n=1000 ∈ [1000,1000] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H02_ens3/s0 transfer_b0_n=1000 ∈ [1000,1000] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H03_freelb/s0 transfer_b0_n=1000 ∈ [1000,1000] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_baseline/s0 val_transfer_b0_oz_dogru_oran=0.001255 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_baseline/s0 saldiri_sure_sn=67.3 ∈ [5,1200] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H01_ada10/s0 saldiri_sure_sn=77.3 ∈ [5,1200] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H02_ens3/s0 saldiri_sure_sn=102.3 ∈ [5,1200] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H03_freelb/s0 saldiri_sure_sn=67.4 ∈ [5,1200] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_baseline/s0 gpu_tepe_bellek_mib_gpu0=1385 ∈ [300,15000] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H01_ada10/s0 gpu_tepe_bellek_mib_gpu0=1385 ∈ [300,15000] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H02_ens3/s0 gpu_tepe_bellek_mib_gpu0=2159 ∈ [300,15000] |
| 🟢 OK | ikincil_aralik | k5_test_valkapi_H03_freelb/s0 gpu_tepe_bellek_mib_gpu0=1293 ∈ [300,15000] |
