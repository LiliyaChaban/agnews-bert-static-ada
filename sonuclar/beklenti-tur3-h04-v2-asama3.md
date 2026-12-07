# Beklenti Kapısı — kuyruk `tur3-h04-v2` aşama 3 → **GEÇTİ**
*2026-11-07 18:25* · metrik `val_aua_textfooler` (max) · beklenti: `tur3-h04-v2.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H04_rastgele_ikame | 3 | 0.2217 | 0.237, 0.237, 0.191 | 5876.6 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
| 🟢 OK | farkli_seedler_farkli | H04_rastgele_ikame: seed'ler farklı |
| 🟢 OK | aralik | H04_rastgele_ikame: ort 0.2217 ∈ [0.14, 0.5] (kart Uygulama notu 5: aşama 3 val_aua ∈ [0.14, 0.50] (B 0.158 … H01 0.442 + pay). Alt ucun ihlali hata değil, K1-0 bölgesidir; tahlilci + h04_karar.py karar verir) |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s0 val_aua_textfooler=0.237 ∈ [0.0,0.6] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s1 val_aua_textfooler=0.237 ∈ [0.0,0.6] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s2 val_aua_textfooler=0.191 ∈ [0.0,0.6] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s0 delta_aua_vs_ebeveyn=0.087 ∈ [-1.0,0.35] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s1 delta_aua_vs_ebeveyn=0.094 ∈ [-1.0,0.35] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s2 delta_aua_vs_ebeveyn=0.01 ∈ [-1.0,0.35] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s0 val_accuracy=0.9498 ∈ [0.94,0.956] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s1 val_accuracy=0.95 ∈ [0.94,0.956] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s2 val_accuracy=0.9497 ∈ [0.94,0.956] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s0 delta_acc_vs_ebeveyn=-0.001333 ∈ [-1.0,0.008] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s1 delta_acc_vs_ebeveyn=-0.001333 ∈ [-1.0,0.008] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s2 delta_acc_vs_ebeveyn=0.0005 ∈ [-1.0,0.008] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s0 egitim_sure_orani_vs_ebeveyn=1.038 ∈ [0.5,1.3] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s1 egitim_sure_orani_vs_ebeveyn=1.036 ∈ [0.5,1.3] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s2 egitim_sure_orani_vs_ebeveyn=1.051 ∈ [0.5,1.3] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s0 n_train_ozgun=1.14e+05 ∈ [114000,114000] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s1 n_train_ozgun=1.14e+05 ∈ [114000,114000] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s2 n_train_ozgun=1.14e+05 ∈ [114000,114000] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s0 ada_n_eklenen=9386 ∈ [9386,9386] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s1 ada_n_eklenen=9386 ∈ [9386,9386] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s2 ada_n_eklenen=9386 ∈ [9386,9386] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s0 saldiri_n=1000 ∈ [1000,1000] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s1 saldiri_n=1000 ∈ [1000,1000] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s2 saldiri_n=1000 ∈ [1000,1000] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s0 saldiri_temiz_uyum=0.998 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s1 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s2 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s0 kopru_uyum_fark=0.0001667 ∈ [0.0,0.0017] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s1 kopru_uyum_fark=0.0001667 ∈ [0.0,0.0017] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s2 kopru_uyum_fark=0 ∈ [0.0,0.0017] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s1 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s2 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s0 kayip_dustu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s1 kayip_dustu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s2 kayip_dustu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s0 val_pert_kelime_pct=26.09 ∈ [5.0,45.0] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s1 val_pert_kelime_pct=24.14 ∈ [5.0,45.0] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s2 val_pert_kelime_pct=25.35 ∈ [5.0,45.0] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s0 saldiri_sure_sn=648.2 ∈ [60,10800] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s1 saldiri_sure_sn=638.4 ∈ [60,10800] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s2 saldiri_sure_sn=623.4 ∈ [60,10800] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s0 gpu_tepe_bellek_mib_gpu0=3249 ∈ [500,15000] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s1 gpu_tepe_bellek_mib_gpu0=3249 ∈ [500,15000] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame/s2 gpu_tepe_bellek_mib_gpu0=3249 ∈ [500,15000] |
