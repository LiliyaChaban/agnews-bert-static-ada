# Beklenti Kapısı — kuyruk `tur1-h01` aşama 3 → **GEÇTİ**
*2026-10-17 16:11* · metrik `val_aua_textfooler` (max) · beklenti: `tur1-h01.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H01_ada10 | 3 | 0.4423 | 0.446, 0.441, 0.44 | 6030.4 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
| 🟢 OK | farkli_seedler_farkli | H01_ada10: seed'ler farklı |
| 🟢 OK | aralik | H01_ada10: ort 0.4423 ∈ [0.2, 0.45] (H01 kartı uygulama notu 3: 'aşama 3'te val_aua ∈ [0.20, 0.45]' (baseline 0.158 + beklenen ΔAuA +8…+20 puan, Li 2021 T2 ADA +19.5). Alt ucun ihlali = kart beklentisinin altında (ÖLDÜR adayı), hata değil.) |
| 🟢 OK | ikincil_aralik | H01_ada10/s0 val_aua_textfooler=0.446 ∈ [0.0,0.6] |
| 🟢 OK | ikincil_aralik | H01_ada10/s1 val_aua_textfooler=0.441 ∈ [0.0,0.6] |
| 🟢 OK | ikincil_aralik | H01_ada10/s2 val_aua_textfooler=0.44 ∈ [0.0,0.6] |
| 🟢 OK | ikincil_aralik | H01_ada10/s0 delta_aua_vs_ebeveyn=0.296 ∈ [-1.0,0.35] |
| 🟢 OK | ikincil_aralik | H01_ada10/s1 delta_aua_vs_ebeveyn=0.298 ∈ [-1.0,0.35] |
| 🟢 OK | ikincil_aralik | H01_ada10/s2 delta_aua_vs_ebeveyn=0.259 ∈ [-1.0,0.35] |
| 🟢 OK | ikincil_aralik | H01_ada10/s0 val_accuracy=0.9505 ∈ [0.94,0.956] |
| 🟢 OK | ikincil_aralik | H01_ada10/s1 val_accuracy=0.9532 ∈ [0.94,0.956] |
| 🟢 OK | ikincil_aralik | H01_ada10/s2 val_accuracy=0.9492 ∈ [0.94,0.956] |
| 🟢 OK | ikincil_aralik | H01_ada10/s0 delta_acc_vs_ebeveyn=-0.0006667 ∈ [-1.0,0.008] |
| 🟢 OK | ikincil_aralik | H01_ada10/s1 delta_acc_vs_ebeveyn=0.001833 ∈ [-1.0,0.008] |
| 🟢 OK | ikincil_aralik | H01_ada10/s2 delta_acc_vs_ebeveyn=0 ∈ [-1.0,0.008] |
| 🟢 OK | ikincil_aralik | H01_ada10/s0 egitim_sure_orani_vs_ebeveyn=1.047 ∈ [0.5,1.15] |
| 🟢 OK | ikincil_aralik | H01_ada10/s1 egitim_sure_orani_vs_ebeveyn=1.043 ∈ [0.5,1.15] |
| 🟢 OK | ikincil_aralik | H01_ada10/s2 egitim_sure_orani_vs_ebeveyn=1.047 ∈ [0.5,1.15] |
| 🟢 OK | ikincil_aralik | H01_ada10/s0 n_train_ozgun=1.14e+05 ∈ [114000,114000] |
| 🟢 OK | ikincil_aralik | H01_ada10/s1 n_train_ozgun=1.14e+05 ∈ [114000,114000] |
| 🟢 OK | ikincil_aralik | H01_ada10/s2 n_train_ozgun=1.14e+05 ∈ [114000,114000] |
| 🟢 OK | ikincil_aralik | H01_ada10/s0 ada_n_eklenen=9386 ∈ [6500,10500] |
| 🟢 OK | ikincil_aralik | H01_ada10/s1 ada_n_eklenen=9386 ∈ [6500,10500] |
| 🟢 OK | ikincil_aralik | H01_ada10/s2 ada_n_eklenen=9386 ∈ [6500,10500] |
| 🟢 OK | ikincil_aralik | H01_ada10/s0 saldiri_n=1000 ∈ [1000,1000] |
| 🟢 OK | ikincil_aralik | H01_ada10/s1 saldiri_n=1000 ∈ [1000,1000] |
| 🟢 OK | ikincil_aralik | H01_ada10/s2 saldiri_n=1000 ∈ [1000,1000] |
| 🟢 OK | ikincil_aralik | H01_ada10/s0 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | H01_ada10/s1 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | H01_ada10/s2 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | H01_ada10/s0 kopru_uyum_fark=0 ∈ [0.0,0.0017] |
| 🟢 OK | ikincil_aralik | H01_ada10/s1 kopru_uyum_fark=0 ∈ [0.0,0.0017] |
| 🟢 OK | ikincil_aralik | H01_ada10/s2 kopru_uyum_fark=0 ∈ [0.0,0.0017] |
| 🟢 OK | ikincil_aralik | H01_ada10/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H01_ada10/s1 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H01_ada10/s2 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H01_ada10/s0 kayip_dustu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H01_ada10/s1 kayip_dustu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H01_ada10/s2 kayip_dustu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H01_ada10/s0 val_pert_kelime_pct=27.43 ∈ [5.0,45.0] |
| 🟢 OK | ikincil_aralik | H01_ada10/s1 val_pert_kelime_pct=26.23 ∈ [5.0,45.0] |
| 🟢 OK | ikincil_aralik | H01_ada10/s2 val_pert_kelime_pct=25.42 ∈ [5.0,45.0] |
| 🟢 OK | ikincil_aralik | H01_ada10/s0 saldiri_sure_sn=778.5 ∈ [60,10800] |
| 🟢 OK | ikincil_aralik | H01_ada10/s1 saldiri_sure_sn=773.5 ∈ [60,10800] |
| 🟢 OK | ikincil_aralik | H01_ada10/s2 saldiri_sure_sn=758.4 ∈ [60,10800] |
| 🟢 OK | ikincil_aralik | H01_ada10/s0 gpu_tepe_bellek_mib_gpu0=3249 ∈ [500,15000] |
| 🟢 OK | ikincil_aralik | H01_ada10/s1 gpu_tepe_bellek_mib_gpu0=3249 ∈ [500,15000] |
| 🟢 OK | ikincil_aralik | H01_ada10/s2 gpu_tepe_bellek_mib_gpu0=3249 ∈ [500,15000] |
