# Beklenti Kapısı — kuyruk `k3-baseline` aşama 3 → **GEÇTİ**
*2026-10-15 10:39* · metrik `val_accuracy` (max) · beklenti: `k3-baseline.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| baseline | 3 | 0.9506 | 0.9512, 0.9513, 0.9492 | 6060.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
| 🟢 OK | farkli_seedler_farkli | baseline: seed'ler farklı |
| 🟢 OK | aralik | baseline: ort 0.9506 ∈ [0.9413, 0.9574] (literatur-cipa.md §2: replikasyon kapısı lit [0.9443, 0.9514] ± tol 0.003 → YEŞİL [0.9413, 0.9544], SARI üst ucu 0.9574 (tol gerekçesi: en büyük seed std 0.14 ×2 ≈ 0.28; test binom SE 0.26). Üstü KIRMIZI (sızıntı/protokol şüphesi, §2 + §4 eşiği 0.956). Kaynaklar: Jin'20 T2 94.6; Li'21 T2 94.5; Sun'19 T6 94.75; TextAttack kartı 95.14; Valdes'26 T4 94.43±0.10.) |
| 🟢 OK | ikincil_aralik | baseline/s0 val_aua_textfooler=0.15 ∈ [0.05,0.4] |
| 🟢 OK | ikincil_aralik | baseline/s1 val_aua_textfooler=0.143 ∈ [0.05,0.4] |
| 🟢 OK | ikincil_aralik | baseline/s2 val_aua_textfooler=0.181 ∈ [0.05,0.4] |
| 🟢 OK | ikincil_aralik | baseline/s0 saldiri_dusus_puan=0.797 ∈ [0.5,1.0] |
| 🟢 OK | ikincil_aralik | baseline/s1 saldiri_dusus_puan=0.807 ∈ [0.5,1.0] |
| 🟢 OK | ikincil_aralik | baseline/s2 saldiri_dusus_puan=0.759 ∈ [0.5,1.0] |
| 🟢 OK | ikincil_aralik | baseline/s0 val_asr=0.8416 ∈ [0.55,1.0] |
| 🟢 OK | ikincil_aralik | baseline/s1 val_asr=0.8495 ∈ [0.55,1.0] |
| 🟢 OK | ikincil_aralik | baseline/s2 val_asr=0.8074 ∈ [0.55,1.0] |
| 🟢 OK | ikincil_aralik | baseline/s0 val_pert_kelime_pct=26.27 ∈ [5.0,40.0] |
| 🟢 OK | ikincil_aralik | baseline/s1 val_pert_kelime_pct=23.96 ∈ [5.0,40.0] |
| 🟢 OK | ikincil_aralik | baseline/s2 val_pert_kelime_pct=24.3 ∈ [5.0,40.0] |
| 🟢 OK | ikincil_aralik | baseline/s0 saldiri_n=1000 ∈ [1000,1000] |
| 🟢 OK | ikincil_aralik | baseline/s1 saldiri_n=1000 ∈ [1000,1000] |
| 🟢 OK | ikincil_aralik | baseline/s2 saldiri_n=1000 ∈ [1000,1000] |
| 🟢 OK | ikincil_aralik | baseline/s0 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | baseline/s1 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | baseline/s2 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | baseline/s0 kopru_uyum_fark=0.0001667 ∈ [0.0,0.0017] |
| 🟢 OK | ikincil_aralik | baseline/s1 kopru_uyum_fark=0 ∈ [0.0,0.0017] |
| 🟢 OK | ikincil_aralik | baseline/s2 kopru_uyum_fark=0 ∈ [0.0,0.0017] |
| 🟢 OK | ikincil_aralik | baseline/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline/s1 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline/s2 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline/s0 kayip_dustu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline/s1 kayip_dustu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline/s2 kayip_dustu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline/s0 egitim_sure_sn=4958 ∈ [300,8100] |
| 🟢 OK | ikincil_aralik | baseline/s1 egitim_sure_sn=4976 ∈ [300,8100] |
| 🟢 OK | ikincil_aralik | baseline/s2 egitim_sure_sn=4958 ∈ [300,8100] |
| 🟢 OK | ikincil_aralik | baseline/s0 saldiri_sure_sn=1080 ∈ [60,10800] |
| 🟢 OK | ikincil_aralik | baseline/s1 saldiri_sure_sn=1026 ∈ [60,10800] |
| 🟢 OK | ikincil_aralik | baseline/s2 saldiri_sure_sn=989.1 ∈ [60,10800] |
| 🟢 OK | ikincil_aralik | baseline/s0 gpu_tepe_bellek_mib_gpu0=3271 ∈ [500,15000] |
| 🟢 OK | ikincil_aralik | baseline/s1 gpu_tepe_bellek_mib_gpu0=3271 ∈ [500,15000] |
| 🟢 OK | ikincil_aralik | baseline/s2 gpu_tepe_bellek_mib_gpu0=3271 ∈ [500,15000] |
