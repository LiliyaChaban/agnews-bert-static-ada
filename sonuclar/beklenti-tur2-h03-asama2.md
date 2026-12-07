# Beklenti Kapısı — kuyruk `tur2-h03` aşama 2 → **GEÇTİ**
*2026-10-20 16:33* · metrik `val_aua_textfooler` (max) · beklenti: `tur2-h03.beklenti.json` · 4 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H03_freelb_onucus | 2 | 0.13 | 0.14, 0.12 | 756.7 |
| H03_freelb_k0_onucus | 2 | 0.14 | 0.12, 0.16 | 483.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 4 başarılı koşum (en az 4) |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | aralik | H03_freelb_onucus: ort 0.13 ∈ [0.02, 0.6] (tur1-h01 aşama 2 ile aynı ölçek (K3 ön-uçuş 114k/1ep AuA@100 0.09; H01 ön-uçuş 20k 0.25); 0.60 = kart İNCELE) |
| 🟢 OK | aralik | H03_freelb_k0_onucus: ort 0.14 ∈ [0.0, 0.5] (ebeveyn yolu, 20k/1ep: K3 ön-uçuş AuA@100 0.09; mekanik üst) |
| 🟢 OK | yon_vs | H03_freelb_onucus vs H03_freelb_k0_onucus: yönlü fark -0.01, beklenen + (en az -0.07) |
| 🟢 OK | tavan | H03_freelb_onucus vs H03_freelb_k0_onucus: kazanç -0.01 ≤ tavan 0.25  |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s0 adim_sure_orani_vs_k0=1.937 ∈ [1.5,2.6] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s1 adim_sure_orani_vs_k0=1.949 ∈ [1.5,2.6] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s0 h03_oturum_D_projeksiyon_sa=6.769 ∈ [0.0,11.0] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s1 h03_oturum_D_projeksiyon_sa=6.792 ∈ [0.0,11.0] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s0 k0_ref_bulundu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s1 k0_ref_bulundu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s0 logit_ayni_vs_k0=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s1 logit_ayni_vs_k0=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s0 delta_acc_vs_k0=-0.0005 ∈ [-0.015,0.02] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s1 delta_acc_vs_k0=0.002167 ∈ [-0.015,0.02] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s0 freelb_istatistik_var=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s0 freelb_istatistik_var=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s1 freelb_istatistik_var=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s1 freelb_istatistik_var=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s0 freelb_k_eslesti=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s0 freelb_k_eslesti=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s1 freelb_k_eslesti=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s1 freelb_k_eslesti=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s0 freelb_yukselis_orani=1 ∈ [0.95,1.0] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s1 freelb_yukselis_orani=1 ∈ [0.95,1.0] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s0 freelb_naninf_ilk200_oran=0 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s1 freelb_naninf_ilk200_oran=0 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s0 freelb_delta_norm_ort=0.04163 ∈ [0.0001,1.0] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s1 freelb_delta_norm_ort=0.04163 ∈ [0.0001,1.0] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s1 seed_farkli_kanit=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s1 seed_farkli_kanit=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s0 val_accuracy=0.9267 ∈ [0.88,0.956] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s0 val_accuracy=0.9272 ∈ [0.88,0.956] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s1 val_accuracy=0.9287 ∈ [0.88,0.956] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s1 val_accuracy=0.9265 ∈ [0.88,0.956] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s0 n_train=2e+04 ∈ [20000,20000] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s0 n_train=2e+04 ∈ [20000,20000] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s1 n_train=2e+04 ∈ [20000,20000] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s1 n_train=2e+04 ∈ [20000,20000] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s0 kayip_dustu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s0 kayip_dustu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s1 kayip_dustu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s1 kayip_dustu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s1 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s1 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s0 kopru_uyum_fark=0 ∈ [0.0,0.0017] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s0 kopru_uyum_fark=0 ∈ [0.0,0.0017] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s1 kopru_uyum_fark=0 ∈ [0.0,0.0017] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s1 kopru_uyum_fark=0 ∈ [0.0,0.0017] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s0 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s0 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s1 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s1 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s0 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s0 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s1 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s1 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s0 val_pert_kelime_pct=29.56 ∈ [5.0,45.0] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s0 val_pert_kelime_pct=27.31 ∈ [5.0,45.0] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s1 val_pert_kelime_pct=27.82 ∈ [5.0,45.0] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s1 val_pert_kelime_pct=26.66 ∈ [5.0,45.0] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s0 val_sorgu_ort=343 ∈ [30,3000] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s0 val_sorgu_ort=316.8 ∈ [30,3000] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s1 val_sorgu_ort=328.3 ∈ [30,3000] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s1 val_sorgu_ort=329.8 ∈ [30,3000] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s0 saldiri_sure_sn=97.4 ∈ [10,1800] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s0 saldiri_sure_sn=92.6 ∈ [10,1800] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s1 saldiri_sure_sn=92.4 ∈ [10,1800] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s1 saldiri_sure_sn=97.4 ∈ [10,1800] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s0 egitim_sure_sn=599.3 ∈ [30,1800] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s0 egitim_sure_sn=324.4 ∈ [30,1800] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s1 egitim_sure_sn=597.9 ∈ [30,1800] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s1 egitim_sure_sn=321.1 ∈ [30,1800] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s0 gpu_tepe_bellek_mib_gpu0=3897 ∈ [500,15000] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s0 gpu_tepe_bellek_mib_gpu0=3249 ∈ [500,15000] |
| 🟢 OK | ikincil_aralik | H03_freelb_onucus/s1 gpu_tepe_bellek_mib_gpu0=3897 ∈ [500,15000] |
| 🟢 OK | ikincil_aralik | H03_freelb_k0_onucus/s1 gpu_tepe_bellek_mib_gpu0=3249 ∈ [500,15000] |
