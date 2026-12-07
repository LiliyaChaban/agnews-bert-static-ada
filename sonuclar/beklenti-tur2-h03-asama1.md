# Beklenti Kapısı — kuyruk `tur2-h03` aşama 1 → **GEÇTİ**
*2026-10-20 15:51* · metrik `val_aua_textfooler` (max) · beklenti: `tur2-h03.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| bolme_esdegerlik | 1 | 0.12 | 0.12 | 156.4 |
| H03_freelb_duman | 2 | 0.225 | 0.25, 0.2 | 205.6 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
| 🟢 OK | ikincil_aralik | bolme_esdegerlik/s0 esd_tek_k3_ayni=1 ∈ [1,1] |
| 🟢 OK | aralik | H03_freelb_duman: ort 0.225 ∈ [0.0, 0.7] (mekanik: K3 duman AuA@20 0.20/0.35 (4096/1000, 1 ep); 0.70 üstü = saldırı çalışmıyor (tur1-h01 ile aynı)) |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s1 val_accuracy=0.919 ∈ [0.4,1.0] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 val_accuracy=0.917 ∈ [0.4,1.0] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s1 kayip_dustu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 kayip_dustu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s1 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | bolme_esdegerlik/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s1 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s1 kopru_uyum_fark=0 ∈ [0.0,0.002] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 kopru_uyum_fark=0 ∈ [0.0,0.002] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s1 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s1 n_train=4096 ∈ [4096,4096] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 n_train=4096 ∈ [4096,4096] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s1 egitim_sure_sn=126.5 ∈ [5,1800] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 egitim_sure_sn=128 ∈ [5,1800] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s1 freelb_istatistik_var=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 freelb_istatistik_var=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s1 freelb_k_eslesti=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 freelb_k_eslesti=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s1 freelb_k=2 ∈ [2,2] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 freelb_k=2 ∈ [2,2] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s1 freelb_yukselis_orani=1 ∈ [0.95,1.0] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 freelb_yukselis_orani=1 ∈ [0.95,1.0] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s1 freelb_naninf_ilk200_oran=0 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 freelb_naninf_ilk200_oran=0 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s1 freelb_delta_norm_ort=0.04163 ∈ [0.0001,1.0] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 freelb_delta_norm_ort=0.04163 ∈ [0.0001,1.0] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s1 seed_farkli_kanit=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s1 gpu_tepe_bellek_mib_gpu0=3899 ∈ [500,15000] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 gpu_tepe_bellek_mib_gpu0=3899 ∈ [500,15000] |
