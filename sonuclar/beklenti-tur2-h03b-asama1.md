# Beklenti Kapısı — kuyruk `tur2-h03b` aşama 1 → **GEÇTİ**
*2026-10-23 14:44* · metrik `val_aua_textfooler` (max) · beklenti: `tur2-h03b.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H03_freelb_duman | 1 | 0.2 | 0.2 | 195.4 |
| bolme_esdegerlik | 1 | 0.12 | 0.12 | 152.8 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
| 🟢 OK | ikincil_aralik | bolme_esdegerlik/s0 esd_tek_k3_ayni=1 ∈ [1,1] |
| 🟢 OK | aralik | H03_freelb_duman: ort 0.2 ∈ [0.0, 0.7] (mekanik: K3 duman AuA@20 0.20/0.35 (4096/1000, 1 ep); 0.70 üstü = saldırı çalışmıyor (tur1-h01 ile aynı)) |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 val_accuracy=0.917 ∈ [0.4,1.0] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 kayip_dustu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | bolme_esdegerlik/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 kopru_uyum_fark=0 ∈ [0.0,0.002] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 n_train=4096 ∈ [4096,4096] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 egitim_sure_sn=116.9 ∈ [5,1800] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 freelb_istatistik_var=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 freelb_k_eslesti=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 freelb_k=2 ∈ [2,2] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 freelb_yukselis_orani=1 ∈ [0.95,1.0] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 freelb_naninf_ilk200_oran=0 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 freelb_delta_norm_ort=0.04163 ∈ [0.0001,1.0] |
| 🟢 OK | ikincil_aralik | H03_freelb_duman/s0 gpu_tepe_bellek_mib_gpu0=3897 ∈ [500,15000] |
