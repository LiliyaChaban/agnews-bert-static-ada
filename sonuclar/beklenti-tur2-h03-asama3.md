# Beklenti Kapısı — kuyruk `tur2-h03` aşama 3 → **GEÇTİ (uyarılı)**
*2026-10-21 19:56* · metrik `val_aua_textfooler` (max) · beklenti: `tur2-h03.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H03_freelb | 1 | 0.195 | 0.195 | 10600.6 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟡 UYARI | min_kosum | 1 başarılı koşum (en az 3) |
| 🟢 OK | aralik | H03_freelb: ort 0.195 ∈ [0.16, 0.32] (hipotezler/H03.md (sha256 702abd38...) uygulama notu 5: 'aşama 3'te val_aua ∈ [0.16, 0.32]' (baseline 0.158 + ΔAuA +4…+10; Li'21 FreeLB +12.5, Hoang'24 +13.1, PGD-K +5.7). ALT UÇ İHLALİ HATA DEĞİL: kart beklentisinin altı (ÖLDÜR adayı; karar tahlilcinin)) |
| 🟢 OK | ikincil_aralik | H03_freelb/s0 val_aua_textfooler=0.195 ∈ [0.0,0.6] |
| 🟢 OK | ikincil_aralik | H03_freelb/s0 delta_aua_vs_ebeveyn=0.045 ∈ [-1.0,0.25] |
| 🟢 OK | ikincil_aralik | H03_freelb/s0 val_accuracy=0.9532 ∈ [0.944,0.956] |
| 🟢 OK | ikincil_aralik | H03_freelb/s0 delta_acc_vs_ebeveyn=0.002 ∈ [-1.0,0.008] |
| 🟢 OK | ikincil_aralik | H03_freelb/s0 egitim_sure_orani_vs_ebeveyn=1.981 ∈ [1.7,2.6] |
| 🟢 OK | ikincil_aralik | H03_freelb/s0 freelb_istatistik_var=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb/s0 freelb_k_eslesti=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb/s0 freelb_k=2 ∈ [2,2] |
| 🟢 OK | ikincil_aralik | H03_freelb/s0 freelb_yukselis_orani=1 ∈ [0.95,1.0] |
| 🟢 OK | ikincil_aralik | H03_freelb/s0 freelb_naninf_ilk200_oran=0 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | H03_freelb/s0 freelb_delta_norm_ort=0.04163 ∈ [0.0001,1.0] |
| 🟢 OK | ikincil_aralik | H03_freelb/s0 n_train=1.14e+05 ∈ [114000,114000] |
| 🟢 OK | ikincil_aralik | H03_freelb/s0 saldiri_n=1000 ∈ [1000,1000] |
| 🟢 OK | ikincil_aralik | H03_freelb/s0 epoch=3 ∈ [3.0,3.0] |
| 🟢 OK | ikincil_aralik | H03_freelb/s0 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | H03_freelb/s0 kopru_uyum_fark=0 ∈ [0.0,0.0017] |
| 🟢 OK | ikincil_aralik | H03_freelb/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb/s0 kayip_dustu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H03_freelb/s0 val_pert_kelime_pct=26.31 ∈ [5.0,45.0] |
| 🟢 OK | ikincil_aralik | H03_freelb/s0 saldiri_sure_sn=688.8 ∈ [60,10800] |
| 🟢 OK | ikincil_aralik | H03_freelb/s0 gpu_tepe_bellek_mib_gpu0=3919 ∈ [500,15000] |
