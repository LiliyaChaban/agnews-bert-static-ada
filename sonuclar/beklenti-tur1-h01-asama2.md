# Beklenti Kapısı — kuyruk `tur1-h01` aşama 2 → **GEÇTİ**
*2026-10-16 17:34* · metrik `val_aua_textfooler` (max) · beklenti: `tur1-h01.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H01_ada10_onucus | 1 | 0.25 | 0.25 | 494.2 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |
| 🟢 OK | aralik | H01_ada10_onucus: ort 0.25 ∈ [0.02, 0.6] (K3 ön-uçuş (114k, 1 ep) AuA@100 0.09; 20k modeli daha zayıf, ADA yükseltebilir; 0.02 altı (Jin p=.125 altında P≈1e-6) veya 0.60 üstü (kart KIRMIZI mutlak eşiği) kurulum hatası sayılır) |
| 🟢 OK | ikincil_aralik | H01_ada10_onucus/s0 val_accuracy=0.9243 ∈ [0.88,0.956] |
| 🟢 OK | ikincil_aralik | H01_ada10_onucus/s0 kayip_dustu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H01_ada10_onucus/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H01_ada10_onucus/s0 kopru_uyum_fark=0 ∈ [0.0,0.0017] |
| 🟢 OK | ikincil_aralik | H01_ada10_onucus/s0 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | H01_ada10_onucus/s0 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H01_ada10_onucus/s0 n_train_ozgun=2e+04 ∈ [20000,20000] |
| 🟢 OK | ikincil_aralik | H01_ada10_onucus/s0 ada_n_eklenen=1647 ∈ [1100,1900] |
| 🟢 OK | ikincil_aralik | H01_ada10_onucus/s0 egitim_sure_sn=327.8 ∈ [30,900] |
| 🟢 OK | ikincil_aralik | H01_ada10_onucus/s0 saldiri_sure_sn=102.2 ∈ [10,1800] |
| 🟢 OK | ikincil_aralik | H01_ada10_onucus/s0 val_pert_kelime_pct=29.65 ∈ [5.0,45.0] |
| 🟢 OK | ikincil_aralik | H01_ada10_onucus/s0 val_sorgu_ort=374 ∈ [30,3000] |
| 🟢 OK | ikincil_aralik | H01_ada10_onucus/s0 gpu_tepe_bellek_mib_gpu0=3271 ∈ [500,15000] |
