# Beklenti Kapısı — kuyruk `tur1-h01u` aşama 3 → **GEÇTİ**
*2026-10-16 18:01* · metrik `ada_uretim_asr` (max) · beklenti: `tur1-h01u.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H01_ada10_uretim | 1 | 0.8443 | 0.8443 | 6723.3 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |
| 🟢 OK | aralik | H01_ada10_uretim: ort 0.8443 ∈ [0.6, 0.92] (H01 kartı uygulama notu 3 (ASR_train 0.60–0.92)) |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim/s0 ada_uretim_n_kaynak=1.14e+04 ∈ [11400,11400] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim/s0 ada_n_eklenen=9386 ∈ [6500,10500] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim/s0 ada_etiket_ozgun_ok=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim/s0 ada_metin_farkli_ok=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim/s0 ada_kaynak_denetim_ok=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim/s0 ada_val_kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim/s0 ada_uretim_temiz_acc=0.9752 ∈ [0.85,1.0] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim/s0 ada_sinif_pay_min=0.2287 ∈ [0.1,0.25] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim/s0 ada_sinif_pay_maks=0.2656 ∈ [0.25,0.4] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim/s0 ada_uretim_sure_sn=6723 ∈ [600,19800] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim/s0 m4_testsiz=1 ∈ [1,1] |
