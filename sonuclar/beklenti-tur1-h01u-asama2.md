# Beklenti Kapısı — kuyruk `tur1-h01u` aşama 2 → **GEÇTİ**
*2026-10-16 11:53* · metrik `ada_uretim_asr` (max) · beklenti: `tur1-h01u.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H01_ada10_uretim_onucus | 1 | 0.8947 | 0.8947 | 218.5 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |
| 🟢 OK | aralik | H01_ada10_uretim_onucus: ort 0.8947 ∈ [0.6, 0.92] (H01 kartı uygulama notu 3: 'üretim ASR_train 0.60–0.92'. Dayanak: K3 val ASR 0.81–0.85; eğitim örneklerinde güven yüksek → biraz düşük olabilir (kart Bütçe satırı).) |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim_onucus/s0 ada_uretim_projeksiyon_tek_sa=3.013 ∈ [0.0,4.5] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim_onucus/s0 ada_dur_butce=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim_onucus/s0 ada_uretim_bolme=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim_onucus/s0 ada_uretim_n_kaynak=200 ∈ [200,200] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim_onucus/s0 ada_etiket_ozgun_ok=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim_onucus/s0 ada_metin_farkli_ok=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim_onucus/s0 ada_kaynak_denetim_ok=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim_onucus/s0 ada_uretim_temiz_acc=0.95 ∈ [0.85,1.0] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim_onucus/s0 ada_uretim_pert_kelime_pct=26.21 ∈ [5.0,45.0] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim_onucus/s0 ada_uretim_sorgu_ort=314.6 ∈ [30,3000] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim_onucus/s0 ada_sinif_pay_min=0.2294 ∈ [0.1,0.25] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim_onucus/s0 ada_sinif_pay_maks=0.2706 ∈ [0.25,0.4] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim_onucus/s0 m4_testsiz=1 ∈ [1,1] |
