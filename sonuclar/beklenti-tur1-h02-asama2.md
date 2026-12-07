# Beklenti Kapısı — kuyruk `tur1-h02` aşama 2 → **GEÇTİ**
*2026-10-16 11:25* · metrik `val_aua_textfooler` (max) · beklenti: `tur1-h02.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H02_ensemble_onucus | 1 | 0.1 | 0.1 | 225.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |
| 🟢 OK | aralik | H02_ensemble_onucus: ort 0.1 ∈ [0.03, 0.4] (K3 ilk-100 tekil AuA 0.12/0.13/0.20 (ort 0.150), n=100 binom SE≈0.036; kart beklenen ΔAuA 0…+5 puan → ens AuA@100 ≈ 0.15–0.20. Alt 0.03 ≈ tekil ortalamanın 3 SE altı (logit ortalaması tekilden belirgin kötü olamaz → etiket/sarmalayıcı hatası); üst 0.40 = kart İNCELE mutlak eşiği 0.35 + n=100 gürültüsü (~1.5 SE).) |
| 🟢 OK | ikincil_aralik | H02_ensemble_onucus/s0 delta_aua_vs_tekil=-0.05 ∈ [-0.1,0.15] |
| 🟢 OK | ikincil_aralik | H02_ensemble_onucus/s0 supheli_sorgu_asr=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H02_ensemble_onucus/s0 ens_tekil_ayni_oran_maks=0.12 ∈ [0.0,0.9] |
| 🟢 OK | ikincil_aralik | H02_ensemble_onucus/s0 ens_val_dogrulama_ok=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H02_ensemble_onucus/s0 ens_dogrulama_fark=0 ∈ [-0.0005,0.0005] |
| 🟢 OK | ikincil_aralik | H02_ensemble_onucus/s0 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | H02_ensemble_onucus/s0 saldiri_n=100 ∈ [100,100] |
| 🟢 OK | ikincil_aralik | H02_ensemble_onucus/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H02_ensemble_onucus/s0 transfer_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H02_ensemble_onucus/s0 transfer_eksi_uyarlamali=0.54 ∈ [-0.05,1.0] |
| 🟢 OK | ikincil_aralik | H02_ensemble_onucus/s0 val_sorgu_ort=337.8 ∈ [30,3000] |
| 🟢 OK | ikincil_aralik | H02_ensemble_onucus/s0 val_pert_kelime_pct=28.84 ∈ [5.0,45.0] |
| 🟢 OK | ikincil_aralik | H02_ensemble_onucus/s0 saldiri_sure_sn=145.4 ∈ [10,1800] |
| 🟢 OK | ikincil_aralik | H02_ensemble_onucus/s0 gpu_tepe_bellek_mib_gpu0=2585 ∈ [300,15000] |
