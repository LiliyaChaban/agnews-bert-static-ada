# Beklenti Kapısı — kuyruk `tur1-h02` aşama 3 → **GEÇTİ**
*2026-10-16 18:01* · metrik `val_aua_textfooler` (max) · beklenti: `tur1-h02.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H02_ensemble | 1 | 0.144 | 0.144 | 1218.4 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |
| 🟢 OK | aralik | H02_ensemble: ort 0.144 ∈ [0.08, 0.35] (Üst: H02 kartı 'mutlak AuA > 0.35 → İNCELE' (KIRMIZI). Alt: K3 tekil ort 0.158, n=1000 binom SE 0.012 → 0.08 ≈ 6 SE altı (logit ortalaması tekilden belirgin kötü olamaz → hata).) |
| 🟢 OK | ikincil_aralik | H02_ensemble/s0 delta_aua_vs_tekil=-0.014 ∈ [-0.06,0.15] |
| 🟢 OK | ikincil_aralik | H02_ensemble/s0 supheli_sorgu_asr=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H02_ensemble/s0 ens_tekil_ayni_oran_maks=0.091 ∈ [0.0,0.9] |
| 🟢 OK | ikincil_aralik | H02_ensemble/s0 ens_val_dogrulama_ok=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H02_ensemble/s0 ens_dogrulama_fark=0 ∈ [-0.0005,0.0005] |
| 🟢 OK | ikincil_aralik | H02_ensemble/s0 saldiri_temiz_uyum=0.999 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | H02_ensemble/s0 saldiri_n=1000 ∈ [1000,1000] |
| 🟢 OK | ikincil_aralik | H02_ensemble/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H02_ensemble/s0 transfer_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H02_ensemble/s0 transfer_eksi_uyarlamali=0.507 ∈ [-0.05,1.0] |
| 🟢 OK | ikincil_aralik | H02_ensemble/s0 val_asr=0.8479 ∈ [0.55,1.0] |
| 🟢 OK | ikincil_aralik | H02_ensemble/s0 val_sorgu_ort=327.4 ∈ [30,3000] |
| 🟢 OK | ikincil_aralik | H02_ensemble/s0 val_pert_kelime_pct=25.65 ∈ [5.0,45.0] |
| 🟢 OK | ikincil_aralik | H02_ensemble/s0 saldiri_sure_sn=1127 ∈ [60,7200] |
| 🟢 OK | ikincil_aralik | H02_ensemble/s0 gpu_tepe_bellek_mib_gpu0=2845 ∈ [300,15000] |
