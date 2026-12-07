# Beklenti Kapısı — kuyruk `tur1-h02` aşama 1 → **GEÇTİ**
*2026-10-16 11:22* · metrik `val_aua_textfooler` (max) · beklenti: `tur1-h02.beklenti.json` · 5 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| bolme_esdegerlik | 1 | 0.12 | 0.12 | 149.4 |
| H02_ensemble_duman | 1 | 0.05 | 0.05 | 126.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
| 🟢 OK | ikincil_aralik | bolme_esdegerlik/s0 esd_tek_k3_ayni=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | bolme_esdegerlik/s0 esd_n=50 ∈ [50,50] |
| 🟢 OK | ikincil_aralik | H02_ensemble_duman/s0 ens_val_dogrulama_ok=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H02_ensemble_duman/s0 ens_dogrulama_fark=0 ∈ [-0.0005,0.0005] |
| 🟢 OK | ikincil_aralik | H02_ensemble_duman/s0 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | H02_ensemble_duman/s0 ens_k=3 ∈ [3,3] |
| 🟢 OK | ikincil_aralik | H02_ensemble_duman/s0 ens_tokenizer_ayni=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H02_ensemble_duman/s0 saldiri_n=20 ∈ [20,20] |
| 🟢 OK | ikincil_aralik | H02_ensemble_duman/s0 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H02_ensemble_duman/s0 transfer_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | bolme_esdegerlik/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H02_ensemble_duman/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H02_ensemble_duman/s0 ens_tekil_ayni_oran_maks=0.15 ∈ [0.0,0.95] |
| 🟢 OK | aralik | H02_ensemble_duman: ort 0.05 ∈ [0.0, 0.6] (Mekanik: n=20'de K3 tekil AuA 0.10–0.20 (ilk 20); 0.60 üstü = saldırı fiilen çalışmıyor (USE/gömme/sarmalayıcı softmax hatası). Kart beklentisi değil.) |
