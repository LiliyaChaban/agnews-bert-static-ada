# Beklenti Kapısı — kuyruk `k3-baseline` aşama 2 → **GEÇTİ**
*2026-10-14 17:51* · metrik `val_accuracy` (max) · beklenti: `k3-baseline.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| baseline_onucus | 1 | 0.9442 | 0.9442 | 1856.6 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |
| 🟢 OK | aralik | baseline_onucus: ort 0.9442 ∈ [0.93, 0.9574] (literatur-cipa.md §1: BERT-base AG test acc 94.43–95.14 (L1 Jin'20 T2 94.6, L2 Sun'19 T6 94.75, L3 Li'21 T2 94.5, L4 TextAttack kartı 95.14 [en iyi epoch 3/5], L6 Valdes'26 94.43±0.10); §2 kapı YEŞİL alt ucu 0.9413. KISALTILMIŞ eğitim (1 epoch) için alt sınır 1.1 puan gevşetildi → 0.930 (gerekçe: L4 kartında en iyi epoch 3; 1 epoch'ta ≤~1 puan kayıp beklenir). Üst sınır 0.9574 = §2 SARI üst ucu; üstü 'görülmemiş kadar iyi' (§4 eşiği 0.956) → val×train yakın-kopya sızıntısı şüphesi (§2, manifest: 38 yakın kopya).) |
| 🟢 OK | ikincil_aralik | baseline_onucus/s0 kayip_dustu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_onucus/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_onucus/s0 kopru_uyum_fark=0 ∈ [0.0,0.0017] |
| 🟢 OK | ikincil_aralik | baseline_onucus/s0 val_aua_textfooler=0.09 ∈ [0.02,0.5] |
| 🟢 OK | ikincil_aralik | baseline_onucus/s0 saldiri_dusus_puan=0.82 ∈ [0.4,1.0] |
| 🟢 OK | ikincil_aralik | baseline_onucus/s0 val_pert_kelime_pct=29.43 ∈ [5.0,40.0] |
| 🟢 OK | ikincil_aralik | baseline_onucus/s0 val_sorgu_ort=343.2 ∈ [30,2000] |
| 🟢 OK | ikincil_aralik | baseline_onucus/s0 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | baseline_onucus/s0 egitim_sure_sn=1652 ∈ [60,2700] |
| 🟢 OK | ikincil_aralik | baseline_onucus/s0 saldiri_sure_sn=116.9 ∈ [10,1800] |
| 🟢 OK | ikincil_aralik | baseline_onucus/s0 gpu_tepe_bellek_mib_gpu0=3271 ∈ [500,15000] |
