# Beklenti Kapısı — kuyruk `tur3-h04` aşama 1 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-11-06 15:40* · metrik `val_aua_textfooler` (max) · beklenti: `tur3-h04.beklenti.json` · 8 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H04_rastgele_ikame_duman | 2 | 0.175 | 0.15, 0.2 | 140.6 |
| bolme_esdegerlik | 1 | 0.12 | 0.12 | 187.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🔴 İHLAL | mekanik | 1 koşum rc≠0: 20261106-153234_h04_kandirma_s0(rc=2) |
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
| 🟢 OK | ikincil_aralik | bolme_esdegerlik/s0 esd_tek_k3_ayni=1 ∈ [1,1] |
| 🟢 OK | aralik | H04_rastgele_ikame_duman: ort 0.175 ∈ [0.0, 0.7] (mekanik: tur1-h01 duman H01 AuA@20 0.30/0.25, K3 duman 0.20/0.35 (4096/1000, 1 ep); 0.70 üstü = saldırı çalışmıyor) |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame_duman/s0 val_accuracy=0.915 ∈ [0.4,1.0] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame_duman/s1 val_accuracy=0.915 ∈ [0.4,1.0] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame_duman/s0 kayip_dustu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame_duman/s1 kayip_dustu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame_duman/s0 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame_duman/s1 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame_duman/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame_duman/s1 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | bolme_esdegerlik/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame_duman/s0 kopru_uyum_fark=0 ∈ [0.0,0.002] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame_duman/s1 kopru_uyum_fark=0 ∈ [0.0,0.002] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame_duman/s0 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame_duman/s1 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame_duman/s0 n_train_ozgun=4096 ∈ [4096,4096] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame_duman/s1 n_train_ozgun=4096 ∈ [4096,4096] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame_duman/s0 ada_n_eklenen=337 ∈ [337,337] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame_duman/s1 ada_n_eklenen=337 ∈ [337,337] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame_duman/s0 ada_n_dosya=9386 ∈ [9386,9386] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame_duman/s1 ada_n_dosya=9386 ∈ [9386,9386] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame_duman/s0 egitim_sure_sn=64.88 ∈ [5,900] |
| 🟢 OK | ikincil_aralik | H04_rastgele_ikame_duman/s1 egitim_sure_sn=64.03 ∈ [5,900] |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).
