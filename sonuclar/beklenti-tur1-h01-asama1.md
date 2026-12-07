# Beklenti Kapısı — kuyruk `tur1-h01` aşama 1 → **GEÇTİ**
*2026-10-16 17:25* · metrik `val_aua_textfooler` (max) · beklenti: `tur1-h01.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| bolme_esdegerlik | 1 | 0.12 | 0.12 | 159.6 |
| H01_ada10_duman | 2 | 0.275 | 0.3, 0.25 | 141.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
| 🟢 OK | farkli_seedler_farkli | H01_ada10_duman: seed'ler farklı |
| 🟢 OK | ikincil_aralik | bolme_esdegerlik/s0 esd_tek_k3_ayni=1 ∈ [1,1] |
| 🟢 OK | aralik | H01_ada10_duman: ort 0.275 ∈ [0.0, 0.7] (mekanik: K3 duman AuA@20 0.20/0.35 (4096/1000, 1 ep); 0.70 üstü = saldırı çalışmıyor) |
| 🟢 OK | ikincil_aralik | H01_ada10_duman/s0 val_accuracy=0.911 ∈ [0.4,1.0] |
| 🟢 OK | ikincil_aralik | H01_ada10_duman/s1 val_accuracy=0.916 ∈ [0.4,1.0] |
| 🟢 OK | ikincil_aralik | H01_ada10_duman/s0 kayip_dustu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H01_ada10_duman/s1 kayip_dustu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H01_ada10_duman/s0 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H01_ada10_duman/s1 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | bolme_esdegerlik/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H01_ada10_duman/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H01_ada10_duman/s1 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H01_ada10_duman/s0 kopru_uyum_fark=0 ∈ [0.0,0.002] |
| 🟢 OK | ikincil_aralik | H01_ada10_duman/s1 kopru_uyum_fark=0 ∈ [0.0,0.002] |
| 🟢 OK | ikincil_aralik | H01_ada10_duman/s0 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | H01_ada10_duman/s1 saldiri_temiz_uyum=1 ∈ [0.99,1.0] |
| 🟢 OK | ikincil_aralik | H01_ada10_duman/s0 n_train_ozgun=4096 ∈ [4096,4096] |
| 🟢 OK | ikincil_aralik | H01_ada10_duman/s1 n_train_ozgun=4096 ∈ [4096,4096] |
| 🟢 OK | ikincil_aralik | H01_ada10_duman/s0 ada_n_eklenen=337 ∈ [100,600] |
| 🟢 OK | ikincil_aralik | H01_ada10_duman/s1 ada_n_eklenen=337 ∈ [100,600] |
| 🟢 OK | ikincil_aralik | H01_ada10_duman/s0 egitim_sure_sn=65.14 ∈ [5,900] |
| 🟢 OK | ikincil_aralik | H01_ada10_duman/s1 egitim_sure_sn=67.7 ∈ [5,900] |
