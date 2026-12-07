# Beklenti Kapısı — kuyruk `k3-baseline` aşama 1 → **GEÇTİ**
*2026-10-14 17:20* · metrik `val_accuracy` (max) · beklenti: `k3-baseline.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| baseline_duman | 2 | 0.9145 | 0.916, 0.913 | 134.8 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
| 🟢 OK | farkli_seedler_farkli | baseline_duman: seed'ler farklı |
| 🟢 OK | aralik | baseline_duman: ort 0.9145 ∈ [0.4, 1.0] (Mekanik alt sınır: şans düzeyi 0.25 (4 dengeli sınıf, data/data_manifest.md 'Dağılım'); n_val=1000'de şans hipotezi altında SE=√(.25·.75/1000)≈0.0137 → 0.40 şansın ~11 SE üstü. 128 adımlık (4096 örnek) BERT ince ayarı için öğrenme var/yok ayrımı; bir performans çıpası DEĞİL (literatur-cipa.md §1 tam veri değerleri bu ölçekte uygulanmaz). Üst sınır metrik tanımı (≤1).) |
| 🟢 OK | ikincil_aralik | baseline_duman/s1 kayip_dustu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_duman/s0 kayip_dustu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_duman/s1 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_duman/s0 saldiri_tamam=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_duman/s1 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_duman/s0 m4_testsiz=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_duman/s1 kopru_uyum_fark=0 ∈ [0.0,0.002] |
| 🟢 OK | ikincil_aralik | baseline_duman/s0 kopru_uyum_fark=0.001 ∈ [0.0,0.002] |
| 🟢 OK | ikincil_aralik | baseline_duman/s1 egitim_sure_sn=63.13 ∈ [5,900] |
| 🟢 OK | ikincil_aralik | baseline_duman/s0 egitim_sure_sn=61.91 ∈ [5,900] |
