# Beklenti Kapısı — kuyruk `tur1-h01u` aşama 1 → **GEÇTİ**
*2026-10-16 11:50* · metrik `ada_uretim_asr` (max) · beklenti: `tur1-h01u.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H01_ada10_uretim_duman | 1 | 0.9592 | 0.9592 | 58.1 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |
| 🟢 OK | aralik | H01_ada10_uretim_duman: ort 0.9592 ∈ [0.3, 1.0] (Mekanik: K3 val ASR 0.81–0.85 (s0 0.842); n=50'de 0.30 altı = saldırı eğitim örneklerinde çalışmıyor (yanlış ckpt/etiket/USE). Kart beklentisi değil.) |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim_duman/s0 ada_uretim_n_kaynak=50 ∈ [50,50] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim_duman/s0 ada_etiket_ozgun_ok=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim_duman/s0 ada_metin_farkli_ok=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim_duman/s0 ada_kaynak_denetim_ok=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim_duman/s0 ada_val_kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim_duman/s0 ada_uretim_temiz_acc=0.98 ∈ [0.85,1.0] |
| 🟢 OK | ikincil_aralik | H01_ada10_uretim_duman/s0 m4_testsiz=1 ∈ [1,1] |
