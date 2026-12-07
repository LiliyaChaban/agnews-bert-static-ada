# H02_ensemble — 3-seed logit-ortalaması ensemble'ı, uyarlamalı TextFooler (eğitim yok)

**Ebeveynden fark (tek cümle):** tahmin = baseline s0, s1, s2 checkpoint'lerinin logit'lerinin eşit ağırlıklı aritmetik
ortalaması ve TextFooler bu ensemble'ın kendisine saldırır (her sorgu üç üyeye gider); tokenizer, max_len 128, fp16, saldırı
tarifi, 1 000'lik val alt kümesi ve goal batch ebeveynle aynıdır.

| | |
|---|---|
| Kart | `hipotezler/H02.md` — ön-kayıt sha256 `5f7c76303d4ccfc419b3c43263d4a199e84db8d6f3caeedf6fcee8cf1a58d126` (`hipotezler/ONKAYIT.sha256`) |
| Ebeveyn | `20261014-175107_baseline_s0`, `20261014-193251_baseline_s1`, `20261014-211400_baseline_s2` (K3; ckpt'ler Kaggle K3 defter çıktısında) |
| Varyant adları | Aşama A `H02_ensemble` (seed alanı = TextAttack `set_seed`, hep 0) · Aşama B `H02_ensemble2` (seed alanı = üye kodu 01/02/12) · duman/ön-uçuş `H02_ensemble_duman`, `H02_ensemble_onucus` |
| Kuyruklar | `kuyruk/tur1-h02.jsonl` (Oturum A: aşama 1 ckpt doğrulama ×3 + bölme eşdeğerliği + duman 20; aşama 2 ön-uçuş 100; aşama 3 tam 1 000) · `kuyruk/tur1-h02b.jsonl` (Oturum B, KOŞULLU) |

## Dosyalar
- `ens_saldiri.py` — `EnsembleSarmalayici(textattack ModelWrapper)` + akış: ckpt köken denetimi → **6 000 val doğruluk denetimi**
  (K3 `preds_val.npz` logit ortalamasından 0.95217 ± 0.0005; tutmazsa rc=2, saldırı başlamaz) → uyarlamalı TF
  (`scripts/saldiri_degerlendir.py` `main(argv, sarmalayici_kur=…)`; `--bol otomatik`) → saldırı alt kümesinde temiz uyum ≥ 0.99
  (değilse rc=2) → **transfer okuması** (üyelerin K3 başarılı saldırı metinleri ensemble'a ileri geçişle; kart tanımı
  `val_aua_transfer_ens_s<k>` = (başarısız + transferde doğru kalan başarılı)/N) → aynı ilk N örnekte üyelerle karşılaştırma
  (`delta_aua_vs_tekil` = ΔAuA, eşleştirilmiş bootstrap B=10 000 GA, sorgu oranı, plasebo yakalayıcı `ens_tekil_ayni_oran_*`).
  Ek metrikler: `val_accuracy` (ens, 6 000), `val_ece`, `val_nll`, `val_aua_artefaktsiz/html/ajans`, sınıf AuA, `cikarim_maliyet_kat`,
  `param_sayisi` (üyelerin toplamı), GPU tepe belleği.
- `asama_b_kosul.py` — Aşama B ön koşulu (kart): doğrulama geçti, ΔAuA ≥ +2.0, bootstrap %95 GA alt > 0, İNCELE sınırı altı
  (ΔAuA ≤ +15, AuA ≤ 0.35). rc=0 → `tur1-h02b` koşar (kaggle_k4.py Oturum B'de otomatik); rc=1/2 → koşmaz.
  Rapor `sonuclar/h02-asama-b-kosul.json`. Karar (TUT/ÖLDÜR) deney-tahlilci'nindir.

## Koşma
```bash
# Kaggle (kuyruk satırları; WS kökünden)
python varyantlar/H02_ensemble/ens_saldiri.py --n 1000 --bol otomatik --tahmini-dk 45 --out {RUN_DIR}/metrics.json
python varyantlar/H02_ensemble/ens_saldiri.py --uyeler <sa> <sb> --n 1000 --bol otomatik --out {RUN_DIR}/metrics.json   # Aşama B
python varyantlar/H02_ensemble/asama_b_kosul.py      # Oturum A çıktısı açıldıktan sonra yerelde de koşulabilir
```

## Kartın uygulama notundan sapmalar (bilinçli, şefe bildirildi)
1. Dizin/varyant adı `h02_ens3` yerine `H02_ensemble` / `H02_ensemble2` (orkestratör talimatı). Bilimsel içerik aynı.
2. Kart notu "`scripts/saldiri_degerlendir.py`'ye dokunulmaz" diyor; orkestratör talimatıyla (PWWS bayrağı + 2-GPU bölme)
   bu dosyaya **varsayılanı kapalı** bayraklar eklendi. Bayraksız yürütme K3 gövdesine birebir düşer (CPU regresyon:
   `20261015-143448_duman-cpu-k4reg-eski_s0` ↔ `20261015-145019_duman-cpu-k4reg-yeni_s0` metrikler/kayıtlar/komutlar aynı) ve
   GPU'da her kuyruğun aşama-1 `bolme_esdegerlik` satırı tek süreç yolunun K3 kayıtlarını birebir ürettiğini yeniden sınar
   (`rakip/YAMALAR.md` Y10–Y11).
3. Ensemble ortalaması üyelerin **fp32'ye çevrilmiş** logit'leri üzerinden alınır (kart: `torch.stack(logits).mean(0).float()`);
   K3.5'teki 0.95217 değeri de fp32 logit'lerin ortalamasıdır. Doğruluk denetimi farkı ölçer.

## CPU duman (yerel, bert-tiny üyeler; kod yolu, ÖLÇÜM DEĞİL)
`20261015-150712_duman-cpu-h02-bol_s0` (2 süreç) ve `20261015-151124_duman-cpu-h02-tek_s0` (tek süreç): rc=0; doğrulama farkı 0,
uyum 1.0, transfer hesaplandı; iki koşumun kayıtları (sure_sn hariç) ve metrikleri birebir aynı.
