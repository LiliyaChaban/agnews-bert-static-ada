# H01_ada10 — Statik çevrimdışı TextFooler ADA (train_fit'in %10'u)

**Ebeveynden fark (tek cümle):** eğitim kümesi = train_fit (114 000) + train_fit'in sınıf-katmanlı %10'una (11 400 kaynak,
2 850/sınıf, seed 2026) baseline s0'a karşı bir kez üretilmiş **başarılı** TextFooler örnekleri (özgün doğru etiketle); model,
lr, epoch, batch, warmup, fp16, seed'ler {0,1,2}, en iyi epoch seçimi ve saldırı değerlendirmesi ebeveynle aynıdır.

| | |
|---|---|
| Kart | `hipotezler/H01.md` — ön-kayıt sha256 `642cbda6e34b5a302ffff02b9f8ced541138d374546dbb42d7165ce54fbf2761` |
| Ebeveyn | seed başına K3 baseline: s0 `20261014-175107_baseline_s0`, s1 `20261014-193251_baseline_s1`, s2 `20261014-211400_baseline_s2`; üretim hedefi s0 ckpt'i |
| ADA kaynakları | `data/splits/ag_news_train_ada10_kaynak_seed2026.json` (dosya sha256 `8ef6c9bb95ca0cb8dff45ddbd5af9dcf984a053f6e69eec2c0e1d775cab44485`; idx sha256 sıralı `343120c4…`, sıra `67989b6b…`). Denetim: ⊂ train_fit, ∩ val = 0, ∩ 1 000'lik saldırı alt kümesi = 0, tekrarsız, 2 850/sınıf; test dosyası açılmadı |
| Varyant adları | üretim `H01_ada10_uretim_duman` / `_onucus` / `H01_ada10_uretim`; eğitim `H01_ada10_duman` / `H01_ada10_onucus` / `H01_ada10` |
| Kuyruklar | `kuyruk/tur1-h01u.jsonl` (Oturum A: üretim) · `kuyruk/tur1-h01.jsonl` (Oturum B: eğitim 3 seed + TF 1 000) |

## Dosyalar
- `uret_ada.py` — (a) `--kaynak-uret` (bir kez, yerelde yapıldı) ve üretim: hedef = K3 s0 ckpt (`k4_ortak.ckpt_bul`, köken
  denetimli); saldırı `scripts/saldiri_degerlendir.py` ile aynı kod yolu (`--ornek-dosya`, `--jsonl-dizin`, `--devam`, `--bol`).
  Kayıtlar kalıcı dizinde (`<cikti>/kayitlar/`) → oturum kesilirse kaldığı yerden sürer. Çıktı `ada_ornekleri.jsonl`
  (kaynak_idx, sira, **label = özgün etiket**, text = saldırılmış metin, …) + `ada_meta.json` (sha256, sayımlar, ASR_train,
  süre, projeksiyon) + `ada_ornekleri.sha256`. **Kart DUR (bütçe):** ön-uçuş (200 kaynak, TEK süreç) ile 11 400 projeksiyonu
  > 4.5 sa → rc=3 ve beklenti kuralı → tam üretim başlamaz, H01b (%5).
- `kos.py` — (b) `scripts/rakip_kos.py` import edilir, yalnız `veri_hazirla` sarılır: rakip_kos'un yazdığı train JSON satırları
  aynen + ADA satırları (`{"text","label"}`) → `onbellek/agnews_json/train_n114000_ada<N>.json`; karıştırmayı rakip betiğin
  `--shuffle_train_dataset`'i yapar. Komut satırı ebeveynle aynı (+ `--saldiri-bol otomatik`). ADA sha256'sı `ada_meta.json` ile
  denetlenir; `--ada-orantili` (duman/ön-uçuş) ADA'nın ilk `round(n_ada·n_train/114000)` satırını kullanır.
  Ek metrikler: `ada_n_eklenen`, `ada_dosya_sha256`, `ada_kaynak_sha`, `ada_uretim_asr`, `ada_uretim_sure_sn`, `n_train_ozgun`,
  `val_ece`/`val_nll` (K3.5 tanımı), `val_aua_artefaktsiz/html/ajans` (Z6), `val_aua_textfooler_sizintisiz`,
  `delta_aua_vs_ebeveyn` / `delta_acc_vs_ebeveyn` / `egitim_sure_orani_vs_ebeveyn` (yalnız tam koşumda). Sınıf AuA (World =
  `val_aua_sinif_0`), ASR, sorgu, değişen kelime %, GPU belleği rakip_kos/saldırı köprüsünden.

## Koşma
```bash
python varyantlar/H01_ada10/uret_ada.py --n 11400 --bol otomatik --tahmini-dk 170 --out {RUN_DIR}/metrics.json      # Oturum A
python varyantlar/H01_ada10/kos.py --seed 0 --epoch 3 --saldiri-n 1000 --model-sakla 1 --saldiri-bol otomatik \
    --tahmini-dk 115 --out {RUN_DIR}/metrics.json                                                                   # Oturum B
# hata analizi önce/sonra (CPU, kuyruk sonrası):
python scripts/k35_hata_analizi.py --ws . --runs <H01 run s0>,<s1>,<s2> --etiket H01_ada10
```

## Notlar ve sapmalar
1. Dizin adı `h01_ada_tf10` yerine `H01_ada10`; çıktı adı `ada_ornekler.jsonl` yerine `ada_ornekleri.jsonl` (orkestratör talimatı).
2. Duman üretim 20 yerine **50** kaynak (orkestratör talimatı; kart duman bütçesi içinde). Ön-uçuş eğitimi kartın tarifiyle:
   train 20 000 + orantılı ADA, 1 epoch, TF 100 (Oturum B aşama 2; ADA dosyası Oturum A'nın sonunda oluştuğu için).
3. **Sızıntı notu (bilgi, değişiklik yok):** ADA kaynaklarından 2'si bir val örneğiyle tam-metin aynı (K2: val×train_fit 8 tam
   eşleşme); biri (train idx 2256 = val idx 2270) 1 000'lik saldırı alt kümesinde. Baseline bu train örneğini zaten görüyor; ADA
   onun saldırılmış hâlini de ekler → o tek val örneğinin AuA'sı etkilenebilir (en çok 0.1 puan/seed). Duyarlılık metriği
   `val_aua_textfooler_sizintisiz` (bu örnekler hariç) her koşumda yazılır.
4. Eğitimde ve ölçümde aynı saldırı tarifi kullanıldığından K5'te transfer saldırısı (PWWS-500) zorunlu; yol
   `scripts/saldiri_degerlendir.py --saldiri pwws` ile hazır (CPU duman `20261015-152408_duman-cpu-pwws_s0` rc=0).

## CPU duman (yerel, bert-tiny; kod yolu, ÖLÇÜM DEĞİL)
Üretim 6 kaynak 2 süreç (`20261015-151417_…`), devam 6→10 (`20261015-151638_…`; ilk 6 kayıt birebir korundu), bütçe-DUR yolu
rc=3 (`20261015-151842_…`), eğitim train 2048 + ADA 9, 1 epoch, TF 4 (2 süreç) (`20261015-151959_duman-cpu-h01-egitim_s0`) rc=0.
