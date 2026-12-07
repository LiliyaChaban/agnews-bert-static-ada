# H03_freelb — Gömme-uzayı adversaryal eğitim: FreeLB, K=2 iç adım

**Ebeveynden fark (tek cümle):** eğitim adımının kaybı FreeLB'dir (kelime gömmelerine L2 pertürbasyonu δ, K=2 gradyan-yükseliş
adımı, birikmiş kayıp/K); veri, model, lr 2e-5, 3 epoch, batch 32, warmup 0.1, fp16, seed {0,1,2}, en iyi epoch seçimi ve TF-1000
val saldırısı ebeveynle (K3 baseline) aynıdır.

| | |
|---|---|
| Kart | `hipotezler/H03.md` — ön-kayıt sha256 `702abd3819fdf67e2ced3084ce20f9d9edf4f3408a8611974cd2b18b58f1fea9` (karta dokunulmadı; Sonuç ayrı `H03-sonuc.md`) |
| Ebeveyn | seed başına K3 baseline: s0 `20261014-175107_baseline_s0`, s1 `20261014-193251_baseline_s1`, s2 `20261014-211400_baseline_s2` |
| FreeLB ayarı | TextDefender `trainer/freelb.py` varsayılanları: `adv_learning_rate=0.03`, `adv_init_mag=0.05`, `adv_max_norm=0` (sınırsız), `adv_norm_type=l2`; yalnız `adv_steps` 5 → **2** (kart) |
| Varyant adları | duman `H03_freelb_duman` · ön-uçuş `H03_freelb_onucus` (K=2) ve `H03_freelb_k0_onucus` (K=0 ebeveyn kolu) · tam `H03_freelb` |
| Kuyruklar | `kuyruk/tur2-h03.jsonl` (Oturum C: eşdeğerlik + duman 2 seed + ön-uçuş 2 kol × 2 seed + s0) · `kuyruk/tur2-h03b.jsonl` (Oturum D: eşdeğerlik + duman s0 + s1, s2) |

## Dosyalar
- `freelb_trainer.py` — `FreeLBTrainer(transformers.Trainer)`; `training_step(model, inputs, num_items_in_batch)` ezilir
  (transformers 4.57.6 imzası). `FREELB_K=0` (veya ortam değişkeni yok) → `super().training_step(...)` **aynen** (ebeveyn yolu).
  K ≥ 1: δ başlatma `U(−1,1)·mask · init/√(L_eff·d)`; her iç adımda gömme `E(input_ids)` yeniden hesaplanır (gömme ağırlığına
  gradyan akar); kayıp ebeveynin `compute_loss`'u ile (`inputs_embeds = emb + δ`), `n_gpu>1` ortalaması ve GA normalizasyonu ebeveynle
  aynı, `/K`; `accelerator.backward`; δ güncellemesi `δ + lr·g/‖g‖₂` (örnek başı), g sonlu değilse atlanır ve sayılır.
  İstatistik: `{RUN_DIR}/freelb_istatistik.json` (adım, yükseliş adımı, inf/NaN atlanan, ilk 200 adımda inf/NaN, ‖δ‖ ort.,
  ardışık adım aralığının medyanı).
- `run_freelb.py` — başlatıcı: rakip betiğin sha256'sını denetler, betiğin import ettiği bütün `transformers` adlarını önceden
  yükler, `sys.modules["transformers"].Trainer` ve `sys.modules["transformers.trainer"].Trainer`'ı FreeLBTrainer'a bağlar,
  `from transformers import Trainer` ile **doğrular**, `runpy` ile `run_classification.py`'yi koşar; betik FreeLBTrainer kurmadıysa
  rc=2 (YAMALAR Y13: yerel CPU'da ilk sürümde yama etkisiz kalmıştı; bkz. "Bulunan hata").
- `kos.py` — `scripts/rakip_kos.py` import edilir; yalnız `pin_denetle` sarılır: özgün denetim (betik sha256, git HEAD, temiz
  ağaç, transformers 4.57.6) aynen koşar, ardından alt süreç komutunun **yalnız betik yolu** `run_freelb.py` olur. Bütün argümanlar
  ebeveynle bayt-aynı. Ek metrikler: `freelb_*`, `adim_sure_medyan_sn`, `adim_sure_orani_vs_k3`, `val_ece`/`val_nll`, marj
  (`val_marj_medyan`, `delta_marj_medyan_vs_ebeveyn`, `val_sagkalim_marj_q1..q4`), `val_aua_artefaktsiz/html/ajans` (Z6),
  `val_aua_textfooler_sizintisiz` (train_fit'te tam-metin eşi olan val örnekleri hariç; 1 000'lik alt kümede 2 örnek: sıra 811,
  881), tam koşumda `delta_aua_vs_ebeveyn`, `delta_acc_vs_ebeveyn`, `egitim_sure_orani_vs_ebeveyn`, `delta_aua_artefaktsiz_vs_ebeveyn`.
  Ön-uçuşta `--oran-ref-varyant H03_freelb_k0_onucus`: aynı kuyruk + aynı seed'deki K=0 koluna karşı `adim_sure_orani_vs_k0`,
  `delta_aua_vs_k0`, `delta_acc_vs_k0`, `logit_ayni_vs_k0` (plasebo), `h03_tam_seed_projeksiyon_sa`, `h03_oturum_D_projeksiyon_sa`.
  `--seed-ref`: s≠0 satırında aynı varyantın s0 koşumuna karşı `seed_farkli_kanit` (val_loss farkı; R5).
- `birim_test.py` — adım düzeyi CPU testleri T1–T7 (aşağıda). `esdegerlik_karsilastir.py` — iki koşum dizinini karşılaştırır.
- `kayitlar/` — `birim_test.json`, `esdegerlik_cpu.json`.

## Koşma
```bash
python varyantlar/H03_freelb/kos.py --freelb-k 2 --seed 0 --epoch 3 --saldiri-n 1000 --model-sakla 1 --saldiri-bol otomatik \
    --tahmini-dk 200 --out {RUN_DIR}/metrics.json                                  # tam (aşama 3; kuyruk satırı)
env/.venv-cpu/Scripts/python.exe varyantlar/H03_freelb/birim_test.py --out varyantlar/H03_freelb/kayitlar/birim_test.json
env/.venv-cpu/Scripts/python.exe varyantlar/H03_freelb/esdegerlik_karsilastir.py runs/<rakip_kos koşumu> runs/<kos.py --freelb-k 0>
```

## fp16 / GradScaler ve gömme pertürbasyonu
- K geri yayılımın hepsi aynı ölçek S ile ölçeklenir (S yalnız `scaler.update()`'te, optimizer adımından sonra değişir); parametre
  gradyanları Σ_k S·∇(L_k/K), clip/step öncesi `unscale_` tek kez S'ye böler → doğru FreeLB gradyanı.
- δ.grad = S·∇_δ L_0; güncelleme g/‖g‖ ile normalize olduğundan S'den bağımsız (birim test T4: g ile 65 536·g aynı δ, adım normu
  tam 0.03). Taşmada (inf/NaN) δ güncellemesi atlanır (T5) ve sayılır; aynı adımda GradScaler optimizer adımını da atlar.
- δ fp32 yaprak tensör; `nn.Embedding` autocast'te fp32 kalır, gömme toplamı + LayerNorm fp32 → δ fp16'ya yuvarlanmadan girer.
  İlk fp16 matmul'da LayerNorm çıktısına göre bağıl pertürbasyon ≈ %0.5–1 (fp16 bağıl çözünürlüğü ≈ %0.1) → etki zayıflamaz
  ama TextDefender'ın (muhtemelen fp32) koşumundan sayısal rejim farkı vardır; açık risk olarak raporlanır.
- Kart DUR kuralı "fp16'da δ gradyanı ilk 200 adımın > %5'inde inf/NaN" → `freelb_naninf_ilk200_oran ≤ 0.05` (aşama 1–3 kapısı).
  Not: GradScaler başlangıç ölçeği 2¹⁶ olduğundan ilk birkaç adımda taşma olağandır (baseline'da da); 200 adımda 10'dan fazlası DUR.

## CPU kanıtı (yerel, bert-tiny @6f75de8; ÖLÇÜM DEĞİL, kod yolu)
| test | sonuç |
|---|---|
| T1 K=0 ≡ `Trainer.training_step` (dropout açık, aynı RNG) | kayıp ve tüm parametre gradyanları **bit-aynı** |
| T2 K=1, init 0 (inputs_embeds yolu) ≡ ebeveyn (input_ids yolu) | kayıp farkı 0.0, gradyan farkı 0.0 |
| T3 K=2 gradyanı = elle ∇[(L(e+δ0)+L(e+δ1))/2] | fark 0.0; gömme ağırlığına gradyan akıyor (‖∇‖ 0.53) |
| T4 ölçek bağımsızlığı (GradScaler) | göreli fark 0.0; adım normu 0.0300 |
| T5 inf/NaN → atla | geçti |
| T6 yükseliş yönü | L(e+δ1) 1.458 > L(e+δ0) 1.424 |
| T7 başlatma ‖δ0‖ ve dolgu | 0.02884 (beklenen 0.02887); dolguda δ = 0 |
| **Uçtan uca eşdeğerlik** `20261017-170550_duman-cpu-h03-esd-baseline_s0` (rakip_kos.py) ↔ `20261017-171502_duman-cpu-h03-esd-k0_s0` (kos.py --freelb-k 0) — bert-tiny 2048/6000, 1 ep, TF 4 | `preds_val.npz` (idx/label/**logits**/pred) bit-aynı, trainer log_history aynı, saldırı kayıtları aynı, 53 ortak metrik aynı, komut argümanları (betik yolu ve run dizini dışında) aynı, eğitim/val dosyası sha aynı; FreeLBTrainer kuruldu (istatistik dosyası var) → `kayitlar/esdegerlik_cpu.json` `esdeger=1` |
| K=2 uçtan uca `20261020-153345_duman-cpu-h03-k2_s0` (bert-tiny 1024/6000, 1 ep, TF 3, fp32) | rc=0; FreeLBTrainer kuruldu, 32/32 yükseliş adımı, inf/NaN 0, ‖δ0‖ 0.0289 → ‖δ‖ 0.0416; artefakt/sızıntı/marj anahtarları yazıldı |
| Adım süresi (aynı süreç, `adim_olcum.py`, bs 32 × len 128) | K=2 / K=0 = **1.74–1.81×** (iki tekrar) → uygulama ek yükü yok; kart beklentisi 1.9–2.3× (GPU) |
| Önceki yerel denemeler (geçersiz, kayıt için) | `20261017-184227_…k2_s0` rc=143 ve `20261020-144717_…k2_s0` rc=143: duman sarmalayıcımın `timeout`'u; `20261017-184817_…k2_s0` rc=4: makine ~2.5 gün askıya alındıktan sonra saldırı alt süreci 0xC0000142 (Windows DLL başlatma) ile açılamadı — kod dışı |

## Bulunan hata (düzeltildi, Y13)
İlk sürümde başlatıcı `transformers.Trainer = FreeLBTrainer` atıyordu. transformers 4.57'nin `_LazyModule`'ü tembel bir adın ilk
erişiminde `sys.modules["transformers"]`'i yeni bir modül nesnesiyle değiştirdiğinden atama etkisiz kaldı: koşum
`20261017-170820_duman-cpu-h03-esd-k0_s0` rc=0 bitti ama **FreeLBTrainer hiç kurulmadı** (istatistik dosyası yok). K=0 kolunda
sonuç zaten baseline'a eşit olacağından bu sessiz bir plasebo olurdu; K=2'de FreeLB hiç çalışmadan "FreeLB" diye raporlanırdı.
Düzeltme: güncel `sys.modules` nesnelerine yama + `from transformers import Trainer` doğrulaması + koşum sonunda kurulum sayacı
(rc=2) + kapıda `freelb_istatistik_var = 1` kuralı. Hatalı koşum dizini kanıt olarak duruyor (kuyruk dışı CPU duman).

## Notlar ve sapmalar
1. Dizin/varyant adı kartın `h03_freelb_k2` önerisi yerine `H03_freelb` (orkestratör talimatı; tur 1'deki `H01_ada10` ile aynı kalıp).
2. Kartın kuyruk notundaki beklenti aralıkları aşama 3'e aynen girdi; tek fark: not 5 val_acc üst ucu 0.958 iken İNCELE eşiği 0.956 →
   katı olan 0.956 kullanıldı (kartın kendi içinde tutarsızlık; rapor edildi).
3. Ön-uçuşa kartta olmayan bir **ebeveyn kolu** (K=0, aynı başlatıcı) eklendi: kart "adım süresi baseline'a oranla ölçülür" diyor;
   oran aynı oturumda, aynı ölçüm yöntemiyle alınır ve kollar_farkli/yön kuralları için zorunlu. Maliyet ≈ 2 × 8 dk.
4. Duman ve ön-uçuşta `farkli_seedler_farkli` yerine `seed_farkli_kanit` (val_loss) — AuA@20/100 eşitliği küçük n'de yanlış alarm verir.
