# Rakip Kurulumu — K3 · BERT-base-uncased ince ayarı (HF resmî örneği) + TextFooler değerlendirmesi

*rakip-kurucu · 2026-10-14 · hedef D (Kaggle 2×T4, yarı-manuel). Çıpa: `notlar/literatur-cipa.md`. Veri: `data/data_manifest.md`.*

## 0. Pinler

| bileşen | pin | doğrulama |
|---|---|---|
| Rakip kodu | `huggingface/transformers` tag **v4.57.6** = commit **`753d61104116eefc8ffc977327b441ee0c8d599f`**, yalnız `examples/pytorch/text-classification/` (seyrek klon, `rakip/transformers/`) | `run_classification.py` sha256 `489c1ebd5bb503d15a749e04627c2bcf987cb4803d21c3d6506f67f804dada14`; `requirements.txt` sha256 `d5d8ee1d…`. `rakip_kos.py` her koşumda sha256 + `git rev-parse HEAD` + `git status --porcelain` (boş olmalı) denetler, tutmazsa rc=2 |
| transformers (kütüphane) | **4.57.6** (betiğin `check_min_version("4.57.0")` ile uyumlu son v4) | `rakip_kos.py` sürüm ≠ pin → rc=2 |
| Model | `google-bert/bert-base-uncased` @ **`86b5e0934494bd15c9632b12f734a8a67f723594`** (K2 tokenizer pini ile aynı) | `--model_revision` olarak betiğe verilir |
| Saldırı | **textattack 0.3.10** (tag v0.3.10 = commit **`b2344a3cfbaddffa64457329311d98f53419502a`**; PyPI tekerlek sha256 `55159ca2e5b7e091ecad8ddf228fd3d37a03b78af41b11bf13dc661a7ed9eaac`), tarif `TextFoolerJin2019` | `saldiri_degerlendir.py` sürüm ≠ pin → rc=2 |
| USE | `https://tfhub.dev/google/universal-sentence-encoder/3` (TextAttack 0.3.10 kodundaki URL; 2026'da Kaggle Models'e yönleniyor: `google/universal-sentence-encoder/tensorFlow2/.../1`, arşiv 962 525 828 B) | `saldiri_ortam.json` `use_url` |
| Counter-fitted gömmeler | TextAttack S3 `word_embeddings/paragramcf` (481 433 576 B, zip sha256 `beb3bc48aee3db78b58e2a8a6c7693a6ce9e989f754f117032ad25193de9ac22`; 2026-10-14 erişilebilir) | yerelde indirildi; Kaggle'da `--isit` indirir |
| Veri | `fancyzhx/ag_news` @ `eb185aa…` (K2) — split `data/splits/ag_news_seed2026.json` | `scripts/veri_dogrula.py --ws . --indir` → `SONUÇ: GEÇTİ` şart |
| Saldırı alt kümesi | `data/splits/ag_news_val_saldiri1000_seed2026.json` (val'den 250/sınıf, round-robin sıra; `scripts/saldiri_alt_kume.py`) | sıralı-idx sha256 `ef8a6d5a209b12002a5c005712a62372f4dce0cec058c2af2fb325e13c7607cc`, sıra sha256 `f02048e94757edbbb69d970393a9134250ae908f92701ab3e149ec027fc797ef`, dosya sha256 `a0d267c8…c0ad`; koşumda denetlenir |
| Kaggle paket pinleri | `env/requirements-kaggle.lock` (transformers 4.57.6, tokenizers 0.22.2, huggingface-hub 0.36.2, accelerate 1.15.0, datasets 5.0.1, evaluate 0.4.6, tensorflow-hub 0.16.1, nltk 3.10.3, flair 0.15.1 …) | `kaggle_k3.py ortam` pin denetimi; tam döküm `env/kaggle/pip-freeze-kaggle.txt` (Kaggle çıktısında) |
| Yerel duman ortamı | `env/requirements.lock` (`env/.venv-cpu`, Python 3.13.16, torch 2.11.0+cpu, tensorflow 2.20.0) | — |

**Neden transformers 4.57.6 (Kaggle imajı ≥5.0 iken):** TextAttack 0.3.10'un `import textattack` sırasında hevesle yüklediği
`flair` (0.15.1) `transformers<5` ister; TextAttack 0.3.10 v5 öncesinde yazıldı; çıpadaki HF README sürümü (v4.46) v4 çizgisinde.
Kaggle'da 4.57.6'ya **indirgenir** (torch/TF/numpy/protobuf imaj sürümünde kısıtlıyken). Bu bir ortam kararıdır, rakip koduna dokunmaz.

## 1. Rakip kodu (seyrek, pinli klon) — kopyala-çalıştır
```bash
cd "$WS/rakip"
git clone -q --filter=blob:none --no-checkout --depth 1 --branch v4.57.6 https://github.com/huggingface/transformers.git transformers
cd transformers
git sparse-checkout init --cone
git sparse-checkout set examples/pytorch/text-classification
git checkout -q
git rev-parse HEAD          # 753d61104116eefc8ffc977327b441ee0c8d599f
git status --porcelain      # boş olmalı (R2)
sha256sum examples/pytorch/text-classification/run_classification.py   # 489c1ebd…dada14
```
Kaggle defteri aynı komutları koşar (hücre b). Rakip kodunda **hiçbir değişiklik yok** (`YAMALAR.md` Y0).

## 2. Yerel CPU duman ortamı (`env/.venv-cpu`) — yalnız kod yolu, ÖLÇÜM DEĞİL
Sistemde yalnız Python 3.14 var. **3.14 kullanılamadı:** `pip index versions tensorflow` / `tensorflow-cpu` cp314 için **boş**
(TensorFlow'un cp314 tekerleği yok) ve TextAttack'in USE kısıtı TensorFlow ister; torch 2.14.1 cp314 tekerleği olsa da saldırı yolu
sınanamazdı. Ayrıca Kaggle imajı Python **3.13** (Kaggle/docker-python `Dockerfile.tmpl`: `PACKAGE_PATH=/usr/local/lib/python3.13`),
`hesaplama-hedefi.md` §4 de 3.13+ yerine ayrı sürüm önerir → uv ile yönetilen **CPython 3.13.16** (WS içinde) kullanıldı.
```bash
WS="/d/Ostim/Yapay zeka/yzmakaleuretimskill/deney_workspace/1-3-robust-short-text-classification-adversarial-tra"
cd "$WS/env"
py -3 -m venv .venv-uv && .venv-uv/Scripts/python.exe -m pip install uv          # uv 0.13.1
export UV_PYTHON_INSTALL_DIR="$WS/env/python-uv"
.venv-uv/Scripts/uv.exe python install 3.13                                       # cpython-3.13.16
.venv-uv/Scripts/uv.exe venv .venv-cpu -p 3.13
.venv-uv/Scripts/uv.exe pip install -p .venv-cpu/Scripts/python.exe --index-url https://download.pytorch.org/whl/cpu "torch==2.11.0"
printf "torch==2.11.0+cpu\nprotobuf==5.29.5\n" > /tmp/kisit.txt                   # protobuf: Kaggle imaj pini ile aynı
.venv-uv/Scripts/uv.exe pip install -p .venv-cpu/Scripts/python.exe -c /tmp/kisit.txt \
  "transformers==4.57.6" "tensorflow==2.20.0" "tensorflow_hub==0.16.1" "evaluate==0.4.6" accelerate datasets scikit-learn pyarrow \
  "bert-score>=0.3.5" flair filelock language-tool-python lemminflect lru-dict nltk pandas scipy terminaltables tqdm \
  word2number num2words more-itertools "pinyin>=0.4.0" jieba OpenHowNet
.venv-uv/Scripts/uv.exe pip install -p .venv-cpu/Scripts/python.exe --no-deps "textattack==0.3.10"
.venv-uv/Scripts/uv.exe pip freeze -p .venv-cpu/Scripts/python.exe > requirements.lock
# birebir yeniden kurulum: uv pip install -p .venv-cpu/Scripts/python.exe --index-strategy unsafe-best-match \
#   --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.lock  (+ textattack --no-deps)
```
`editdistance` (textattack bağımlılığı) **kurulamadı**: 0.8.1'in cp313 tekerleği hiçbir platformda yok, Windows'ta MSVC yok →
`saldiri_degerlendir.py` saf-Python dolgusu (`YAMALAR.md` Y3; TextFooler tarifi Levenshtein kısıtı kullanmaz).
Önbellekler: `HF_HOME=$WS/data/hf_cache` (model), `TA_CACHE_DIR=$WS/env/ta_cache` (gömmeler 1.05 GB açık, USE, NLTK).

## 3. Kaggle ortamı (öğrenci defteri koşar; `scripts/kaggle_k3.py ortam`)
1. `nvidia-smi`; `torch.cuda.device_count()` ≥ 1 (2 beklenir; 1 ise uyarı + süre ×2).
2. İmaj kısıtları `env/kaggle/kisitlar-imaj.txt` = imajdaki `torch, torchvision, torchaudio, tensorflow, keras, tf-keras, numpy, protobuf, jax, jaxlib` sürümleri.
3. `pip install -c kisitlar-imaj.txt -r env/requirements-kaggle.lock` (imajda TF yoksa + `tensorflow==2.20.0`) → `pip install --no-deps textattack==0.3.10` → `pip install editdistance==0.8.1` (derlenemezse devam; dolgu).
4. Yeni süreçte import + pin denetimi; torch sürümü değiştiyse **DUR**. `ortam_raporu.py` → `env/kaggle/ortam-kaggle.md`; `pip freeze` → `env/kaggle/pip-freeze-kaggle.txt`.
5. `scripts/kaggle_k3.py veri`: `veri_dogrula.py --ws . --indir` (**SONUÇ: GEÇTİ** yoksa DUR) → `saldiri_alt_kume.py` → model/evaluate/gömme/USE ısıtma (`saldiri_degerlendir.py --isit`).

## 4. Komutlar (WS kökünden)
```bash
# tam baseline (aşama 3; kuyruk satırı) — eğitim + val değerlendirmesi + 1000 örnek TextFooler
python scripts/rakip_kos.py --seed 0 --epoch 3 --saldiri-n 1000 --model-sakla 1 --tahmini-dk 90 --out {RUN_DIR}/metrics.json
# yalnız saldırı (kayıtlı modele; ayrı koşum gerekirse — şef kuyruğa yazar)
python scripts/saldiri_degerlendir.py --model-dir runs/<run>/ckpt --n 1000 --out {RUN_DIR}/metrics.json --run-dir {RUN_DIR} \
    --preds-npz runs/<run>/preds_val.npz
# saldırı alt kümesi doğrulama / (bir kez) üretme
python scripts/saldiri_alt_kume.py --ws .            # [--uret]
# Kaggle paketi (kod değişince yeniden üret, Dataset'e New Version)
python scripts/ws_kod_paketle.py                     # → colab/ws_kod.zip
```
`rakip_kos.py` alt süreçte şu komutu kurar (birebir; `{RUN_DIR}/kopru_config.json`'a da yazılır):
```
python rakip/transformers/examples/pytorch/text-classification/run_classification.py \
  --model_name_or_path google-bert/bert-base-uncased --model_revision 86b5e0934494bd15c9632b12f734a8a67f723594 \
  --train_file onbellek/agnews_json/train_n114000.json --validation_file onbellek/agnews_json/val_n6000.json \
  --text_column_names text --label_column_name label --shuffle_train_dataset --metric_name accuracy --do_train --do_eval \
  --max_seq_length 128 --per_device_train_batch_size 16 [2 GPU; 1 GPU'da 32] --per_device_eval_batch_size 64 \
  --learning_rate 2e-05 --num_train_epochs 3.0 --warmup_ratio 0.1 --seed <s> --output_dir {RUN_DIR}/ckpt --overwrite_output_dir \
  --eval_strategy epoch --save_strategy epoch --load_best_model_at_end --metric_for_best_model accuracy --greater_is_better True \
  --save_total_limit 1 --save_only_model --logging_strategy steps --logging_steps 50 --report_to none --disable_tqdm True --fp16
```
Köprü çıktıları: `metrics.json` (düz; `val_accuracy` = betiğin `eval_results.json`'ı, en iyi epoch modeli), `preds_val.npz`
(idx, label, logits, pred — K3.5), `egri_val.csv` (epoch başı val acc/loss), `rakip_cikti/` (eval/train/all_results, trainer_state),
`progress.json` (canlı; `kosum.py --kural`), `ortam.json`, `kopru_config.json`, `saldiri_sonuclari.jsonl` + `saldiri_ortam.json`.
**Test kilidi:** test parquet'ine yalnız `--test-kilidi-ac` ile ve varyant adı `-test` ile bitiyorsa (K5) dokunulur; aksi hâlde
eğitimden önce rc=2. Bayraksız koşumda `metrics.json`'a yazmadan önce `test_` anahtarı yokluğu assert edilir (`m4_testsiz=1`).
K5'te sonuçlar `test_kilitli.json`'a + (yalnız `-test` varyantında) `metrics.json`'a `test_*` olarak yazılır.

## 5. Protokol ve protokol farkları

**Protokol (sabit tarif, arama yok):** bert-base-uncased @86b5e09 · max_len 128 (betik varsayılanı `pad_to_max_length`) ·
toplam batch 32 · AdamW (Trainer varsayılanı: β 0.9/0.999, ε 1e-8, wd 0) · lr 2e-5 lineer azalma · warmup_ratio 0.1 · 3 epoch ·
fp16 · her epoch val değerlendirmesi, en iyi epoch (val accuracy) seçilir · seed ∈ {0,1,2} (`set_seed`: başlık ağırlıkları +
veri sırası; `farkli_seedler_farkli` kuralı aşama 1'de denetlenir) · eğitim 114 000 / val 6 000.

| # | konu | literatür / HF README | bizim | gerekçe | beklenen etki |
|---|---|---|---|---|---|
| P1 | eğitim verisi | tüm 120 000 (Jin, Li, Sun, TA kartı) | **114 000** (train_fit) | V4: test kilitli, seçim için %5 val ayrıldı (K2) | %5 az veri; tahmini ≤0.1–0.2 puan (ölçülmedi) |
| P2 | raporlama kümesi | resmî test 7 600 | **val-proxy 6 000** (train'den seed 2026) | M4: döngüde test yok; test replikasyonu K5'te ayrı satır | val SE ≈0.29 puan; val test'ten sistematik sapabilir |
| P3 | metin biçimi | Jin/Li birleştirme belirtilmemiş; orijinal CSV başlık/açıklama ayrı | HF `text` = başlık + " " + açıklama, ters bölü kaçışları ve `#39;` gibi artıklar **olduğu gibi** | HF sürümünde ayrı sütun yok (manifest) | bilinmiyor; küçük |
| P4 | warmup | HF README: yok (warmup_steps 0) | **warmup_ratio 0.1** | çıpa §3 önerisi; Sun 2019 (L2) warm-up 0.1 | ±; BERT'te warmup kararlılık sağlar |
| P5 | epoch seçimi | README: son model | **en iyi epoch (val)**; `val_accuracy_son_epoch` ayrıca raporlanır | çıpa §3 önerisi; TA kartı da en iyi epoch | 3 seçenekte hafif iyimser yanlılık (≲0.1 puan) |
| P6 | lr | çıpa: {2e-5, 3e-5, 5e-5} val'de seçilebilir | **2e-5 sabit** | HF README varsayılanı + Sun 2019 en iyisi; orkestratör talimatı; 3× bütçe | baseline'ı zayıflatma riski düşük; SARI/KIRMIZI'da **ilk teşhis lr ızgarası** (aynı bütçe varyantlara da: M3) |
| P7 | batch yerleşimi | 1 GPU × 32 | **2 GPU × 16 DataParallel = 32** (1 GPU'da 1×32) | Kaggle 2×T4 süresi; efektif batch ve adım sayısı aynı | BERT'te BN yok → matematiksel eşdeğer; dropout RNG farkı (seed gürültüsü düzeyi) |
| P8 | max_len | Sun 512 (L2); Jin kodu/Li/TA 128 | **128** | katalog + çıpa; kesme %0.70 val | Sun'a göre çok az bilgi kaybı |
| P9 | fp16 | README: opsiyon ("same final results") | **açık** (CUDA'da) | T4 hızı | ihmal edilebilir |
| P10 | seed sayısı | çoğu 1 seed; Valdes 3 | **3 seed** | M5 | — |
| P11 | saldırı kümesi | test'ten rastgele 1000 | **val'den sınıf-katmanlı 1000** (250/sınıf) | M4 (test kilitli); katmanlama sınıf-başı AuA varyansını düşürür | AuA kümeye göre ±1.2 puan (binom SE) |
| P12 | saldırı tarifi | Jin kodu (USE v?, eşik 0.7/π hatası), Li 2021: ρmax 0.3, K 50, USE 0.84, Qmax | **TextAttack 0.3.10 `TextFoolerJin2019` aynen**: K=50, cos≥0.5, POS (fiil↔isim serbest), USE v3 açısal ≥0.8408 (pencere 15), stopword, tekrar yok, WIR=delete; **ρmax ve sorgu bütçesi YOK** | orkestratör talimatı (Jin 2019 tarifi); kapı aralığı (12.5–19.1) iki tarifi de kapsar | ρmax yok → Li'den daha güçlü saldırı → AuA Li'nin 19.1'inden düşük olabilir |
| P13 | saldırı sayısal rejimi | fp32 (TextAttack varsayılanı) | model çağrısı **fp16 autocast** (Trainer eval'iyle aynı), tokenizer max 128 (sarmalayıcı varsayılanı 512 doldururdu), USE **CPU**'da | Y4/Y5/Y1 (`YAMALAR.md`) | logit farkı ~1e-3; temiz tahmin uyumu (`saldiri_temiz_uyum` ≥0.99) kapıda denetlenir |
| P14 | kütüphane | çıpa README v4.46 | **transformers 4.57.6** (Kaggle imajı ≥5.0 → indirgenir) | TextAttack/flair `<5` gereği | yok (aynı Trainer çizgisi) |

**Baseline'ı zayıflatabilecek ayar yok** listesi (saman adam denetimi): augmentation kullanılmıyor (rakip protokolünde de yok);
lr literatürün en sık değeri; epoch kısaltılmadı (3 = README; TA kartının en iyisi epoch 3); fp16 sonuç değiştirmez; val
seçimi baseline lehine. Kısaltılmış koşumlar (aşama 1–2) yalnız `baseline_duman`/`baseline_onucus` adıyla, kapıya girmez.

## 6. Süre ve donanım

**Yerel duman (CPU, Intel Model 142 4 çekirdek, 7.9 GB; Python 3.13.16; ÖLÇÜM DEĞİL, yalnız kod yolu):**

| koşum | ayar | sonuç | süre |
|---|---|---|---|
| `20261014-181417_duman-cpu_s0` | bert-base 256/256, 1 ep | **rc=143** (`timeout 290` alt süreci kesti; 8 adım ≈ 4 dk ≈ 30 sn/adım). Damgalı, metrik yok; baseline değil | 302 s |
| `20261014-182007_duman-cpu_s0` (A) | bert-base@86b5e09 64/64, 1 ep (2 adım) | rc=0; val_acc 0.344, köprü uyum farkı 0.0; şema + `preds_val.npz` (64×4) + test anahtarı yok | 123 s |
| `20261014-182247_duman-cpu_s1` (B) | bert-tiny@6f75de8 2048/512, 1 ep + TF 5 | rc=0; 3 başarılı / 2 atlanan; TA metrikleriyle sayım tutarlı | 127 s |
| `20261014-183012_duman-cpu_s2` (B2, son kod) | bert-tiny 2048/1000 + TF 5 | rc=0; hazırlık 46 s (USE ısıtma 18 s), saldırılan örnek başı ≈0.2–3.6 s (CPU) | 109 s |

**Kaggle tahmini (2×T4 fp16; ölçüm aşama 2'de yapılacak, kapı tavanları `kuyruk/k3-baseline.beklenti.json`'da):**

| aşama | koşum | eğitim | saldırı | toplam |
|---|---|---|---|---|
| kurulum + veri + ısıtma | — | — | — | ≈ 10–15 dk |
| 1 duman | 2 × (4096/1000, 1 ep, TF 20) | ≈ 1 dk | ≈ 1–2 dk (+hazırlık 1 dk) | ≈ 8–12 dk |
| 2 ön-uçuş | 1 × (114k, 1 ep, TF 100) | ≈ 8–15 dk | ≈ 3–8 dk | ≈ 15–25 dk |
| 3 tam | 3 × (114k, 3 ep, TF 1000) | ≈ 25–45 dk/seed | ≈ 25–70 dk/seed | ≈ 2.7–6 sa |
| **toplam** | 6 koşum | | | **≈ 3.5–6.5 sa** (en olası ≈ 4.5–5 sa) → **tek Kaggle oturumu** (12 sa); 11.5. saatten sonra yeni koşum başlamaz (rc=75) ve devam oturumu kalan seed'leri koşar |

Tahmin dayanağı: BERT-base seq 128 fp16 T4'te ≈100–150 örnek/s/GPU (DataParallel ≈×1.7); 342 000 örnek-epoch. Saldırı:
Jin'20 T3 ort. 357 sorgu; CPU tarafı (NLTK POS, USE-CPU) baskın; yerelde bert-tiny ile saldırılan örnek başı 0.2–3.6 s.
Kaggle haftalık kotası 30 sa → K3 ≈ 5 sa (bütçenin 25 GPU-sa'lik K4+K5 kısmından sayılmaz, `orkestrasyon_durumu.md`).
Gerçek süre/bellek: her koşumun `.done` damgası + `metrics.json` (`egitim_sure_sn`, `saldiri_sure_sn`, `gpu_tepe_bellek_mib_gpu*`).

## 7. Replikasyon kapısı (şef koşar; aşama 3 bittikten sonra)
```
python SK/beklenti_kontrol.py --kok WS --kuyruk k3-baseline --asama 3
python SK/replikasyon_kapisi.py --kok WS --metrik val_accuracy --yon max --lit 0.9443 --lit-ust 0.9514 --tolerans 0.003 --min-seed 3 \
  --kaynak "BERT-base-uncased AG News test acc aralığı: Jin+ AAAI'20 Tablo 2 (94.6, doi:10.1609/aaai.v34i05.6311); Li+ EMNLP'21 Tablo 2 (94.5, doi:10.18653/v1/2021.emnlp-main.251); Sun+ CCL'19 Tablo 6 (94.75, doi:10.1007/978-3-030-32381-3_16); TextAttack bert-base-uncased-ag-news kartı (95.14); Valdes Gonzalez arXiv:2602.06370 Tablo 4 (94.43±0.10, 3 seed). Bizim: val-proxy (6K, train'den seed2026), 114K eğitim, max_len 128, HF run_classification@v4.57.6, en iyi epoch val"
python SK/replikasyon_kapisi.py --kok WS --metrik val_aua_textfooler --yon max --lit 0.125 --lit-ust 0.191 --tolerans 0.025 --min-seed 3 \
  --kaynak "BERT-base AG News, TextFooler, 1000 örnek: Jin+ AAAI'20 Tablo 3 (orijinal kod, 12.5); Li+ EMNLP'21 Tablo 2 (TextAttack, rho_max=0.3, USE 0.84, K=50: 19.1); TextAttack (Morris+ EMNLP-demo'20 Tablo 4, ASR 79.5 → ~19.3). Bizim: TextAttack 0.3.10 TextFoolerJin2019 (rho_max/sorgu bütçesi yok), val'den sınıf-katmanlı 1000"
```
(İkincil kapı bilgi amaçlı. `replikasyon_kapisi.py` `sonuclar/replikasyon.md`'yi her çağrıda **üzerine yazar** → birincil
kapıdan sonra dosyayı `sonuclar/replikasyon-val_accuracy.md` olarak kopyala, sonra ikincil kapıyı koş.)

## 8. Açık riskler
1. **Kaggle bağımlılık çözümü sınanmadı** (yerel Windows cp313'te sınandı). Olası kırılma: imajın numpy/protobuf kısıtı ile
   `datasets 5.0.1`/`flair 0.15.1` uyuşmazlığı → `kaggle_k3.py ortam` DURUR (rc≠0), defter ilerlemez; şef pinleri gevşetir.
2. **editdistance** Kaggle'da kaynaktan derlenmezse dolgu devreye girer (`saldiri_editdistance_dolgu=1`); sonuç etkisi yok.
3. **USE/TF**: imajda TF yoksa `tensorflow==2.20.0` kurulur (+~600 MB). `tfhub.dev` yönlendirmesi kapanırsa USE yüklenemez →
   aşama 1 `saldiri_tamam=0` ile durur (erken ve ucuz).
4. **TextAttack S3** (gömmeler) kapanırsa aynı biçimde aşama 1'de durur.
5. Süre tahmini ±%50; aşama 2 ölçümü sonrası aşama 3 süresi `egitim_sure_sn × 3 + saldiri_sure_sn × 10` ile yeniden kestirilir.
6. P12: saldırı tarifi Li 2021'den güçlü (ρmax yok) → AuA ikincil kapı alt ucunun altına inebilir (SARI); bu tarif farkıdır,
   kurulum hatası değil — `val_pert_kelime_pct` ve `val_sorgu_ort` ile ayırt edilir.
