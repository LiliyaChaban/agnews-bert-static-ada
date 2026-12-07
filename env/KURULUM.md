# KURULUM — 1.3 AG News (adversaryal eğitim)

Hesaplama hedefi: **D — Kaggle/Colab (GPU, yarı-manuel)**. Yerel makine yalnız CPU işleri içindir
(veri indirme/hash/denetim, analiz). GPU koşumlarının ortamı (torch/transformers, Kaggle) ayrı bölümde
şef/rakip-kurucu tarafından eklenecek.

## Yerel CPU veri ortamı

Kuruldu: 2026-10-14, DESKTOP-IILOO5S, Windows 11, Git Bash. Sistem Python'u: 3.14.3 (`py -3`);
uv/conda yok, torch yok (bu ortamda torch GEREKMEZ — yalnız veri işleri). `python` komutu Windows Store
takma adıdır ve çalışmaz → venv oluşturmak için `py -3`, sonrasında venv'in kendi `python.exe`'si.

```bash
WS="/d/Ostim/Yapay zeka/yzmakaleuretimskill/deney_workspace/1-3-robust-short-text-classification-adversarial-tra"
cd "$WS"
py -3 -m venv env/.venv-veri
env/.venv-veri/Scripts/python.exe -m pip install --upgrade pip
env/.venv-veri/Scripts/python.exe -m pip install --only-binary=:all: huggingface_hub pyarrow tokenizers numpy
env/.venv-veri/Scripts/python.exe -m pip freeze > env/requirements-veri.lock
# birebir yeniden kurulum için:
# env/.venv-veri/Scripts/python.exe -m pip install --only-binary=:all: -r env/requirements-veri.lock
```

Sabitlenen sürümler (`env/requirements-veri.lock`): huggingface_hub 2.2.0, pyarrow 26.0.0,
tokenizers 0.23.3, numpy 2.5.4 (+ bağımlılıklar). Hepsi cp314 / abi3 tekerleğiyle kuruldu (kaynaktan
derleme yok). `datasets` paketi bilinçli olarak kurulmadı: parquet doğrudan `hf_hub_download` ile
pinli revizyondan iniyor, pyarrow ile okunuyor.

Ortam değişkenleri ve notlar:
- `HF_HOME=$WS/data/hf_cache` (kişisel önbelleğe karışmaz; betikler bunu varsayılan yapar).
- Betikler `-I` (izole mod) ile koşturulur; `-I` `PYTHONIOENCODING`'i yok saydığı için betikler
  stdout'u kendileri UTF-8'e ayarlar (cp1251 konsolda Türkçe karakter hatası yaşandı ve düzeltildi).

Veri hattı (sırayla; ayrıntı `data/data_manifest.md`):
```bash
cd "$WS"
HF_HOME="$WS/data/hf_cache" env/.venv-veri/Scripts/python.exe -I scripts/veri_indir.py --ws . --tokenizer
env/.venv-veri/Scripts/python.exe -I scripts/veri_analiz.py --ws . --seed 2026 --val-per-class 1500   # ~40-70 sn CPU
env/.venv-veri/Scripts/python.exe -I scripts/veri_dogrula.py --ws . --yeniden-uret                    # beklenen: SONUÇ: GEÇTİ
```

Pinlenen kaynaklar:
- Veri: `fancyzhx/ag_news` @ `eb185aade064a813bc0b7f42de02595523103ca4`
- Tokenizer (yalnız uzunluk ölçümü): `google-bert/bert-base-uncased` @ `86b5e0934494bd15c9632b12f734a8a67f723594`

## Kaggle/Colab tarafında veri (GPU ortamı kurulurken uygulanacak)
1. WS'den `scripts/veri_dogrula.py` ve `data/splits/` (git'te izlenir) Kaggle'a taşınır.
2. Veri aynı revizyonla indirilir ve doğrulanır:
   `python scripts/veri_dogrula.py --ws . --indir` (pyarrow + huggingface_hub; Kaggle imajında mevcut)
   ya da `datasets` ile yükleniyorsa `python scripts/veri_dogrula.py --ws . --datasets`
   (içerik sha256'sı biçimden bağımsız denetlenir).
3. `SONUÇ: GEÇTİ` görülmeden eğitim başlatılmaz. Koşumlar val'i `data/splits/ag_news_seed2026.json`'dan
   okur; split'i yeniden üretmez.

## K3 — eğitim/saldırı ortamları (rakip-kurucu, 2026-10-14)
Ayrıntı ve kopyala-çalıştır komutlar: `rakip/KURULUM.md` §2–§3.
- **Yerel CPU duman** `env/.venv-cpu`: uv-yönetimli CPython **3.13.16** (`env/python-uv/`; Python 3.14'te TensorFlow tekerleği yok,
  TextAttack'in USE kısıtı TF ister; Kaggle imajı da 3.13). torch 2.11.0+cpu, transformers 4.57.6, tensorflow 2.20.0,
  textattack 0.3.10 (`--no-deps`; editdistance cp313 tekerleği yok → dolgu). Kilit: `env/requirements.lock`.
  Önbellekler: `data/hf_cache` (bert-base @86b5e09), `env/ta_cache` (counter-fitted gömmeler, USE v3, NLTK). Yalnız kod yolu; ölçüm değil.
- **Kaggle (2×T4)**: `scripts/kaggle_k3.py ortam` → `env/requirements-kaggle.lock` pinleri, torch/TF/numpy/protobuf imaj sürümünde
  kısıtlı; tam döküm Kaggle çıktısında `env/kaggle/pip-freeze-kaggle.txt`. Defter `colab/k3_baseline_kaggle.ipynb`, talimat `colab/KAGGLE-TALIMAT.md`.
