# Yamalar — K3 rakip (R2)

**Y0 — Rakip koduna yama YOK.** `rakip/transformers` (v4.57.6, commit `753d611`, `run_classification.py` sha256 `489c1ebd…dada14`)
ve TextAttack 0.3.10 (`b2344a3`) kaynak dosyaları **değiştirilmedi**. `rakip_kos.py` her koşumda betik sha256'sını, `git rev-parse HEAD`'i
ve `git status --porcelain` boşluğunu denetler; TextAttack sürümünü `saldiri_degerlendir.py` denetler.

Aşağıdakiler **ortam / çalışma zamanı** ayarlarıdır: hepsi köprü betiklerinde (`scripts/`), rakip kodunun dışında. Her biri için
"neden zorunlu" ve "sonuca etkisi" yazılıdır. Kod alıntıları köprüdeki birebir satırlardır (diff yerine; rakip dosyası değişmediği için).

## Y1 — TensorFlow (USE) CPU'da, GPU görünmez · `saldiri_degerlendir.py: tf_cpu()`
```python
import tensorflow as tf
tf.config.set_visible_devices([], "GPU")      # TextAttack import'undan ve hub.load'dan ÖNCE
```
- **Neden:** TextAttack 0.3.10 USE'yi `tensorflow_hub.load` ile aynı süreçte yükler; TF varsayılan olarak **tüm görünür GPU'ların
  belleğini kapar** (2×T4'te torch modeline yer kalmaz) ve TF'nin kendi CUDA/cuDNN kitaplıkları torch'unkilerle çakışabilir
  (Kaggle'da bilinen "DNN library is not found" tipi hatalar). TextAttack yalnız `parallel=True` Attacker yolunda memory_growth ayarlar;
  biz tek süreç `Attack.attack` kullanıyoruz.
- **Etki:** USE gömmeleri CPU'da hesaplanır → sayısal olarak aynı model, yalnız süre. Eğitim ayrı süreçte (TF hiç yüklenmez).

## Y2 — NLTK kaynak adları ve dizini · `saldiri_degerlendir.py: ortam_hazirla(), nltk_hazirla()`
```python
os.environ.setdefault("NLTK_DATA", str(Path(TA_CACHE_DIR) / "nltk_data"))
for k in ["averaged_perceptron_tagger_eng", "averaged_perceptron_tagger", "universal_tagset", "stopwords", "wordnet", "omw-1.4", "punkt"]:
    nltk.download(k, download_dir=nd, quiet=True)
```
- **Neden:** `PartOfSpeech` kısıtı `nltk.pos_tag(..., tagset="universal")` çağırır; NLTK ≥3.9 `averaged_perceptron_tagger_eng`
  kaynağını ister, TextAttack 0.3.10'un `_post_install`'u yalnız eski adı (`averaged_perceptron_tagger`) indirir → LookupError.
  Dizin WS/`/tmp` içinde tutulur (kişisel önbelleğe karışmaz).
- **Etki:** yok (aynı perceptron etiketleyici; nltk 3.10.3 pinli). Duman: `pos_test=[('markets','NOUN'),('rallied','VERB'),('today','NOUN')]`.

## Y3 — `editdistance` dolgusu (yalnız paket yoksa) · `saldiri_degerlendir.py: editdistance_dolgu()`
- **Neden:** `editdistance==0.8.1`'in **cp313 tekerleği hiçbir platformda yok** (PyPI: cp38–cp312 + sdist). `import textattack`,
  `constraints/overlap/levenshtein_edit_distance.py` üzerinden onu hevesle import eder. Kaggle'da (build-essential var) kaynaktan derleme
  denenir; olmazsa ve yerel Windows'ta (MSVC yok) saf-Python Levenshtein modülü `sys.modules["editdistance"]`'e konur.
- **Etki:** **yok** — TextFooler tarifi `LevenshteinEditDistance` kısıtını kullanmaz. Kullanım `metrics.json` `saldiri_editdistance_dolgu` (0/1).

## Y4 — Saldırı sarmalayıcısında `tokenizer.model_max_length = 128` · `saldiri_degerlendir.py`
- **Neden:** `HuggingFaceModelWrapper.__call__` `padding="max_length", max_length=tokenizer.model_max_length` kullanır; bert-base
  tokenizer'ında bu **512**'dir → model eğitimdekinden (128) farklı kesme/dolgu görür ve sorgular 4× yavaşlar.
- **Etki:** saldırı altındaki model, eğitilen/değerlendirilen modelle aynı girdi rejimini görür (P13). Temiz tahmin uyumu
  (`saldiri_temiz_uyum`, köprünün `preds_val.npz`'iyle) ≥0.99 olarak kapıda denetlenir.

## Y5 — Model çağrısı fp16 autocast (CUDA) · `saldiri_degerlendir.py: class Sarmalayici(HuggingFaceModelWrapper)`
```python
def __call__(self, text_input_list):
    if fp16:
        with torch.autocast("cuda", dtype=torch.float16):
            return super().__call__(text_input_list).float()
    return super().__call__(text_input_list)
```
- **Neden:** HF Trainer `--fp16` ile değerlendirmeyi de autocast altında yapar; saldırının aynı sayısal rejimde olması ve T4'te
  fp32'nin ≈4–6× yavaş olması. Girdi/çıktı sözleşmesi (logit tensörü) değişmez; TextAttack kodu değişmez (alt sınıf).
- **Etki:** logit farkı ~1e-3; karar sınırındaki nadir örneklerde etiket değişebilir → `saldiri_temiz_uyum` ile ölçülür.
  Ayrıca `attack.goal_function.batch_size = 64` (TextAttack varsayılanı 32; yalnız gruplama — sonuç aynı).

## Y6 — transformers'ın TF yolu kapalı · `rakip_kos.py`, `saldiri_degerlendir.py`
`USE_TF=0`, `USE_TORCH=1`, `TOKENIZERS_PARALLELISM=false` ortam değişkenleri. **Neden:** Kaggle imajında TF + Keras 3 kurulu;
transformers 4.57'nin TF otomatik algılaması gereksiz import/uyarı (Keras 3 ↔ tf-keras) üretir. **Etki:** yok (PyTorch yolu).

## Y7 — Kurulum: `textattack==0.3.10 --no-deps` + bağımlılıklar açıkça; transformers 4.57.6'ya indirgeme
- **Neden:** (a) `editdistance` derlenemediğinde tüm çözüm atomik başarısız oluyordu (yerelde görüldü: uv "Build failures…");
  (b) Kaggle imajı transformers ≥5.0 taşır, `flair 0.15.1` (textattack'in hevesle import ettiği) `transformers<5` ister;
  (c) torch/TF/numpy/protobuf imaj sürümünde **kısıtlanır** (CUDA uyumu). Bağımlılık listesi textattack 0.3.10 METADATA'sındaki
  `Requires-Dist` listesinin editdistance hariç aynısıdır (`env/requirements-kaggle.lock`).
- **Etki:** yok (aynı paketler; yalnız kurulum sırası).

## Y8 — TextAttack önbellek yan etkisi (belgeleme)
`TA_CACHE_DIR` tanımlıyken `import textattack` `set_cache_dir()` ile `HF_HOME`, `TFHUB_CACHE_DIR`, `XDG_CACHE_HOME`'u da bu dizine
eşitler. Saldırı sürecinde model yerel `ckpt/`'tan yüklendiği ve `transformers` önce import edildiği için etkisi yok; eğitim süreci
ayrı olduğundan `HF_HOME` orada değişmez. USE önbelleği bu yüzden `TA_CACHE_DIR` kökündedir (`/tmp/ta_cache`, yerelde `env/ta_cache`).

## Y9 — NLTK kaynakları paketten kurulur · `saldiri_degerlendir.py: nltk_paketten_kur()` + `env/nltk_paket/`
- **Arıza (Kaggle oturum 1, 2026-10-14, `kaggle_k3.py veri` → `saldiri_degerlendir.py --isit` rc=1):** nltk 3.10.3, Kaggle'ın
  çıkış proxy'si üzerinden `nltk.download`'u reddediyor (`Security Violation [pathsec.urlopen]: refusing a proxied fetch`,
  CWE-918 SSRF koruması) → `averaged_perceptron_tagger_eng` yok → `LookupError`. Kuyruk hiç başlamadı (koşum/damga yok).
- **Çözüm:** yerel CPU duman testinde `nltk.download` ile inen 7 zip (`env/nltk_paket/{taggers,corpora,tokenizers}/*.zip`,
  ~53 MB; `.zip.paket` uzantısıyla — Kaggle Dataset yüklemesi iç içe arşivleri açmasın) `ws_kod.zip`'e konur; `SHA256SUMS.json` ile denetlenip `NLTK_DATA`'ya nltk.download'un yerleşimiyle (zip + açılmış
  dizin; wordnet/omw-1.4 yalnız zip) kurulur. İndirme yalnız pakette olmayan kaynak için denenir.
  **SSRF korumasını kapatan `NLTK_ALLOW_PROXIED_URLOPEN=1` bilinçli olarak KULLANILMADI** (güvenlik denetimini atlamak yerine
  sürümü sabit veri).
- **Doğrulama (yerel, 2026-10-14):** `nltk.download` yasaklanmış (exception) ve boş `NLTK_DATA` ile `nltk_hazirla` → POS
  `markets/NOUN rallied/VERB today/NOUN`, stopwords 198, wordnet synset OK; idempotent. `--isit` boş NLTK_DATA ile rc=0.
- **Etki:** yok — aynı nltk sürümü (3.10.3), aynı veri dosyaları (yerel indirmeyle bayt-bayt aynı); TextFooler tarifi değişmez.

---
# K4 tur 1 ekleri (deney-yurutucu, 2026-10-15) — rakip koduna yine YAMA YOK (Y0 geçerli)

Aşağıdakiler yalnız köprü betiklerine (`scripts/`) eklenen, **varsayılanı kapalı** bayraklardır. Hiçbiri verilmezse K3 baseline
yolu bayt-eşdeğer çalışır. Dosya sürümleri: `saldiri_degerlendir.py` K3 `75aa49a8…` → K4 `f386d368…`; `rakip_kos.py` K3
`55b740a1…` → K4 `e142b9ea…` (K3 kopyaları `ws_kod.zip`'in K3 sürümünde ve `runs_k3.zip` koşumlarının `kopru_config.json`'ında).

## Y10 — `saldiri_degerlendir.py`: K4 genişletilmiş yolu (`genis_ana`, `bolunmus_kos`), varsayılanı KAPALI
Yeni seçenekler: `--saldiri {textfooler,pwws}` (vars. textfooler), `--bol {2,otomatik}`, `--parca i/K` (iç), `--ornek-dosya`,
`--jsonl-dizin`, `--devam`; ayrıca `main(argv=None, sarmalayici_kur=None)` (H02 ensemble sarmalayıcısını verir).
- **K3 gövdesine yapılan değişiklik (tamamı):** `def main():` → `def main(argv=None, sarmalayici_kur=None):`;
  `a = p.parse_args()` → `a = p.parse_args(argv)` (argv=None iken argparse yine `sys.argv[1:]` okur); argparse'a 6 seçenek
  (varsayılanları textfooler/None/False); parse'tan hemen sonra tek dağıtım satırı:
  ```python
  if not a.isit and (a.saldiri != "textfooler" or a.bol or a.parca or a.ornek_dosya or a.jsonl_dizin or a.devam
                     or sarmalayici_kur is not None):
      return genis_ana(a, rd, t0, sarmalayici_kur)   # K4 yolu; aşağıdaki K3 gövdesi değişmedi
  ```
  Koşul bayraksız çağrıda (rakip_kos'un K3 komutu, `--isit`) her zaman yanlıştır → yürütme K3 gövdesinin değişmemiş
  satırlarına düşer. Geri kalan 440 satır yeni fonksiyondur ve yalnız bu dağıtımla çağrılır.
- **Neden:** (a) 2-GPU bölme (kullanıcı kararı 2026-10-15: Kaggle 2×T4 + 4 vCPU; saldırı CPU ağırlıklı, iki süreçle duvar saati
  ≈0.55–0.65×); (b) H02 ensemble'ının aynı saldırı kod yolundan geçmesi; (c) H01 ADA üretiminin train kaynak listesi ve
  devam edebilirliği; (d) K5 transfer saldırısı PWWS (`textattack.attack_recipes.PWWSRen2019`, TA 0.3.10, **tarif değişmez**;
  AuA anahtarı `val_aua_pwws`).
- **Bölme mantığı:** alt kümenin konumları k%2 ile ikiye (sınıf round-robin sırası iki yarıyı dengeli böler); her alt süreç aynı
  betik + aynı argümanlarla `--parca i/2`, `CUDA_VISIBLE_DEVICES=i`; ana süreç model/TF yüklemez, `progress.json` yazar, biri
  hata verirse diğerini durdurur; bitince kayıtlar `sira`'ya göre birleştirilir (eksik/tekrar/idx-etiket uyuşmazlığı → HATA) ve
  metrikler `kayitlardan_metrikler()` ile hesaplanır (TextAttack 0.3.10 `WordsPerturbed`/`AttackQueries` formülleri: başarılılarda
  değişen % ortalaması, >0 süzgeci, `round(.,2)`; atlanmayanlarda sorgu ortalaması). Her alt süreç kendi alt kümesinde TextAttack
  sayımıyla tutarlılık denetimi yapar. `saldiri_temiz_uyum` bölünmüş yolda kayıtların `orijinal_tahmin`'inden hesaplanır.
- **Etki:** TextFooler deterministiktir (WIR=delete, açgözlü arama, USE CPU'da); örnek başı sonuç alt kümenin bölünmesine bağlı
  değildir. **Kanıt:** (i) CPU regresyonu — K3 sürümüyle (`20261015-143448_duman-cpu-k4reg-eski_s0`) ve K4 sürümüyle
  (`20261015-145019_duman-cpu-k4reg-yeni_s0`) aynı komut (bert-tiny 2048/6000, 1 ep, TF 6): metrik anahtar listesi ve zaman
  dışı tüm değerler, `saldiri_sonuclari.jsonl` (sure_sn hariç), rakip komutu, saldırı alt süreç komutu, `preds_val` logit'leri
  bit-aynı, `saldiri_ortam.json` aynı; (ii) CPU bölme testi `20261015-150303_duman-cpu-k4-esd_s0`: tek süreç ve 2 süreç
  kayıtları referansla 8/8 birebir, iki metrik sözlüğü (zaman hariç) aynı; (iii) **GPU'da** her K4 kuyruğunun aşama 1'inde
  `scripts/bolme_esdegerlik.py`: K3 s0 ckpt'i, ilk 50 örnek, tek süreç (= bu bayraksız K3 yolu) ve 2 süreç, K3
  `saldiri_sonuclari.jsonl` ile örnek başı birebir. Tek süreç K3'ü üretmezse rc=2 (kuyruk durur); yalnız bölünmüş tutmazsa
  veya döngü oranı > 0.90 ise `env/kaggle/bolme_karari.json` "tek süreç" der ve `--bol otomatik` 1'e düşer (kayda geçer).

## Y11 — `rakip_kos.py --saldiri-bol {2,otomatik}`, varsayılan YOK
Saldırı alt süreç listesinin sonuna yalnız bayrak verilirse `["--bol", <değer>]` eklenir:
```python
if a.saldiri_bol is not None:   # K4 eki; bayraksız koşumda liste K3 ile birebir aynı
    sk += ["--bol", str(a.saldiri_bol)]
```
Başka satır değişmedi (diff: 1 argparse seçeneği + bu 2 satır). Bayraksız komut listesi bayt-aynıdır (Y10 kanıt (i): stdout'taki
`saldırı $` satırı iki sürümde aynı). H01 eğitimi rakip_kos'u import edip yalnız `veri_hazirla`'yı sarar
(`varyantlar/H01_ada10/kos.py`); rakip_kos dosyasında bunun için değişiklik yok.

## Y12 — K3 checkpoint'leri Kaggle Input'tan (köken denetimli) · `scripts/k4_ortak.py`
K4 satırları K3 ağırlıklarını K3 defter sürümünün çıktısından okur (`/kaggle/input/**/runs/<run_id>/ckpt/`). Aday ancak yanındaki
`config.json`'un `run_id`'si ve `metrics.json`'un sha256'sı yerel K3 kopyasıyla (`ref_k3/<run_id>/`, ws_kod.zip) aynıysa kabul
edilir; ardından `ckpt-dogrula` 6 000 val'de logit'leri K3 köprüsünün aynı fonksiyonuyla (`rakip_kos.val_tahmin`, fp16, bs 128)
yeniden hesaplar: doğru sayısı K3 `val_accuracy_kopru` ve `val_accuracy` ile ±1 örnek, tahmin uyumu ≥ 0.999 — tutmazsa rc=2.
**Etki:** yok (aynı ağırlıklar; yalnız okuma).

---
# K4 tur 2 ekleri (deney-yurutucu, 2026-10-20) — rakip koduna yine YAMA YOK (Y0 geçerli)

`run_classification.py` (sha256 `489c1ebd…`), TextAttack 0.3.10 ve `scripts/saldiri_degerlendir.py` (K4 `f386d368…`) ile
`scripts/rakip_kos.py` (K4 `e142b9ea…`) **değişmedi**. Değişen/eklenen köprü dosyaları aşağıda.

## Y13 — H03 FreeLB: `Trainer` alt sınıfı + başlatıcı · `varyantlar/H03_freelb/{freelb_trainer,run_freelb,kos}.py`
- **Bağlama noktası:** `run_freelb.py` rakip betiği aynı süreçte `runpy.run_path(..., run_name="__main__")` ile koşar; öncesinde
  betiğin `from transformers import (...)` listesindeki bütün adları yükler, `sys.modules["transformers"].Trainer` ve
  `sys.modules["transformers.trainer"].Trainer`'ı `FreeLBTrainer`'a bağlar ve `from transformers import Trainer` ile doğrular.
  Betik dosyası, argümanları ve diğer bütün sınıflar aynı; `kos.py` `rakip_kos.pin_denetle`'yi sarar (özgün denetim aynen,
  sonra yalnız alt süreç komutunun betik yolu `run_freelb.py`).
- **Bulunan hata (yerel CPU, 2026-10-17):** ilk sürüm yalnız `transformers.Trainer = FreeLBTrainer` atıyordu; transformers 4.57
  `_LazyModule`'ü tembel adın ilk erişiminde `sys.modules["transformers"]`'i yeni nesneyle değiştiriyor → atama etkisiz, koşum
  `20261017-170820_duman-cpu-h03-esd-k0_s0` rc=0 ama FreeLBTrainer kurulmadı (sessiz plasebo). Düzeltme yukarıdaki doğrulama +
  koşum sonu kurulum sayacı (`FreeLBTrainer.ornek_sayisi < 1` → rc=2) + kapı kuralı `freelb_istatistik_var = 1`.
- **FreeLB kapalı (`FREELB_K=0`):** `training_step` → `super().training_step` aynen. **Kanıt:** (i) birim test T1 (kayıp ve tüm
  gradyanlar bit-aynı), T2 (K=1, δ≡0: inputs_embeds yolu ≡ input_ids yolu, fark 0.0); (ii) uçtan uca CPU:
  `20261017-170550_duman-cpu-h03-esd-baseline_s0` (rakip_kos.py) ↔ `20261017-171502_duman-cpu-h03-esd-k0_s0` (kos.py --freelb-k 0):
  `preds_val.npz` logit'leri bit-aynı, log_history, saldırı kayıtları ve 53 ortak metrik aynı (`varyantlar/H03_freelb/kayitlar/esdegerlik_cpu.json`).
- **FreeLB açık (K=2):** T3 (gradyan = elle hesaplanan FreeLB gradyanı, fark 0.0), T4 (GradScaler ölçeğinden bağımsız δ adımı),
  T5 (inf/NaN atlama), T6 (yükseliş yönü), T7 (başlatma normu). fp16 ayrıntısı `varyantlar/H03_freelb/README.md`.
- **Etki:** yalnız H03 koşumlarının eğitim kaybı (kartın tek değişkeni). Değerlendirme/saldırı yolu ebeveynle aynı (δ yok).

## Y14 — `scripts/k4_ortak.py`: H01 checkpoint'leri ve `ref_k4/` (davranış K3 run'ları için DEĞİŞMEDİ)
`H01_RUNS` sabiti; `ref_dizin()` aramasına `ref_k4/<run_id>` eklendi (runs/ ve ref_k3/ önce aranır); `ckpt_bul` hata iletisi
H01 için "k4-tur1-B defteri" der; `ckpt-liste` H01'i de listeler. Köken ölçütü aynı: ckpt yanındaki `config.json` run_id'si ve
`metrics.json` sha256'sı ws_kod.zip'teki kopya ile aynı olmalı (yerel kopyalar `runs_k4t1_B.zip` üyeleriyle sha-eşit, 27/27 dosya).

## Y15 — `scripts/pwws_olc.py` (yeni; saldırı kodu değişmez)
PWWS ölçümü `saldiri_degerlendir.py --saldiri pwws` (Y10, TA 0.3.10 `PWWSRen2019` aynen) alt süreç olarak; bölme kararı TF'ninkinden
ayrı dosyada (`env/kaggle/bolme_karari_pwws.json`, `K4_BOLME_KARARI` ortam değişkeniyle — Y10'daki mevcut kanca). `esd`: aynı ckpt'e
tek süreç ↔ 2 süreç, örnek başı birebirlik (PWWS'de referans kayıt olmadığından TF'deki "K3 ile birebir" yerine). Alt küme
`data/splits/ag_news_val_saldiri500_pwws_seed2026.json` = 1 000'lik TF alt kümesinin ilk 500'ü (125/sınıf; sha(sıra) `6c12ebd7…`),
her koşumda yeniden türetilip doğrulanır. TF transferi yalnız ileri geçiştir (`rakip_kos.val_tahmin`, K3 köprüsüyle aynı rejim).

## Y16 — `scripts/kaggle_k4.py` oturum C/D, `scripts/ws_kod_paketle.py` tur 2 dosyaları
`KUYRUKLAR["C"] = [tur2-pwws, tur2-h03]`, `["D"] = [tur2-h03b]`; `veri` oturuma göre dosya denetimi + PWWS alt küme doğrulaması;
`girdi` C'de H01 ckpt'lerini de denetler; `paketle` zip adı `runs_k4t2_<C|D>.zip`, H01 ADA dizini yalnız A/B'de. A/B yolları aynı.
Paket: + `pwws_olc.py`, `varyantlar/H03_freelb/` (kod + README), `kuyruk/tur2-*`, `ref_k4/<H01 run>/` (val çıktıları, ağırlık yok).

---
# K5 ekleri (deney-yurutucu, 2026-10-26) — rakip koduna yine YAMA YOK (Y0 geçerli)

`run_classification.py`, TextAttack 0.3.10, `scripts/saldiri_degerlendir.py` (`f386d368…`) ve `scripts/rakip_kos.py` (`e142b9ea…`)
**değişmedi**. Eğitim yok; K5 yalnız checkpoint'ten değerlendirme yapar.

## Y17 — `scripts/k4_ortak.py`: H03 checkpoint'leri ve `ref_k5/` (mevcut run'lar için davranış DEĞİŞMEDİ)
`H03_RUNS` sabiti eklendi (s0 `20261020-163324` → `k4-tur2-C`; s1/s2 `20261023-144408`/`-173854` → `k4-tur2-D`). `ref_dizin()` aramasının
**sonuna** `ref_k5/<run_id>` eklendi; `runs/`, `ref_k3/`, `ref_k4/` önce aranır, bu yüzden K3/H01 için sonuç aynıdır. `ckpt_bul` hata
iletisi H03'ün defterini söyler. `ckpt-liste` H03'ü de listeler. Köken ölçütü aynı: config run_id + metrics.json sha256.

## Y18 — `scripts/veri_dogrula.py --bolumler` (varsayılan `train,test` = önceki davranış)
K5 oturumunda `kaggle_k4.py veri` `--indir --bolumler train` çağırır. Test parquet'i oturum başında **inmez**. Önceki oturumlarda
`--indir` test dosyasını da indiriyordu (kod kilidiyle korunuyordu, hiç okunmadı). K5'te test yalnız aşama 1 kapısı geçtikten sonra
`k5_test_olc.py kilit-ac` ile iner. **Etki:** yok. Train denetimleri ve temiz-test indis denetimi aynı; yerelde
`--bolumler train` ile GEÇTİ (test dosyası açılmadı).

## Y19 — `scripts/k5_test_olc.py` (yeni; saldırı kodu DEĞİŞMEZ) + `scripts/k5_karar.py` (yeni; CPU, test parquet'i okumaz)
- **Saldırı:** `saldiri_degerlendir.main(argv, sarmalayici_kur)` alt süreçte çağrılır. Her zaman K4 yolu kullanılır (`--bol 1|2|otomatik`;
  `genis_ana`/`bolunmus_kos`). Ensemble sarmalayıcısı `ens_saldiri.sarmalayici_fabrikasi`'dir, aynı fonksiyon.
- **Test modunda süreç içi yönlendirme** (dosya değişmez, yalnız modül değişkeni):
  - `SD.ornekler` → test alt kümesinin ilk n'i, kilit doğrulandıktan sonra test parquet'inden.
  - `SD.alt_kume` → hata fırlatır. Val alt kümesi test adıyla yanlışlıkla saldırılamaz.
  - `SD.ALT_KUME`/`ALT_KUME_SHA` → test alt küme dosyası (yalnız `saldiri_ortam.json` kaydı için).

  `bolunmus_kos` alt süreçleri `sys.argv[0]` = `k5_test_olc.py saldiri …` ile yeniden çağrılır. Kapı ve yönlendirme alt süreçte de
  kurulur; kilit kaydı alt süreçte yeniden doğrulanır.
- **Val modu** yönlendirme yapmaz; val yolu tur 1–2 ile aynıdır. CPU dumanında birebir eşdeğerlik şöyle görüldü:
  - tiny tek model: 6000 val doğru sayısı fark 0, TF 6/6, PWWS 4/4, transfer fark 0.
  - ensemble, 2 süreç: doğru sayısı fark 0, TF 4/4.
- **Kilit:** test verisine yalnız `--test-kilidi-ac <kayıt>` ile erişilir. Kayıt şunları içermeli: tür, zaman + ≤48 sa geçerlilik,
  plan sha, K5-ONKAYIT sha (+ satır satır `sha256sum -c` eşdeğeri), test sha/revizyon, kuyruk, Dataset içerik özeti. Koşum varyantı
  `-test` ile bitmeli. Herhangi biri eksikse rc=2. Val modunda bayrak verilirse de rc=2.
- **CPU duman kancası** `K5_SAHTE_TEST_PARQUET` yalnız şu koşullarda kabul edilir: `--cihaz cpu` + duman kaydı + çıktı WS dışında.
  Gerçek kayıtla sahte veri ya da duman kaydıyla gerçek veri birlikte kullanılırsa rc=2.
- **Test anahtarları:** `test_*` (ve sayılar için `k5_test_*`). Test modunda SD'nin `val_` adlı ham çıktısı `test_` adlarıyla yeniden
  yazılır; test verisinden hesaplanmış bir sayı `val_` adıyla diskte kalmaz.
- **Etki:** ölçüm protokolü val ile aynı (TA 0.3.10, ρmax yok, fp16, bs 64, len 128, aynı bölme kararı). Yeni olan yalnız örnek
  kaynağıdır (test alt kümesi).

## Y20 — `scripts/kaggle_k4.py` oturum K5, `scripts/ws_kod_paketle.py` K5 dosyaları
- **`kaggle_k4.py`:** `KUYRUKLAR["K5"] = ["k5-test"]`.
  - `veri_k5`: yalnız train; çalışma dizininde test parquet'i varsa siler; alt küme + ön-kayıt doğrulaması; ısıtma.
  - `girdi_k5`: 9 ckpt köken denetimi + `kilit-dogrula`.
  - `paketle`: `runs_k5_test.zip`, `*.parquet` hariç.
  - A–D yolları aynı.
- **Paket:** eklenenler `k5_test_olc.py`, `k5_karar.py`, `sonuclar/k5-test-plani.md`, `sonuclar/K5-ONKAYIT.sha256`, `kuyruk/k5-test.*`,
  `ref_k4/<H03>` ve `ref_k5/<6 PWWS + H02>` (ağırlıksız kayıtlar). Pakete girmeyenler kod koruyucusuyla engellenir: kilit kaydı,
  `preds_test`, `test_locked` ve parquet.

---
# K4 tur 3 / H04 ekleri (deney-yurutucu, 2026-11-05) — rakip koduna yine YAMA YOK (Y0 geçerli)

`run_classification.py`, TextAttack 0.3.10, `scripts/saldiri_degerlendir.py`, `scripts/rakip_kos.py`, `scripts/pwws_olc.py` ve
`varyantlar/H01_ada10/kos.py` **değişmedi**. H04 yalnız yeni dosyalar ve oturum E dalı ekler.

## Y21 — H04 üretici + bekçiler + oturum E (`varyantlar/H04_rastgele_ikame/`, `scripts/kaggle_k4.py`, `scripts/ws_kod_paketle.py`)
- **Üretim (yerel CPU, kart §E):** `uret_rastgele.py` TA'nın `TextFoolerJin2019.build` nesnelerini **sahte model sarmalayıcısıyla**
  (`SorguBekcisi`: `__call__` sayaç + `RuntimeError`) kurar; yalnız `attack.get_indices_to_order` ve `attack.get_transformations`
  (TA'nın dönüşüm + kısıt kodu) çağrılır, `attack.attack`/hedef fonksiyonu hiç çağrılmaz. Ortam yardımcıları (Y1–Y3, Y9)
  `saldiri_degerlendir.py`'den import edilir. Bekçi sınaması: bilerek bir sorgu → rc=2 (duman `20261105-010200_duman-cpu-h04-bekci_s0`).
- **Belirlenimcilik:** satır başına `default_rng([2026, 4, kaynak_idx])`; çıktı süreç sayısından ve parçalamadan bağımsız
  (20 satır: tek süreç = 2 süreç + devam, bayt-bayt; tam üretimin ilk 200 satırı = ön-uçuş çıktısı, bayt-bayt).
- **Bekçi satırları:** `denetim.py ada|plasebo`, `kandirma.py` (B s0 ileri geçişi, `rakip_kos.val_tahmin`), `pwws_kos.py`
  (aynı oturumdaki H04 run_id'sini bulup `pwws_olc.py olc`'yi değiştirmeden çağırır).
- **`kaggle_k4.py` oturum E:** `KUYRUKLAR["E"] = [tur3-h04, tur3-h04p]`; `veri_e` = `veri_dogrula --indir --bolumler train` (test
  parquet'i inmez; varsa silinir; sonra yokluğu denetlenir) + alt kümeler + bert-base/evaluate/TA ısıtma; `girdi` E = K3 ckpt köken
  + `denetim.py ada`; `tur3-h04` rc=3 ise `tur3-h04p` atlanır; zip `runs_k4t3_E.zip`. A–D, K5 yolları aynı.
- **`ws_kod_paketle.py`:** + H04 dizini (kod + README + yerelde üretilmiş ADA dosyası/meta/sha), H01 ADA dosyası + meta (H04 denetimi
  hiza ve plasebo için), `kuyruk/tur3-h04*`, `hipotezler/H04.md` + `ONKAYIT-H04.sha256`, `scripts/h04_karar.py`. **Test indis dosyaları
  (`data/splits/ag_news_test_*.json`) artık pakete girmez** (K5 kapandı); koruyucu bu adları da reddeder.
- **Etki:** ölçüm protokolü H01 ile aynı (eğitim betiği, TF/PWWS tarifleri, alt kümeler, bölme kararı yolu). Değişen tek şey ADA
  dosyasının içeriğidir.

## Y22 — K5 donmuş betiğinin geri yüklenmesi (şef, 2026-11-06)
Y21 `scripts/kaggle_k4.py`'yi yerinde değiştirmişti; bu dosya `sonuclar/K5-ONKAYIT.sha256` kapsamında (81c5bcff…) olduğundan K5 donma kaydını bozuyordu. Ajanın düzenleme geçmişi tersine uygulanarak K5 sürümü bayt-bayt geri kuruldu (sha eşleşti, K5-ONKAYIT 18/18 OK). Oturum E dalı `scripts/kaggle_k4_e.py`'ye taşındı; `k4_tur3_kaggle_E.ipynb` ve `ws_kod_paketle.py` ona işaret eder. `ws_kod.zip` yeniden paketlendi (208 dosya, içerik-özeti 8d440eb257928120).

## Y23 — tur3-h04-v2: kandırma satırı yalnız tanı (şef, 2026-11-06, kullanıcı onayı)
tur3-h04 aşama 1'de `h04_kandirma` rc=2 verdi (B s0 kandırma oranı 0.0099, ön-kayıtlı aralık [0.03, 0.40] dışında). Teşhis `sonuclar/beklenti-ihlali-tur3-h04.md`: yanlış dosya, uygulanmamış ikame ve ölçüm hatası hipotezleri elendi, sonuç gerçek etki. Aralık DEĞİŞMEDİ. `kandirma.py`'ye `--yalniz-tani` eklendi (varsayılan 0 = eski davranış; 1 = sonucu ve `kandirma_beklenti_ok` bayrağını yazar, rc=0). CPU duman (bert-tiny, n=60): 0 → rc=2, 1 → rc=0, bayrak 0, tani_modu 1.
- Yeni kuyruklar `tur3-h04-v2` / `tur3-h04p-v2`: beklentiler (23:44:05) kuyruklardan (23:44:07) önce yazıldı. Satırlar birebir aynı; tek farklar kandırma satırındaki bayrak ve PWWS satırlarındaki `--egitim-kuyruk tur3-h04-v2`.
- Bağlantılar: `kaggle_k4_e.py` (E kuyrukları), `k4_tur3_kaggle_E.ipynb`, `h04_karar.py` (keşif kuyrukları), `ws_kod_paketle.py`.
- Oturum son tarihi 6.15 sa olarak ayarlandı (kümülatif 6.5 sa − ilk E oturumu ≈0.35 sa).
- `ws_kod.zip`: 212 dosya, içerik-özeti 43b4358563075804, test verisi yok.
