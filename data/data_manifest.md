# Veri Manifesti — AG News (1.3 / nlp-3)

İndirme komutu (WS kökünden):
`HF_HOME="$WS/data/hf_cache" env/.venv-veri/Scripts/python.exe -I scripts/veri_indir.py --ws . --tokenizer`
(`huggingface_hub.hf_hub_download("fancyzhx/ag_news", ..., repo_type="dataset", revision="eb185aade064a813bc0b7f42de02595523103ca4")`)
Analiz / split / sızıntı: `env/.venv-veri/Scripts/python.exe -I scripts/veri_analiz.py --ws . --seed 2026 --val-per-class 1500`
Doğrulama (her ortamda): `python scripts/veri_dogrula.py --ws . [--indir | --datasets] [--yeniden-uret]` → `SONUÇ: GEÇTİ`
Tarih: 2026-10-14 (indirme 17:40 +03:00) · Hedef makine: yerel DESKTOP-IILOO5S (Windows 11, CPU; yalnız veri işi) ·
Ortam: `env/.venv-veri` (Python 3.14.3; huggingface_hub 2.2.0, pyarrow 26.0.0, tokenizers 0.23.3, numpy 2.5.4 — `env/requirements-veri.lock`) ·
Eğitim/değerlendirme hedefi: Kaggle/Colab GPU (veri orada aynı revizyonla iner, `veri_dogrula.py` ile denetlenir).
Tüm sayıların makine-okur kopyası: `data/data_manifest.json`.

## Kaynak ve sürüm
| alan | değer |
|---|---|
| HF repo | `fancyzhx/ag_news` (dataset) |
| HF revizyon (commit, pinli) | `eb185aade064a813bc0b7f42de02595523103ca4` (lastModified 2024-03-07) |
| Biçim | parquet, şema `text: string; label: int64` |
| Etiket eşlemesi (HF kartı `class_label`) | 0 World · 1 Sports · 2 Business · 3 Sci/Tech |
| Metin alanı | başlık + boşluk + açıklama tek alanda birleşik (HF sürümü; ayrı başlık sütunu yok) |
| Tokenizer (yalnız uzunluk ölçümü) | `google-bert/bert-base-uncased` @ `86b5e0934494bd15c9632b12f734a8a67f723594`, `tokenizer.json` sha256 `ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98` |

## Bütünlük
| dosya | bayt | SHA256 (ölçülen) | resmî (HF LFS oid) |
|---|---:|---|---|
| `data/ag_news/data/train-00000-of-00001.parquet` | 18 585 438 | `fc508d6d9868594e3da960a8cfeb63ab5a4746598b93428c224397080c1f52ee` | aynı — EŞLEŞTİ |
| `data/test_locked/ag_news/data/test-00000-of-00001.parquet` | 1 234 829 | `71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb` | aynı — EŞLEŞTİ |

- Resmî hash kaynağı: `https://huggingface.co/api/datasets/fancyzhx/ag_news/tree/eb185aa…?recursive=true` (`lfs.oid`, `size`).
- İçerik hash'i (biçimden bağımsız; satır sırasıyla `sha256("<label>\t<text>\n"…)`, `veri_dogrula.icerik_hash`):
  train `972a3fe594047be7b9c8e166dc6865cfbb63fd93384ee2c43dd382b5714335d2`, test `8e15073022edc0b748e5720f5ad6026817b5734ab18475aa2887c95aeae499ad`.
  Kaggle'da `datasets.load_dataset(..., revision=…)` ile yüklenirse bu hash denetlenir (`--datasets`).
- Veri dosyası sayısı: 2 parquet (+ HF meta dosyaları); ham veri toplamı 19 820 267 bayt (HF kartındaki
  `download_size` 19 820 267 ile birebir). `data/` toplamı (tokenizer ve split dahil) `du -sh` = 21M.
- Boş metin: train 0, test 0. Etiket kümesi: train {0,1,2,3}, test {0,1,2,3}.

## Split
| bölüm | örnek | kaynak |
|---|---:|---|
| train (resmî) | 120 000 | HF `train` |
| → train_fit (eğitim) | 114 000 | resmî train − val |
| → val (seçim/erken durdurma) | 6 000 | train'den **seed=2026, oran=%5 (0.05), sınıf-katmanlı, 1500/sınıf** |
| test (resmî, **KİLİTLİ**) | 7 600 | HF `test` |

- Yöntem: `numpy.random.default_rng(2026)`; sınıflar 0,1,2,3 sırasıyla `rng.permutation(sınıf_indisleri)[:1500]` → val, kalan → train_fit. İndisler HF train split'inin 0-tabanlı satır numaralarıdır.
- Dosya: `data/splits/ag_news_seed2026.json` (sha256 `c7127513fade30f2a518aabbf81641f88fcf47b6076860af8348d78f62826a7e`)
  - `train_idx` sha256 `6cf5f453b24b13a4c6825d45d62d6e0660f4ad4fd3ace7f17ee403610096d4d4`
  - `val_idx` sha256 `a38ab134ecbb0e2f7547969d81a0a0163d6bd9514bc5c8da4c1fa343f5d52f0a`
  - indeks hash tanımı: `sha256(ascii(",".join(str(i) for i in sorted(idx))))`
- Denetimler (`veri_dogrula.py`): train∩val = ∅; train∪val = {0…119999}; analiz iki kez koşuldu, split dosyası
  bayt-bayt aynı (aynı sha256); `--yeniden-uret` numpy 2.5.4 ile kayıtlı val'i aynen üretti. Koşumlar split'i
  **üretmez**, dosyadan okur (numpy sürümü değişse de etkilenmez).
- **Test kilidi:** test dosyası ayrı dizinde (`data/test_locked/`). Bu aşamada test yalnız sayım, sınıf dağılımı,
  uzunluk istatistiği ve train ile çakışma için okundu; hiçbir test metni görüntülenmedi/yazdırılmadı. Model/hiperparametre
  seçimi, erken durdurma, eşik ve artırma yalnız train_fit/val üzerinde yapılır; test yalnız nihai raporlamada açılır.
- Protokol kararı (alan-protokolleri §01, V4): AG News'te resmî val yok ve literatür test'i raporlar →
  test kilitlenir, seçim train'den ayrılan %5 val ile yapılır. Literatürdeki BERT baseline'ları çoğunlukla tüm 120k ile
  eğitilir; bizim baseline 114k ile eğitilir (%5 daha az veri) — bu protokol farkı K3'te `replikasyon.md`'ye yazılmalı.

## Dağılım
| sınıf | train (120k) | train_fit | val | test |
|---|---:|---:|---:|---:|
| 0 World | 30 000 | 28 500 | 1 500 | 1 900 |
| 1 Sports | 30 000 | 28 500 | 1 500 | 1 900 |
| 2 Business | 30 000 | 28 500 | 1 500 | 1 900 |
| 3 Sci/Tech | 30 000 | 28 500 | 1 500 | 1 900 |
| dengesizlik oranı (max/min) | 1.0 | 1.0 | 1.0 | 1.0 |

Metin uzunluğu (kelime = boşlukla ayrılmış; token = bert-base-uncased, `[CLS]`/`[SEP]` dahil, kesmesiz):

| ölçü | bölüm | min | ort | medyan | p95 | p99 | max |
|---|---|---:|---:|---:|---:|---:|---:|
| kelime | train 120k | 8 | 37.85 | 37 | 53 | 70 | 177 |
| kelime | test | 11 | 37.72 | 37 | 52 | 69 | 137 |
| karakter | train 120k | 100 | 236.48 | 232 | 343 | 464 | 1012 |
| karakter | test | 100 | 235.30 | 231 | 336 | 445 | 892 |
| BERT token | train 120k | 15 | 53.17 | 51 | 82 | 124 | 379 |
| BERT token | train_fit | 15 | 53.16 | 51 | 81 | 124 | 379 |
| BERT token | val | 19 | 53.35 | 51 | 83 | 125 | 261 |
| BERT token | test | 18 | 52.75 | 50 | 79 | 122 | 277 |

**max_length=128 kesme oranı** (token sayısı > 128):

| bölüm | kesilen | oran |
|---|---:|---:|
| train 120k | 915 | %0.7625 |
| train_fit | 873 | %0.7658 |
| val | 42 | %0.70 |
| test | 51 | %0.6711 |
| (bilgi) >64 — train 120k / test | 18 303 / 1 153 | %15.25 / %15.17 |

→ max_length=128 örneklerin ~%99.3'ünü kesmesiz kapsar; konu kartındaki "kısa metin (max_length=128)" varsayımı ölçümle tutarlı.

## Sızıntı denetimi
Normalizasyon: **tam eşleşme** = lowercase + boşluk birleştirme; **yakın kopya** = lowercase, alfanümerik-dışı → boşluk,
kelime 3-gram kümeleri, MinHash-LSH (128 permütasyon, 16 bant × 8 satır; J=0.9'da aday yakalama olasılığı ≈ 0.9999),
LSH adayları (1 712 çift) **tam Jaccard** ile doğrulandı, eşik J ≥ 0.9 → 90 doğrulanmış split-arası çift (en büyük kova 13).
Sayılar "A tarafında en az bir eşi olan örnek" sayısıdır.

| karşılaştırma | tam eşleşme (örnek) | yakın kopya J≥0.9 (örnek; tam dahil) | bunlardan tam eşleşmesi olmayan | etiketi farklı eşi olan |
|---|---:|---:|---:|---:|
| test × train_fit | 10 | 47 | 37 | tam: 0 · yakın: 3 |
| test × val | 0 | 3 | 3 | 0 |
| val × train_fit | 8 | 38 | 30 | tam: 0 · yakın: 2 |
| **test × train (120k)** | **10** | **50** | 40 | tam: 0 · yakın: 3 |

- Bölünme içi tam kopya: train_fit 143 kopya çifti (143 fazladan örnek; 22 çiftte **etiket çatışması** — 16× Business/Sci-Tech,
  5× World/Business, 1× World/Sci-Tech; 120k genelinde 151 çift = 143 train_fit içi + 8 val×train_fit), val 0, test 0.
- Gevşek gösterge (başlık-benzeri; temizlemede kullanılmadı): ilk 10 normalize kelimesi bir train örneğiyle aynı olan test örneği: 267.
  HF sürümünde başlık ayrı sütun olmadığından gerçek "başlık eşleşmesi" ölçülemedi; bu sayı ortak ajans girişleri
  ("… (Reuters) Reuters - …" vb.) nedeniyle şişkin olabilir.
- **Karar:** çakışan örnekler **silinmedi**; resmî test (7 600) literatürle kıyaslanabilirlik için değişmez. Sızıntı payı:
  test'in 50/7 600 = %0.66'sı train'de tam/yakın kopyaya sahip (1 test örneği = 0.0132 puan; accuracy'ye olası etkinin
  üst sınırı 0.66 puan; gerçek etki ölçülmedi — K3'te resmî ve temiz alt kümede accuracy birlikte raporlanarak görülecek). Train içi etiket-çatışmalı 22 çift de
  dokunulmadan bırakıldı (eğitim verisi temizliği bir manipülasyon olarak ele alınacaksa yalnız train'de, ön-kayıtla yapılmalı).
- **Temizlenmiş-test alt kümesi (opsiyonel raporlama):** `data/splits/ag_news_test_temiz_idx.json`
  (dosya sha256 `bb66a92b2885ef1e24903d21d87b4cdd939c0cdd44214a30c89ef3ef8e3d3047`): train(120k) ile tam eşleşmesi veya J≥0.9
  yakın kopyası olmayan **7 550** test indisi (çıkarılan 50); sınıf dağılımı 1887 / 1894 / 1883 / 1886;
  `test_idx` sha256 `6cf6f5d86f2cad8723a869717bbf4638749ccc2b9495fc45c8b55c48b0bfb028`. Ana metrik resmî 7 600'de; temiz alt küme ek satır olarak.
- Zaman sırası / belge bazlı bölme: uygulanmaz (konu sınıflandırma; resmî rastgele split). Artırma (adversaryal örnek, TTA
  hariç) yalnız train_fit'e uygulanır; val/test'e sızan artırma ihlaldir (alan-protokolleri §01).

## Lisans ve etik
- **HF kartı lisans alanı: `unknown`** ("Licensing Information: More Information Needed").
- Kaynak koşulları (HF kartı, ComeToMyHead açıklaması): veri "akademik topluluk tarafından veri madenciliği, bilgi erişimi,
  … araştırma amaçlarıyla ve **ticari olmayan** her türlü etkinlik için" sağlanmıştır → **yalnız akademik / ticari olmayan
  kullanım**; ticari kullanım için izin belirsiz. Yeniden dağıtım yapılmaz (veri git'e girmez; Kaggle'da HF'den indirilir).
- Atıf gereği: Zhang, Zhao, LeCun, "Character-level Convolutional Networks for Text Classification", NIPS 2015
  (HF kartındaki BibTeX `Zhang2015CharacterlevelCN`); orijinal derlem: A. Gulli, AG's corpus of news articles
  (http://groups.di.unipi.it/~gulli/AG_corpus_of_news_articles.html).
- Kişisel veri: kamuya açık haber başlık/özetleri; kişi adları kamusal haber bağlamında geçer, ek anonimleştirme yapılmadı.
  Tıbbi veri değil.

## Literatürle uyum
| ölçüt | konu.md / beklenen | ölçülen | durum |
|---|---|---|---|
| train / test | 120K / 7,6K | 120 000 / 7 600 | uyumlu (HF kartı `num_examples` 120000/7600 ile de aynı) |
| sınıf sayısı | 4, dengeli (30 000 / 1 900 sınıf başına) | 4 × 30 000 / 4 × 1 900 | uyumlu |
| max_length=128 "kısa metin" | yeterli | %0.76 train / %0.67 test kesiliyor | uyumlu |
| HF `download_size` | 19 820 267 B | 18 585 438 + 1 234 829 = 19 820 267 B | birebir |
| çıpa doğruluğu | BERT %94.6 (TextFooler Tablo 2) | — (K3'te ölçülecek) | `literatur-cipa.md` henüz yok (K1.5); çıpanın train boyutu (120k vs 114k), max_length ve epoch protokolü orada doğrulanmalı |

## Belirsizlikler
1. Lisans resmî olarak "unknown"; kullanım koşulu yalnız kaynak açıklamasındaki "araştırma / ticari olmayan" ifadesine dayanıyor.
2. Yakın-kopya eşiği (J≥0.9, kelime 3-gram) bir tasarım seçimi; daha gevşek eşik (ör. 0.8) veya başlık-düzeyi eşleşme
   daha fazla çakışma bulur (ilk-10-kelime göstergesi: 267). Başlık sütunu HF sürümünde ayrı olmadığından başlık eşleşmesi yapılamadı.
3. Train içindeki 22 etiket-çatışmalı kopya çifti, etiket gürültüsünün (özellikle Business↔Sci/Tech) bir alt sınırıdır;
   %94–95 civarı tavan doğruluğunun bir nedeni olabilir — K3.5 hata analizinde bu sınıf çiftine bakılmalı.
4. Baseline 114k ile eğitilecek (val ayrıldığı için); literatür çıpaları tüm 120k ile raporlanıyorsa K3'te sapma ve olası
   etkisi (büyüklüğü ölçülmedi) `replikasyon.md`'ye yazılmalı; gerekirse final modeli 120k ile yeniden eğitme kararı ön-kayıtla verilmeli.
5. Saldırı değerlendirmesi (TextFooler) test'in bir alt örneklemi üzerinde yapılacaksa, o alt örneklem de seed'iyle
   `data/splits/` altına kaydedilmeli (bu manifestte yok).
6. Token sayıları yalnız bert-base-uncased içindir; RoBERTa/DeBERTa-v3 (BPE/SentencePiece) kesme oranı farklı olacaktır (ölçülmedi).
