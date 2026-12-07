# Kaggle Talimatı — K3 baseline (BERT-base + TextFooler) · tek oturum ≈ 4.5–5 sa

Kodu, kuyruğu ve kontrolleri şef hazırladı. Senin işin: kod paketini Kaggle'a yüklemek, defteri **Commit** olarak başlatmak,
bitince çıktı zip'ini getirmek. **Defterde hücre veya kod değiştirme.** Bir şey ters giderse çıktıyı olduğu gibi şefe getir.

| | |
|---|---|
| Defter | `colab/k3_baseline_kaggle.ipynb` |
| Kod paketi | `colab/ws_kod.zip` → Kaggle Dataset **`agnews-k3-ws-kod`** (Private) |
| Donanım / İnternet | **GPU T4 x2** / **On** |
| Süre | ≈ 4.5–5 sa (en kötü ≈ 7 sa; 12 sa sınırının altında) |
| Çıktı | `runs_k3.zip` (birkaç MB) |

## Oturum 2 (2026-10-14, NLTK düzeltmesi sonrası)
Oturum 1 ısıtma adımında durdu (NLTK, Kaggle proxy'sinde indirmeyi reddetti; kuyruk hiç başlamadı → koşum/bütçe harcanmadı).
Düzeltme: NLTK verisi artık kod paketinin içinde (`rakip/YAMALAR.md` Y9). Yapılacak: **Dataset `agnews-k3-ws-kod` → New Version →
yeni `colab/ws_kod.zip` (~56 MB)** → aynı defterde Input'un **en son sürüm** olduğunu kontrol et → **Save & Run All (Commit)**.
Defteri yeniden içe aktarmana gerek yok; ayarlar aynı.

## Adımlar
1. **Dataset oluştur:** kaggle.com → *Datasets* → *New Dataset* → `colab/ws_kod.zip` dosyasını yükle → başlık **`agnews-k3-ws-kod`**
   → **Private** → *Create*. (Daha önce oluşturduysan: Dataset → *New Version* → yeni zip.)
2. **Defteri içe aktar:** *Code* → *New Notebook* → *File → Import Notebook* → `colab/k3_baseline_kaggle.ipynb`.
3. **Ayarlar (sağ panel):** *Accelerator* **GPU T4 x2** · *Internet* **On** (telefon doğrulaması gerekebilir) · *Add Input* →
   *Your Datasets* → `agnews-k3-ws-kod` (en son sürüm).
4. **Commit:** *Save Version* → **Save & Run All (Commit)** → sürüm adı `k3-baseline`. Tarayıcıyı kapatabilirsin.
5. **Bitince** (sürüm sayfası → *Output*): `runs_k3.zip`'i indir → WS köküne aç
   (`deney_workspace/1-3-robust-short-text-classification-adversarial-tra/`):
   `py -3 -c "import zipfile; zipfile.ZipFile(r'<indirilen>.zip').extractall('.')"`
6. Şefe **"K3 bitti"** de + son hücredeki `kuyruk rc: {...}` satırı. **Sürümü silme:** aşama-3 modelleri Kaggle çıktısında
   (`ws/runs/*/ckpt/`) duruyor; K5 test değerlendirmesi onları kullanacak.

## Sonucu okuma (`kuyruk rc: {'k3-baseline': …}`)
- `0` tamam · `1` bazı koşumlar başarısız **veya** süre yetmediği için ertelendi (`75`) · `3` **aşama kapısı İHLAL**
  (kuyruk kendini durdurdu; rapor `sonuclar/beklenti-k3-baseline-asama<k>.md`; tam koşum başlamadı — normaldir, şef teşhis eder).
- Defter val doğruluğu ve saldırı-altı doğruluğu yazdırır (val; test kilitli, hiçbir yerde test sayısı yok).

## Sorun giderme
| Belirti | Yapılacak |
|---|---|
| `ws_kod bulunamadı` / `... yok → ws_kod.zip eski sürüm` / `env/nltk_paket yok` | Input'ta Dataset yok ya da eski sürüm → adım 1 ve 3 |
| `HATA: GPU yok` / `UYARI: 1 GPU` | Accelerator **GPU T4 x2** değil → adım 3 (1 GPU'da da çalışır ama ≈2× sürer) |
| `git clone` / `pip` / indirme hatası | Internet **On** değil → adım 3 |
| `HATA: pin tutmuyor` / `torch değişti` / `KOMUT BAŞARISIZ` (ortam) | **Devam etme**, çıktıyı şefe getir (Kaggle imajı değişmiş olabilir) |
| `veri_dogrula.py GEÇMEDİ` | **Devam etme**, çıktıyı şefe getir |
| `CUDA out of memory` | **Kendin ayar değiştirme.** Zip'i getir |

## Devam oturumu (YALNIZ çıktıda `75` / "ERTELENDİ" görüldüyse)
Aynı defter → *Add Input* → *Notebook Output Files* → bu defterin son sürümü (içinde `runs_k3.zip`) → **Save & Run All (Commit)**.
Bitmiş seed'ler yeniden koşulmaz; yalnız eksik aşama-3 seed'leri aynı komutlarla koşar (bu yeni bir arama değildir).

---
# K4 tur 1 — H02 (ensemble) + H01 (ADA) · iki oturum

Kod, kuyruklar ve ön-kayıtlı beklentiler hazır. **Defterlerde hücre veya kod değiştirme.** Ters giden bir şey olursa çıktıyı olduğu
gibi şefe getir. **K3 defter sürümünü SİLME** (baseline modelleri onun çıktısında; K4 ve K5 onları kullanıyor).

| | Oturum A | Oturum B |
|---|---|---|
| Defter | `colab/k4_tur1_kaggle_A.ipynb` | `colab/k4_tur1_kaggle_B.ipynb` |
| İş | H02 ensemble ölçümü + H01 ADA üretimi (eğitim yok) | H01 eğitimi (3 seed) + koşullu H02 Aşama B |
| Input'lar | ① Dataset `agnews-k3-ws-kod` **yeni sürüm** ② K3 defter çıktısı | ① aynı Dataset sürümü ② K3 defter çıktısı ③ **Oturum A defter çıktısı** |
| Donanım / İnternet | **GPU T4 x2** / **On** | **GPU T4 x2** / **On** |
| Sürüm adı (Commit) | `k4-tur1-A` | `k4-tur1-B` |
| Süre | ≈ 3–4.5 sa | ≈ 5.5–7 sa |
| Getirilecek | `runs_k4t1_A.zip` | `runs_k4t1_B.zip` |

## Adımlar
1. **Kod paketini güncelle (bir kez):** kaggle.com → *Datasets* → `agnews-k3-ws-kod` → **New Version** → yeni `colab/ws_kod.zip`
   (~56 MB) → *Create*. (İki oturum da bu sürümü kullanır; arada yeniden yükleme yok.)
2. **Oturum A defteri:** *Code* → *New Notebook* → *File → Import Notebook* → `colab/k4_tur1_kaggle_A.ipynb`.
3. **Ayarlar (sağ panel):** *Accelerator* **GPU T4 x2** · *Internet* **On** · *Add Input*:
   - *Your Datasets* → `agnews-k3-ws-kod` (en son sürüm),
   - *Notebook Output Files* → **K3 defteri** (çıktısında `runs_k3.zip` olan, başarılı K3 sürümü).
4. **Commit:** *Save Version* → **Save & Run All (Commit)** → sürüm adı `k4-tur1-A`. Tarayıcıyı kapatabilirsin.
5. **Bitince:** sürüm sayfası → *Output* → `runs_k4t1_A.zip`'i indir → WS köküne aç
   (`deney_workspace/1-3-robust-short-text-classification-adversarial-tra/`):
   `py -3 -c "import zipfile; zipfile.ZipFile(r'<indirilen>.zip').extractall('.')"` → şefe **"K4 A bitti"** de + son hücredeki
   `kuyruk rc` satırı. **Şef "B'ye geç" diyene kadar Oturum B'yi başlatma** (şef A sonuçlarını önce denetler).
6. **Oturum B defteri:** *Import Notebook* → `colab/k4_tur1_kaggle_B.ipynb`. Aynı ayarlar; *Add Input*: aynı Dataset sürümü,
   K3 defter çıktısı **ve** *Notebook Output Files* → **K4 Oturum A defteri** (sürüm `k4-tur1-A`). Commit adı `k4-tur1-B`.
7. **Bitince:** `runs_k4t1_B.zip`'i indir → WS köküne aç → şefe **"K4 B bitti"** + `kuyruk rc` satırı.
   **`k4-tur1-B` sürümünü SİLME:** H01 modelleri (`ws/runs/*/ckpt/`) onun çıktısında; K5 kullanacak.

## Sonucu okuma (`kuyruk rc (en kötü): …`)
- `0` tamam · `1` bazı koşumlar başarısız **veya** süre yetmediği için ertelendi (`75`) · `2` ön koşul eksik (ör. Oturum B'de
  ADA dosyası yok → H01 atlandı) · `3` **aşama kapısı İHLAL** (kuyruk kendini durdurdu; rapor `sonuclar/beklenti-<kuyruk>-asama<k>.md`;
  tam koşum başlamadı — normaldir, şef teşhis eder). Oturum B'de "tur1-h02b KOŞULMADI" yazısı **hata değildir** (kart koşulu).
- Defterin son hücresi her koşumun ana sayılarını (val AuA, val acc, ΔAuA, ADA ASR, …) yazdırır. Test sayısı hiçbir yerde yok.

## Sorun giderme
| Belirti | Yapılacak |
|---|---|
| `ws_kod (K4 sürümü) bulunamadı` / `... yok → ws_kod.zip eski sürüm` | Dataset yeni sürüm yüklenmemiş ya da Input eski sürüm → adım 1 ve 3 |
| `K3 checkpoint'leri bulunamadı` | Input'ta K3 defter çıktısı yok veya yanlış sürüm → adım 3 (K3 defteri, *Notebook Output Files*) |
| `Oturum A çıktısı (runs_k4t1_A.zip) Input'ta yok` | Oturum B'de ③ eksik → adım 6 |
| `HATA: GPU yok` / `UYARI: 1 GPU` | Accelerator **GPU T4 x2** değil → adım 3 |
| `git clone` / `pip` / indirme hatası | Internet **On** değil |
| `pin tutmuyor` / `torch değişti` / `veri_dogrula.py GEÇMEDİ` | **Devam etme**, çıktıyı şefe getir |
| `CUDA out of memory` | **Kendin ayar değiştirme.** Zip'i getir |

## Devam oturumu (YALNIZ çıktıda `75` / "ERTELENDİ" görüldüyse ya da oturum 12 saatte kesildiyse)
Aynı defter (A veya B) → aynı Input'lar + *Notebook Output Files* → **bu defterin son sürümü** (içinde `runs_k4t1_<A|B>.zip`) →
**Save & Run All (Commit)**. Bitmiş koşumlar yeniden koşulmaz; H01 ADA üretimi kaldığı örnekten sürer.

---
# K4 tur 2 — PWWS ölçümü + H03 FreeLB · iki oturum

Kod, kuyruklar ve ön-kayıtlı beklentiler hazır. **Defterlerde hücre veya kod değiştirme.** Ters giden bir şey olursa çıktıyı olduğu
gibi şefe getir. **K3, k4-tur1-A ve k4-tur1-B defter sürümlerini SİLME** (baseline ve H01 modelleri onların çıktısında).

| | Oturum C | Oturum D |
|---|---|---|
| Defter | `colab/k4_tur2_kaggle_C.ipynb` | `colab/k4_tur2_kaggle_D.ipynb` |
| İş | PWWS ölçümü (6 model × 500, val) + H03 FreeLB duman, ön-uçuş ve seed 0 | H03 FreeLB seed 1 ve seed 2 |
| Input'lar | ① Dataset `agnews-k3-ws-kod` **yeni sürüm** ② K3 defter çıktısı (`k3-baseline`) ③ **K4 Oturum B defter çıktısı** (`k4-tur1-B`) | ① aynı Dataset sürümü ② K3 defter çıktısı |
| Donanım / İnternet | **GPU T4 x2** / **On** | **GPU T4 x2** / **On** |
| Sürüm adı (Commit) | `k4-tur2-C` | `k4-tur2-D` |
| Süre | ≈ 5.5–6.5 sa (en kötü ≈ 7.5) | ≈ 6.5–7 sa (en kötü ≈ 8.5) |
| Getirilecek | `runs_k4t2_C.zip` | `runs_k4t2_D.zip` |

## Adımlar
1. **Kod paketini güncelle (bir kez):** kaggle.com → *Datasets* → `agnews-k3-ws-kod` → **New Version** → yeni `colab/ws_kod.zip`
   (~57 MB) → *Create*. İki oturum da bu sürümü kullanır.
2. **Oturum C defteri:** *Code* → *New Notebook* → *File → Import Notebook* → `colab/k4_tur2_kaggle_C.ipynb`.
3. **Ayarlar:** *Accelerator* **GPU T4 x2** · *Internet* **On** · *Add Input*:
   - *Your Datasets* → `agnews-k3-ws-kod` (en son sürüm),
   - *Notebook Output Files* → **K3 defteri** (sürüm `k3-baseline`),
   - *Notebook Output Files* → **K4 Oturum B defteri** (sürüm `k4-tur1-B`; içinde H01 modelleri var).
4. **Commit:** *Save Version* → **Save & Run All (Commit)** → sürüm adı `k4-tur2-C`. Tarayıcıyı kapatabilirsin.
5. **Bitince:** *Output* → `runs_k4t2_C.zip`'i indir → WS köküne aç:
   `py -3 -c "import zipfile; zipfile.ZipFile(r'<indirilen>.zip').extractall('.')"` → şefe **"K4 C bitti"** + son hücredeki `kuyruk rc`
   satırı. **Şef "D'ye geç" diyene kadar Oturum D'yi başlatma** (şef ön-uçuş kapısını ve seed 0'ı önce denetler).
6. **Oturum D defteri:** *Import Notebook* → `colab/k4_tur2_kaggle_D.ipynb`. Ayarlar aynı; *Add Input*: aynı Dataset sürümü + K3 defter
   çıktısı (Oturum C çıktısı **gerekmez**). Commit adı `k4-tur2-D`.
7. **Bitince:** `runs_k4t2_D.zip`'i indir → WS köküne aç → şefe **"K4 D bitti"** + `kuyruk rc` satırı.
   **`k4-tur2-C` ve `k4-tur2-D` sürümlerini SİLME:** H03 modelleri (`ws/runs/*/ckpt/`) onların çıktısında; K5 kullanacak.

## Sonucu okuma (`kuyruk rc: {...}`)
- `0` tamam · `1` bazı koşumlar başarısız **veya** süre yetmediği için ertelendi (`75`) · `3` **aşama kapısı İHLAL** (kuyruk kendini
  durdurdu; rapor `sonuclar/beklenti-<kuyruk>-asama<k>.md`; tam koşum başlamadı — normaldir, şef teşhis eder).
- Oturum C'de iki kuyruk **bağımsızdır**: `tur2-pwws` durursa `tur2-h03` yine koşar; her birinin rc'si ayrı yazılır.
- `tur2-h03` aşama 2'de durursa en olası neden kart DUR kuralıdır (FreeLB adım süresi baseline'ın > 2.6 katı veya Oturum D 11 saate
  sığmıyor, ya da fp16'da çok sayıda inf/NaN). Bu bir hata değil, **kullanıcı kararı** gerektirir — çıktıyı şefe getir.

## Sorun giderme
| Belirti | Yapılacak |
|---|---|
| `ws_kod (K4 sürümü) bulunamadı` / `... yok → ws_kod.zip eski sürüm` | Dataset yeni sürüm yüklenmemiş ya da Input eski sürüm → adım 1 ve 3 |
| `checkpoint'ler bulunamadı` / `H01 checkpoint'leri bulunamadı → ... k4-tur1-B` | Input'ta K3 veya **k4-tur1-B** defter çıktısı yok → adım 3 |
| `HATA: GPU yok` / `UYARI: 1 GPU` | Accelerator **GPU T4 x2** değil → adım 3 |
| `git clone` / `pip` / indirme hatası | Internet **On** değil |
| `pin tutmuyor` / `torch değişti` / `veri_dogrula.py GEÇMEDİ` / `PWWS 500 alt kümesi doğrulanamadı` | **Devam etme**, çıktıyı şefe getir |
| `[run_freelb] DUR` | FreeLB bağlanamadı (koşum geçersiz sayılır) → **devam etme**, çıktıyı şefe getir |
| `CUDA out of memory` | **Kendin ayar değiştirme.** Zip'i getir |

## Devam oturumu (YALNIZ `75` / "ERTELENDİ" görüldüyse ya da oturum 12 saatte kesildiyse)
Aynı defter (C veya D) → aynı Input'lar + *Notebook Output Files* → **bu defterin son sürümü** (içinde `runs_k4t2_<C|D>.zip`) →
**Save & Run All (Commit)**. Bitmiş koşumlar yeniden koşulmaz; yalnız eksik son-aşama satırları aynı komutlarla koşar.

---
# K5 test — tek oturum, test BİR KEZ açılır · ≈ 4.0–4.5 sa

Kod, kuyruk (`k5-test`, 17 satır) ve ön-kayıtlı beklenti hazır. **Defterde hücre veya kod değiştirme** — tek istisna hücre (0)'daki
`K5_KILIT_KAYDI`: oraya **şefin verdiği** JSON'u olduğu gibi yapıştırırsın. Ters giden bir şey olursa çıktıyı şefe getir.
**k3-baseline, k4-tur1-B, k4-tur2-C, k4-tur2-D defter sürümlerini SİLME** (9 model onların çıktısında).

| | K5 oturumu |
|---|---|
| Defter | `colab/k5_test_kaggle.ipynb` |
| İş | aşama 1: val-mod yeniden üretim kapıları (test kapalı) → aşama 3: test kilidi açılışı + 10 ölçüm satırı |
| Input'lar | ① Dataset `agnews-k3-ws-kod` **K5 sürümü** ② `k3-baseline` ③ `k4-tur1-B` ④ `k4-tur2-C` ⑤ `k4-tur2-D` (hepsi *Notebook Output Files*) |
| Donanım / İnternet | **GPU T4 x2** / **On** (test parquet'i HF'den iner) |
| Sürüm adı (Commit) | `k5-test` |
| Süre | ≈ 4.0–4.5 sa (aşama 1 ≈ 0.5 sa) |
| Getirilecek | `runs_k5_test.zip` |

## Adımlar
1. **Kod paketi:** kaggle.com → *Datasets* → `agnews-k3-ws-kod` → **New Version** → yeni `colab/ws_kod.zip` → *Create*.
2. **Şeften kilit açma kaydını al** (JSON metni). Kayıt yoksa **başlatma**. Kayıt, bu zip'in içerik özetini taşır (eski/yeni zip
   karışırsa defter durur) ve en çok 48 sa geçerlidir.
3. *Code* → *New Notebook* → *File → Import Notebook* → `colab/k5_test_kaggle.ipynb`. *Accelerator* **GPU T4 x2**, *Internet* **On**,
   *Add Input*: tablodaki 5 girdi.
4. Hücre (0)'da `K5_KILIT_KAYDI = r"""` ile `"""` arasına şefin JSON'unu yapıştır. Başka hiçbir şeyi değiştirme.
5. *Save Version* → **Save & Run All (Commit)** → sürüm adı `k5-test`. Tarayıcıyı kapatabilirsin.
6. **Bitince:** *Output* → `runs_k5_test.zip`'i indir → WS köküne aç:
   `py -3 -c "import zipfile; zipfile.ZipFile(r'<indirilen>.zip').extractall('.')"` → şefe **"K5 bitti"** + son hücredeki `kuyruk rc`.

## Sonucu okuma (`kuyruk rc: …`)
- `0`: tamam (17/17).
- `3`: **aşama 1 kapısı İHLAL**. Val-mod yeniden üretim tutmadı, **test açılmadı**. Rapor `sonuclar/beklenti-k5-test-asama1.md`. Bu
  durum normaldir, şef teşhis eder. **Yeniden çalıştırma.**
- `1`: bazı satırlar başarısız ya da ertelendi (`75`). Zip'i getir; devam kararı şefin.

## Sorun giderme
| Belirti | Yapılacak |
|---|---|
| `K5_KILIT_KAYDI boş` / `kayıt türü yanlış` | Hücre (0)'a şefin JSON'u yapıştırılmamış → adım 2 ve 4 |
| `ws_kod içerik özeti … ≠ kayıttaki` | Dataset sürümü ile kayıt farklı → **devam etme**, şefe getir (şef ya zip'i ya kaydı yeniler) |
| `KİLİT REDDİ` (herhangi bir satırda) | Kayıt süresi dolmuş, ön-kayıt dosyası değişmiş vb. → **devam etme**, çıktıyı şefe getir |
| `checkpoint'ler bulunamadı` | Input'larda 4 defter çıktısından biri eksik → adım 3 |
| `HATA: GPU yok` / `git clone` / `pip` / indirme hatası | Accelerator **GPU T4 x2** değil / Internet **On** değil |
| `val-mod yeniden üretim kapısı TUTMADI` | Normal bir kapı sonucudur. Test açılmaz; zip'i getir |
| `CUDA out of memory` | **Kendin ayar değiştirme.** Zip'i getir |

## Devam oturumu (YALNIZ oturum kesildiyse ya da `75` görüldüyse)
Aynı defter, aynı Input'lar + *Notebook Output Files* → **bu defterin son sürümü** (içinde `runs_k5_test.zip`). Hücre (0)'a **aynı**
kayıt yapıştırılır; kayıt farklıysa defter durur, çünkü bu ikinci açılış olur. Kayıt süresi dolduysa şef yeni kayıt yazar ve bunu
beyan eder (D1). Bitmiş satırlar yeniden koşulmaz; eksik son-aşama satırları **aynı komutlarla** koşar. Teknik yeniden koşum
"ikinci bakış" sayılmaz, nedeni kayda geçer.

---
# K4 tur 3 (H04) — tek oturum E, YALNIZ VAL · ≈ 5.8 sa (DUR 6.5 sa)

Kod, ADA dosyası (yerelde üretildi), kuyruklar (`tur3-h04`, `tur3-h04p`) ve ön-kayıtlı beklentiler hazır. **Defterde hücre veya kod
değiştirme.** Test kümesi bu oturumda hiçbir adımda inmez. **k3-baseline defter sürümünü SİLME.**

| | Oturum E |
|---|---|
| Defter | `colab/k4_tur3_kaggle_E.ipynb` |
| İş | aşama 1: ADA denetimi, eşdeğerlik (TF + PWWS), B s0 kandırma oranı, H04 duman s0/s1, PWWS duman, plasebo → aşama 3: H04 s0/s1/s2 (3 ep) + TF 1 000 → PWWS-500 × 3 |
| Input'lar | ① Dataset `agnews-k3-ws-kod` **H04 sürümü** (yeni `colab/ws_kod.zip`) ② **K3 defter çıktısı** (`k3-baseline`) |
| Donanım / İnternet | **GPU T4 x2** / **On** |
| Sürüm adı (Commit) | `k4-tur3-E` |
| Süre | ≈ 5.8 sa (5.4–6.2). 6.5 sa'e sığmayan koşum başlamaz (`75`) |
| Getirilecek | `runs_k4t3_E.zip` |

## Adımlar
1. **Kod paketi:** kaggle.com → *Datasets* → `agnews-k3-ws-kod` → **New Version** → yeni `colab/ws_kod.zip` → *Create*.
2. *Code* → *New Notebook* → *File → Import Notebook* → `colab/k4_tur3_kaggle_E.ipynb`. *Accelerator* **GPU T4 x2**, *Internet* **On**,
   *Add Input*: Dataset (en son sürüm) + *Notebook Output Files* → K3 defteri (`k3-baseline`).
3. *Save Version* → **Save & Run All (Commit)** → sürüm adı `k4-tur3-E`. Tarayıcıyı kapatabilirsin.
4. **Bitince:** *Output* → `runs_k4t3_E.zip`'i indir → WS köküne aç:
   `py -3 -c "import zipfile; zipfile.ZipFile(r'<indirilen>.zip').extractall('.')"` → şefe **"H04 bitti"** + son hücredeki `kuyruk rc`.

## Sonucu okuma (`kuyruk rc: {...}`)
- `tur3-h04: 0`, `tur3-h04p: 0` → tamam (3 eğitim + 3 PWWS).
- `tur3-h04: 3` → **aşama 1 kapısı İHLAL** (rapor `sonuclar/beklenti-tur3-h04-asama1.md`); tam koşum başlamadı, `tur3-h04p` atlandı.
  Normal bir kapı sonucudur; **yeniden çalıştırma**, zip'i getir.
- `1` → bazı satırlar başarısız ya da 6.5 sa sınırı yüzünden ertelendi (`75`). Zip'i getir; devam kararı şefin (kart: n < 3 → K0).

## Sorun giderme
| Belirti | Yapılacak |
|---|---|
| `... yok → ws_kod.zip eski sürüm` / `test indis dosyası içeriyor` | Dataset H04 sürümü yüklenmemiş ya da Input eski sürüm → adım 1–2 |
| `checkpoint'ler bulunamadı` | Input'ta K3 defter çıktısı yok → adım 2 |
| `H04 ADA denetimi ... TUTMADI` | **Devam etme**, çıktıyı şefe getir |
| `test parquet'i indi` / `test parquet'i var` | **Devam etme**, çıktıyı şefe getir |
| `HATA: GPU yok` / `git clone` / `pip` hatası | Accelerator **GPU T4 x2** / Internet **On** değil |
| `CUDA out of memory` | **Kendin ayar değiştirme.** Zip'i getir |

## Devam oturumu (YALNIZ oturum kesildiyse)
Aynı defter, aynı Input'lar + *Notebook Output Files* → **bu defterin son sürümü** (içinde `runs_k4t3_E.zip`). Bitmiş satırlar yeniden
koşulmaz. **Not:** yeni oturumun 6.5 sa sayacı sıfırdan başlar; kümülatif bütçe şef tarafından iki oturumun toplamıyla denetlenir —
devam oturumunu **şef onayı olmadan başlatma**.

## K4 tur 3 — v2 oturumu (2026-11-06, Y23)
İlk E oturumu (`k4-tur3-E`) kandırma kapısında durdu. v2 için adımlar yukarıdakiyle aynıdır, şu farklarla:
- **Dataset:** `agnews-k3-ws-kod` için yeni sürüm yükle (içerik-özeti `43b4358563075804`, 212 dosya).
- **Defter:** güncel `colab/k4_tur3_kaggle_E.ipynb`'yi yeniden import et. Kuyruklar `tur3-h04-v2` → `tur3-h04p-v2`; son tarih 6.15 sa.
- **Input:** yalnız Dataset (yeni sürüm) + `k3-baseline` çıktısı. İlk E oturumunun çıktısını Input olarak **ekleme**.
- **Sürüm adı:** `k4-tur3-E-v2`. Getirilecek dosya yine `runs_k4t3_E.zip`.
- Kapı raporu: `sonuclar/beklenti-tur3-h04-v2-asama1.md`. Kandırma satırı artık kuyruğu durdurmaz; sonucu kaydedilir.
