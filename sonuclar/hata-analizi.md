# K3.5 Hata Analizi: BERT-base-uncased baseline (AG News, val)

*deney-tahlilci · mod: hata-analizi · 2026-10-15 · yalnız val (6 000) ve val saldırı alt kümesi (1 000). Test KİLİTLİ, okunmadı.*

**Kaynak koşumlar:** `runs/20261014-175107_baseline_s0`, `20261014-193251_baseline_s1`, `20261014-211400_baseline_s2` (duman/önüçuş koşumları dahil edilmedi).
**Betik:** `scripts/k35_hata_analizi.py`. Komut: `PYTHONIOENCODING=utf-8 env/.venv-cpu/Scripts/python.exe -I scripts/k35_hata_analizi.py --ws .` (CPU, yaklaşık 45 s).
**Sayıların kaynağı:** her sayı `sonuclar/hata-analizi-sayilar.json` ya da `sonuclar/hata-analizi-*.csv` dosyasından geliyor. Elle yapılan tek iş, 20 hatanın nitel etiketlenmesi (`hata-analizi-ornek20-etiket.csv`). Bu etiketlerden çıkan oranları ve güven aralıklarını da betik hesaplıyor.
**K5 kullanımı:** aynı betik `--runs <kazanan koşumlar> --etiket <ad>` ile çalıştırılırsa "önce/sonra" tablosu üretir.
**Not:** s0'ın `preds_val.npz` dosyasında acc 0.9510, `metrics.json`'da 0.95117. Aradaki fark tek örnek ve köprü yeniden-değerlendirmesinden geliyor (`kopru_uyum_fark` = 0.00017, K3 kapısında biliniyordu). Bu rapordaki tahmin tabanlı bütün sayılar npz dosyalarından hesaplandı.

| Kırılım CSV | İçerik |
|---|---|
| `hata-analizi-sinif.csv` | Sınıf bazında: seed başına acc, precision, ensemble ve oracle acc, AuA, ASR, sorgu, değişen kelime yüzdesi |
| `hata-analizi-karisiklik.csv` | Karışıklık matrisi (3 seed ortalaması) |
| `hata-analizi-kalibrasyon.csv` | 15 bin güven histogramı (bin başına n, acc, güven); s0, s1, s2 ve logit ortalaması ensemble'ı |
| `hata-analizi-uzunluk.csv` | BERT token dilimi başına acc, hata payı, AuA, ASR, sorgu |
| `hata-analizi-artefakt.csv` | HTML işaretleme, ajans etiketi ve artefaktsız gruplar için acc, AuA, ASR |
| `hata-analizi-saldiri-akis.csv` | Başarılı saldırılarda kaynak → hedef sınıf (seed ortalaması, adet) |
| `hata-analizi-kelime-turu.csv` | İlk değişen kelimenin ve değişen tüm kelimelerin türü |
| `hata-analizi-saldiri-seed-ortusme.csv` | 1 000 örneğin her biri için hangi seed'de saldırıdan sağ çıktığı |
| `hata-analizi-mde.csv` | 3 ve 5 seed için MDE |
| `hata-analizi-ornek20.csv`, `-ornek20-etiket.csv` | Ensemble hatalarından seed=35 ile seçilen 20 örnek ve nitel etiketleri |

---

## 1. Temiz hata

**Seed başına val acc:** 0.9510 / 0.9513 / 0.9492, ortalama 0.9505, std 0.0012. 6 000 örnekte binom SE 0.28 puan.

| Sınıf | acc (3 seed ort ± std) | precision ort | ensemble acc | oracle acc | Toplam hatadaki payı |
|---|---|---|---|---|---|
| World | 0.9498 ± 0.0010 | 0.969 | 0.9533 | 0.9613 | %25.4 |
| Sports | 0.9927 ± 0.0013 | 0.989 | 0.9933 | 0.9947 | %3.7 |
| **Business** | **0.9220 ± 0.0044** | 0.924 | 0.9247 | 0.9407 | **%39.4** |
| Sci/Tech | 0.9376 ± 0.0023 | 0.920 | 0.9373 | 0.9547 | %31.5 |

**Karışıklık matrisi** (seed ortalaması; satır gerçek sınıf, sütun tahmin):

| | World | Sports | Business | SciTech |
|---|---|---|---|---|
| World | 1424.7 | 9.0 | 36.3 | 30.0 |
| Sports | 3.7 | 1489.0 | 5.3 | 2.0 |
| Business | 20.7 | 5.7 | 1383.0 | **90.7** |
| SciTech | 21.0 | 1.3 | **71.3** | 1406.3 |

- **En sık karışan çift Business ↔ Sci/Tech.** Seed başına 297 hatanın ortalama 162'si bu çiftte (%54.5). Ardından World ↔ Business (%19.2) ve World ↔ Sci/Tech (%17.2) geliyor. Sports'u içeren hatalar seed başına yalnız 27.
- **Seed uyuşmazlığı:** 160 örnekte (%2.67) üç seed aynı tahmini vermiyor. Seed çiftleri arasındaki uyuşmazlık %1.6–2.1. Üç seed'in üç farklı sınıf söylediği örnek sayısı 4.
- **Doğru seed sayısına göre dağılım:** 0 seed doğru 223 örnek (%3.7), 1 seed 67, 2 seed 88, 3 seed 5 622. Hep yanlış olan 223 örneğin 218'inde üç seed aynı yanlış sınıfı veriyor. Bu sert çekirdek seed ortalamasıyla düzelmiyor.
- **Ensemble ön-göstergesi** (yeni koşum yok; aynı 3 seed'in logit ortalaması):
  - Logit ortalaması acc 0.95217 (seed ortalamasına göre +0.17 puan).
  - Çoğunluk oyu 0.95217, olasılık ortalaması 0.95167.
  - **Oracle** (en az bir seed doğru) 0.9628. Bu, 3 seed'li bir ensemble'ın en iyimser tavanı.
  - Ensemble kazancı (+0.17) 3 seed MDE'sinin (0.51 puan, §6) altında kalıyor.

## 2. Etiket gürültüsü ve yakın kopya

`veri_analiz.py` ile aynı normalizasyon ve kelime 3-gram shingle'ları kullanıldı. Yakın kopyalar val × train_fit üzerinde **tam Jaccard** ile, kesin prefix filtrelemesiyle sayıldı. J ≥ 0.9'da manifestteki 38 örnek birebir yeniden bulundu.

| Eşik | Train komşusu olan val örneği | Etiketi çelişen komşusu olan | Komşulu örnek acc | Komşusuz örnek acc | Çelişkili örnek acc | Ensemble hatalarının komşulu / çelişkili payı |
|---|---|---|---|---|---|---|
| J ≥ 0.9 | 38 | 2 | 0.974 | 0.950 | 0.50 | %0.3 / %0.3 (1 hata) |
| J ≥ 0.7 | 462 | 52 | 0.937 | 0.952 | 0.551 | %10.5 / %8.4 |
| J ≥ 0.5 | 887 | 109 | 0.945 | 0.951 | 0.642 | %17.1 / %13.6 |

- **Sızıntının val acc'ye etkisi çok küçük.** J ≥ 0.9 komşulu 38 örneğin yalnız 1'i ensemble hatası. Çelişkili komşular ise hataya katkı veriyor: J ≥ 0.5'te çelişkili 109 örneğin 38'inde ensemble, komşunun (çelişen) etiketini veriyor. Bu bulgu, train'deki etiket gürültüsünün (manifest: 22 çatışmalı tam kopya çifti, 16'sı Business/Sci-Tech) modele aktarıldığıyla tutarlı.
- **Güvenle yanlış örnekler** (confident-learning vekili; üç seed aynı yanlış sınıf, ensemble p ≥ 0.9): 124 örnek, val'in %2.07'si. Bu sayı "yanlış etiket + muğlak" için kaba bir üst gösterge.
- **Elle incelenen 20 ensemble hatası** (287 hata içinden seed=35 ile seçildi; gerekçeler `hata-analizi-ornek20-etiket.csv`'de):

| Nitel tür | n/20 | Oran (Wilson %95) | Val'e yansıması (puan) |
|---|---|---|---|
| Yanlış etiket (olası); örn. Olimpiyat futbolu "World", BM diplomasisi "Business", salt hisse fiyatı "Sci/Tech" | 5 | 0.25 (0.11–0.47) | 1.20 (0.54–2.24) |
| Muğlak (Business/Sci-Tech veya World/Business sınırı; iki etiket de savunulabilir) | 10 | 0.50 (0.30–0.70) | 2.39 (1.43–3.35) |
| Gerçek model hatası | 5 | 0.25 (0.11–0.47) | 1.20 (0.54–2.24) |

- **Tavan tahmini (n=20 olduğu için kaba):**
  - Yanlış etiketler çıkarıldığında val acc'nin ulaşılabilir üst sınırı yaklaşık **0.988**.
  - Muğlak örnekler bir modelin "düzeltebileceği" bir şey değil. Pratikte gerçek hatalardan geri kazanılabilecek pay yalnız yaklaşık **+1.2 puan** (Wilson aralığı 0.5–2.2).
  - Yöntem kaynaklı temiz-acc kazancının literatürde +0.2–0.6 puan bandında kalması (literatur-cipa §4) bu tavanla tutarlı.

## 3. Kalibrasyon

| Model | ECE (15 bin) | NLL | Yanlışların güveni ort / medyan | Yanlışların p ≥ 0.9 olan payı | p ≥ 0.99 olan örnek payı (acc) | Val'de uydurulan T* (ECE_T) |
|---|---|---|---|---|---|---|
| s0 | 0.0216 | 0.1600 | 0.821 / 0.872 | %46.3 | %74.0 (0.992) | 1.30 (0.0054) |
| s1 | 0.0293 | 0.1786 | 0.868 / 0.930 | %57.9 | %80.9 (0.989) | 1.45 (0.0079) |
| s2 | 0.0316 | 0.1839 | 0.861 / 0.925 | %57.7 | %80.9 (0.987) | 1.50 (0.0094) |
| logit ortalaması | 0.0267 | 0.1636 | — | — | — | — |

- **Model aşırı güvenli.** T* > 1 çıkıyor ve hataların yarısı p ≥ 0.9 ile veriliyor. T* değerleri val'in kendisinde uyduruldu, yani iyimser. K4'te sıcaklık ayarı için ayrı bir bölme gerekir.
- **Güven histogramı** `hata-analizi-kalibrasyon.csv`'de. s0'da örneklerin 5 423/6 000'i (%90.4) en üst bin'de [0.933, 1] ve bu bin'in acc'si 0.979. Alt bin'lerde acc güvenin 5–10 puan altında.

## 4. Uzunluk ve kesme (BERT token, [CLS]/[SEP] dahil)

| Dilim | n val | acc (3 seed ort) | Hata payı | n saldırı / seed | AuA ort | ASR ort | Sorgu ort |
|---|---|---|---|---|---|---|---|
| ≤32 | 344 | **0.913** | %10.1 | 56 | 0.155 | 0.835 | 204 |
| 33–48 | 2 176 | 0.941 | **%43.2** | 372 | 0.160 | 0.831 | 276 |
| 49–64 | 2 504 | 0.958 | %35.5 | 415 | 0.114 | 0.879 | 332 |
| 65–96 | 786 | 0.963 | %9.9 | 124 | 0.164 | 0.831 | 411 |
| 97–128 | 148 | 0.986 | %0.7 | 26 | **0.731** | 0.24 | 715 |
| >128 (kesik) | 42 | 0.952 | %0.7 | 7 | 0.429 | 0.40 | 607 |

- **128 kesmesinin etkisi ihmal edilebilir.** Kesilen 42 örnekte acc 0.952 ve toplam hatanın yalnız %0.7'si burada. max_len'i artırmak bir manipülasyon adayı değil.
- **Kısa metin zayıf.** ≤48 token val'in %42'sini oluşturuyor ama temiz hatanın %53'ünü taşıyor. Acc tekdüze biçimde uzunlukla artıyor (0.913 → 0.986).
- **97–128 dilimindeki yüksek AuA (0.73) gerçek dayanıklılık değil, bir artefakt** (§5d). Bu dilimdeki metinler HTML işaretlemesiyle şişmiş Reuters/CNET şablonları. Bu dilimdeki örneklerde kelime/token oranı medyanı 0.55, genel ortalama ise 0.74.

## 5. Saldırı kırılımı (TextAttack 0.3.10 TextFoolerJin2019, 1 000 val, ρmax yok)

**a) Sınıf bazında** (her sınıfta 250 örnek; `hata-analizi-sinif.csv`):

| Sınıf | AuA s0/s1/s2 | AuA ort ± std | ASR ort | Saldırılan örnek başına sorgu | Değişen kelime % (başarılı) |
|---|---|---|---|---|---|
| **World** | 0.080 / 0.060 / 0.068 | **0.069 ± 0.010** | **0.928** | 298 | 24.7 |
| Sports | 0.244 / 0.260 / 0.288 | 0.264 ± 0.022 | 0.734 | 370 | 29.4 |
| Business | 0.160 / 0.156 / 0.208 | 0.175 ± 0.029 | 0.807 | 358 | 23.9 |
| Sci/Tech | 0.116 / 0.096 / 0.160 | 0.124 ± 0.033 | 0.865 | 276 | 21.7 |

**b) Başarılı saldırıların kaynak → hedef akışı** (satır yüzdesi; hedef dağılımı Business %40.8, Sci/Tech %28.7, World %25.1, Sports %5.5):

| Kaynak \ hedef | World | Sports | Business | Sci/Tech |
|---|---|---|---|---|
| World | — | 11.6 | 39.3 | 49.0 |
| Sports | 39.0 | — | 42.7 | 18.3 |
| Business | 47.8 | 6.9 | — | 45.3 |
| Sci/Tech | 19.7 | 2.3 | **77.9** | — |

Saldırı temiz karışıklık yapısını izliyor: Sci/Tech → Business en kolay kapı. Business en çok "çekilen" hedef.

**c) Değişen kelimeler.** Hizalama, kayıttaki `degisen_kelime` sayısıyla örneklerin %97.0'sinde birebir eşleşiyor.

| Tür (vekil sezgisel) | İlk değişen kelime | Tüm değişen kelimeler |
|---|---|---|
| Özel ad (train'de ≥%90 büyük harfli; varlık adı vekili) | %29.1 | %18.1 |
| Alan terimi (train belge frekansında tek sınıf payı ≥ %60, df ≥ 20) | %28.1 | %28.3 |
| Genel içerik kelimesi | %36.1 | %44.2 |
| İşlev / sık kelime (gün adları, "said", "new" dahil) | %6.6 | %9.4 |
| Sayı | ~0 (sayılar eş-anlamlı adayı almıyor) | ~0 |

- İlk değişen kelime metnin başında: göreli konum medyanı 0.04, yani başlıkta.
- Değişen kelimelerin %36'sı kaynak sınıfın güçlü belirteci (sınıf payı ≥ 0.6).
- En sık değişen kelimeler: *ap* (194), *new* (183), *has*, *said*, *us*, *tuesday*, *will*, *friday*, *oil*, *be*, *wednesday*, *have*, *reuters* (85), *york*, *world*. Yani saldırı ajans etiketlerini ve gün adlarını da (kaynak şablonu) hedefliyor.

**d) Kaynak-şablon artefaktı** (`hata-analizi-artefakt.csv`):

| Grup | n val | Temiz acc | n saldırı / seed | AuA | ASR |
|---|---|---|---|---|---|
| HTML işaretleme (`&lt;`, `href`) | 284 (Business 128, Sci/Tech 80) | 0.989 | 45 | **0.533** | 0.467 |
| Ajans etiketi ("(Reuters)", "(AP)", "AFP") | 1 052 | 0.965 | 163 | **0.074** | 0.923 |
| Artefakt yok | 4 664 | 0.945 | 792 | 0.154 | 0.836 |

- HTML işaretlemesi kelime ikamesiyle değiştirilemiyor ve sınıfı ele veren bir kısayol işlevi görüyor. Toplam AuA'nın bir bölümü bu "dokunulamaz" örneklerden geliyor.
- Ajanslı örneklerde ise ajans adı/gün adı ikamesi modeli kolayca deviriyor.
- **Ölçüm uyarısı (A12):** K4/K5'te AuA artefakta göre katmanlanarak da raporlanmalı. Aksi hâlde bir varyantın kazancı alt kümenin bileşimiyle karışabilir.

**e) Sağ kalanların özellikleri** (saldırılan örnekler, Skipped hariç):
- Temiz logit marjı medyanı: sağ kalanlarda 7.76, düşenlerde 6.93.
- p ≥ 0.999 olan payı: sağ kalanlarda %63.7, düşenlerde %39.5.
- Sorgu sayısı: sağ kalanlarda 570, düşenlerde 277.
- **Marj → sağ kalım AUC:** 0.686 / 0.688 / 0.598 (s0/s1/s2). p_maks için AUC 0.689 / 0.703 / 0.623. Uzunluk için AUC 0.557 / 0.553 / 0.500, yani uzunluk zayıf bir belirleyici.
- **Marj çeyreğine göre sağ kalım:** Q1 %5.2, Q2 %16.8, Q3 %19.6, Q4 %25.2. Marj anlamlı bir yordayıcı ama tek başına belirleyici değil.

**f) Seed'ler arası AuA varyansının kaynağı:**
- Sağ kalan küme Jaccard'ı seed çiftlerinde 0.48 / 0.40 / 0.41.
- 1 000 örneğin 739'u hiçbir seed'de sağ kalmıyor, 119'u 1 seed'de, 71'i 2 seed'de, **71'i (%7.1) 3 seed'de** kalıyor. Bağımsızlık altında beklenen 3-seed kesişimi %0.39.
- Yorum: sağ kalım kısmen örneğe bağlı (kesişim beklenenin 18 katı), ama büyük ölçüde seed'e özgü (birleşim %26.1, en az 2 seed %14.2).
- s2'nin yüksek AuA'sı (0.181) özellikle Business (+0.05) ve Sci/Tech (+0.05) sınıflarından geliyor. Bunlar, s2'nin farklı örnekleri kurtarmasından kaynaklanıyor.
- **Ensemble için kaba saldırı-altı gösterge:** en az 2 seed'de sağ kalım %14.2, 3 seed kesişimi %7.1, birleşim %26.1. Bu bir **transfer/bağımsız saldırı** okumasıdır. Ensemble'a doğrudan (uyarlamalı) saldırıda AuA buradan çıkarılamaz. Ensemble kartı mutlaka ensemble'ın kendisine saldırarak ölçülmeli.
- Başarılı saldırılarda seed çiftleri arasında bit-bit aynı saldırılmış metin sayısı yaklaşık 700 örnekte 13–16. Greedy arama aynı adaylara düştüğü için bu makul, bir bayrak değil.

## 6. Varyans ve MDE

Eşleştirilmiş t-testi, α = 0.05 (iki yönlü), güç 0.8. Fark std'si σ·√(2(1−ρ)). ρ, aynı seed'le eşleştirmenin getirdiği korelasyon; ölçülmedi, bu yüzden 0 ve 0.5 için verildi (`hata-analizi-mde.csv`).

| Metrik | Seed std | MDE, 3 seed (ρ=0 / 0.5) | MDE, 5 seed (ρ=0 / 0.5) |
|---|---|---|---|
| val acc | 0.12 puan | **0.51 / 0.36 puan** | **0.27 / 0.19 puan** |
| val AuA | 2.02 puan | **8.9 / 6.3 puan** | **4.8 / 3.4 puan** |

- 1 000 örnekte AuA'nın binom SE'si **1.15 puan**. Seed std'si (2.02) bunun yaklaşık 1.75 katı. AuA varyansında model (seed) varyansı baskın; örnekleme gürültüsü ikinci planda.
- **Çıkarımlar:**
  - Temiz acc için literatürde beklenen etkiler (+0.2–0.6) 3 seed'le çoğunlukla tespit edilemez. Acc iddiası için 5 seed gerekir.
  - AuA için ayrık AT'nin beklenen etkisi (+15–20) 3 seed'le tespit edilebilir. Gömme-uzayı AT'de (+6–13) 3 seed sınırda kalıyor; 5 seed öneriliyor.

## 7. Eğitim eğrisi

| Seed | ep1 acc / loss | ep2 acc / loss | ep3 acc / loss | Seçilen epoch |
|---|---|---|---|---|
| s0 | 0.9427 / 0.1651 | **0.9512** / 0.1601 | 0.9507 / 0.1799 | 2 |
| s1 | 0.9452 / 0.1631 | 0.9460 / 0.1630 | **0.9513** / 0.1786 | 3 |
| s2 | 0.9425 / 0.1693 | 0.9472 / 0.1719 | **0.9492** / 0.1839 | 3 |

- Üç seed'de de val loss ep2 → ep3 arasında artıyor (+0.012 ile +0.020). Acc ise sabit kalıyor ya da hafifçe artıyor. Bu, **aşırı güven yönünde hafif bir aşırı uyum** işareti; acc'de bozulma yok.
- Train loss 0.284–0.292'den 0.085–0.086'ya iniyor.
- Seçilen epoch'un seed'e göre değişmesi (2, 3, 3) eğrinin ep2–3 arasında düz olduğunu gösteriyor. Daha uzun eğitimden acc kazancı beklenmez.

## 8. Hız, bellek ve K4 bütçesi (Kaggle 2×T4, fp16)

- **Eğitim:** 4 958 / 4 976 / 4 958 s, seed başına ortalama 1.38 sa (epoch başına yaklaşık 1 655 s). Hız 68.7–69.0 örnek/s.
- **Saldırı:** 1 080 / 1 026 / 989 s, seed başına 0.29 sa (örnek başına 0.96–1.05 s). Ortalama sorgu 313–333.
- **GPU belleği:** tepe 3 271 MiB (gpu0), 15 GB'ın çok altında.
- **Bir varyantın 3 seed tam koşumu (eğitim + saldırı): 5.05 sa.** 25 GPU-saatlik K4+K5 bütçesi yaklaşık **4.95 adet** baseline maliyetli 3-seed varyantı karşılıyor. K5 için en az 1–2 adet ayrılırsa K4'e en fazla 3 varyant kalıyor.
- **Dolgu israfı:** `pad_to_max_length`=128 kullanılıyor ama train_fit'in ortalama etkin uzunluğu 52.8 token. **Token'ların %58.7'si dolgu.** Dinamik dolgu ile eğitim hızlanmasının teorik üst sınırı yaklaşık 2.4×. Bu bir tahmin, ölçülmedi; dikkat maliyeti doğrusal olmadığı için gerçek kazanç daha az olabilir. Önce bir duman koşumunda ölçülmeli ve sonucun değişmediği (acc farkı seed gürültüsü içinde) gösterilmeli. Sonra baseline ile varyanta aynı biçimde uygulanmalı, aksi hâlde süre kıyası adil olmaz.
- **Adversaryal eğitim maliyeti** (TAHMİN; ölçülen 1.0 s/örnek saldırı ve 1.38 sa eğitimden doğrusal ölçekleme, mevcut dolguyla):

| Yöntem | 3 seed toplam (sa) | Not |
|---|---|---|
| Offline TextFooler, train_fit'in %10'u (11 400 örnek), tek üretim (baseline s0'a karşı, statik) | **8.6** | Üretim 3.2 sa + 3 × (1.1 × eğitim + saldırı) |
| Offline TF %10, her seed kendi modeline karşı üretim | 15.0 | Bütçenin %60'ı |
| Offline TF %20 statik | 12.2 | |
| Offline TF %100 | (yalnız üretim 31.8) | Bütçeyi aşıyor |
| FreeLB / PGD, K=2 | **9.1** | Adım başına yaklaşık K ileri-geri |
| FreeLB / PGD, K=3 | 13.3 | |

A2T tarifi (200 sorgu bütçesi, ρ 0.1) sorgu başına daha ucuz. Mevcut ortalama sorgu 313–333 olduğundan üretim süresinin kabaca 0.6× olması beklenir, ama bu ölçülmedi. Dinamik dolgu doğrulanırsa eğitim kalemleri kabaca yarıya iner.

## 9. Sonuç: ölçülmüş zayıflıklar → manipülasyon aileleri

| # | Zayıflık (ölçülen) | Hedefleyen aile (manipulasyon-kutuphanesi) | Beklenen yön ve büyüklük |
|---|---|---|---|
| **Z1** | **Saldırı altında çöküş, sınıfa göre asimetrik.** AuA 0.158 ± 0.020 (ASR 0.81–0.85). World AuA 0.069 (ASR 0.93), Sports 0.264. Saldırı ilk olarak başlıktaki özel adları (%29) ve sınıf-belirteci alan terimlerini (%28) değiştiriyor. Hedef sınıfların %40.8'i Business. | **A14**: ayrık AT (offline TF / A2T, train'in %10'u) veya gömme-uzayı AT (FreeLB/PGD) | AuA +15–20 puan (ayrık), +6–13 puan (FreeLB) (Li 2021 T2). Temiz acc −0.2 … +0.5. World ve Sci/Tech'te en büyük kazanç beklenir. Transfer, ikinci bir saldırıyla zorunlu ölçülmeli. |
| **Z2** | **Business ↔ Sci/Tech sınırı.** Temiz hataların %54.5'i bu çiftte. Business acc 0.922 (en düşük, seed std'si de en büyük: 0.44 puan). Saldırıda Sci/Tech → Business %77.9. J ≥ 0.5'te etiketi çelişen komşusu olan 109 val örneğinin acc'si 0.64; 38'inde model komşunun etiketini veriyor. | **A10** (yalnız train'de etiket gürültüsü temizliği / cleanlab, ön-kayıtlı) veya **A5** (label smoothing / GCE) | Toplamda küçük (+0.1–0.3 puan), sınıf düzeyinde görünür. 3 seed MDE'sinin (0.51) altında olduğu için 5 seed ya da alt-grup metriği şart. Tavan: elle örneklemeye göre hataların yarısı muğlak, dörtte biri olası yanlış etiket; geri kazanılabilir pay yaklaşık 1.2 puan. |
| **Z3** | **Aşırı güven ve marj-kırılganlık bağı.** ECE 0.022–0.032, NLL 0.160–0.184, T* 1.3–1.5. Hataların %46–58'i p ≥ 0.9 ile veriliyor. Val loss ep2 → ep3 artıyor (3/3 seed). Düşük marjlı çeyrekte sağ kalım %5.2, yüksek marjlıda %25.2 (AUC 0.60–0.69). | **A5** (label smoothing) ve kalibrasyon için **A8** (sıcaklık, tablo kapatıcı); marj artıran **A14** (FreeLB) ile etkileşir | ECE ↓, acc ≈ 0. AuA'ya etkisi belirsiz, çünkü label smoothing marjı küçültebilir. Kartta yön iki taraflı yazılmalı; M7 gereği kalibrasyon raporlanmalı. |
| **Z4** | **Seed varyansı yüksek, ensemble potansiyeli sınırlı.** Seed'ler 160 örnekte (%2.7) ayrışıyor. Logit ensemble'ı +0.17 puan, oracle 0.9628. AuA seed std'si 2.0 puan (binom SE'nin 1.75 katı). Sağ kalanların seed Jaccard'ı 0.40–0.48. | **A9** (seed ensemble, son itme) | Temiz +0.1–0.2 puan (MDE altında). AuA'da transfer göstergesi %14.2 (en az 2 seed) ama **uyarlamalı saldırıyla** ölçülmeli. Katkı değil, tablo kapatıcı. |
| **Z5** | **Kısa metin.** ≤48 token val'in %42'si ama temiz hatanın %53'ü. ≤32 token acc 0.913, 49–64 token 0.958. | **A3** (yalnız train artırma: eş-anlamlı/EDA; AT örnekleri kısa metinde yoğunlaştırılabilir) veya **A4** (RoBERTa; büyük/küçük harf duyarlı) | Kısa dilimde +0.5–1 puan, toplamda ≤ +0.3. Dilim bazında raporlanmalı. |
| **Z6** | **Kaynak-şablon kısayolu.** HTML işaretlemeli 284 val örneğinde acc 0.989 ve AuA 0.533; ajans etiketli 1 052 örnekte AuA 0.074. "ap" ve "reuters" en sık değişen kelimeler arasında. 97–128 token dilimindeki AuA 0.73 bu artefaktın yan ürünü. | **A12** (protokol bulgusu: AuA'nın artefakta göre katmanlanması); ikincil olarak **A3** (train'de ajans/şablon belirteçlerini rastgele maskeleme) | A12: "kazanç" değil, raporlama kuralı; her kartta artefaktsız alt kümede AuA da raporlanır. A3: artefaktsız alt kümede AuA ↑ küçük, HTML grubunda acc ↓ olası. |
| (Altyapı) | %58.7 dolgu israfı; bir varyantın 3 seed'i 5.05 sa, AT'nin 3 seed'i 8.6–15 sa | — (bütçe kaldıracı; manipülasyon değil) | Dinamik dolgu önce bir duman koşumunda doğrulanmalı. Doğrulanırsa K4'e en az 1 ek AT varyantı sığar. |

**Önerilen sıra:** literatür çıpası ve hata kütlesi en büyük olduğu için Z1 (A14) önce gelir. 25 saatlik bütçeye göre önce statik offline TF %10 (8.6 sa) ya da FreeLB K=2 (9.1 sa). Ardından Z2 (A10/A5, ucuz: baseline eğitim maliyeti). Z4 (A9) son itme. Z6 her kartta zorunlu bir raporlama satırı.

### Kırmızı bayrak kontrolü

**Engelleyici bayrak: 0. Ölçüm uyarısı: 1.**

| Denetim | Sonuç |
|---|---|
| val ∩ train_fit | 0 örnek |
| preds idx = split val_idx; preds etiketleri = parquet | evet / evet |
| Seed logitleri bit-bit aynı mı | Hayır, üç çiftte de farklı (en büyük mutlak fark 5.9–8.1) |
| npz acc = metrics val_acc | s1 ve s2'de birebir; s0'da 1 örnek fark (bilinen köprü farkı) |
| Saldırı alt kümesi ⊂ val; test'e dokunuldu mu | evet; hayır |
| Saldırı `orijinal_tahmin` = npz tahmini | %100 |
| Skipped = temizde yanlış | %100 |
| Val acc ile "görülmemiş kadar iyi" eşiği (0.956) | 0.9506 < 0.956, bayrak yok |
| Yakın-kopya sızıntısı | J ≥ 0.9'da 38 örnek, bunların 1'i hata; val acc'ye etkisi ≤ 38/6 000 |
| Seed'ler arası bit-bit aynı saldırı metni | yaklaşık 700'de 13–16, makul |
| **Uyarı (İNCELE değil, raporlama):** | AuA'nın bir kısmı HTML artefaktlı örneklerden geliyor (AuA 0.533). K4/K5 kartlarında artefaktsız alt kümede de AuA verilmeli. |

## Ek (2026-11-07): Kazanan H01 için yeniden koşum (önce/sonra)
`k35_hata_analizi.py --runs 20261016-173414/-191512/-205539_H01_ada10_s{0,1,2} --etiket H01` → `hata-analizi-H01-*.csv` + `-sayilar.json`; karşılaştırma `scripts/hata_kirilim.py` → `hata-kirilim.csv` (61 satır). Yalnız val.
- Sınıf bazında TF-AuA (B → H01): World 0.069 → 0.379, Sports 0.264 → 0.651, Business 0.175 → 0.395, SciTech 0.124 → 0.345. Kazanç her sınıfta var; en zayıf sınıf (World) en büyük göreli kazancı alıyor.
- Ajans etiketli örnekler 0.074 → 0.411 (+33.7 puan). Artefaktsız örnekler 0.154 → 0.432. Kazanç artefakt öğrenmesinden gelmiyor.
- Saldırganın ilk değiştirdiği kelime türünün dağılımı neredeyse aynı kalıyor (özel ad 29.1 → 28.8, alan terimi 28.1 → 27.6). H01 saldırının hedeflediği kelimeleri değiştirmiyor; o kelimelerdeki ikamelere karşı dayanıklılık kazanıyor.
- Kalibrasyon (H01): ECE15 0.025–0.030; sıcaklık ölçeklemesiyle 0.004–0.007.
