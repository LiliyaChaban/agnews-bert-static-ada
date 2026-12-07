# Hipotez Sıralaması — K4 (1.3 AG News, BERT-base: adversaryal eğitim + ensemble)

*hipotez-tasarimcisi · 2026-10-15 · tur 1 (ilk tur, kartlar kullanıcı onayına gidecek). Kapanmış kart yok.*
*Girdiler: `sonuclar/hata-analizi.md` (Z1–Z6, MDE, maliyet), `notlar/literatur-cipa.md` §4–5, `rakip/KURULUM.md`,
`manipulasyon-kutuphanesi.md`. Leaderboard henüz yok; ebeveyn = baseline (3 seed).*

## 0. Çerçeve: neyi optimize ediyoruz
- **Temiz acc doygun.** Baseline val 0.9506 ± 0.0012; literatürde base-boyut tavanı yaklaşık 0.956; MDE₃ 0.51 puan. Hata
  analizine göre geri kazanılabilir pay yaklaşık 1.2 puan. Hiçbir kart temiz acc rekoru hedeflemiyor. Temiz acc **bedel sınırı**
  olarak izleniyor (her kartta sayısal ÖLDÜR eşiği var).
- **Ana eksen: `val_aua_textfooler`** (1 000 val örneği, uyarlamalı) ve temiz/dayanıklılık ödünleşimi (Pareto). Baseline AuA
  0.158 ± 0.020. MDE₃ = 8.9 (ρ=0) / 6.3 (ρ=0.5) puan; MDE₅ = 4.8 / 3.4.
- **Her kartta zorunlu ölçüm satırları:** AuA'nın artefaktsız alt kümede de verilmesi (Z6); sınıf başına AuA (World); ASR,
  sorgu sayısı, değişen kelime yüzdesi; ECE/NLL; süre ve bellek (M7).
- **Değerlendirme dürüstlüğü:** ensemble için saldırı ensemble'ın kendisine uyarlanır (H02). Transfer okuması yalnız ikincil.
  TextFooler'la eğitilen H01 kazanırsa K5'te en az bir transfer saldırısı koşulur (PWWS; §4). Seçim yalnız val'de, test kilitli.

## 1. Sıralama: beklenen kazanç × olasılık / maliyet

| Sıra | Kart | Aile | Hedef hata | E[ΔAuA] (puan, kaynak) | P(TUT) (tahmin) | Maliyet (GPU-sa) | Skor = E×P/maliyet | Tur |
|---|---|---|---|---|---|---|---|---|
| 1 | **H01** statik çevrimdışı TextFooler ADA, train'in %10'u | A14 (ayrık AT) | Z1 | ≈ +12 (+8…+20; Li 2021 ADA +19.5) | 0.65 | 9.6 (duman/ön-uçuş dahil; üretim parçalanırsa yaklaşık 8.3) | **0.81** | **1** |
| 2 | **H02** 3-seed logit ensemble'ı, uyarlamalı TF | A9 + A12 | Z4 (Z1) | ≈ +2 (0…+5; seed-ensemble için AG sayısı yok, yön He 2017 + K3.5 transfer göstergesi) | 0.30 | 0.8 (Aşama A) / ≤ 2.6 (A+B) | **0.75** | **1** (önce koşar) |
| 3 | **H03** FreeLB K=2 | A14 (gömme AT) | Z1, Z3 | ≈ +7 (+4…+10; Li 2021 +12.5, Hoang 2024 +13.1, PGD-K +5.7) | 0.40 | 9.6 | **0.29** | **2** (koşullu, §3) |
| — | (kart değil) RoBERTa-base omurga | A4 | Z5 (büyük/küçük harf) | ≈ +2 (0…+4; Hoang 2024 +4.2); Δacc −0.1…+0.5 (Valdes 2026 +0.20) | 0.15 (her iki eksen MDE₃ altında) | ≥ 5.6 | 0.05 | 3+ (yalnız bütçe kalırsa, §5) |

**Bu sıranın gerekçesi:**
- **H01 birinci.** En büyük ölçülmüş hata kütlesini (Z1: ASR 0.81–0.85, World 0.93) hedefliyor. Literatür çıpası en güçlü
  olan kart (+19.5) ve beklenen bant MDE₃'ün üstünde, yani 3 seed'le tespit edilebilir. Katalog stratejisi #2 ve konu başlığının
  "adversaryal eğitim" ayağı. Bütçenin en büyük tek kalemi, bu yüzden bütçe kuralları (DUR → H01b %5) kartta yazılı.
- **H02 skorda ikinci, ama zamanda ilk koşar.** Gerekçeler:
  - Eğitim gerektirmiyor (0.8 sa).
  - Konu başlığının "ensemble" ayağı.
  - Sonucu ne olursa olsun makaleye bir **protokol bulgusu** (A12) verir. Uyarlamalı ve transfer AuA farkı ön-kayıtlı (≥ +10 puan).
    "Ensemble'lar transferle ölçülünce dayanıklı görünür" iddiası doğrudan sınanır. Bu, kütüphanenin "A9 = tablo kapatıcı"
    uyarısının ötesine geçen bir katkı.
  - Uyarlamalı ensemble sarmalayıcısını şimdi doğrular. Tur 2+'daki "AT modellerinin ensemble'ı" kartı aynı altyapıyı kullanacak.

  Beklenen kazancı küçük ve iki yönlü yazıldı. Kütüphanenin "ucuz-kesin aileler son itme" ilkesinden bilinçli bir sapma:
  gerekçe maliyetin baseline koşumunun yaklaşık %16'sı olması ve ölçüm altyapısı değeri.
- **H03 üçüncü.** Literatür etkisi gerçek ama bütçe nedeniyle K=2 ve 3 epoch kullanılıyor; beklenen bandın yaklaşık yarısı MDE₃'ün
  altında. Maliyeti H01 kadar. Yine de makalenin "iki AT ailesi" karşılaştırması ve "aynı tarifle eğit-ölç" yanlılığından arınmış
  kontrol için değerli. Kart tur 1'de **ön-kayıtlı**; koşumu tur 2'de ve bütçe koşuluna bağlı.
- **RoBERTa kart yazılmadı.** Tur başına ≤ 3 kart sınırı var ve skoru en düşük. İki eksende de beklenen etki MDE₃ altında, yani
  3 seed'le "fark yok"tan ayırt edilemez. DeBERTa-v3 için AG çıpası DOĞRULANAMADI (lit-çıpa §1), önerilmiyor.

## 2. Tur 1 kapsamı (kullanıcı onayı istenen)

| Sıra | İş | GPU-sa (tahmin) | Not |
|---|---|---|---|
| 1 | H02 duman (20) → ön-uçuş (100) → Aşama A (1 000, ens3 uyarlamalı) + transfer okuması | 0.8 | Önce `ensemble val acc = 0.95217 ± 0.0005` doğrulaması |
| 2 | H01 duman → ön-uçuş (üretim 200 + mini eğitim) | 0.5 | Ölçülen üretim s/örnek ile kalan üretim süresi yeniden kestirilir; > 4.5 sa ise DUR → H01b |
| 3 | H01 üretim (11 400 örnek, baseline s0'a karşı) | 3.2–4.0 (2 GPU'ya bölünürse duvar saati yaklaşık 2.0–2.4) | Devam ettirilebilir jsonl |
| 4 | H01 tam: 3 seed eğitim + 1 000 TF | 5.5 | |
| 5 | H02 Aşama B (yalnız Aşama A TUT koşulunu geçerse) | ≤ 1.8 | 2'li ensemble'lar, M5 için |
| | **Tur 1 toplamı** | **10.0 (B'siz) – 12.6 (B'li)**; parçalama kabul edilirse yaklaşık 8.7–11.3 | |

Kaggle oturum planı (12 sa sınırı): oturum 1 = 1+2+3 (yaklaşık 5 sa); oturum 2 = 4 (+5) (yaklaşık 5.5–7.3 sa).

## 3. Toplam bütçe planı (25 GPU-sa, K4 + K5)

| Kalem | Plan (sa) | Koşul |
|---|---|---|
| Tur 1 (H02-A, H01, gerekirse H02-B) | 10.0–12.6 | — |
| Tur 2: H03 FreeLB K=2 | 9.6 | **Ancak** tur 1 sonunda kalan bütçe ≥ 9.6 + 4.5 (K5 rezervi) = 14.1 sa ise. Yani tur 1 ≤ 10.9 sa harcamışsa koşar. Aksi hâlde H03 ertelenir ve §5'teki ucuz kartlardan biri seçilir |
| Tur 2 (paralel, ucuz): H01 TUT ise "H01 modellerinin 3-seed ensemble'ı" kartı (ebeveyn = H01, tek değişiklik = logit ortalaması) | 0.8 | H02 ÖLDÜ ise bu kart H02'nin öldürülme nedenine atıf yapan yeni bir gerekçe ister (AT modellerinin çeşitliliği) |
| **K5 rezervi** | **4.5** | Kalemler aşağıda |
| ↳ Test kilidi açılışı: baseline + kazanan, 3 seed, temiz test | 0.3 | `-test` varyantı, checkpoint'ler mevcut |
| ↳ Test'te TF-AuA (test'ten 1 000 örnek): baseline + kazanan | 2.0 | Literatürle kıyas tablosu test üzerinden |
| ↳ **Transfer saldırısı PWWS** (`textattack.attack_recipes.PWWSRen2019`, v0.3.10), aynı 1 000 alt kümenin round-robin ilk 500'ü (125/sınıf): baseline + kazanan, 3 seed | 1.0–1.5 | Süre ölçülmedi; K5 dumanında 20 örnekle ölçülür. BERT-Attack (`BERTAttackLi2020`) yavaş olduğu için yalnız bütçe kalırsa 200 örnekle |
| ↳ Pay | 0.2–0.7 | |
| **Toplam** | **24.1 (en iyi durum) – 26.7 (en kötü durum)** | En kötü durumda 25 aşılır. Çözüm: altyapı notu 2 (saldırı parçalama, yaklaşık −1.5…−2.5 sa) kabul edilirse plan sığar. Edilmezse H02-B ile H03 arasında seçim yapılır (§6 soru 3) |

**Durma kuralı (konu.md) uygulanışı:** ardışık 2 turda en iyi varyantın Δval_acc'si < +0.2 puan ve AuA'da anlamlı kazanç yoksa
(p ≥ 0.05 ve Δ < MDE₃) K5'e geçilir. H01 TUT alırsa durma kuralı tetiklenmez; H03 o durumda "ikinci AT ailesi" olarak koşar.

## 4. K5'e şimdiden yazılan değerlendirme yükümlülükleri (kartlardan)
1. **Transfer:** H01 (TextFooler'la eğitildi) kazanırsa PWWS-500 zorunlu; ana tabloda TF-AuA'nın yanında. H03 kazanırsa aynı tablo.
2. **Artefakt katmanlaması:** her kazanan için AuA {artefaktsız, HTML, ajans} (`k35_hata_analizi.py --runs ... --etiket ...`, CPU).
3. **Ensemble:** uyarlamalı AuA ana metriktir; transfer AuA ve aradaki fark ayrı satırda verilir.
4. **Ödünleşim:** temiz acc, AuA, çıkarım maliyeti ve eğitim maliyeti tek Pareto tablosunda.
5. **Ablasyonlar** (bütçe kalırsa; kalmazsa sınırlılık olarak yazılır): H01 için eşleştirilmiş rastgele eş-anlamlı kontrolü
   (yaklaşık 5.4 sa); H03 için K=1 gürültü kontrolü (yaklaşık 5.5 sa). Mevcut 25 sa planında **ikisi de sığmıyor**; bu, kullanıcıya
   açıkça söylenmeli.

## 5. Tur 2+ aday havuzu (kart DEĞİL; sırası tur-1 tahliline göre yeniden yapılır)
- **AT-ensemble** (yukarıda, 0.8 sa): konu başlığının iki ayağını birleştiren en ucuz kart. Ebeveyn TUT'lu AT varyantıdır, bu yüzden
  "birleşik kart" değil, tek değişiklikli bir karttır.
- **H01b**: H01 BELİRSİZ çıkarsa veya bütçe DUR'una takılırsa. Oran %5 ya da World/≤48 token ağırlıklı kaynak seçimi (Z1 + Z5).
  Bunlardan yalnız biri seçilir, tek değişiklik.
- **RoBERTa-base** (A4): yalnız H03 koşulmazsa veya ÖLDÜ ise ve kalan ≥ 5.6 + K5 rezervi ise. M3 notu: lr 2e-5 (baseline'la aynı
  bütçe, arama yok). Büyük/küçük harf duyarlılığı saldırı sözlüğüyle etkileşir (lit-çıpa §5.6). Beklenen Δ'lar MDE₃ altında
  olduğu için "B tipi" (fark yok, anlaşıldı) sonuç beklenmeli.
- **TTA** (katalog #4): rastgeleleştirilmiş TTA (SAFER/RanMASK tipi) için değerlendirme EOT/çok-örneklemli uyarlamalı saldırı
  gerektirir. Saldırı maliyeti örnek sayısı m ile katlanır ve temiz bedel −0.2…−3 puan (lit-çıpa §4). Belirlenimci TTA'nın AG'de
  AuA çıpası yok. **Önerilmiyor**, ancak kullanıcı isterse ayrı kart ve bütçe yeniden planlanır.
- **A5 label smoothing / A10 cleanlab** (Z2, Z3): beklenen temiz kazanç +0.1–0.3 puan, MDE₃'ün altında. AuA'ya etkisi iki yönlü.
  Yalnız analiz amaçlı ve bütçe kalırsa.

## 6. ALTYAPI KARARLARI — kullanıcıya sorulacak (kart değil; manipülasyon değil)

**Altyapı notu 1 — Dinamik dolgu (`run_classification.py --pad_to_max_length False`).** Rakip betiğin kendi bayrağı, kod
değişmez; fp16'da `DataCollatorWithPadding(pad_to_multiple_of=8)` devreye girer.
- *Getiri:* token'ların %58.7'si dolgu. `group_by_length` olmadan batch başına en uzun örneğe göre dolgu yapılır; tahmini eğitim
  hızlanması 1.3–1.5× (ölçülmedi; K3.5'in 2.4× tavanı gruplamalı teorik üst sınır). Tasarruf: H01 eğitimi yaklaşık −1.2 sa,
  H03 eğitimi yaklaşık −2.3 sa. Saldırı süresi değişmez; saldırı CPU ağırlıklı ve Y4 ile 128'e dolduruluyor.
- *Risk:* Dikkat maskesi sayesinde matematiksel olarak eşdeğer, örnek sırası da değişmiyor. Ancak fp16 sayısal yolu farklı ve
  baseline `max_length` dolgusuyla eğitildi. Adil kıyas için **eşdeğerlik kanıtı** gerekir: baseline s0'ı dinamik dolguyla
  yeniden eğitip |Δval_acc| ≤ 0.3 ve |ΔAuA| ≤ 4 puan göstermek. Maliyeti yaklaşık 1.3 sa, net kazanç yaklaşık 2 sa. Daha güçlü
  seçenek olan `--group_by_length` (yaklaşık 2×) batch bileşimini değiştirir; baseline'ın 3 seed'inin yeniden koşulmasını
  gerektirir (yaklaşık 3.3 sa) ve kazancı siler.
- *Öneri:* **Şimdilik hayır.** Plan, aşağıdaki not 2 ile sığıyor. Yalnız kullanıcı RoBERTa veya ablasyonlara yer açmak isterse
  ve eşdeğerlik koşumuna razıysa evet.

**Altyapı notu 2 — Saldırıları 2 GPU'ya bölmek** (iki süreç, `CUDA_VISIBLE_DEVICES=0/1`, örnek idx kümesi ayrık ikiye bölünür).
- *Getiri:* Kaggle 2×T4 + 4 vCPU. Saldırı CPU ağırlıklı (USE CPU'da, POS); iki süreçle duvar saatinin yaklaşık 0.55–0.65 katı
  bekleniyor (ölçülmedi). Kaggle kotası duvar saatiyle sayıldığından tasarruf yaklaşık 1.5–2.5 sa (H01 üretimi + tüm 1 000'lik
  saldırılar).
- *Risk:* Düşük. TextFooler'ın `delete`-WIR + greedy araması ve USE belirlenimci; sonuçlar örnek başına aynı olmalı. **Doğrulama:**
  baseline s0 checkpoint'iyle 50 örnek parçalı koşulur ve `saldiri_sonuclari.jsonl`'daki K3 sonuçlarıyla örnek örnek
  karşılaştırılır (sonuç türü + saldırılmış metin aynı olmalı); yaklaşık 0.05 sa. Tutmazsa vazgeçilir. RAM: iki süreçte USE +
  gömmeler yaklaşık 2 × 3 GB.
- *Öneri:* **Evet** (doğrulamadan sonra). Bütçe planının en kötü durumunu 25 sa'in altına indiren kalem bu.

## 7. Kullanıcıya sorulacak açık kararlar (tur 1 onayıyla birlikte)
1. Tur 1 kapsamı: **H02 (Aşama A) + H01** onayı. H03 tur 2'de, §3'teki bütçe koşuluyla.
2. Altyapı notu 2 (saldırı parçalama): evet/hayır. Altyapı notu 1 (dinamik dolgu): öneri "hayır".
3. Bütçe en kötü duruma giderse öncelik: **H02 Aşama B** (ensemble için M5 uyumlu kanıt, yaklaşık 1.8 sa) mı, **H03 FreeLB**
   (ikinci AT ailesi, yaklaşık 9.6 sa) mi? Öneri: H03. Ensemble iddiası Aşama A'nın örnek-bootstrap'ıyla "kanıt düzeyi sınırlı"
   olarak yazılabilir.
4. H01 veya H03 BELİRSİZ çıkarsa (Δ, MDE₃'ün altında ama pozitif) 5 seed'e çıkmak (yaklaşık 7–8 sa) bütçeyi aşar. Kabul mü,
   yoksa "3 seed'le tespit edilemedi" diye mi raporlanır? Öneri: raporla.
5. K5'teki transfer saldırısı (PWWS-500) ve test'te TF-AuA (1 000) bir **değerlendirme eki**. Seçim için kullanılmaz ve onayla
   K5'e yazılır.
6. Ön koşul: K3 Kaggle defter sürümünün (baseline checkpoint'leri) silinmemiş olması. H01 üretimi (s0) ve H02 buna bağlı.

## 8. Kapanmış kartlar
(yok — ilk tur)
