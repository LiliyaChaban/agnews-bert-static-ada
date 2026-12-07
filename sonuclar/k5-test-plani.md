# K5 Test Protokolü — ÖNERİ (kullanıcı onayına sunulacak; henüz koşum yok, test kilitli)

*deney-tahlilci · 2026-10-25. Dayanak: `tahlil-tur1.md`, `tahlil-tur2.md` (+ `-sayilar.json`), `H01/H02/H03(-sonuc).md`,
`SIRALAMA.md` §3–4, `orkestrasyon_durumu.md` (2026-10-15 onayı: "K5: test TF-AuA 1000 + PWWS-500 transfer, rezerv 4.5 sa"),
`rakip/KURULUM.md`, `notlar/literatur-cipa.md` §3, §5. Süreler ölçülmüş val koşumlarından alındı (`tahlil-tur2-sayilar.json` →
`sure_olcum`, `PWWS.sure_sn`). Bu belge onaylandıktan sonra hash'lenir (§6) ve test açılışından önce değiştirilmez.*

## 0. Özet
- **Kazanan aday:** H01 (statik TF-ADA %10). Lider değişmedi: val TF-AuA 0.442 (+28.4), PWWS 0.617 (+26.1), temiz bedel yok.
- **Zorunlu paket:** baseline × 3 seed + H01 × 3 seed. Her biri için:
  - temiz test (7 600 + temiz 7 550 alt kümesi),
  - test TF-1000 uyarlamalı,
  - test PWWS-500 uyarlamalı.
  
  Maliyet ≈2.4 GPU-sa.
- **Önerilen ek paket:** H02 ens3 (≈0.45 sa) + H03 × 3 (≈1.05 sa) + B s0 TF transfer satırı (≈0.05 sa). Makale tablosunun
  tamamı ≈3.9 sa, rezerv 4.5'in içinde. Serbest 2.0 sa tampon olarak kalır.
- **Birincil test kararı:** H01 − baseline test TF-AuA, 3 seed eşleştirilmiş. Kuralın tamamı §5'te.

---

## 1. Hangi modeller testte koşulmalı

| Model | Checkpoint (Kaggle çıktısı) | Test işi | Neden | Durum |
|---|---|---|---|---|
| baseline s0, s1, s2 | K3 oturum 2 (`--model-sakla 1`) | temiz 7600/7550 + TF-1000 + PWWS-500 | Ebeveyn; replikasyonun test satırı (lit 94.43–95.14) | **Zorunlu** |
| H01 s0, s1, s2 | Oturum B (`--model-sakla 1`) | aynı | Kazanan aday | **Zorunlu** |
| H02 ens3 (baseline s0+s1+s2) | baseline ckpt'leri | temiz: baseline test logitlerinin ortalaması (CPU, 0 GPU); TF-1000 ensemble'a uyarlamalı; PWWS-500 ensemble'a uyarlamalı (isteğe bağlı) | Makaledeki protokol bulgusu (uyarlamalı vs transfer, +50.7) test'te de görülsün; ensemble satırı tabloda | Önerilir |
| H03 s0, s1, s2 | Oturum C (s0), D (s1, s2) (`--model-sakla 1`) | temiz + TF-1000 (+ PWWS-500) | "İki AT ailesi" satırı; negatif sonucun test'te de raporlanması (seçim val'de yapıldı, test satırı yalnız rapor) | Önerilir |
| B s0 TF transferi → tüm modeller | B s0'ın test TF çıktıları | ileri geçiş (yeni saldırı yok) | Transfer − uyarlamalı farkının test'te ölçümü (H01 +46, H02 +51 val) | Önerilir (≈0) |

**Ön koşul:** üç Kaggle defter sürümünün (K3 oturum 2, Oturum B, C+D) checkpoint'leri silinmemiş olmalı. Her checkpoint yüklenirken
`ckpt_metrics_sha_ayni=1` (PWWS ölçümündeki denetim) ve val_accuracy yeniden hesabı ±0.0005 içinde olmalı.

**Kural:** H02 ve H03 test'e girmesi seçim değildir. Kararları val'de verildi (ÖLDÜR). Test satırları "seçilmemiş karşılaştırma
satırı" olarak işaretlenir. Test sonucu ne olursa olsun bu kararlar değişmez.

---

## 2. Örnek kümeleri

### 2.1 Temiz doğruluk
- **Tam test 7 600** (literatürle kıyas için birincil temiz satır) ve **temiz-test 7 550** alt kümesi. Alt küme
  `data/splits/ag_news_test_temiz_idx.json`, sha256 `6cf6f5d8…`, 50 kopya/yakın-kopya çıkarılmış, sınıf dağılımı 1887/1894/1883/1886.
- `rakip_kos.test_degerlendir` ikisini de zaten hesaplıyor (`test_accuracy`, `test_accuracy_temiz7550`). **Ama** o yol eğitimin
  sonunda çağrılıyor. K5 için checkpoint'ten yalnız değerlendirme yapan bir giriş noktası gerekiyor (§7 kod işi).
- Raporlanacaklar: acc, macro-F1, ECE/NLL, sınıf başına acc, McNemar (B vs H01, seed başına).

### 2.2 Test saldırı alt kümesi (önceden kaydedilir)
**Önerilen tasarım (A, test dosyasına hiç dokunmadan üretilebilir):**
- Kaynak: `ag_news_test_temiz_idx.json` → `test_idx` (7 550 indis; yalnız indis, metin ve etiket yok).
- `rng = numpy.random.default_rng(2026)`; `perm = rng.permutation(sorted(test_idx))`; `idx = perm[:1000]`.
- PWWS-500 = `idx[:500]` (val'deki önek kuralıyla aynı).
- Dosya: `data/splits/ag_news_test_saldiri1000_seed2026.json`. Alanlar: `idx`, `idx_sha256_sirali`, `idx_sha256_sira`, kaynak dosya
  sha256'sı, yöntem metni, numpy sürümü.
- **Test metnine veya etiketine bakmadan üretilebilir mi? Evet.** Yalnız indis dosyasını okur.
- Bedeli: sınıf dengesi garanti değil. Beklenen 250 ± 14 / sınıf (binom sd). Sınıf sayıları açılıştan sonra raporlanır. Literatür
  protokolü (Jin 2020, Li 2021: "test'ten rastgele 1 000") zaten katmanlamasız olduğundan bu seçenek literatüre daha yakın.
- Kaynak 7 600 yerine 7 550: sızıntılı 50 örnek saldırı alt kümesine hiç girmez. Böylece "sızıntısız AuA" ayrı satır gerektirmez.
  Protokol farkı olarak KURULUM'a yazılır (P11'in test karşılığı).

**Alternatif (B, val ile birebir aynı tasarım):** sınıf-katmanlı 250/sınıf ve round-robin sıra. Bunun için test parquet'inin
**yalnız `label` sütunu** okunmalı. Etiket dağılımı manifestte zaten biliniyor (1 900/sınıf) ve model çıktısı içermediği için
karar bilgisi sızdırmaz. Yine de "test kilitli" kuralına teknik bir dokunuştur. Kilit açma kaydının ilk adımı olarak yapılmalı ve
beyan edilmeli. **Öneri: A.** Dosya onaydan hemen sonra, kilit açılmadan önce üretilir ve hash'lenir. Bu, ön-kaydı en güçlü
kılan seçenek.

---

## 3. Saldırı protokolü: PWWS uyarlamalı mı, transfer mi?
2026-10-15 onayında "PWWS-500 **transfer**" yazıyor. Val'de (tur 2) PWWS **uyarlamalı** koşuldu: her model kendisine saldırıldı.
**Öneri: test'te PWWS uyarlamalı.** Onaydaki "transfer" kelimesi bu bağlamda "**çapraz-tarif** transferi" (TF ile eğitilmiş
modelin PWWS'ye genellenmesi) olarak okunmalı. Gerekçeler:
1. **Val ↔ test tutarlılığı.** Val'de raporlanan +26.1 uyarlamalı. Test'te transfer koşmak val→test düşüşünü protokol farkıyla
   karıştırır.
2. **Ölçülmüş abartı.** Transfer okuması val'de dayanıklılığı H01 için +46.1, baseline için +38.4, H02 için +50.7 puan şişirdi
   (`tahlil-tur2` §3.3). Transfer ana metrik olursa makalenin kendi protokol bulgusuyla çelişir.
3. **Literatür.** Li 2021 ve Hoang 2024 her savunmayı kendisine uyarlanmış saldırıyla ölçüyor (lit-çıpa §3).
4. **Maliyet farkı yok.** PWWS-500 uyarlamalı model başına ≈300 s.

Transfer bilgisi kaybolmaz. B s0'ın test TF metinleri tüm modellere ileri geçişle verilir (§1 son satır, ≈0 maliyet) ve ayrı bir
"transfer" sütunu olur. **Kullanıcı teyidi gerekiyor (soru 2).**

Saldırı ayarları val ile birebir aynı kalır: TA 0.3.10, `TextFoolerJin2019` ve `PWWSRen2019`, ρmax yok, fp16, model batch 64,
max_len 128, 2-GPU bölme. Bölme eşdeğerliği oturum başında 50 **val** örneğiyle yeniden doğrulanır (`bolme_esdegerlik`).

---

## 4. Maliyet (ölçülmüş val sürelerinden; Kaggle 2×T4)

| İş | Model başı süre (ölçüm) | Adet | GPU-sa |
|---|---|---|---|
| Kurulum + ısınma + duman (val 20 örnek; test değil) + bölme eşdeğerliği (50 val) | — | 1 | 0.30 |
| Temiz test 7 600 (ileri geçiş) + ckpt yükleme ve doğrulama | ≈2–3 dk (tahmin; val 6 000 çıkarımı ile aynı ölçek) | 9 | 0.40 |
| TF-1000 uyarlamalı, 2-GPU bölme | 588–779 s (H01/H03 ölçümü; bölmesiz baseline 989–1 080 s) → 780 s alındı | 9 | 1.95 |
| PWWS-500 uyarlamalı | 278–303 s | 9 | 0.76 |
| H02 ens3 TF-1000 uyarlamalı | 1 127 s (val ölçümü) | 1 | 0.31 |
| H02 ens3 PWWS-500 (isteğe bağlı) | ≈500 s (tahmin: TF'deki ens/tekil oranı ×1.7) | 1 | 0.14 |
| B s0 TF transferi → 8 model (ileri geçiş) | < 1 dk | 1 | 0.05 |
| **Toplam (tam paket)** | | | **≈3.9** |
| Yalnız zorunlu (baseline + H01, 6 model) | 0.30 + 6 × (0.045 + 0.217 + 0.084) | | **≈2.4** |

- **Sığma:** tam paket ≈3.9 sa ≤ rezerv 4.5. Payla birlikte (serbest 2.0) kalan ≈2.6 sa yeniden koşum tamponu.
- **Kesinti sırası** (aşım olursa): önce H03 PWWS, sonra H02 PWWS, sonra H03 TF.
- **Kaggle 12 sa sınırı:** tek oturuma sığıyor.
- Tahmindeki belirsizlik: temiz test ve kurulum kalemleri ölçülmedi. Test metinlerinin uzunluk dağılımı val ile aynı ölçekte
  (manifest; %0.67 kesme). TF süresi uzunlukla ölçeklenir.

---

## 5. Ön-kayıtlı karar kuralı (test)

**Birincil test metriği:** `test_aua_textfooler`. Tanım: §2.2'deki 1 000 test örneği, uyarlamalı, ρmax yok (val birincil metriğiyle
aynı). Karşılaştırma H01 − baseline, aynı seed {0,1,2}, eşleştirilmiş.

| # | Koşul (val TUT kuralının test karşılığı + D2) | Ölçüm |
|---|---|---|
| G1 | ort ΔAuA_test ≥ **+8.9 puan** (MDE₃; H01 TUT eşiği) **ve** eşleştirilmiş t (n=3) **p < 0.05** | Val'de "veya" vardı. Test'te D2 gereği ("anlamlı" = p < 0.05 **ve** pratik marj) **ve** kullanılır |
| G2 | Örnek-bootstrap (seed ortalaması, B=10 000, rng 2026) GA95 alt sınırı > 0 | `tahlil_tur1/2.py` ile aynı yöntem |
| G3 | Temiz bedel: Δtest_acc (7 600) ≥ **−1.0 puan** ve Δtest_acc_temiz7550 ≥ −1.0 | H01 kart kuralı (b) |
| G4 | **Artefaktsız** alt kümede (§2.2'nin 1 000'i içinde, `tahlil_tur1.artefakt` regex'i; test metni açılıştan sonra okunur) ΔAuA ≥ 0.5 × genel Δ | H01 TUT koşulu |
| G5 | Kırmızı bayrak yok: H01 test AuA ≤ 0.60, Δ ≤ +35, test_acc ≤ 0.956, Δacc ≤ +0.8 | Aşılırsa İNCELE: GEÇTİ verilmez, teşhis yapılır, test yeniden açılmaz |

- **A (GEÇTİ):** G1–G5'in hepsi sağlanır.
- **B (GEÇEMEDİ, anlaşıldı):** G1 veya G2 tutmaz ve G5 temiz. Mekanizma analizi val→test düşüşüyle birlikte yazılır.
- **G3 tutmazsa:** ödünleşim olarak B'ye gider, A verilmez.
- **G4 tutmazsa:** İNCELE, kazancın kaynağı artefakt bileşimi olabilir.

**İkincil (karar kapısı değil, ön-kayıtlı raporlama; sonuç ne olursa olsun yazılır):**
- **S1 PWWS-500 test:** ΔAuA, p, bootstrap GA. **Oran** PWWS-Δ / TF-Δ, aynı 500 örnekte (val 0.93 [0.81, 1.06]).
  - "İki tarifte dayanıklılık" cümlesi yalnız PWWS Δ > 0, p < 0.05 ve GA alt sınırı > 0 ise kurulur.
  - Aksi hâlde iddia TF ile sınırlanır.
- **S2 Post-hoc ρmax 0.3 / 0.2:** TF ve PWWS için aynı kayıtlardan, CPU'da (`aua_cap`). Birincil metrik değişmez; tabloda "post-hoc
  duyarlılık" başlığıyla, birincilin yanında. Val değerleri: TF ρ0.3 +19.8, ρ0.2 +14.2; PWWS ρ0.3 +20.9.
- **S3 val → test düşüşü:** ΔAuA_val (+28.4 TF / +26.1 PWWS) ile ΔAuA_test kıyaslanır. Test Δ'sı val Δ'sının yarısının altındaysa
  bu, "val seçim yanlılığı veya dağılım farkı" bayrağıdır. Tartışmaya girer, kararı değiştirmez. Seçim yalnız 2 aday arasında
  yapıldığından büyük bir seçim yanlılığı beklenmiyor.
- **S4 Diğer satırlar:**
  - sınıf başına AuA (Sci/Tech iddiası);
  - HTML/ajans alt kümeleri;
  - ASR, sorgu, değişen kelime;
  - transfer sütunu (B s0 → hepsi);
  - H02 uyarlamalı − transfer farkı;
  - H03 satırı;
  - replikasyon test satırı: baseline test_acc ve literatür aralığı 94.43–95.14. Bu satır bilgi amaçlıdır; replikasyon kapısı val'de
    YEŞİL verdi ve yeniden açılmaz.

---

## 6. Tek kez açma prosedürü
1. **Ön-kayıt (açılıştan önce, sırayla):**
   - (a) Kullanıcı bu planı onaylar. Seçenek kararları §8'e işlenir.
   - (b) §2.2 dosyası üretilir (yalnız indis).
   - (c) `kuyruk/k5-test.beklenti.json` yazılır. İçerik: aralıklar yalnız **mekanik** olur (sonlu, n'ler, temiz uyum 1.0, ckpt sha
     eşleşmesi, süre). Sonuç beklentisi koyulmaz, çünkü test sonucuna göre kuyruk durdurulmamalı.
   - (d) `sonuclar/K5-ONKAYIT.sha256` dosyası yazılır. Kapsamı: bu plan, saldırı alt küme dosyası, beklenti json'u, K5 betikleri,
     `ws_kod.zip` içerik özeti.
   - (e) Şef `sha256sum -c` ile denetler. Hepsinin mtime'ı ilk test koşumunun `baslangic`'ından önce olmalı.
2. **Kilit açma kaydı:** `sonuclar/test-kilit-acma.md`. İçerik:
   - tarih/saat (UTC), açan (şef + öğrenci oturumu), Kaggle oturum kimliği;
   - test parquet sha256 `71de87ec…` (kod zaten denetliyor);
   - K5-ONKAYIT hash'leri;
   - koşulacak run listesi ve checkpoint kaynakları;
   - "bu andan sonra arama yok" beyanı.
   
   Kod tarafı mevcut: yalnız `--test-kilidi-ac` + `-test` son ekli varyant ile açılır. Sonuçlar `test_kilitli.json` dosyasına ve
   `-test` koşumlarının `metrics.json`'una `test_*` olarak yazılır.
3. **Tek oturum, tek kuyruk:** `k5-test`.
   - Kademeli değil. Duman yalnız **val** örnekleriyle aynı kod yolunda (§7) koşar. Test kısmı tek aşamada koşar.
   - Teknik çöküşte (rc≠0, OOM, Kaggle kesintisi) **aynı komut aynı ayarla** yeniden koşulabilir. Yeniden koşum ve nedeni kayda
     yazılır. Bu "ikinci bakış" sayılmaz, çünkü değişen bir şey yok.
   - Herhangi bir ayar değişikliği (saldırı, örnek, ckpt) ikinci açılıştır ve makalede beyan edilir (D1).
4. **Kapanış:**
   - `leaderboard.py` val ve test için ayrı ayrı koşulur.
   - `scripts/tahlil_k5.py` §5 kurallarını uygular (CPU).
   - `karar.md` yazılır, kullanıcı çıkışı seçer.
   - Test sonuçları görüldükten sonra val tarafında yeni kart açılırsa bu "test görüldükten sonra" diye etiketlenir.

---

## 7. Kod işi (deney-yurutucu; açılıştan önce, CPU dumanıyla)
- `scripts/k5_test_olc.py`: checkpoint'ten yalnız değerlendirme yapar.
  - `--bolum {val,test}`. Test yalnız `--test-kilidi-ac` ve `-test` varyantıyla açılır.
  - İçerik: temiz acc (7600/7550), TF-1000, PWWS-500, transfer. Saldırı kodu olarak `saldiri_degerlendir.py` ve `pwws_olc.py`'nin
    fonksiyonları yeniden kullanılır; alt küme dosyası parametre olur.
- **Yol sağlaması test açmadan yapılır.** `--bolum val` ile aynı betik:
  - val_accuracy'yi ±0.0005 içinde,
  - val TF kayıtlarının ilk 50'sini örnek örnek (sonuç türü + saldırılmış metin),
  - PWWS kayıtlarının ilk 50'sini aynı biçimde
  
  yeniden üretmeli. Tutmazsa test açılmaz.
- H02 için: test logit ortalaması CPU'da; ensemble saldırısı mevcut `ens_saldiri.py`'nin alt küme parametreli hâli.

---

## 8. Ablasyon tablosunun durumu ve sınırlılıklar
| Satır | Durum | Makalede |
|---|---|---|
| baseline (= H01 − ADA) | Var (3 seed, val + test) | Ablasyonun tek satırı. Zincir tek adımlı olduğu için "her değişikliği geri al" kuralı baseline ile karşılanıyor |
| ADA oranı (%5 / %20 / %50) | **Yok** (≈5.5 sa, %20+ yeni üretim) | **Sınırlılık:** "tek oran (%10, train'in %8.2'si); doz-yanıt ölçülmedi" |
| Mekanizma kontrolü (eşleştirilmiş rastgele counter-fitted ikame) | **Yok** (≈5.4 sa) | **Sınırlılık:** "kazancın adversaryal seçimden mi, ek/çeşitlendirilmiş veriden mi geldiği ayrıştırılmadı". Bu en önemli eksik; hakem sorusu olarak beklenmeli |
| ADA üretim varyansı (ikinci üretim, s1'e karşı) | **Yok** | **Sınırlılık:** seed std'si (0.32) üretim varyansını içermiyor; B s0 transferi H01 için kaynak-içi |
| Saldırı ailesi genişliği (TextBugger, BERT-Attack) | **Yok** | **Sınırlılık:** "yalnız kelime-ikame ailesi (TF, PWWS)" |
| H03 K=1 / K=5 | Düştü (kart ÖLDÜ) | Başarısız denemeler tablosunda "K ve epoch ayrıştırılmadı" notu |

Bütçe kalanı (tam paketten sonra ≈2.6 sa) bu ablasyonların hiçbirini 3 seed'le karşılamıyor. n<3 koşum makaleye giremez (M5).
**Öneri:** dördü de sınırlılık olarak yazılır. Ablasyon tablosu dürüstçe "baseline / H01" olarak kalır. H02 ve H03 kardeş dal
olarak aynı tabloda verilir.

**ρmax duyarlılığının test raporundaki yeri:**
- Ana tablo birincil, ön-kayıtlı (ρmax'sız) AuA'yı verir.
- Hemen yanında (veya alt tabloda) "post-hoc ρmax 0.3 / 0.2" sütunları yer alır, TF ve PWWS için, aynı kayıtlardan CPU'da hesaplanır.
- Tablo notu: "ρmax okuması post-hoc'tur; TextFooler açgözlü araması tek yönlü olduğundan değişen/kelime > ρ olan başarılı
  saldırılar ρmax kısıtı altında başarısız sayılır. TextAttack `MaxModificationRate` ile yuvarlama ayrıntısı dışında eşdeğerdir;
  Li 2021 protokolünün birebir yeniden üretimi değildir."
- Literatür kıyası (Li ADA +19.5, FreeLB +12.5) yalnız ρ0.3 sütunuyla yapılır.

---

## 9. Üç-çıkış ön değerlendirmesi (yalnız val'e dayanır; karar değil)

**(a) GEÇTİ — iyileştirme makalesi: olasılık yüksek.**
- G1 için test Δ'sının +28.4'ten +8.9'un altına, yani %69'dan fazla düşmesi gerekir.
- Val'de seed Δ'ları +25.9…+29.8, bootstrap [+26.2, +30.6]. İkinci tarifte de +26.1 ölçüldü. Val ile test aynı dağılımdan (AG
  resmî train/test).
- Başlıca risk G5. Test AuA'sı val'den farklı bir ölçekte çıkabilir: literatürde aynı adla 12.5 / 19.1 / 36.8.
- İkinci risk n=3'te p < 0.05'in seed tutarlılığı istemesi. Val'de seed fark std'si 2.2 puan ve p 0.002 idi.
- Sayısal bir olasılık vermiyorum, çünkü kaynaklı bir val→test aktarım modeli yok.

Kapsam ve tez taslağı (A): "AG News'te BERT-base için baseline s0'a karşı bir kez üretilmiş TextFooler örnekleriyle (%8.2 ek veri)
yapılan statik veri artırması, uyarlamalı TextFooler ve PWWS altında doğruluğu ≈26–28 puan artırır, temiz doğruluk ve kalibrasyon
bedeli yoktur. Buna karşılık 3-seed ensemble ve tek-adımlı FreeLB, aynı bütçede ölçülebilir kazanç vermez. Transfer
değerlendirmesi ensemble ve ADA dayanıklılığını 38–51 puan abartır." Katkılar:
1. H01 sağlamlık kazancı: iki tarif, artefaktsız alt küme, ρmax duyarlılığıyla.
2. Değerlendirme-protokolü bulgusu (H02 +50.7, H01 +46.1, baseline +38.4 transfer şişmesi): uyarlamalı vs transfer.
3. Negatif sonuçlar: H02 ensemble (−1.4) ve H03 FreeLB K=2 (+2.4, seed varyansı ölçeğinde). Başarısız denemeler tablosu, maliyet
   satırlarıyla (×3 çıkarım, ×1.97 eğitim).
4. Replikasyon + hata analizi: Sci/Tech'in iki tarifte de en az kazanan sınıf olması; ağır pertürbasyon payı.

Zayıf noktalar (sınırlılık): mekanizma kontrolü ve ADA oranı yok; tek ADA üretimi; tek backbone; yalnız kelime-ikame saldırıları;
insan geçerlilik değerlendirmesi yok. Hedef (workshop / SCI-E) için bu kapsam makul. Q1 iddiası için mekanizma kontrolü eksikliği
bir risk.

**(b) GEÇEMEDİ-ANLAŞILDI:** ancak test'te G1/G2 çökerse olur. Olası nedenler val→test dağılım farkı veya saldırı alt kümesi
duyarlılığıdır. Bu durumda bile protokol bulgusu (uyarlamalı vs transfer) ve negatif sonuçlar bir analiz makalesi taşır.

**(c) TEKRARLANAMADI:** düşük olasılık. Replikasyon val-proxy'de YEŞİL. Test satırı literatür aralığının dışına düşerse (< 94.43
veya > 95.14) protokol farkı (114k eğitim, max_len 128) tartışılır, ama çıkışı tek başına C'ye çevirmez.

---

## 10. Kullanıcıya sorulacak kararlar
1. **Model kapsamı:** (i) yalnız zorunlu paket (baseline + H01, ≈2.4 sa), (ii) + H02 (≈2.9), (iii) tam paket + H03 (≈3.9;
   **öneri**).
2. **PWWS test protokolü:** uyarlamalı (**öneri**; val ile tutarlı) ve ayrı transfer sütunu. Onaydaki "transfer" kelimesinin
   "çapraz-tarif" anlamında okunması teyit edilsin.
3. **Test saldırı alt kümesi:** A = temiz 7 550'den yalnız indisle rastgele 1 000, test dosyasına dokunmadan, şimdi üretilir
   (**öneri**). B = sınıf-katmanlı; açılışta test `label` sütununun okunmasını gerektirir.
4. **Karar kuralı:** G1'de "ve" (D2) kullanılması onayı. Val TUT kuralında "veya" vardı.
5. **Serbest 2 sa:** K5 tamponu (**öneri**) mi, yoksa H01-ens3 val kartı (≈0.8 sa, beklenen Δ ≈ 0) mı?
6. **Sınırlılıklar:** mekanizma kontrolü ve ADA oranı ablasyonu bütçe dışında; makalede sınırlılık olarak yazılması kabul mü?
   Kabul edilmezse ek bütçe gerekir (≈5.4 sa).
