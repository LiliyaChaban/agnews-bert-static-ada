# Tur 1 Tahlili (K4c) — AG News / BERT-base: H01 (statik TF-ADA %10) + H02 (3-seed ensemble, uyarlamalı)

*deney-tahlilci · mod 2 (tur tahlili) · 2026-10-17. Girdiler: `leaderboard-tur1-{aua,acc,aua-artefaktsiz}.md`,
`beklenti-tur1-*-asama3.md` (üç kuyrukta 0 ihlal), `hata-analizi*.csv`, kartlar `H01.md` ve `H02.md` (ONKAYIT sha256 4/4 OK),
koşum çıktıları. Bağımsız yeniden hesap: `scripts/tahlil_tur1.py` (CPU, saniyeler; yalnız `saldiri_sonuclari.jsonl`,
`preds_val.npz`, `metrics.json` ve train parquet; **test açılmadı**). Sayıların tamamı `sonuclar/tahlil-tur1-sayilar.json`'da.
Kart Sonuçları `hipotezler/H01-sonuc.md` ve `H02-sonuc.md` dosyalarında: ONKAYIT hash'i kartın tamamını kapsıyor, kartlara
dokunulmadı.*

## 0. Tur özeti

| Kart | Koşum (n) | Birincil: val_aua_textfooler | Δ vs ebeveyn (puan) | p / GA95 | val_acc (Δ) | Artefaktsız AuA (Δ) | Bayrak | Öneri |
|---|---|---|---|---|---|---|---|---|
| baseline | 3 | 0.158 ± 0.020 (.150/.143/.181) | — | — | 0.9506 ± 0.0012 | 0.154 | — | ebeveyn |
| **H01** ADA-TF %10 | 3 | **0.4423 ± 0.0032** (.446/.441/.440) | **+28.43** | t p=0.0020; bootstrap [+26.2, +30.6] | 0.9509 (+0.04, p=.655) | 0.432 (+27.8) | 0 kural bayrağı; 4 sarı uyarı (§2.4) | **TUT** |
| **H02** ens3 uyarlamalı | 1 ensemble (3 üye) | 0.144 | **−1.4** | bootstrap [−2.9, +0.07] | 0.95217 (+0.17, bilinen) | 0.131 (−2.3) | 0 | **ÖLDÜR** (ön-kayıtlı) |

Doğrulama: şefin bütün sayıları bağımsız hesapla **eşleşti** (§4). Tek nüans: "ortalama sorgu ≈435"in artışı büyük ölçüde
bileşimden geliyor. Daha çok başarısız saldırı var ve her biri ≈580 sorgu harcıyor. Yalnız başarılı saldırılarda artış
277 → 309 (×1.12).

---

## 1. Kırmızı bayrak taraması (deney-tahlilci Mod 2 §2)

| Bayrak | H01 | H02 |
|---|---|---|
| Δ > "görülmemiş" eşiği | Hayır: +28.4 < +35, AuA 0.442 < 0.60; val_acc 0.951 < 0.956, Δacc +0.04 < +0.8 | Hayır: −1.4 < +15, 0.144 < 0.35 |
| Ebeveynle bit-bit aynı | Hayır: 305/308/277 örnek baseline'da düşüp H01'de sağ kalıyor | Hayır: ens–tekil aynı-sonuç oranı 0.076–0.091 (kayıtlı); ens AuA farklı |
| n < 3 | Hayır (3 seed) | Kart tasarımı gereği tek ensemble. Karşılaştırma örnek-bootstrap ile; Aşama B kural gereği koşulmadı |
| İkincil metrikte gizli bedel | Yok: ECE 0.0275 = 0.0275, NLL +0.001, eğitim süresi ×1.046 (≤1.15). ADA üretimi tek seferlik 1.87 sa duvar saati, maliyet tablosuna girer | 3× çıkarım/parametre (M7 satırı zorunlu) |
| Beklentinin tersi, mekanizma yok | Yön beklenen; büyüklük bandın üstünde → §2.4 teşhisi | Yön bandın biraz altında; mekanizma var (ortak kırılgan yön, He 2017) → ÖLDÜR, İNCELE değil |
| Doygun benchmark'ta gürültü içi Δ | Değil (AuA ekseni doygun değil) | Evet, gürültü içinde → etkisiz |

Kural bayrağı sayısı: **0**. Sarı uyarı (TUT'u kaldırmayan, makaleye giden): H01'de 4 (§2.4).

---

## 2. H01 — Statik çevrimdışı TextFooler ADA (%10)

### 2.1 S — Sonuç (ölçüm okuması)
- **Birincil:** AuA 0.4423 ± 0.0032. Seed Δ'ları +29.6 / +29.8 / +25.9; ortalama **+28.43** (std 2.2), eşleştirilmiş t p = 0.00198.
  Örnek düzeyinde bootstrap (3 seed ortalaması, B=10 000) GA95 [+26.2, +30.6]. Seed başına GA'lar [+26.7, +32.6] /
  [+26.9, +32.8] / [+23.0, +28.9]. McNemar p < 1e-60 (üç seed).
- **Bedel:** val_acc 0.9509 ± 0.0020, Δ +0.04 (p = 0.655). Saldırı alt kümesinde temiz doğru oranı 0.944 / 0.951 / 0.949
  (baseline 0.947 / 0.950 / 0.940). Atlanan sayısı 56/49/51 (baseline 53/50/60).
- **Artefakt (Z6):** artefaktsız 0.4306 / 0.4331 / 0.4331, Δ **+27.8** (genel Δ'nın 0.98 katı ≥ 0.5×). HTML (45) 0.71–0.78
  (baseline 0.51–0.56). Ajans (163) 0.38–0.45 (baseline 0.04–0.10). Kazanç kaynak-şablon artefaktından gelmiyor; en büyük
  göreli kazanç ajans alt kümesinde.
- **Sızıntı:** sızıntısız AuA 0.4454 / 0.4404 / 0.4394 (1 örnek hariç; fark ≤ 0.1 puan). ADA kaynak ∩ val = 0,
  ∩ saldırı alt kümesi = 0. ADA kaynak metni = alt küme metni: 0. ADA adversaryal metni = alt küme metni: 0.
- **Kalibrasyon:** ECE 0.0269 / 0.0255 / 0.0302 (baseline 0.0216 / 0.0293 / 0.0316), p = 0.996. NLL 0.175 (0.174).
- **Saldırı istatistikleri (ortalama 3 seed; baseline parantezde):**
  - ASR 0.533 (0.833).
  - Başarılı saldırıda sorgu 309 (277), medyan 261–309 (235–262).
  - Başarısız saldırıda sorgu ≈581 (≈570); < 100 sorguyla biten başarısız saldırı **0**.
  - Değişen kelime %26.4 (%24.8), p = 0.057.
  - Tek kelimeyle kırılan örnek payı %5.8–8.4 (%6.4–7.1).
  - Hem B s0 hem H01 s0'ın kırdığı 481 örnekte değişen kelime 10.4 (7.8), sorgu 324 (231).
- **Sınıf ΔAuA (puan):** World **+30.9** (0.069 → 0.379), Sports +38.7, Business +22.0, Sci/Tech **+22.1**.
  Seed bazında Sci/Tech +20.8 / +28.4 / +17.2. Ön-kayıtlı iddia ("World ve Sci/Tech > 4 sınıf ortalaması +28.4"):
  **World tuttu, Sci/Tech tutmadı**. Business ve Sci/Tech (Z2 karışıklık çifti) en az kazanan sınıflar.
- **Kart beklentisi:** beklenti aşama 3 aralığı [0.20, 0.45] içinde ama üst uca yakın (0.4423). Beklenen ΔAuA bandı
  +8…+20'nin **üstünde** (+28.4); İNCELE eşiğinin (+35) altında.

### 2.2 D — Doğrulama (bu sonuç bir arıza olabilir mi?)

| Test | Ölçüm | Hüküm |
|---|---|---|
| Aynı 1 000 örnek, aynı sıra | 7 koşumun hepsinde idx dizisi = `ag_news_val_saldiri1000_seed2026.json` (assert) | Temiz |
| Saldırı gerçekten çalıştı mı? (kart İNCELE ilk kontrolü) | Başarılı saldırıda sorgu ebeveynin **1.12 katı** (şüphe eşiği < 0.5×). Başarısız saldırılar tam arama yapıyor (≈580 sorgu, baseline ile aynı). ASR'deki düşüş sorgu artışıyla birlikte geliyor. Saldırı 2-GPU bölmeli: `bolme_esdegerlik` (Oturum B) 50/50 tek-süreçle aynı | Temiz |
| Gradyan/skor maskeleme | TF gradyansız (WIR = delete); maskeleme yalnız olasılık doygunluğu yoluyla olabilir. Alt kümede marj medyanı H01 7.08–7.16, baseline 6.52–7.27. p_max medyanı 0.9987–0.9989 (0.9979–0.9990). float32'de p = 1.0'a doygun örnek **0** (iki model). ECE değişmedi | Maskeleme belirtisi yok |
| "Başarısız" ve "atlanan" ayrımı | Atlanan (temiz yanlış) 49–56, baseline 50–60 ile aynı ölçek. AuA artışı tamamen Failed sınıfında (446/441/440, baseline 150/143/181). Atlanan sayısı şişirilmiyor | Temiz |
| Monotonluk | Baseline'ın sağ kalan örneklerinin %90–94'ü H01'de de sağ. Ters geçiş (B sağ, H düştü) 9–18 örnek | Tutarlı bir "dayanıklılık eklenmesi" deseni |
| s0'a karşı üretilen ADA → s0 avantajı? | H01 s0 Δ +29.6, s1 +29.8, s2 +25.9 (s2'nin baseline'ı yüksek: 0.181). B s0'ın kırdığı örneklerde üç H01 seed'inin AuA'sı 0.383 / 0.376 / 0.375: **s0'a özgü kazanç yok**. H01 s0 ile B s0 sağ kalım Jaccard'ı 0.31 (s1: 0.29, s2: 0.36) | Temiz |
| Seed bağımsızlığı | H01 seed'leri arası sağ kalım Jaccard'ı 0.67–0.69 (baseline 0.40–0.48); 3/3 sağ kalım %31.2 (baseline %7.1). Seed std'si 0.32 puan (baseline 2.0) | Arıza değil, **paylaşılan ADA kümesinin** sonucu (§2.4-iv) |
| Leaderboard/metrics tutarlılığı | t p, Δ ve artefaktsız değerler `metrics.json` ile birebir; baseline artefaktsız 0.1540 = `hata-analizi-artefakt.csv` | Temiz |

### 2.3 I — İhtimal (bu büyüklük literatürde makul mü? Neden beklenti üstü?)
Çıpa: Li 2021 TextDefender Tablo 2, ADA Δ +19.5 (BERT-base AG; ρmax 0.3, K 50, USE 0.84; `notlar/literatur-cipa.md` §4).
Gözlenen +28.4 bunun 1.46 katı. Olası nedenler, ölçülen kanıtıyla:

1. **Protokol: ρmax yok (KURULUM P12). Ölçülen en güçlü açıklama bu.** TextFooler'ın açgözlü araması tek yönde ilerlediği
   için, değişen/kelime oranı ρ'yu aşan bir başarılı saldırı ρmax kısıtı altında başarısız olurdu. Bu post-hoc okuma, TextAttack
   `MaxModificationRate`'in yuvarlama ayrıntısı dışında eşdeğerdir:

   | post-hoc ρmax | baseline AuA | H01 AuA | Δ (puan) | p (n=3) |
   |---|---|---|---|---|
   | yok (birincil) | 0.158 | 0.442 | **+28.4** | 0.002 |
   | 0.5 | 0.199 | 0.478 | +27.9 | 0.004 |
   | 0.3 (Li 2021) | 0.455 | 0.653 | **+19.8** | 0.005 |
   | 0.2 | 0.606 | 0.748 | +14.2 | 0.004 |
   | 0.1 | 0.792 | 0.847 | +5.5 | 0.004 |

   Kazancın ≈8.6 puanı, %30'dan fazla kelime değiştiren saldırılardan geliyor: H01 bu saldırılara dayanıyor, baseline dayanmıyor.
   ρmax 0.3'te Δ Li'nin +19.5'iyle neredeyse aynı ve ön-kayıtlı bandın üst ucunda. **Uyarı:** ρmax 0.3'teki baseline AuA'mız
   (0.455), Li'nin 19.1'inden çok yüksek. Yani post-hoc kesme Li protokolünün birebir yeniden üretimi değil (sorgu bütçesi,
   sürüm ve kelime sayımı farkları; lit-çıpa §5.7: aynı adla 12.5 / 19.1 / 36.8). Bu tablo bir protokol duyarlılığı, çıpa değil.
2. **Aynı tarif ve aynı aday uzayı (tarife özgü kazanç).** Eğitim ve ölçüm aynı counter-fitted komşuluk, USE eşiği ve POS
   kısıtını kullanıyor. Ölçülen: H01'e karşı başarılı saldırıların (eski → yeni) ikamelerinin %49–51'i ADA'da da geçen çiftler
   (baseline'a karşı %54–59). Yeni kelimelerin %81–83'ü ADA sözlüğünde (baseline %83–85). Yorum: model yalnız ADA çiftlerini
   ezberlemiş değil, saldırgan hâlâ aynı uzaydan çiftler buluyor. Ama kazanç **aynı uzayda** ölçüldüğü için genel dayanıklılık
   olarak okunamaz. Ayrıştırma yalnız farklı aday uzaylı bir saldırıyla mümkün (PWWS: WordNet). lit-çıpa'daki açık not da bunu
   destekliyor: Li 2021'in ADA'sı TextDefender varsayılanında PWWS ile üretiliyor (`aug_attacker='pwws'`). Doğruysa Li'nin
   +19.5'i **çapraz tarif** (PWWS ile eğit, TF ile ölç), bizimki aynı tarif. Aynı tarifin daha büyük Δ vermesi beklenir.
3. **ADA oranı.** Eklenen 9 386 örnek = train'in %8.2'si. TextDefender varsayılanı 0.5. Oranın düşük olması Δ'yı küçültmeli,
   büyütmemeli; beklenti üstünü açıklamaz.
4. **Sızıntı / s0 / maskeleme:** §2.2'de üçü de ölçüldü ve dışlandı.
5. **Adversaryal metin kalitesi** (H01 s0'a karşı başarılı, rastgele 6 örnek, `tahlil-tur1-sayilar.json` → `ornekler`).
   Başarılı saldırıların çoğu anlam ve etiket korumuyor. Örnekler:
   - "Sun Microsystems … settle all claims in pending litigation" → "Sunbeam Microsystems … settled all **debts** in expecting
     **prosecutions**" (15/36 kelime). Business'a kayması etiket açısından tartışmalı.
   - "Chris DiMarco and Chris Riley … PGA Championship" → "Steph DiMarco and Kris Roberts … PGA Invitational … Ryder **Coupe**
     … concerts **Sabbath**" (32/89).
   - "U.S. Forces Advance Ahead of Falluja Assault" → "yu.seconds. Sil Growth Ahead of Falluja Abused" (13/41).

   Aynı örneklerde baseline'ı kırmak için de benzer biçimde bozuk metinler gerekiyor. H01'e karşı ise ortalama **1.33 kat daha
   çok** kelime değiştirmek gerekiyor (10.4'e karşı 7.8). Morris 2020 (lit-çıpa §5.7) gevşek kısıtların geçersiz
   adversaryaller ürettiğini bildiriyor. Burada da birincil AuA, geçersiz saldırıları da "başarılı" sayan karamsar bir ölçü.
   **Sonuç:** H01'in kazancı gerçek ve monoton. Ama mutlak büyüklüğü protokole (ρmax) ve tarife bağlı; "literatürün 1.5 katı"
   diye sunulamaz.

### 2.4 Karar: **TUT** (öneri) ve dört sarı uyarı
TUT koşullarının üçü de sağlandı (ΔAuA +28.4 ≥ +8.9 ve p = 0.002; Δacc +0.04 ≥ −1.0; artefaktsız Δ = 0.98× ≥ 0.5×).
İNCELE eşiği aşılmadı. Kural bayrağı yok. Makaleye giden uyarılar:
- **(i) Beklenti üstü ve ρmax duyarlı:** birincil +28.4, ρmax 0.3 okumasında +19.8. Makalede iki satır birlikte verilmeli.
  ρmax okuması **post-hoc bir duyarlılık analizi** olarak beyan edilir; ön-kayıtlı metrik değişmez.
- **(ii) Tarife özgüllük çözülmedi:** K5'te PWWS transferi zorunlu (§5).
- **(iii) Ön-kayıtlı sınıf iddiası kısmen yanlışlandı:** Sci/Tech +22.1 < +28.4. Business ve Sci/Tech'te (Z2) kazanç en düşük.
  Bu, "kısayol" mekanizmasının alan terimi ağırlıklı sınıflarda daha zayıf işlediğini düşündürüyor.
- **(iv) Seed varyansı eksik tahmin ediliyor:** üç seed tek bir ADA kümesini (s0'a karşı, TA `set_seed(0)`) paylaşıyor. Std 0.32
  ve p = 0.002 üretim varyansını içermiyor. Makalede "ADA tek üretim" beyan edilir. Bütçe kalırsa ikinci bir üretim (ör. s1'e
  karşı) bu varyansı ölçer.

---

## 3. H02 — 3-seed logit ensemble'ı, uyarlamalı TextFooler

### 3.1 S
Doğruluk denetimi geçti: 6 000 val acc 0.95217 (referansla fark 0), alt kümede tahmin uyumu 0.999. Uyarlamalı AuA **0.144**,
tekil ortalama 0.158 → **Δ −1.4 puan**. Bootstrap GA95 [−2.9, +0.07] (kuyruk). Bağımsız yeniden hesap [−2.83, +0.03]: aynı.
Artefaktsız AuA 0.131 (0.154). Dört sınıfın hepsinde Δ ≤ 0 (World −0.5, Sports −3.2, Business −0.7, Sci/Tech −1.2).
ASR 0.848, başarılı saldırıda sorgu 283 (≈ tekil, oran 1.005), değişen kelime %25.7. Transfer AuA 0.651 (0.528 / 0.704 / 0.721)
→ transfer − uyarlamalı **+50.7 puan**.

### 3.2 D
Sarmalayıcı doğrulandı (temiz acc ve uyum). Sorgu sayısı ve ASR tekil modellerle aynı ölçekte; `supheli_sorgu_asr = 0`.
Ensemble'ın tek model gibi davrandığına dair bir arıza belirtisi yok: ens–tekil aynı sonuç oranı 0.076–0.091 ve AuA farklı.

### 3.3 I
He 2017 ("zayıf savunmaların ensemble'ı güçlü değildir") ile uyumlu. Üyeler aynı ön-eğitim ve aynı veriden geliyor, uyarlamalı
saldırgan ortak kırılgan yönü buluyor. Δ'nın hafif negatif olması, logit ortalamasının marjı artırmadığını gösteriyor.
Kart beklentisi 0…+5 idi; yön bandın biraz altında ama açıklanabiliyor. Transfer/uyarlamalı farkı A12 ön-kaydını (≥ +10)
5 kat aştı: makalenin protokol bulgusu bu.

### 3.4 Karar: **ÖLDÜR** (ön-kayıtlı kural)
ΔAuA −1.4 < +2.0 ve GA alt sınırı ≤ 0 → Aşama B koşulmadı (`asama_b_kosul.py` rc=1, doğru).
**Başarısız denemeler tablosu (D4) cümlesi:**
> Üç baseline seed'inin logit-ortalaması ensemble'ı (3× çıkarım), kendisine uyarlanmış TextFooler altında tekil modellerden
> daha dayanıklı değildir: AuA 14.4 ve 15.8, Δ −1.4 puan, örnek-bootstrap GA95 [−2.9, +0.1]. Aynı ensemble'ı tekil modellerin
> adversaryal metinleriyle (transfer) ölçmek AuA'yı 65.1'e çıkarır. Transfer değerlendirmesi, sıfır olan kazancı +50.7 puan
> abartır.

---

## 4. Şef sayılarının doğrulaması

| Kalem | Şef | Tahlilci (bağımsız) | Durum |
|---|---|---|---|
| Baseline val_acc | .9512/.9513/.9492 | 0.95117/0.95133/0.94917 | ✓ |
| Baseline AuA | .150/.143/.181 (ort .158) | aynı | ✓ |
| Baseline artefaktsız AuA | 0.154 | 0.1414/0.1427/0.1780 → 0.1540 | ✓ |
| H02 AuA / Δ / GA | 0.144 / −1.4 / [−2.9, +0.07] | 0.144 / −1.4 / [−2.83, +0.03] (farklı bootstrap tohumu) | ✓ |
| H02 transfer / val acc | 0.651 / 0.95217 | 0.651 (kayıt) / 0.95217 | ✓ |
| H01 AuA | .446/.441/.440, .4423 ± .0032, Δ +28.43, p = 0.002 | aynı; p = 0.00198 | ✓ |
| H01 val_acc | .9505/.9532/.9492, Δ +0.04, p = .655 | 0.9505/0.95317/0.94917, Δ +0.039, p = 0.655 | ✓ |
| H01 artefaktsız | .4306/.4331/.4331, Δ ≈ +27.8 | aynı; Δ +27.82 | ✓ |
| H01 sızıntısız | ~.440–.445 | 0.4454/0.4404/0.4394 | ✓ |
| H01 ECE | .027/.025/.030 | 0.0269/0.0255/0.0302 | ✓ |
| H01 ASR / sorgu | ~.53 / ~435 | 0.533 / 435.8 (tüm saldırılanlar) | ✓ Nüans: başarılı saldırılarda 309 (277); artışın çoğu başarısız saldırı payının artmasından |
| ADA | 9 386 örnek, s0'a karşı | 9 386, hedef ckpt kökeni s0 (`ada_meta.json` metrics sha eşleşmesi) | ✓ |

**Farklılık yok.** Tek ek: H01 başarılı saldırılarında sorgu artışı ×1.12. "435" toplam ortalama ve bileşim etkisi taşıyor.

---

## 5. K5'e taşınacak riskler
1. **Tarife özgüllük (en önemli):** H01 TextFooler ile eğitildi ve TextFooler ile ölçüldü. K5'te zorunlu PWWS-500 (aynı
   1 000'lik alt kümenin round-robin ilk 500'ü, baseline ve H01, 3 seed). Okunacaklar:
   - (a) PWWS-ΔAuA > 0 ve p < 0.05 mi;
   - (b) **oran = PWWS-Δ / TF-Δ**. Oran ≈ 1 ise genel dayanıklılık; ≪ 1 ise tarife özgü kazanç. Makale tezi buna göre kurulur.
   Ölçüm val'de olduğu için K5'i beklemek gerekmiyor; tur 2'ye **öne çekilmesi** önerilir (§7). Test'te yalnız TF-1000
   (SIRALAMA §3). H01 checkpoint'leri Oturum B çıktısında (`--model-sakla 1`) → B defter sürümü SİLİNMEMELİ.
2. **ρmax duyarlılığı:** ana tabloda birincil (ρmax'sız) AuA'nın yanında post-hoc ρmax 0.3 / 0.2 satırları; test'te de aynı
   betikle. Post-hoc olduğu beyan edilir.
3. **Mekanizma kontrolü eksik:** "adversaryal seçim mi, fazladan veri mi?" sorusu (rastgele counter-fitted ikame, 5.4 sa) mevcut
   planda bütçeye sığmıyor. Koşulmazsa sınırlılık olarak yazılır.
4. **ADA tek üretim:** seed std'si üretim varyansını içermiyor (§2.4-iv). Sınırlılık.
5. **Adversaryal örnek geçerliliği:** başarılı saldırıların önemli bir kısmı etiket korumuyor. AuA bu nedenle karamsar.
   Makalede insan değerlendirmesi yok → sınırlılık. İsteğe bağlı olarak 50 örneklik elle etiket kontrolü (CPU, insan zamanı).
6. **Sci/Tech iddiasının yanlışlanması** başarısız ön-kayıt olarak raporlanır. Gizlenmez.
7. **H02 kanıt düzeyi:** Aşama B koşulmadı. Ensemble iddiası tek ensemble ve örnek-bootstrap'a dayanıyor; "kanıt düzeyi sınırlı"
   diye yazılır (SIRALAMA §7-3 ile uyumlu).
8. Test kilidi hâlâ kapalı. K5'te tek açılış; validation → test düşüşü raporlanacak.

---

## 6. Bütçe sayacı (K3 hariç; plan 25 GPU-sa)

| Kalem | Ölçülen | Kaynak |
|---|---|---|
| Oturum A: tur1-h02 (1 809 s) + tur1-h01u (7 180 s) | **2.50 sa** kuyruk (+ kurulum; şef ≈2.5) | `runs/BILDIRIM.log` |
| Oturum B: tur1-h01 (7/7; 19 045 s) | **5.29 sa** kuyruk | `runs/BILDIRIM.log` 17:18:27 → 22:35:52 |
| Oturum B kurulum/ısınma | ≈0.2 sa (tahmin; günlükte ölçülmedi) | şef ≈5.5 sa toplam |
| **Tur 1 toplamı** | **≈8.0 sa** (plan 10.0–12.6; bölme ve H02-B'nin atlanması ≈2 sa kazandırdı) | |
| **Kalan** | **≈17.0 sa** | 25 − 8.0 |
| K5 rezervi (test 0.3 + test TF-1000 2.0 + PWWS-500 1.0–1.5 + pay) | 4.5 sa | SIRALAMA §3 |
| **Manipülasyona serbest** | **≈12.5 sa** | |

H03 koşulu (kalan ≥ 9.6 + 4.5 = 14.1 sa): **sağlanıyor** (17.0). H03 koşarsa geriye ≈2.9 sa pay kalır. Bu pay H01-ensemble'ı
(0.8) alır, mekanizma kontrolünü (5.4) almaz. Durma kuralı tetiklenmedi (H01 AuA'da anlamlı kazanç). Tur sayısı 1/6.

---

## 7. Tur 2 önerisi (kart yazılmadı; 4a'ya girdi)

### 7.1 H03 FreeLB'nin ebeveyni: **baseline** (ön-kayıtlı kart değişmeden)
- **Ön-kayıt:** H03.md (sha `702abd38…`) ebeveyni baseline olarak kilitli. Beklenen bant (+4…+10), İNCELE eşiği (+25) ve
  öldürme kuralı baseline'a göre yazılmış. Ebeveyni H01 yapmak yeni bir kart (H03b) ve yeni beklentiler gerektirir.
  Mevcut kart geçersiz olur.
- **Tek değişken kuralı:** iki seçenek de tek değişkenli (baseline + FreeLB veya H01 + FreeLB). Fark **ablasyon ağacında**.
  Ebeveyn H01 olursa zincir baseline → H01 → H01+FreeLB olur. K5 ablasyonu "zincirdeki her değişikliği tek tek geri al" der;
  bu da "FreeLB tek başına" koşumunu (= baseline ebeveynli H03, ≈9.6 sa) ayrıca gerektirir. Toplam ≈19 sa, bütçe ≈12.5 sa.
  **Sığmıyor.** Ebeveyn baseline olursa H01 ve H03 kardeş dallar olur, ablasyonları kendi ebeveynleri olan baseline'dır.
  Ek koşum gerekmez.
- **Bilimsel gerekçe:** FreeLB sürekli gömme uzayında ve TextFooler aday uzayından bağımsız eğitiliyor. TF-AuA'sı H01 için
  eksik olan **tarife-özgüllükten arınmış kontrol** işlevini görür (SIRALAMA §1). H01'in üzerine kurmak, çözülmemiş tarif
  riskini (§5-1) yeni varyanta taşır ve iki etkiyi karıştırır.
- **Kombinasyon (H01+FreeLB):** yalnız ikisi de TUT alırsa ve bütçe kalırsa ayrı kart. Mevcut bütçede önerilmiyor.

### 7.2 Sıralı tur 2 listesi

| Sıra | Aday | Maliyet | Gerekçe |
|---|---|---|---|
| 1 | **PWWS-500 transfer ölçümü, baseline + H01, 3 seed (val; K5 rezervinden öne çekilir, ek maliyet yok)** | 1.0–1.5 sa (rezervden) | Kart değil, değerlendirme ölçümü. H01'in TUT'unun ne anlama geldiğini (genel mi, tarife özgü mü) tur 2 kararlarından önce belirler. Seçim için kullanılmaz; sonuç ne olursa olsun yazılır. H03 ile aynı oturuma koyulur |
| 2 | **H03 FreeLB K=2, ebeveyn baseline** (ön-kayıtlı) | 9.6 sa | Konu başlığının ikinci AT ailesi. Bütçe koşulu sağlanıyor. Tarifsiz kontrol. Ablasyon ağacı bütçe içinde kalıyor |
| 3 | H01-ens3 uyarlamalı (ebeveyn H01, tek değişiklik logit ortalaması; H02 altyapısı hazır) | 0.8 sa | Ucuz ve pay içinde. Ama beklenen Δ ≈ 0 ya da negatif: H02 −1.4, ayrıca H01 seed'lerinin sağ kalım Jaccard'ı 0.67–0.69 (baseline 0.40–0.48), yani çeşitlilik daha da az. Değeri "AT modellerinin ensemble'ı da kazanmıyor" bulgusunun tamamlanması. Kart, H02'nin ölüm nedenine yanıt veren bir gerekçe istiyor (SIRALAMA §3) |
| 4 (H03'ün alternatifi) | H01 mekanizma kontrolü: aynı 11 400 kaynakta, eşleştirilmiş sayıda rastgele counter-fitted ikame (modele sorgusuz) | ≈5.4 sa | H01 iddiasının en önemli ablasyonu (adversaryal seçim mi, fazladan veri mi?). H03 ile birlikte sığmıyor (9.6 + 5.4 > 12.5). Kullanıcı "genişlik" yerine "derinlik" isterse H03'ün yerine geçer |
| 5 | ADA oranı ablasyonu (%5: mevcut ADA dosyasından sınıf-katmanlı alt örnek, **yeni üretim yok**) | ≈5.5 sa | Doz-yanıt. %5 ucuz; %20 ve %50 yeni üretim ister (+1.9–9 sa). Mekanizma kontrolünden daha az bilgi verir |

**Önerilen tur 2:** 1 + 2 (+ pay kalırsa 3). Kullanıcıya sorulacak tek karar: H03 (genişlik: iki AT ailesi) ile H01
mekanizma kontrolü (derinlik) arasında seçim. Tahlilcinin önerisi H03. Gerekçe: tarifsiz kontrol işlevi ve ön-kaydın zaten var
olması. Mekanizma kontrolü koşulmazsa sınırlılık olarak yazılır.

---

*Orkestratöre: mod 2 · `sonuclar/tahlil-tur1.md` · H01 TUT (4 sarı uyarı) · H02 ÖLDÜR · kural bayrağı 0.*
