# K5 Karar Taslağı — 1.3 AG News / BERT-base: statik TextFooler-ADA, FreeLB, 3-seed ensemble

*deney-tahlilci · mod 3 (karar) · 2026-10-29. **Taslaktır; çıkışı kullanıcı seçer.***

**Girdiler:**
- Ön-kayıtlı kural: `k5-test-plani.md` §5 (sha `144c355d…`, kilit kaydında). G1'de "VE" kullanılması 2026-10-25'te onaylandı.
- `k5-karar-sayilar.json` (`k5_karar.py`), `leaderboard-k5-test_*.md`.
- `runs/*k5_test_*`: 17/17 rc=0. İçerik: `metrics.json`, `textfooler|pwws/saldiri_sonuclari.jsonl`, `preds_test.npz`.
- `tahlil-tur1/2.md`, `hata-analizi.md`, `replikasyon*.md`, `H0*-sonuc.md`, `literatur-cipa.md`, `data_manifest.md`,
  `test-kilit-acma.json`, `rakip/YAMALAR.md`, `gunluk/deney-gunlugu.md`, `orkestrasyon_durumu.md`.

**Bağımsız yeniden hesap:** `scripts/k5_tahlil.py` (CPU, yeni). Sayılar `sonuclar/k5-tahlil-sayilar.json` dosyasında.
- Betik `k5_karar.py` ile ortak kod kullanmıyor.
- Saldırı kayıtlarından, npz'den ve temiz-test indis dosyasından hesaplıyor.
- Test parquet'i **okunmadı**, yeni test koşumu yapılmadı, test üzerinde seçim ya da ayar yapılmadı.
- Bütün sayılar `k5-tahlil-sayilar.json` dosyasından geliyor. Değerler "puan" (yüzde puanı) ya da oran olarak veriliyor.

---

## 0. Özet

| | |
|---|---|
| Mekanik karar (ön-kayıtlı kural) | **A (GEÇTİ)**: G1–G5'in hepsi ✓, mekanik bayrak 0 |
| Tahlilci doğrulaması | Şefin 16 sayısının hepsi bağımsız hesapla **eşleşti**. Sayısal farklılık yok, 6 yorum nüansı var (§1) |
| Kırmızı bayrak | 0. İNCELE eşikleri aşılmadı: H01 test AuA 0.463 ≤ 0.60, Δ +28.7 ≤ +35, acc 0.948 ≤ 0.956, Δacc +0.25 ≤ +0.8 |
| val → test | TF Δ +28.43 → **+28.73** (×1.01); PWWS Δ +26.07 → **+23.0** (×0.88). Bayrak eşiği ×0.5; aşırı ayar işareti yok |
| **Önerilen çıkış** | **A: iyileştirme makalesi, dar kapsamlı.** B'nin içeriği (protokol bulgusu ve negatif sonuçlar) A'nın 2. ve 3. katkısı olarak girer |
| Bütçe (K3 hariç) | Tur 1 8.0 + tur 2 10.5 + K5 ≈3.5 (kuyruk 11 864 s = 3.30 sa + kurulum) = **≈22.0 / 25 GPU-sa**. Kalan ≈3.0 |

---

## 1. Şef okumasının doğrulaması

| Kalem | Şef | Tahlilci (`k5_tahlil.py`) | Durum |
|---|---|---|---|
| Test TF-AuA, B / H01 | .1757 / .4630 | 0.1757 (.166/.165/.196) / 0.4630 (.484/.451/.454) | ✓ |
| Δ, p, GA95 | +28.73, p = .0036, [+26.4, +31.0] | +28.73 (seed +31.8 / +28.6 / +25.8), p = 0.0036, [+26.43, +30.97] | ✓ |
| Δacc 7600 / 7550 | +0.25 / +0.25 | +0.246 / +0.247; **p = 0.074** (ikisi de) | ✓ Nüans (a) |
| Artefaktsız Δ | +28.39 | +28.39 (n = 776; p = 0.0053; genel Δ'nın 0.99 katı) | ✓ |
| PWWS-500 Δ, p | +23.0, p = .0014 | +23.0 (+21.6 / +24.6 / +22.8), p = 0.0014, GA [+19.9, +26.1] | ✓ |
| H03 TF / PWWS | +3.6 (p = .25) / +2.7 | +3.60 (p = 0.250) / +2.67 (p = 0.379) | ✓ Nüans (d) |
| H02 TF / PWWS / acc | −1.5 / −1.0 / .9487 | −1.47 / −1.00 / 0.94868 (= baseline logit ortalaması, yol sağlaması ✓) | ✓ |
| Baseline test acc | .9460 ∈ 94.43–95.14 | 0.94596 ∈ [0.9443, 0.9514] | ✓ |
| Transfer (B s0 metinleri) | H01 ≈ .91, H03 ≈ .70, H02 .54 | H01 .911/.901/.907, H03 .702/.706/.691, H02 .541; ayrıca B s1/s2 .548/.579, B s0 (kendisi) .167 | ✓ Nüans (b) |
| Bütçe | ≈22/25 | 8.0 + 10.5 + 3.5 = 22.0 | ✓ |

**Mekanik denetimler.** Hepsi temiz:
- 10 koşumun hepsinde alt küme hash'i tek (`04aa866d…`) ve kilit kaydı hash'i tek (`54bac5eb…`).
- Saldırı temiz uyumu en düşük 1.0. Artefaktsız n her koşumda 776.
- PWWS-500, TF-1000'in öneki.
- Kayıttan yeniden hesaplanan AuA ve npz'den hesaplanan acc, `metrics.json` ile birebir aynı.
- Etiket ve idx dizileri 10 npz'de özdeş.
- H01–B aynı seed TF kayıt özdeşliği 0.055–0.066 (plasebo değil).
- Sahte veri yok.
- `sha256sum -c K5-ONKAYIT.sha256` 18/18 OK ve dosya sha'sı `a9e57b39…` = kilit kaydındaki `onkayit_sha256`.
- `hipotezler/ONKAYIT.sha256` 4/4 OK.
- Damgasız koşum yok. rc ≠ 0 olan 8 damganın hepsi CPU dumanı (runs/README).

**Nüanslar:**
- **(a) Temiz doğruluk:** Δ +0.25 **anlamlı değil**. Değerler: t p = 0.074; seed başına McNemar 99/74 (p = 0.068), 92/84 (0.60), 100/77 (0.098).
  Örnek-bootstrap aralığı [+0.03, +0.47] ama bu aralık eldeki modellere koşullu. Değer MDE₃ (0.51) altında. Makalede "temiz doğruluk
  bedeli yok" denir; "temiz kazanç" **denmez**.
- **(b) H02 transferinin tanımı:** Test transferi yalnız B s0 kaynaklı ve s0 ensemble'ın bir üyesi. Val'deki "+50.7 şişme", üç üye
  kaynağının ortalamasıydı (0.651). Aynı tanımla (s0 kaynağı) val'de 0.528 − 0.144 = **+38.4**, test'te 0.541 − 0.161 = **+38.0**:
  tutarlı. Makalede tek tanım kullanılmalı (B s0 kaynağı). Val'in +50.7'si ile test'in +38.0'ı yan yana yazılmamalı.
- **(c) H02 n=1:** Test leaderboard'unda H02 "YETERSİZ SEED (<3)" görünüyor. Kart tasarımı gereği tek ensemble var (3 üye) ve Aşama B
  koşulmadı. M5 gereği "3 seed eşleştirilmiş" satırı olarak sunulamaz. Etiketi "tek ensemble, örnek-bootstrap" olmalı (§10, soru 2).
- **(d) H03 test Δ +3.6:** Val'deki öldürme eşiğinin (+3.0) üstünde görünüyor, ama kart kararı val'de verildi ve test satırı yalnız
  rapor amaçlı (plan §1). Test'te p = 0.25. Seed Δ'ları +5.0 / +6.6 / −0.8; s2 yine baseline'ın altında (McNemar 57/65, p = 0.53).
  Bu yüzden ÖLDÜR kararı değişmez. Makalede "test'te de seed varyansı ölçeğinde" diye yazılır, "test'te geçti" denmez.
- **(e) PWWS-500 sınıf dağılımı dengesiz:** 107 / 137 / 138 / 118 (World / Sports / Business / Sci/Tech). TF-1000'de 240 / 266 / 254 / 240.
  Bu, A seçeneğinin (yalnız indisle rastgele seçim) bilinen bedeli. Sınıf bazında PWWS satırları n ≈ 110–140'tır, gürültülüdür.
- **(f) mtime kanıtı:** Yerelde `kuyruk/*`, `sonuclar/k5-test-plani.md` ve `K5-ONKAYIT.sha256` dosyalarının mtime'ı 2026-10-28 16:09.
  Bu, zip açılımından gelen yeniden yazımdır. M1 sırası (beklenti < kuyruk < ön-kayıt < açılış) artık yerel mtime'a dayanamaz.
  Dayanaklar: hash kayıtları (yukarıda OK), kilit kaydındaki plan ve ön-kayıt sha'ları, şefin 2026-10-26 denetim satırı.
  Makalenin "ön-kayıt" cümlesi hash'lere atıf yapmalı.

---

## 2. Ön-kayıtlı test kuralı (plan §5)

| # | Koşul | Ölçüm | |
|---|---|---|---|
| G1 | ort ΔAuA ≥ +8.9 **ve** p < 0.05 | +28.73, p = 0.0036 | ✓ |
| G2 | Örnek-bootstrap GA95 alt sınırı > 0 | [+26.43, +30.97] | ✓ |
| G3 | Δacc 7600 ≥ −1.0 **ve** Δacc 7550 ≥ −1.0 | +0.25 / +0.25 | ✓ |
| G4 | Artefaktsız Δ ≥ 0.5 × genel | +28.39 = 0.99 × | ✓ |
| G5 | AuA ≤ 0.60, Δ ≤ +35, acc ≤ 0.956, Δacc ≤ +0.8; mekanik bayrak yok | 0.463, +28.7, 0.948, +0.25; 0 | ✓ |
| S1 | İki tarif iddiası: PWWS Δ > 0, p < 0.05, GA alt > 0 | +23.0, p = 0.0014, [+19.9, +26.1] | **kurulur** |
| S2 | Post-hoc ρmax 0.3 / 0.2 | §5.2 | raporlanır |
| S3 | val → test (test Δ < 0.5 × val Δ ise bayrak) | ×1.01 (TF), ×0.88 (PWWS) | bayrak yok |

### S / D / I okuması
- **S (ölçüm):**
  - Seed başına McNemar (H01 sağ kalıp B düşen / ters): 332/14, 294/8, 273/15. Hepsinde p < 1e-60.
  - 9 çapraz (H01 seed × B seed) çiftin hepsi pozitif (+25.5 … +31.9).
  - Sonuç: etki seed eşleştirmesine bağlı değil.
- **D (arıza olabilir mi?):**
  - Saldırı çalışıyor: ASR 0.813 → 0.513; sorgu 335 → 433, yani saldırgan daha çok çalışıyor.
  - Başarılı saldırıda değişen kelime %25.4 → %26.3 (p = 0.37).
  - Kalibrasyon değişmedi: ECE 0.0302 → 0.0289 (p = 0.62), NLL 0.187 → 0.181 (p = 0.48). Maskeleme belirtisi yok.
  - Baseline'ın kendi TF metinleri kendisine verildiğinde AuA 0.167; uyarlamalı 0.166. Transfer yolu doğru.
  - Sızıntı: saldırı alt kümesi temiz 7 550'den seçildi. 50 kopya ve yakın-kopya örnek alt kümeye girmez.
  - Tur 1'de dışlananlar test'te de geçerli: s0 özgüllüğü, ADA ∩ değerlendirme = 0.
- **I (literatürle uyum):**
  - Baseline test acc 94.60 ∈ 94.43–95.14. Baseline TF-AuA 17.6 ∈ 12.5–19.1 (Jin 2020; Li 2021).
  - H01'in ρmax 0.3 okumasında Δ +19.8. Li 2021 ADA +19.5 (çapraz tarif, ρ0.3) ile aynı ölçekte.
  - Ama bizim ρ0.3 baseline AuA'mız (46.8), Li'nin 19.1'inden çok yüksek. Bu post-hoc kesme Li protokolünün yeniden üretimi
    **değil**. Kıyas yalnız nitel yapılabilir.
  - Birincil Δ (+28.7) literatürde aynı adla verilen ADA kazançlarının üstünde. Bunun ölçülmüş açıklaması ρmax'sız protokol (§5.2).

---

## 3. Üç çıkış: kanıt tablosu

| Çıkış | Gerekli kanıt | Eldeki durum | Değerlendirme |
|---|---|---|---|
| **A: GEÇTİ** (iyileştirme) | Test'te anlamlı + pratik marj, bayrak yok, ablasyonla tutarlı | G1–G5 ✓; iki tarifte (TF, PWWS) ve artefaktsız alt kümede tutuyor; val → test ×1.01; ablasyon (baseline = H01 − ADA) tek adım | **En güçlüsü (önerilen)** |
| **B: GEÇEMEDİ, ANLAŞILDI** (analiz / negatif) | Kazanç yok ya da anlamsız, mekanizma açıklanmış | Ana kazanç var, B'nin ön koşulu tutmuyor. B'nin malzemesi gerçek ama yardımcı rolde: H02 (−1.5) ve H03 (+3.6, p = 0.25) negatif; transfer okuması 38–49 puan şişiriyor | A'nın içinde katkı 2–3 olarak |
| **C: TEKRARLANAMADI** | Replikasyon SARI/KIRMIZI | Val-proxy YEŞİL (0.9506 ∈ [0.9413, 0.9544]); test acc ve TF-AuA literatür bandında | Desteklenmiyor |

### Tez cümlesi taslakları
- **A (önerilen):** "AG News'te BERT-base için, baseline modeline karşı bir kez üretilmiş TextFooler adversaryal örnekleriyle yapılan
  statik veri artırması (eğitim kümesine %8.2 ek) uyarlamalı TextFooler altında test doğruluğunu 17.6'dan 46.3'e (+28.7 puan),
  uyarlamalı PWWS altında 36.0'dan 59.0'a (+23.0 puan) çıkarır (3 seed). Temiz doğrulukta ve kalibrasyonda ölçülebilir bir bedeli
  yoktur. Kazancın büyüklüğü değişiklik oranı kısıtına duyarlıdır (ρmax 0.3'te +19.8, 0.2'de +13.6). Aynı bütçede FreeLB (K=2) ve
  3-seed ensemble ayırt edilebilir bir kazanç vermez."
- **B (alternatif çerçeve; önerilmez):** "Kelime-ikame saldırılarına karşı dayanıklılık ölçümü değerlendirme protokolüne aşırı
  duyarlıdır. Transfer okuması dayanıklılığı uyarlamalı saldırıya göre 38–49 puan, ρmax seçimi ise ADA kazancını 13.6 ile 28.7 puan
  arasında değiştirir. Bu rejimde ensemble ve tek-adımlı FreeLB, seed varyansının ötesinde kazanç vermez."
- **C:** önerilmez (kanıt yok).

### Katkı listesi (A; en fazla 4 madde)
1. **Ölçülmüş sağlamlık kazancı:** statik TF-ADA; iki kelime-ikame tarifi; artefaktsız alt küme; post-hoc ρmax duyarlılığı;
   3 seed; tek test açılışı; temiz/kalibrasyon bedeli yok.
2. **Değerlendirme-protokolü bulgusu:** aynı modeller için transfer (B s0 metinleri) ile uyarlamalı saldırı arasındaki fark
   +38 … +49 puan. ADA transferde 0.91 görünürken uyarlamalı saldırıda 0.46 veriyor.
3. **Aynı bütçede iki negatif sonuç** (başarısız denemeler tablosu, maliyet satırlarıyla): 3-seed ensemble (×3 çıkarım) ve
   FreeLB K=2 (×1.97 eğitim).
4. **Baseline replikasyonu ve hata analizi:** Business ve Sci/Tech iki tarifte de en az kazanan sınıflar. Ön-kayıtlı sınıf
   iddiasının yarısı tutmadı ve bu raporlanıyor.

---

## 4. Makaleye girecek iddia cümleleri (abartısız)

1. "Statik TextFooler adversaryal veri artırması (baseline s0'a karşı **tek bir üretim**, eğitim kümesine %8.2 ek; eğitimde ve
   birincil ölçümde **aynı saldırı tarifi**), **iki kelime-ikame saldırı tarifine karşı** (TextFooler ve PWWS, uyarlamalı) AG News
   test doğruluğunu sırasıyla +28.7 puan (17.6 → 46.3; 3 seed, eşleştirilmiş t p = 0.004, örnek-bootstrap GA95 [+26.4, +31.0]) ve
   +23.0 puan (36.0 → 59.0; p = 0.001) artırmıştır."
2. "Kazancın büyüklüğü değişiklik oranı sınırına duyarlıdır. Ön-kayıtlı birincil ölçüm ρmax'sızdır. Post-hoc ρmax 0.3 okumasında
   kazanç TextFooler için +19.8 ve PWWS için +19.3, ρmax 0.2'de ise +13.6 ve +14.1 puandır. Bu okuma Li vd. (2021) protokolünün
   birebir yeniden üretimi değildir."
3. "Temiz test doğruluğu değişmedi (94.60 → 94.84; Δ +0.25, p = 0.07, MDE altında). Kalibrasyon da değişmedi (ECE 0.030 → 0.029).
   Ek maliyet, eğitim süresinde ×1.05 ve tek seferlik bir üretim adımıdır (≈1.35 baseline eğitimi duvar süresi, 2×T4)."
4. "Aynı bütçede FreeLB (K=2, 3 epoch; eğitim ×1.97), uyarlamalı TextFooler altında +3.6 puan (p = 0.25; val'de +2.4) verdi.
   Üç baseline seed'inin logit-ortalaması ensemble'ı (×3 çıkarım) ise −1.5 puan verdi. İki sonuç da seed varyansı (≈2 puan)
   ölçeğindedir. FreeLB için 'bu ayarda ayırt edilemedi' denir, 'işe yaramaz' denmez."
5. "Aynı modellerin baseline s0'ın adversaryal metinleriyle (transfer) ölçülmesi, uyarlamalı saldırıya göre dayanıklılığı 38–49 puan
   yüksek gösterir: ADA modeli 0.91'e karşı 0.46, ensemble 0.54'e karşı 0.16. Ayrıca bu kaynak ADA'nın üretildiği modelin
   kendisidir."

**Kullanılmaması gereken ifadeler:**
- "genel/evrensel dayanıklılık"
- "SOTA" ya da "literatürün 1.5 katı"
- "temiz doğrulukta iyileşme"
- "FreeLB işe yaramaz"
- "ensemble zarar verir" (Δ GA'sı 0'ı kapsıyor: [−2.9, +0.07])
- "anlamlı" kelimesi, p ≥ 0.05 olan herhangi bir satır için

---

## 5. Tablo taslakları

### 5.1 Ana tablo: val ve test

Birim: %. ort ± std, n = 3 seed (H02: tek ensemble). TF: TextAttack 0.3.10 `TextFoolerJin2019`; val'de 1 000 sınıf-katmanlı örnek,
test'te temiz 7 550'den seed 2026 ile rastgele 1 000. PWWS: aynı alt kümenin ilk 500'ü. Hepsi uyarlamalı ve ρmax'sız.

| Model | Val acc | Val TF-AuA | Val PWWS-AuA | Test acc (7 600) | Test acc (temiz 7 550) | **Test TF-AuA** | Test PWWS-AuA | Test TF-AuA artefaktsız (n = 776) | Test transfer (B s0 metinleri) | Eğitim maliyeti × |
|---|---|---|---|---|---|---|---|---|---|---|
| BERT-base (baseline) | 95.06 ± 0.12 | 15.8 ± 2.0 | 35.7 ± 1.6 | 94.60 ± 0.12 | 94.59 | 17.6 ± 1.8 | 36.0 ± 2.3 | 17.3 | 56.4ᵃ | 1.00 (4 964 s, T4) |
| **+ TF-ADA %10 (H01)** | 95.09 ± 0.20 | **44.2 ± 0.3** | **61.7** | 94.84 ± 0.14 | 94.83 | **46.3 ± 1.8** | **59.0 ± 1.1** | **45.7** | 90.6ᵇ | 1.05 + tek seferlik üretim 1.35ᶜ |
| Δ H01 − B (p) | +0.04 (0.66) | +28.4 (0.002) | +26.1 (0.003) | +0.25 (0.07) | +0.25 (0.07) | **+28.7 (0.004)** | **+23.0 (0.001)** | +28.4 (0.005) | — | |
| FreeLB K=2 (H03) | 95.26 ± 0.17 | 18.2 ± 2.2 | —ᵈ | 94.76 ± 0.24 | — | 21.2 ± 2.2 | 38.7 ± 3.0 | 21.0 | 70.0 | 1.97 |
| Ensemble ×3 (H02)ᵉ | 95.22 | 14.4 | — | 94.87 | 94.86 | 16.1 | 35.0 | 15.9 | 54.1ᶠ | 3 üye; çıkarım ×3, param ×3 |

- ᵃ B s1 ve s2 ortalaması (0.548 / 0.579). B s0 kaynağın kendisi: 0.167, uyarlamalıyla aynı (yol sağlaması).
- ᵇ **Kaynak-içi:** H01'in ADA'sı B s0'a karşı üretildi. Kaynağa özgü olmayan karşılaştırmada H01 ile B s1/s2 farkı +34.3.
- ᶜ ADA üretimi 6 723 s duvar süresi (2×T4 bölmeli). 3 seed'e amortize edildiğinde toplam ×1.50 duvar.
- ᵈ H03 val PWWS yalnız dumanda koşuldu (plan sapması, 2026-10-26'da kabul).
- ᵉ Tek ensemble. "Δ" yerine tekil ortalamaya göre fark ve örnek-bootstrap verilir. Değerler: TF −1.5 [−2.9, +0.1]; PWWS −1.0 [−3.1, +1.1].
- ᶠ Kaynak s0 ensemble üyesidir (§1-b).

### 5.2 Post-hoc ρmax duyarlılığı (test; aynı saldırı kayıtlarından, CPU)

Okuma: değişen/kelime oranı > ρ olan başarılı saldırı "başarısız" sayılır.

| ρmax | TF: B → H01 | Δ (p) | PWWS: B → H01 | Δ (p) | H03 TF Δ (p) |
|---|---|---|---|---|---|
| yok (**birincil**, ön-kayıtlı) | 17.6 → 46.3 | **+28.7** (0.004) | 36.0 → 59.0 | **+23.0** (0.001) | +3.6 (0.25) |
| 0.5 | 22.9 → 50.0 | +27.1 (0.002) | 36.7 → 59.3 | +22.6 (0.002) | +2.8 (0.36) |
| 0.3 | 46.8 → 66.6 | +19.8 (0.003) | 47.4 → 66.7 | +19.3 (0.012) | +3.2 (0.19) |
| 0.2 | 61.2 → 74.8 | +13.6 (0.014) | 58.9 → 73.1 | +14.1 (0.009) | +2.3 (0.33) |
| 0.1 | 78.8 → 84.8 | +5.9 (0.007) | 74.6 → 82.6 | +8.0 (0.011) | +1.9 (0.09) |

Val'de aynı okuma: TF ρ0.3 +19.8, ρ0.2 +14.2; PWWS ρ0.3 +20.9. Test'te desen birebir tekrarlandı. Kazancın ≈9 puanı, %30'dan fazla
kelime değiştiren (çoğu etiket korumayan; tahlil-tur1 §2.3-5) saldırılardan geliyor.

### 5.3 Transfer ve uyarlamalı (test, TF-1000)

| Hedef | Transfer AuA (B s0 metinleri) | Uyarlamalı AuA | Şişme (puan) | Val karşılığı |
|---|---|---|---|---|
| B s1/s2 | 56.4 | 18.1 | +38.3 | +38.4 |
| H01 (3 seed) | 90.6 | 46.3 | +44.3 | +46.1 |
| H03 (3 seed) | 70.0 | 21.2 | +48.8 | ölçülmedi |
| H02 ens3 | 54.1 | 16.1 | +38.0 | +38.4 (s0 kaynağı; 3 kaynak ort. +50.7) |

### 5.4 Sınıf bazında test AuA (ön-kayıtlı sınıf iddiası: "World ve Sci/Tech > ortalama Δ")

| Sınıf (TF n / PWWS n) | TF: B → H01 (Δ) | H01 seed Δ'ları | PWWS: B → H01 (Δ) | Temiz acc B → H01 |
|---|---|---|---|---|
| World (240 / 107) | 8.2 → 37.8 (**+29.6**) | +27.9 / +31.7 / +29.2 | 32.1 → 58.9 (+26.8) | 95.75 → 96.00 |
| Sports (266 / 137) | 30.1 → 71.3 (+41.2) | +51.9 / +35.3 / +36.5 | 56.7 → 83.0 (+26.3) | 98.72 → 98.56 |
| Business (254 / 138) | 15.5 → 36.2 (+20.7) | +19.7 / +24.0 / +18.5 | 24.9 → 43.7 (+18.8) | 91.51 → 91.32 |
| Sci/Tech (240 / 118) | 15.3 → 37.8 (**+22.5**) | +26.3 / +22.9 / +18.3 | 28.5 → 49.2 (+20.6) | 92.40 → 93.49 |
| Ortalama | 17.6 → 46.3 (+28.7) | | 36.0 → 59.0 (+23.0) | 94.60 → 94.84 |

World kısmen tuttu (TF'de ortalamanın 0.9 puan üstünde, PWWS'de 3.8 puan üstünde). **Sci/Tech iki tarifte de tutmadı.** Val
bulgusu test'te tekrarlandı. Business ve Sci/Tech (Z2 karışıklık çifti) en az kazanan sınıflar. HTML alt kümesinde (n = 37) Δ +20.7,
ajans alt kümesinde (n = 187) Δ +31.7.

---

## 6. Ablasyon ve başarısız denemeler (D4)

### 6.1 Ablasyon (zincir tek adımlı: baseline → H01)

| Satır | Değişiklik | n | Test TF-AuA | Test PWWS-AuA | Test acc | Not |
|---|---|---|---|---|---|---|
| baseline (= H01 − ADA) | — | 3 | 17.6 | 36.0 | 94.60 | Ablasyonun tek satırı |
| H01 | + statik TF-ADA %10 | 3 | 46.3 | 59.0 | 94.84 | Kazanan |
| ADA oranı (%5 / %20 / %50) | — | 0 | — | — | — | **Koşulmadı:** sınırlılık |
| Mekanizma kontrolü (eşleştirilmiş rastgele counter-fitted ikame) | — | 0 | — | — | — | **Koşulmadı:** en önemli eksik |
| İkinci ADA üretimi (s1'e karşı) | — | 0 | — | — | — | **Koşulmadı:** üretim varyansı ölçülmedi |

`sonuclar/ablasyon.csv` **yok** (§9). İçeriği yukarıdaki iki dolu satırdır ve mevcut koşumlardan CPU'da yazılabilir.

### 6.2 Başarısız denemeler

| Kart | Ne denendi | Ön-kayıtlı kural | Val Δ (TF) | Test Δ (TF / PWWS) | Maliyet | Neden başarısız (mekanizma) |
|---|---|---|---|---|---|---|
| **H02** ens3 | Baseline s0+s1+s2 logit ortalaması; ensemble'a uyarlamalı TF | ΔAuA < +2.0 veya GA alt ≤ 0 → ÖLDÜR | −1.4 [−2.9, +0.07] | −1.5 [−2.9, +0.1] / −1.0 [−3.1, +1.1] | Çıkarım ×3, param ×3 (328 M) | Üyeler aynı ön-eğitim ve veriden geliyor, uyarlamalı saldırgan ortak kırılgan yönü buluyor (He 2017). Logit ortalaması marjı artırmıyor. Sağlamlık yalnız transferde görünüyor (54.1; +38 şişme). Aşama B (çok-ensemble) ön-kayıtlı kural gereği koşulmadı → **tek ensemble, kanıt düzeyi sınırlı** |
| **H03** FreeLB K=2 | Gömme-uzayı AT; K=2 (tek yükseliş adımı), 3 epoch, TextDefender adım ayarları; ebeveyn baseline | Δ < +3.0 → ÖLDÜR | +2.4 (p = 0.42) | +3.6 (p = 0.25) / +2.7 (p = 0.38) | Eğitim ×1.97, GPU belleği ×1.20 | Etki seed varyansı (≈2 puan) ölçeğinde. s2 val'de ve test'te baseline'ın altında. Pertürbasyon küçük kalıyor (‖δ‖ 0.029 → 0.042). Marj artışı sistematik değil. K ve epoch ayrıştırılmadı (Li 2021: K=5, 10 epoch, +12.5). Temizde +0.19 (val, p = 0.02) ve +0.16 (test, p = 0.18) yan bulgu, MDE altında |
| (H01 alt-iddia) | Ön-kayıtlı sınıf iddiası "World ve Sci/Tech > ortalama" | — | World ✓, Sci/Tech ✗ | World ✓ (marjinal), Sci/Tech ✗ | — | Alan-terimi ağırlıklı ve karışık sınıflarda (Business↔Sci/Tech) kısayol kırma daha zayıf |

Ön-uçuş dersi (H03): n=100'lük ön-uçuş AuA'sı etki kanıtı olamaz (binom SE ≈ 3.7). Yalnız mekanik kapı olarak kullanılır.

---

## 7. Sınırlılıklar (taslak)

1. **Mekanizma kontrolü yok.** Kazancın adversaryal seçimden mi, ek ve çeşitlendirilmiş veriden mi geldiği ayrıştırılmadı. Bunun
   için eşleştirilmiş sayıda rastgele counter-fitted ikame gerekiyordu (≈5.4 GPU-sa, bütçeye sığmadı). Hakemin en olası sorusu bu.
2. **ADA oranı ablasyonu yok.** Tek oran kullanıldı (%10 kaynak → train'in %8.2'si). Doz-yanıt ölçülmedi.
3. **Tek ADA üretimi.** Üretim baseline s0'a karşı, TA `set_seed(0)` ile bir kez yapıldı. Üç seed aynı ADA kümesini paylaşıyor. H01
   seed std'si (val 0.3, test 1.8 puan) üretim varyansını içermiyor. B s0 transferi H01 için kaynak-içi.
4. **Aynı tarifle eğitim.** Eğitim ve birincil ölçüm aynı TextFooler aday uzayını kullanıyor. PWWS çapraz-tarif kanıtı sağlıyor
   (oran 0.88, GA [0.75, 1.03]). Ama iki saldırı da **kelime düzeyinde eş-anlamlı ikamesi**. Karakter düzeyi (TextBugger) ve
   bağlamsal MLM (BERT-Attack) saldırıları ölçülmedi.
5. **ρmax yok (birincil).** Ön-kayıtlı metrik ρmax'sız. ρ0.3 / 0.2 okumaları post-hoc. Literatürle (Li 2021 ρ0.3) kıyas yalnız
   nitel, çünkü baseline AuA ölçekleri farklı (46.8 ve 19.1).
6. **Tek veri seti** (AG News, HF `fancyzhx/ag_news` @eb185aa, başlık + açıklama birleşik metin) ve **tek backbone**
   (BERT-base-uncased, max_len 128). RoBERTa/DeBERTa ve uzun metin kapsam dışı.
7. **İstatistik gücü:** 3 seed. Eşleştirilmiş t testi n=3'te. Örnek-bootstrap aralıkları **eldeki modellere koşullu**, eğitim
   varyansını içermez. MDE₃ AuA 8.9 / acc 0.51 puan. H03 ve H02 sonuçları bu güçte "ayırt edilemedi" demektir.
8. **Adversaryal örnek geçerliliği:** insan değerlendirmesi yok. Başarılı saldırıların önemli bir kısmı etiket ve anlam korumuyor
   (tahlil-tur1 §2.3-5). Birincil AuA bu açıdan karamsar bir ölçü.
9. **Test bir kez açıldı** (2026-10-28 16:28 UTC, kilit kaydı sha `54bac5eb…`). Sonrasında seçim ya da ayar yok. **Beyan:**
   önceki Kaggle oturum çıktıları (k3-baseline, k4-tur1-A/B, k4-tur2-C/D) `veri_dogrula --indir` yan etkisiyle test parquet
   dosyasını içeriyor. Hiçbir kod okumadı: o koşumların `metrics.json`'larında `test_` anahtarı yok; K5 HF eb185aa'dan taze indirip
   sha ile doğruladı.
10. **Protokol farkları:** baseline 114 000 örnekle eğitildi (6 000 val ayrıldı). Replikasyon kapısı val-proxy'de. TextAttack
    sarmalayıcı yamaları: Y1–Y20. Rakip koduna yama **yok** (Y0); `run_classification.py` sha denetimli. Y1–Y20 yamalarının içeriği:
    USE CPU'da (Y1), NLTK kaynakları paketten (Y2, Y9), `model_max_length` 128 (Y4), saldırı sarmalayıcısında fp16 autocast (Y5),
    2-GPU bölme (Y10/Y11; 50 örneklik eşdeğerlik testiyle) ve K5 değerlendirme girişi (Y19). Hepsi `rakip/YAMALAR.md`'de, diff'leriyle.
11. **Sızıntı:** test'in 50/7 600'ü train'de kopya ya da yakın kopya. Temiz 7 550'de sonuç aynı (Δ +0.247 ve +0.246). Saldırı alt
    kümesi temiz 7 550'den seçildi.
12. **Donanım:** tek platform (Kaggle 2×T4, fp16). Süreler paylaşımsız ölçülmedi, hız iddiası yok.
13. **Kapsam dışı kartlar:** RoBERTa/DeBERTa backbone, TTA, H01-ens3. Ön-kayıtlı sınıf iddiasının Sci/Tech yarısı tutmadı.
14. **Lisans:** HF kartında "unknown". Kullanım "araştırma / ticari olmayan" ifadesine dayanıyor.

---

## 8. K6 brief için kapsam cümlesi önerisi

> "Bu çalışma, AG News üzerinde ince ayarlanmış BERT-base-uncased (max_len 128) için, baseline modeline karşı bir kez üretilmiş
> TextFooler örnekleriyle yapılan statik adversaryal veri artırmasının, iki kelime-ikame saldırı tarifi (TextFooler ve PWWS;
> TextAttack 0.3.10, uyarlamalı, birincil ölçüm ρmax'sız, ρmax 0.3/0.2 post-hoc) altındaki doğruluğa ve temiz doğruluğa etkisini;
> aynı hesaplama bütçesinde FreeLB (K=2) ve 3-seed logit ensemble'ı ile karşılaştırarak 3 seed ve tek test açılışıyla ölçer.
> Transfer ve uyarlamalı değerlendirme farkını raporlar. Karakter düzeyi ve bağlamsal saldırılar, başka veri setleri ve
> backbone'lar, sertifikalı dayanıklılık ve insan geçerlilik değerlendirmesi kapsam dışıdır."

- **Önerilen yöntem:** H01 (statik TF-ADA %10).
- **Otoriter yöntem:** BERT-base fine-tuning (HF `run_classification.py` v4.57.6 @753d611).
- **Sınırlar:** H02 ve H03 yalnız başarısız denemeler tablosunda ve ana tabloda karşılaştırma satırı olarak yer alır.
- **Başlık önerisi:** "AG News'te BERT için Statik Adversaryal Veri Artırması: İki Kelime-İkame Saldırısında Kazanç, ρmax
  Duyarlılığı ve Transfer Değerlendirmesinin Yanılgısı".

---

## 9. Teslim kontrol listesi A (K0–K5): işaretli durum

| Madde | Durum | Not / kim tamamlar |
|---|---|---|
| `konu.md` + `konu.json`; kapsam dışı, bütçe, hesaplama hedefi | [x] | |
| `env/ortam-*.md`, `env/KURULUM.md`, `requirements.lock` | [x] | Yerel ortam yazılı; Kaggle ortamı `requirements-kaggle.lock` + `env/kaggle/`. `ortam-kaggle.md` ayrı dosya olarak yok (isteğe bağlı) |
| `literatur-cipa.md` + `references-cekirdek.bib` | [x] | |
| `data_manifest.md` (hash, split, sızıntı sayısal, lisans, seed'li val) | [x] | |
| `rakip/KURULUM.md`, `YAMALAR.md`, `rakip_kos.py` | [x] | Y0: rakip yamasız |
| `replikasyon.md` YEŞİL, ≥3 seed, seed'ler farklı | [x] | Test bilgi satırı (94.60 ∈ bant) bu belgede; `replikasyon.md`'ye ek satır olarak eklenebilir (şef) |
| `hata-analizi.md` + kırılım CSV + betik, **kazanan için yeniden koşulmuş** | [ ] **kısmen** | CSV'ler `hata-analizi-*.csv` adıyla. `k35_hata_analizi.py --runs <H01 val> --etiket H01` **koşulmadı**: önce/sonra tablosu yok (sınıf ve artefakt kırılımları tahlil-tur1/2 ve bu belgede var). Şef/tahlilci, CPU ≈1 dk, val verisiyle |
| Kartlar koşumdan önce, tek değişken, Sonuç dolu; `SIRALAMA.md` güncel | [x] / [ ] | ONKAYIT 4/4 OK; Sonuçlar `H0*-sonuc.md`'de. `SIRALAMA.md` 2026-10-15'ten beri değişmedi (hash kapsamında); kapanış durumu ayrı bir notla eklenmeli. Yerel mtime'lar zip açılımıyla bozuldu (§1-f) |
| Kuyruklar: jsonl + beklenti.json + KUYRUK.done; beklenti raporları | [x] | 8 kuyruk; `tur1-h02b` ön-kayıtlı kural gereği koşulmadı (done yok, gerekçeli). Durdurulan kuyruk yok, `tesis-*.md` gerekmiyor |
| Yarım/yetim koşum yok; `BILDIRIM.log` tam | [x] | Damgasız klasör 0. rc ≠ 0 olan 8 damganın hepsi CPU dumanı (README) |
| `leaderboard.csv/md` (val), n<3 makaleye girmiyor, eşleştirilmiş p | [x] | H02 n=1 etiketi (§1-c) |
| **`ablasyon.csv`** | [ ] **eksik** | Dosya yok. İçerik baseline/H01 (val + test). Şef, CPU, mevcut koşumlardan |
| Test kilidi bir kez; `-test` varyantları; test leaderboard; beyan | [x] | 3 test leaderboard; kilit kaydı + parquet beyanı |
| `karar.md`: üç çıkış, **seçilen çıkış (kullanıcı)**, tez, katkı, sınırlılıklar | [ ] **kullanıcı seçimi bekleniyor** | Bu belge; seçim §10 |
| **`gunluk/deney-gunlugu.md`**: tur satırları, arıza tablosu, bütçe sayacı, başarısız denemeler | [ ] **büyük ölçüde eksik** | Tur tablosu boş şablon (yalnız örnek satırlar), bütçe sayacı boş, tek oturum notu (Tur 1 A) var, arıza tablosunda 1 satır. Bilgi `orkestrasyon_durumu.md` ve tahlillerde mevcut. Şef doldurmalı: tur 0–2 + K5 satırları, oturum A–D + K5, rc=143/4 uyku arızaları, Y13 plasebo yakalaması, bütçe 22.0/25 |
| Deney kanıt paketi (5'li) | [ ] | (1) günlük ✗; (2) replikasyon ✓; (3) ablasyon ✗ (csv); (4) ≥3 seed istatistik ✓; (5) başarısız denemeler analizi ✓ (bu belge §6 + H0*-sonuc), günlükte ✗ |
| `orkestrasyon_durumu.md`: K0–K5 işaretli, K6 devir satırı, liste kopyası | [ ] | K5 hâlâ açık; kullanıcı seçiminden sonra şef |
| `dashboard/durum.js` güncel, kapı notu | [ ] kısmen | Son not 2026-10-29 05:38 (K5 YEŞİL). Karar notu ve `dashboard_guncelle.py` gerekiyor (şef) |

**K6 öncesi asgari iş (hepsi CPU, GPU gerektirmez):**
1. Günlük doldurulacak.
2. `ablasyon.csv` yazılacak.
3. `k35_hata_analizi.py` H01 için koşulacak.
4. `SIRALAMA.md` için kapanış notu yazılacak.
5. Kullanıcı seçimi `karar.md` ve `konu.md`'ye işlenecek.
6. Orkestrasyon ve dashboard güncellenecek.

---

## 10. Kullanıcı kararı gerekenler

1. **Çıkış seçimi:** A (önerilen; iyileştirme, dar kapsam), B (analiz/protokol çerçevesi) veya C. Seçim buraya ve `konu.md`'ye
   yazılır.
2. **H02'nin yeri:** tek ensemble (n=1) olduğu için ana tabloda "karşılaştırma satırı, tek ensemble" dipnotuyla mı (öneri) yer
   alacak, yoksa yalnız başarısız denemeler tablosunda mı?
3. **ρmax sunumu:** birincil sütun ön-kayıt gereği ρmax'sız kalır. ρ0.3/0.2 ana tabloda ek sütun mu olsun, ayrı bir duyarlılık
   tablosunda mı (öneri: ayrı tablo + özet cümlesinde ρ0.3 değeri)?
4. **Kalan ≈3 GPU-sa:** mekanizma kontrolü (≈5.4 sa) ve ADA oranı (≈5.5 sa) sığmıyor. İkisi sınırlılık olarak mı yazılsın
   (öneri), yoksa ek bütçe mi açılsın? **Not:** bundan sonra açılacak her val kartı "test görüldükten sonra" etiketi taşır ve
   makalede beyan edilir (D1). Test yeniden açılmaz.
5. **Hedef dergi düzeyi:** konu kartı "Workshop / SCI-E" diyor, K6 varsayılanı Q1. Mekanizma kontrolü olmadan Q1 iddiası risklidir.
   Hedef teyit edilsin.
6. **İsteğe bağlı insan işi:** 50 başarılı adversaryal örnekte elle etiket-geçerlilik kontrolü (GPU 0) yapılsın mı? Sınırlılık 8'i
   sayısallaştırır.
7. **Eksiklerin sahibi:** günlük, `ablasyon.csv`, H01 hata-analizi koşumu ve SIRALAMA notu K6'dan önce şef tarafından tamamlansın
   mı (öneri: evet, hepsi CPU)?

## Ek (2026-11-05): İnsan geçerlilik kontrolü
50 başarılı TextFooler test saldırısı (s0, 25 baseline + 25 H01, kaynak gizli, tek işaretleyici). Etiket korunumu: B 0.92 [0.75, 0.98], H01 0.84 [0.65, 0.94], Fisher p = 0.67. Anlam tam korunan: 4/25 her kolda. Doğal olmayan: 17/25 ve 19/25. Makaleye girecek iddia: "Başarılı saldırıların çoğu etiketi korur, ama anlam ve doğallık sıklıkla bozulur. Bu oranlar iki modelde benzerdir, dolayısıyla H01'in kazancı daha geçersiz saldırılardan kaynaklanmaz." Bu cümle düşük güç (n=25/kol) ve tek işaretleyici sınırlılığıyla birlikte verilecek. Ayrıntı: `sonuclar/gecerlilik/gecerlilik-sonuc.json`.

## Ek (2026-11-07): H04 mekanizma kontrolü — K1 (adversaryal seçim baskın)
Yalnız val, test-sonrası, 3 seed. Aynı kaynak ve aynı k ile modelden bağımsız rastgele ikame TF-AuA'yı +6.4 puan artırıyor; H01'in kazancı +28.4 (R = 0.22 [0.18, 0.27]). H01 − H04 farkı +22.1 [+20.1, +24.1], p = 0.004. PWWS'de tutarlı (R = 0.22). Makale kapsamına etkisi: ana iddia (H01, test) değişmez. Tartışma ve analiz bölümüne "kazanç, ikamelerin adversaryal seçilmesinden gelir; eşdeğer miktarda eş-anlamlı veri artırması bunun beşte birini verir" bulgusu eklenir. Bulgu keşif etiketiyle verilir ve kandırma-aralığı ihlali raporlanır. Ayrıntı: `hipotezler/H04-sonuc.md`.
