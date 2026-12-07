# Tur 2 Tahlili (K4c) — AG News / BERT-base: H03 (FreeLB K=2) + PWWS-500 val ölçümü (baseline, H01)

*deney-tahlilci · mod 2 (tur tahlili) · 2026-10-25. Girdiler: `leaderboard-tur2-{val_aua_textfooler,val_accuracy,val_aua_artefaktsiz}.md`,
`beklenti-tur2-{pwws,h03,h03b}-asama*.md` (aşama 3'te 0 ihlal; tek uyarı kuyruk başına min_kosum), kart `H03.md`
(`sha256sum -c hipotezler/ONKAYIT.sha256` → 4/4 OK), tur 1 tahlili ve koşum çıktıları. Bağımsız yeniden hesap:
`scripts/tahlil_tur2.py` (CPU, saniyeler). Betik yalnız `saldiri_sonuclari.jsonl`, `preds_val.npz`, `metrics.json` ve train
parquet'i okur, `tahlil_tur1.py` ile aynı yöntemleri kullanır (bootstrap rng 2026, B=10 000; artefakt regex'i; post-hoc ρmax).
**Test açılmadı.** Bütün sayılar `sonuclar/tahlil-tur2-sayilar.json`'da. Kart sonucu `hipotezler/H03-sonuc.md`'de; kart dosyasına dokunulmadı.*

## 0. Tur özeti

| Kart / ölçüm | n | Birincil | Δ vs ebeveyn (puan) | p / GA95 | val_acc (Δ) | Artefaktsız (Δ) | Kural bayrağı | Öneri |
|---|---|---|---|---|---|---|---|---|
| baseline | 3 | TF-AuA 0.158 ± 0.020 | — | — | 0.9506 | 0.154 | — | ebeveyn |
| **H03** FreeLB K=2 | 3 | TF-AuA **0.1823 ± 0.0219** (.195/.195/.157) | **+2.43** | t p = 0.421; örnek-bootstrap [+1.2, +3.6] | 0.9526 (**+0.19**, p = 0.020) | 0.181 (+2.7) | 0 | **ÖLDÜR** (kural a) |
| PWWS-500 ölçümü (kart değil) | 3+3 | PWWS-AuA B 0.357 → H01 **0.617** | **+26.07** | t p = 0.003; bootstrap [+23.0, +29.3] | — | 0.361 → 0.615 (+25.4) | 0 | Tur 1 sarı uyarısı (ii) **büyük ölçüde kapandı** |

**Lider değişmedi:** H01 (TF-AuA 0.442, val_acc 0.9509). Tur 2'de lideri geçen varyant yok.

**Şef sayılarının doğrulaması — farklılık yok, iki nüans var:**

| Kalem | Şef | Tahlilci (bağımsız) | Durum |
|---|---|---|---|
| H03 AuA | .195/.195/.157, ort .1823, Δ +2.43, p = 0.42 | aynı; p = 0.4213 | ✓ |
| H03 val_acc | .9532/.9538/.9507, Δ +0.20, p = 0.02 | 0.95317/0.95383/0.95067, ort 0.95256, **Δ +0.194**, p = 0.0202 | ✓ Nüans: Δ, yuvarlanmadan +0.19. Durma kuralının +0.2 eşiğinin hemen altında (§5) |
| H03 artefaktsız | .194/.196/.154 | 0.1944/0.1957/0.1540 (aynı regex, kayıttan yeniden hesap = metrics) | ✓ Nüans: orkestrasyon günlüğündeki "artefaktsız .181" ortalamadır; Δ +2.74 |
| PWWS B / H01 | ort .357 / .617, Δ +26.0 | 0.3567 / 0.6173, Δ +26.07, p = 0.0031 | ✓ |
| PWWS artefaktsız | .361 → .615 | 0.3608 → 0.6150 (400/seed) | ✓ |
| Transfer B0 → H01 | ≈ .90 | 0.908 / 0.902 / 0.901 | ✓ |

---

## 1. Kırmızı bayrak taraması

| Bayrak | H03 | PWWS ölçümü |
|---|---|---|
| Δ > "görülmemiş" eşiği | Hayır. +2.4 < +25, AuA 0.195 < 0.60; val_acc 0.9538 < 0.956; Δacc +0.19 < +0.8 | Hayır. H01 PWWS-AuA 0.638 maksimum. PWWS için ayrı tavan yok; TF tavanı (0.60) aşılıyor ama TF tavanı PWWS'ye uygulanmaz: baseline'ın PWWS-AuA'sı zaten 0.357 (TF 0.158), yani PWWS bu kurulumda daha zayıf bir saldırı. Δ +26.1 < +35 |
| Ebeveynle bit-bit aynı | Hayır. FreeLB 3/3 aktif (10 689 yükseliş adımı, ‖δ‖ 0.0416 > başlangıç 0.0289); seed başına 106–125 örnekte sonuç farklı | Hayır. H01 ile B kayıtlarında aynı-sonuç oranı 0.40 (metrics `pwws_kayit_ayni_oran_vs_ebeveyn`) |
| n < 3 | Hayır | Hayır (3 + 3) |
| İkincil metrikte gizli bedel | Eğitim ×1.97, GPU0 belleği ×1.20 (3 919 vs 3 271 MiB). Kalibrasyon değişmedi. M7 satırı zorunlu | — (değerlendirme) |
| Beklentinin tersi, mekanizma yok | Yön beklenen, büyüklük bandın (+4…+10) altında. s2'de ters yön var, ama seed varyansıyla açıklanıyor (§2.2) | Yön beklenen |
| Doygun benchmark'ta gürültü içi Δ | **Evet** (AuA ekseninde seed gürültüsü ölçeğinde, §2.3) | Hayır |
| Yol sağlaması | Saldırı temiz uyumu 1.0; köprü farkı ≤ 0.0003; ön-uçuşta K=0 kolu standart Trainer ile eşdeğer (tur 2 hazırlık denetimi) | B s0'ın kendi TF metinleri kendisine verildiğinde doğru oranı 0.0013 (≈ 0 olmalı): transfer yolu doğru. PWWS 2-GPU bölme eşdeğerliği `20261020-150346` ile doğrulandı |

Kural bayrağı sayısı: **0.**

---

## 2. H03 — FreeLB, K=2 (ebeveyn baseline)

### 2.1 S — Sonuç (ölçüm okuması)
- **Birincil:** AuA 0.1823 ± 0.0219 (0.195 / 0.195 / 0.157), baseline 0.158 ± 0.020. Δ **+2.43** (seed: +4.5 / +5.2 / −2.4; fark std'si 4.2).
  Eşleştirilmiş t p = 0.421, Welch p = 0.231.
  - Örnek-bootstrap (seed ortalaması) GA95 [+1.2, +3.6]. Bu aralık **eldeki üç modele koşullu**; eğitim varyansını içermez.
    Seed başına GA'lar [+2.3, +6.7] / [+3.1, +7.4] / [−4.4, −0.4].
  - McNemar (H03 iyi / B iyi): s0 85/40 (p = 1e-4), s1 86/34 (p < 1e-4), s2 **41/65 (p = 0.025)**.
- **Temiz:** val_acc 0.9526 ± 0.0017. Δ **+0.19** (+0.20 / +0.25 / +0.15), t p = 0.020. Örnek-bootstrap (6 000 val, seed ortalaması)
  [+0.04, +0.39]. Seed başına McNemar p = 0.23 / 0.08 / 0.34: tek tek seed'lerde anlamsız, yön 3/3 tutarlı. MDE₃ = 0.51'in altında.
  Sınıf Δacc: World +0.33, Sci/Tech +0.60, Sports −0.02, Business −0.04.
  - **Lider H01'e göre:** +0.16 (p = 0.11; bootstrap [−0.04, +0.39]). Temiz eksende de H01'den ayrışmıyor.
- **Artefakt (Z6):** artefaktsız 0.181 vs 0.154, Δ +2.7 (p = 0.40); genel Δ'nın 1.13 katı. HTML (45): −2.2; ajans (163): +2.2.
  Gürültü ölçeğinde.
- **Sınıf ΔAuA:** World +1.9 (seed +4.8 / −0.4 / +1.2), Sports +4.3, Business +0.5, Sci/Tech +3.1. Hedeflenen World'de tutarlı
  bir kazanç yok.
- **Kalibrasyon:** ECE 0.0268 (0.0275, p = 0.83), NLL 0.167 (0.174, p = 0.40).
- **Saldırı istatistikleri:** ASR 0.808 (0.833). Ortalama sorgu 345 (326; +19, p = 0.085). Değişen kelime %26.2 (%24.8).
  Saldırı daha çok çalışıyor ama nadiren başarısız kalıyor.
- **Post-hoc ρmax:**

  | ρmax | B | H03 | Δ | p |
  |---|---|---|---|---|
  | yok (birincil) | 0.158 | 0.182 | +2.4 | 0.42 |
  | 0.5 | 0.199 | 0.227 | +2.8 | 0.41 |
  | 0.3 | 0.455 | 0.495 | +4.1 | 0.24 |
  | 0.2 | 0.606 | 0.646 | +4.0 | 0.09 |
  | 0.1 | 0.792 | 0.808 | +1.7 | 0.06 |

  H01'in tersine, H03'ün küçük kazancı düşük-orta pertürbasyon bölgesinde. Ağır pertürbasyonlu saldırılara (ρ > 0.3) karşı neredeyse
  hiç kazanç yok. Li 2021 protokolüne yakın ρmax 0.3 okumasında bile Δ +4.1, literatürdeki FreeLB +12.5'inin üçte biri.
- **Mekanizma testi (kart: "medyan marj ebeveynden yüksek olmalı"):** H03 marjı 7.31 / 7.31 / 7.30, ebeveyn 6.56 / 7.22 / 7.26 →
  Δ +0.74 / +0.09 / +0.03. Yalnız s0'da belirgin. Marj farkı ile ΔAuA aynı sırada değil (s1: en büyük ΔAuA, küçük Δmarj).
  Marj çeyreklerine göre sağ kalım Q1 0.04–0.06 → Q4 0.23–0.32; K3.5 deseni (Q1 %5.2 → Q4 %25.2) korunuyor.
  **Mekanizma kısmen tuttu:** marj–sağ kalım bağı var, ama FreeLB K=2 marjı sistematik olarak artırmıyor.

### 2.2 D — Doğrulama: s2 neden baseline'ın altında?
| Test | Ölçüm | Hüküm |
|---|---|---|
| FreeLB gerçekten çalıştı mı? | 3/3 koşumda yükseliş adımı 10 689/10 689, ‖δ‖ ortalaması 0.04163 (üç seed'de aynı ‖δ‖: normalize adım + sabit başlangıç büyüklüğü beklenen davranış), adım süresi ×1.95. NaN 0 | Plasebo değil |
| s2 bir arıza mı? | H03 s2'nin temiz acc'si (0.9507) ve eğitim eğrisi (en iyi epoch 3, kayıp düştü) diğer seed'lerle aynı profilde. Saldırı temiz uyumu 1.0 | Arıza belirtisi yok |
| s2 farkı saldırı örneklemesinden mi geliyor? | Hayır. Aynı 1 000 örnekte McNemar p = 0.025. İki model arasındaki fark gerçek, ama **bu iki modele** ait | Model düzeyi fark |
| Baseline s2 aykırı mı? | Baseline AuA 0.150 / 0.143 / **0.181**. s2 en yüksek; seed'ler arası açıklık 3.8 puan. H03 s2 (0.157), B s0 ve B s1'den yüksek (+0.7 / +1.4) | **Şanslı baseline seed'i** |
| Seed eşleştirmesi varyansı düşürüyor mu? | Hayır. B ve H03 seed değerleri ters yönde (B en iyi s2, H03 en kötü s2). Eşleştirilmiş fark std'si 4.2, iki kolun tekil std'sinden (2.0 / 2.2) büyük. Aynı seed'in H03–B sağ kalım Jaccard'ı 0.47–0.52, farklı baseline seed'leri arası 0.40–0.48: ortak başlangıç ve veri sırası yalnız hafif bir ortaklık bırakıyor | Seed eşleştirmesi bu metrikte bilgi taşımıyor |
| Çapraz çiftler | 9 H03 × B çiftinin 8'i pozitif; ortalama +2.43 (eşleştirilmiş ortalamayla aynı); aralık −2.4…+5.2 | Küçük pozitif kayma + seed gürültüsü |

**Sonuç:** s2'nin baseline altında kalması eğitim seed varyansından geliyor (baseline AuA seed std 2.0 puan). Etki (+2.4) bu
varyansla aynı ölçekte. 3 seed'le "küçük pozitif etki" ile "etki yok" ayırt edilemiyor. Ön-kayıtlı MDE₃ (8.9) bunu önceden
söylüyordu.

### 2.3 I — İhtimal (literatürle uyum)
Çıpa: Li 2021 FreeLB +12.5 (K=5, 10 epoch, ρmax 0.3); Hoang 2024 +13.1. Kart, K=2 ve 3 epoch nedeniyle bandı bilerek +4…+10'a
indirmişti. Gözlenen +2.4 (ρ0.3 okumasında +4.1), indirilmiş bandın da altında. Olası nedenler (ölçülmüş olan işaretli):
1. **Tek yükseliş adımı** (K=2 → 1 güncelleme, ölçüldü: δ normu 0.029 → 0.042). Pertürbasyon büyük ölçüde rastgele başlangıç
   gürültüsü düzeyinde kalıyor. Gömme normlarına göre göreli büyüklük burada ölçülmedi.
2. **3 epoch** (Li'de 10). Ölçülmedi; bu çalışmada K ve epoch ayrıştırılmadı.
3. **Ön-uçuş K=0 / K=2 kolları** (20 000 örnek, 1 epoch, ilk 100 saldırı örneği, 2 seed):

   | kol | AuA | val_acc | marj medyanı |
   |---|---|---|---|
   | K=0 (FreeLB yok) | 0.12 / 0.16 | 0.9272 / 0.9265 | 4.22 / 4.09 |
   | K=2 | 0.14 / 0.12 | 0.9267 / 0.9287 | 4.20 / 4.13 |

   K2−K0 = −1.0 puan, bootstrap [−5, +3]. Bu ölçekte gürültüden ayrılan bir yükseliş sinyali yok. Ancak ön-uçuş zaten bunun için
   güçsüzdü: 100 örnekte binom SE ≈ 3.7 puan ve tam koşumların ilk 100 örneğindeki H03−B farkı da 0.0. Ön-uçuşun AuA'sı gürültü
   ile yükselişi ayırt edemez. Bunun öğrettiği yöntemsel ders: n=100'lük ön-uçuş AuA'sı yalnız mekanik (P) kapı olarak kullanılmalı,
   etki (E) kanıtı olarak değil.
4. **Sızıntı / maskeleme yok:** sorgu sayısı arttı (+19), ASR düştü. Gradyansız saldırıya maskeleme etkisi beklenmez, kalibrasyon da
   değişmedi.

Doygun temiz eksende +0.19'luk temiz kazanç literatürle uyumlu (Li +0.2, Hoang −0.07), ama MDE₃ altında. **Yan bulgu olarak** yazılır:
"tutarlı yön, n=3'te t p = 0.02; seed başına anlamsız". Ön-kayıtlı birincil metrik değildir ve tez kurulmaz.

### 2.4 Karar: **ÖLDÜR** (ön-kayıtlı kural a)
- (a) ort ΔAuA +2.43 < +3.0 → ÖLDÜR. (b) tetiklenmedi.
- TUT (Δ ≥ +8.9 veya p < 0.05) sağlanmadı. BELİRSİZ bandına 0.57 puan uzakta.
- Örnek-bootstrap GA'sı [+1.2, +3.6] eşiği (+3.0) kapsıyor. Ama kural ön-kayıtta nokta tahmini üzerine yazıldı ve bootstrap eğitim
  varyansını içermiyor. Kural olduğu gibi uygulanır (M9; eşik gevşetilmez).
- BELİRSİZ çıksaydı bile 5 seed (≈8 sa) bütçeye sığmazdı.
- Ablasyon planı (K=1 gürültü kontrolü) kart kazanmadığı için düşer.

**Başarısız denemeler (D4) cümlesi:**
> FreeLB gömme-uzayı adversaryal eğitimi (K=2, 3 epoch, TextDefender adım ayarları), eğitim maliyetini 1.97 katına çıkarırken
> uyarlamalı TextFooler altındaki doğruluğu 15.8'den 18.2'ye taşıdı (Δ +2.4 puan, p = 0.42; seed Δ'ları +4.5 / +5.2 / −2.4). Bu
> artış ön-kayıtlı öldürme eşiğinin (+3.0) ve literatürde K=5 / 10 epoch'la bildirilen kazancın (+12.5) altında; büyüklüğü
> seed'ler arası eğitim varyansıyla (2.0 puan) aynı ölçekte. Post-hoc ρmax 0.3 okumasında Δ +4.1. Temiz doğrulukta küçük ve
> tutarlı bir artış (+0.19 puan, MDE₃ altında) görüldü, kalibrasyon değişmedi. Tek yükseliş adımlı FreeLB, aynı tarifle
> eğitilmiş ayrık ADA'nın (+28.4) çok gerisinde kaldı.

---

## 3. PWWS-500 val ölçümü (baseline 3 seed + H01 3 seed; kart değil, değerlendirme eki)

Kurulum: TextAttack 0.3.10 `PWWSRen2019`, uyarlamalı (her model kendisine saldırılıyor). Örnekler: 1 000'lik TF alt kümesinin
round-robin ilk 500'ü (`ag_news_val_saldiri500_pwws_seed2026.json` = `alt[:500]`, assert; 125/sınıf). PWWS aday uzayı WordNet
eş-anlamlıları, sıralama kelime belirginliği × olasılık değişimi. TF'den farklı olarak counter-fitted gömme, USE ve POS kısıtı yok.

### 3.1 S
- **AuA:** B 0.352 / 0.344 / 0.374 (0.357 ± 0.016), H01 0.638 / 0.604 / 0.610 (0.617 ± 0.018). Δ **+26.07** (+28.6 / +26.0 / +23.6),
  t p = 0.0031.
  - Örnek-bootstrap [+23.0, +29.3]; seed başına [+24.6, +32.8] / [+22.0, +30.2] / [+19.4, +27.8].
  - McNemar (H01 iyi / B iyi) 147/4, 135/5, 131/13 (üçü de p < 1e-20).
- **Artefaktsız** (400/seed): 0.361 → 0.615, Δ **+25.4** (p = 0.006; [+22.1, +28.9]), genel Δ'nın 0.98 katı. HTML (20) +21.7,
  ajans (80) +30.4.
- **Sınıf ΔAuA:** World **+34.7** (0.28 → 0.63), Sports +28.0, Business +25.1, Sci/Tech **+16.5** (0.38 → 0.55). Aynı 500'de TF
  Δ'ları: World +31.7, Sports +42.1, Business +20.8, Sci/Tech +17.9. Sınıf sırası iki tarifte de aynı yönde: Sci/Tech en az kazanan
  sınıf. Tur 1 uyarısı (iii), yani ön-kayıtlı Sci/Tech iddiasının yanlışlanması, ikinci tarifte de tekrarlandı.
- **Saldırı istatistikleri:** ASR 0.622 → 0.346. Başarılı saldırıda değişen kelime %18.7 → %18.6 (fark yok, p = 0.94), sorgu 306 → 308.
  H01'e karşı başarılı olan PWWS saldırıları, baseline'a karşı olanlardan daha ağır değil.
- **Post-hoc ρmax (PWWS):** 0.3 → Δ +20.9 (p = 0.002), 0.2 → +14.7, 0.1 → +8.5. TF'deki ρ0.3 Δ'sı +19.8 ile aynı ölçekte.

### 3.2 Tarife özgüllük (tur 1 sarı uyarısı ii) — yeniden değerlendirme
| Okuma (aynı 500 örnek, aynı modeller) | Δ (puan) | GA95 |
|---|---|---|
| TF (eğitim tarifi), tur 1 kayıtları | +28.1 (p = 0.006) | [+25.0, +31.4] |
| PWWS (farklı aday uzayı ve arama) | +26.1 (p = 0.003) | [+23.0, +29.3] |
| **Oran PWWS-Δ / TF-Δ** | **0.93** | [0.81, 1.06] |
| PWWS-Δ − TF-Δ | −2.1 | [−5.9, +1.6] |
| İki saldırıya birden dayanma | B 0.11–0.15 → H01 0.39–0.42 | |

**Yorum:**
- Tur 1'deki "kazanç TextFooler tarifine özgü olabilir" uyarısı **büyük ölçüde kapandı.** TF-eğitimli statik ADA, farklı aday uzaylı
  ve farklı aramalı bir kelime-ikame saldırısında da TF kazancının %93'ünü (GA 81–106) koruyor. Farkın sıfırdan ayrıldığı
  söylenemez.
- Bu, çapraz-tarif kazancı (TF ile eğit, PWWS ile ölç). Li 2021'in +19.5'i ise ters yönde çapraz tarif (PWWS ile eğit, TF ile ölç;
  lit-çıpa §4 düzeltmesi). Çapraz tarif büyüklüğü artık literatürle aynı yapıda kıyaslanabilir: ρ0.3'te +20.9 ile +19.5.
- **Kalan kapsam sınırı (yeni sarı uyarı ii′):** iki saldırı da **kelime düzeyinde eş-anlamlı ikamesi.** WordNet ve counter-fitted
  komşulukları kısmen örtüşür (örtüşme burada ölçülmedi). Karakter düzeyi (TextBugger) ve bağlamsal MLM (BERT-Attack) saldırılarına
  genelleme ölçülmedi. Makale iddiası "kelime-ikame saldırı ailesinde, iki tarifte" diye sınırlanmalı, "genel dayanıklılık" denmemeli.

### 3.3 `val_aua_tf_transfer_b0` anahtarlarının yorumu
Tanım (`pwws_olc.py`): baseline s0'ın 1 000 örnekteki TF çıktıları (797 başarılı saldırılmış metin + diğerlerinde özgün metin),
yeni saldırı yapılmadan hedef modele ileri geçişle veriliyor. Doğru oranı = transfer AuA.

| Hedef model | transfer AuA | B0'ın başarılı metinlerinde doğru | uyarlamalı TF-AuA | transfer − uyarlamalı |
|---|---|---|---|---|
| B s0 (kaynak, yol sağlaması) | 0.151 | 0.0013 (≈ 0, doğru) | 0.150 | +0.1 |
| B s1 / B s2 | 0.523 / 0.568 | 0.46 / 0.52 | 0.143 / 0.181 | +38.4 (ort) |
| **H01 s0 / s1 / s2** | **0.908 / 0.902 / 0.901** | 0.93–0.94 | 0.446 / 0.441 / 0.440 | **+46.1** (ort) |

- **(1) Seed'ler arası transfer yarım:** B s0'ın başarılı adversaryal metinlerinin yaklaşık yarısı başka bir baseline seed'ini de
  kandırıyor.
- **(2) H01 ≈ 0.90 genel dayanıklılık değil.** H01'in ADA'sı **tam olarak bu kaynak model (B s0)** kullanılarak üretildi (train
  örneklerinde). Bu yüzden B s0 transferi, H01'in eğitim dağılımına en yakın saldırı. Kaynağa özgü olmayan karşılaştırmada H01'in
  avantajı +35.8 (H01 0.904, B s1/s2 0.546). Bu ADA'nın kaynağını "aşılama" etkisini de içeriyor; ayrıştırılmadı.
- **(3) Protokol bulgusu (H02 ile aynı yön):** transfer okuması uyarlamalı saldırıya göre dayanıklılığı H01 için **+46.1**,
  baseline için +38.4, H02 ensemble'ı için +50.7 puan abartıyor. Makale açısından: statik/transfer değerlendirme, ADA'yı
  0.90'lık bir dayanıklılık gibi gösterirken uyarlamalı saldırı 0.44 veriyor. Ana tablo uyarlamalı kalmalı (K5 planı §3).

### 3.4 Karar etkisi
H01'in TUT'u güçlendi: kazanç ikinci bir saldırı tarifinde de aynı büyüklükte, artefaktsız alt kümede de tutuyor. ρmax 0.3'te iki
tarifte +20 civarında. Sarı uyarılar güncellendi:
- (i) ρmax duyarlılığı: geçerli, iki tarifte raporlanacak.
- (ii) Tarife özgüllük: **kapandı**. Yerine (ii′) "yalnız kelime-ikame ailesi" sınırı geldi.
- (iii) Sci/Tech: iki tarifte de tekrarlandı.
- (iv) Tek ADA üretimi: geçerli.

---

## 4. Leaderboard ve ebeveyn zinciri
- Zincir: baseline → H01 (TUT, lider). baseline → H02 (ÖLDÜR). baseline → H03 (ÖLDÜR). Kesintisiz, her kart tek değişkenli.
- Test anahtarı: incelenen 3 H03 + 6 PWWS `metrics.json`'unda `test_` yok (betik assert'i H03 için; PWWS için `m4_testsiz=1`).
- Yarım koşum yok (BILDIRIM.log: tur2-h03b 4/4 rc=0).

---

## 5. Bütçe sayacı ve durma kuralı

| Kalem | GPU-sa | Kaynak |
|---|---|---|
| Tur 1 (Oturum A 2.5 + B 5.5) | 8.0 | tahlil-tur1 §6 |
| Tur 2 Oturum C (tur2-pwws 18 + tur2-h03 8 koşum) | ≈4.5 | şef |
| Tur 2 Oturum D (tur2-h03b 4/4; kuyruk 21 261 s = 5.9 sa + kurulum) | ≈6.0 | BILDIRIM.log |
| **Toplam kullanılan** | **≈18.5 / 25** | |
| Kalan | ≈6.5 | |
| K5 rezervi | 4.5 | |
| **Serbest** | **≈2.0** | |

Not: Tur 2 planı ≈11 sa idi, gerçekleşen ≈10.5 sa.

**Durma kuralı** (konu.md: "ardışık 2 turda en iyi varyantın validation Δ'sı < +0,2 puan (acc) ve saldırı-altı acc'de anlamlı
kazanç yoksa → K5"). **Yorumum:** "Δ", turun en iyi yeni varyantının **o anki lideri** geçme miktarıdır. Tur 1 öncesinde lider
baseline, tur 1 sonrasında H01. "Anlamlı kazanç" = p < 0.05 ve Δ ≥ MDE₃ (SIRALAMA §3'teki uygulamayla aynı). Bir turun "kazançsız"
sayılması için iki koşulun birlikte sağlanması gerekir.
- **Tur 1:** H01 baseline'ı AuA'da +28.4 (p = 0.002) geçti → kazançlı tur. Sayaç 0.
- **Tur 2:** turun en iyisi H03. Lider H01'e göre Δacc +0.16 (< +0.2, p = 0.11) ve ΔAuA −26.0 → **kazançsız tur.** Sayaç 1/2.
  Alternatif okuma (baseline'a göre): Δacc +0.19 (< +0.2) ve ΔAuA +2.4 (p = 0.42, MDE altında) → yine kazançsız. Sayaç her iki
  okumada da 1.
- **Sonuç:** Durma kuralı **resmen tetiklenmedi** (ardışık 2 tur gerekiyor, 1 var). Tur sayısı 2/6.

**Bütçe kuralı (M10) ise K4'ü kapatıyor.** Serbest ≈2.0 sa. Anlamlı bir yeni varyant kartının en ucuzu ≈5 sa (eğitim ×3 seed
+ saldırı; ör. ADA %5 ≈5.5, mekanizma kontrolü ≈5.4, H01b, RoBERTa ≥5.6). Üçüncü bir tur ancak K5 rezervine girilerek
koşulabilir; bu da test protokolünü riske atar.

**Kalan ≈2 sa'te koşulabilecek ucuz işler:**

| Aday | Maliyet | Bilgi değeri | Öneri |
|---|---|---|---|
| CPU analizleri (ρmax, sınıf, transfer, iki-saldırı sağ kalımı, marj) | 0 GPU | Hepsi bu tahlilde yapıldı | Tamam |
| H01-ens3 uyarlamalı (val) | ≈0.8 sa + yeni ön-kayıtlı kart | Düşük. H02 −1.4 ve H01 seed'lerinin sağ kalım Jaccard'ı 0.67–0.69 (baseline 0.40–0.48), yani çeşitlilik daha az. Beklenen Δ ≈ 0 veya negatif. Yalnız "AT ensemble'ı da kazanmıyor" cümlesini tamamlar | **Hayır** (isteğe bağlı; aşağıdaki pay daha değerli) |
| K5 pay / yeniden koşum tamponu | ≈2.0 sa | Yüksek. Kaggle uyku/ckpt sorunları geçmişte koşumları rc=4/143'e düşürdü. K5 tahmini en kötü durumda rezervi aşabilir (k5-test-plani §4) | **Evet** |
| 50 örneklik adversaryal metin etiket-geçerlilik kontrolü (insan zamanı, GPU 0) | 0 GPU | Orta. "Başarılı saldırıların çoğu etiket korumuyor" uyarısını sayısallaştırır (tur 1 §5-5) | İsteğe bağlı, K5'e paralel |

**Öneri: K4 döngüsü kapanır → K5.**
- Gerekçeler: bütçe kuralı (serbest 2.0 < en ucuz kart ≈5 sa); lider sabit ve güçlü (H01 iki tarifte doğrulandı); kalan sorular
  (ADA oranı, mekanizma kontrolü, ADA üretim varyansı) bütçeye sığmıyor ve sınırlılık olarak yazılabilir.
- Serbest 2 sa K5 tamponu olarak tutulur. H03 ve H02'nin test satırları dahil tüm K5 paketi ≈3.9 sa (k5-test-plani §4).

---

## 6. K5'e taşınan riskler (tur 1 listesinin güncellenmiş hâli)
1. **Kapsam:** dayanıklılık iki kelime-ikame tarifinde gösterildi. Karakter düzeyi ve MLM saldırıları ölçülmedi (sınırlılık).
2. **ρmax duyarlılığı:** TF ve PWWS'de ρ0.3 / 0.2 satırları post-hoc olarak verilir.
3. **Mekanizma kontrolü** (rastgele ikame, ≈5.4 sa) ve **ADA oranı** ablasyonu bütçeye sığmıyor → sınırlılık.
4. **ADA tek üretim** (s0'a karşı): seed std'si üretim varyansını içermiyor. Ayrıca B s0 transferi H01 için kaynak-içi.
5. **H03 negatif sonuç:** K ve epoch ayrıştırılmadı. "FreeLB işe yaramaz" değil, "**bu bütçe ayarında** (K=2, 3 epoch) ayırt
   edilemez" diye yazılır.
6. **Sci/Tech** iki tarifte de en az kazanan sınıf. Business↔Sci/Tech karışıklığı (Z2) ile ilişkisi tartışmada ele alınır.
7. **Test bir kez** (k5-test-plani §6).

---

*Orkestratöre: mod 2 · `sonuclar/tahlil-tur2.md` · H03 **ÖLDÜR** (kural a, Δ +2.43 < +3.0) · PWWS: H01 kazancı çapraz-tarifte
korunuyor (oran 0.93) → uyarı (ii) kapandı · kural bayrağı 0 · durma kuralı 1/2 (tetiklenmedi), bütçe kuralı K4'ü kapatıyor →
K5 önerilir.*
