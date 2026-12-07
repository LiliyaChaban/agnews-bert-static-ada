# Hipotez Sıralaması — EK: K5 sonrası mekanizma kontrolü (H04)

*hipotez-tasarimcisi · 2026-11-04 · K4a ek kart (test açıldıktan SONRA). Eski `SIRALAMA.md` (sha `381c5618…`, `ONKAYIT.sha256`
kapsamında) **değiştirilmedi**. Bu dosya onun ekidir. Kart ve bu ek `ONKAYIT-H04.sha256` ile kilitlenir (şef).*
*Girdiler: `orkestrasyon_durumu.md` (2026-11-04 kullanıcı kararı: çıkış A, mekanizma kontrolü için bütçe uzatımı ≈ 5.4 sa, yalnız
VAL, test-sonrası beyanıyla), `sonuclar/karar.md` (§6.1, §7 sınırlılık 1, §10-4), `tahlil-tur1.md` §2.3 ve §7.2, `tahlil-tur2.md` §3,
`H01.md` ablasyon planı (1), `H01-sonuc.md`, `varyantlar/H01_ada10/` (üretim kodu ve meta).*

## 0. Durum: kapanmış kartlar ve lider
| Kart | Karar | Neden (tek cümle) |
|---|---|---|
| **H01** statik TF-ADA %10 | **TUT**; K5'te **A (GEÇTİ)** | Val ΔAuA +28.4 (p = 0.002), test +28.7; PWWS'de korunuyor (val +26.1, test +23.0); temiz bedel yok |
| H02 3-seed ensemble | ÖLDÜR | Uyarlamalı ΔAuA −1.4 [−2.9, +0.07] < +2.0. Üyeler ortak kırılgan yönü paylaşıyor (He 2017) |
| H03 FreeLB K=2 | ÖLDÜR | ΔAuA +2.43 < +3.0 (p = 0.42). Tek yükseliş adımı, seed varyansı ölçeğinde |

Lider H01. H04 **seçim/liderlik adayı değildir**; H01'in mekanizma iddiasını sınar.

## 1. Bu ekte tek kart: H04, ve neden yalnız o
| Sıra | Aday | Hangi soruyu ayırır | Maliyet (GPU-sa) | P(net sınıf)* | Bilgi değeri | Karar |
|---|---|---|---|---|---|---|
| **1** | **H04**: eşleştirilmiş rastgele eş-anlamlı ikame (E1; aynı kaynak, aynı k_i, aynı aday uzayı ve kısıtlar, sorgu yok) | Adversaryal seçim mi, eş-anlamlı artırma mı? (karar.md §7-1: "hakemin en olası sorusu") | ≈ 5.8 (5.4–6.2); üretim CPU, 0 | ≈ 0.60 | Yüksek. Her sınıfın önceden yazılmış bir makale cümlesi var (H04 §D) | **Yaz, kullanıcı onayına** |
| — | E2 konum-eşleşmeli rastgele aday | Seçimin gücü konumda mı adayda mı? | ≈ 5.6 | — | Yalnız H04 K1/K3 çıkarsa anlamlı | Kart yazılmadı (koşullu, bütçe yok) |
| — | ADA oranı %5 (mevcut dosyadan alt örnek) | Doz-yanıt | ≈ 5.5 | — | Orta. Mekanizma iddiasını değiştirmez | Kart yazılmadı. Sınırlılık 2 |
| — | İkinci ADA üretimi (B s1'e karşı) | Üretim varyansı | ≈ 1.9 + 5.4 | — | Orta | Kart yazılmadı. Sınırlılık 3 |

\* P(net sınıf) = P(K1 ∪ K2 ∪ K4) H04 öncellerinden: 0.40 + 0.15 + 0.05. K3 (karma) de bir payla raporlanabilir bir sonuçtur.
Yalnız K5 ve K0 "bilgi yok" sayılır.

**Neden bu sıra?**
1. Kullanıcı ek bütçeyi açıkça bu kontrol için verdi.
2. Bu kontrol H01 kartının ön-kayıtlı ablasyon planının (1) maddesi ve karar taslağındaki "en önemli eksik".
3. Tek-değişken H01'e göre de kurulabiliyor: yalnız satır metninin üretimi değişiyor.
4. Diğer adaylar bütçeye birlikte sığmıyor ve mekanizma dilini değiştirmiyor.

## 2. Bütçe
| Kalem | GPU-sa | Not |
|---|---|---|
| Kullanılan (K3 hariç) | ≈ 22.0 / 25 | Tur 1 8.0, tur 2 10.5, K5 3.5 |
| Kullanıcı uzatması (2026-11-04) | ≈ 5.4 | Mekanizma kontrolü için |
| H04 tahmini | **≈ 5.8 (5.4–6.2)** | Duman 0.15 + 3 × (eğitim 1.44 + TF-1000 0.2 + PWWS-500 0.15 + 0.05) + kurulum 0.15. Üretim yerel CPU'da |
| Olası aşım | ≤ 0.8 | K5 sonrası kalan ≈ 3.0 sa'ten. **Kullanıcı onayı.** PWWS'siz seçenek ≈ 5.35 (önerilmez) |
| DUR eşiği | 6.5 | Aşılırsa kalan seed koşulmaz; n < 3 ise K0 |

## 3. Kullanıcı onayı gereken noktalar
1. **H04 kart metni** (test-sonrası ek koşum; D1 beyanı H04 §G). Otomatik koşmaz.
2. **Bütçe:** ≈ 5.8 sa (onaylanan ≈ 5.4'ün en çok ≈ 0.8 sa üstü, kalan paydan) **veya** PWWS'siz ≈ 5.35 sa.
3. **Eşleme yedeği:** E1 eşleşme toleransını tutturamazsa (Σk < %98 veya eksik satır > %5) H04b = E1 + satır bazlı gevşek tamamlama.
   Bu durumda koşum durur ve ayrıca sorulur. Önceden onay istenmiyor, yalnız haber veriliyor.
4. **Dil:** H04 §D'deki sınıf → cümle eşlemesi, makalenin mekanizma paragrafını bağlar. Özellikle K2 çıkarsa tez cümlesinden
   "adversaryal örnekler sayesinde" ifadesi düşer. Kullanıcı bu bağlayıcılığı şimdi kabul etmeli.

## 4. Test beyanı (özet)
H04 yalnız validation'da koşulur. Test açılmaz ve okunmaz. H01'in K5 kararı değişmez. Makalede "test-sonrası, yalnız val, keşif
niteliğinde" diye yazılır.
