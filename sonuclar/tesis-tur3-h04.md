<!-- Kontrol listesi adı (tesis-*.md); içerik = beklenti-ihlali-tur3-h04.md -->
# Beklenti ihlali — tur3-h04 aşama 1 (Kaggle oturum E, 2026-11-06 15:29–15:40, ≈0.2 GPU-sa)

## Ne oldu
Kuyrukta 8 aşama-1 satırı koştu. Bunlardan 7'si rc=0 verdi, tek İHLAL `20261106-153234_h04_kandirma_s0` (rc=2). Bu yüzden kuyruk durdu ve aşama 3 başlamadı (H04 s0–s2 eğitimi). tur3-h04p da bu nedenle atlandı.

- Ölçülen: B s0 checkpoint'i, H04 satırlarının **%0.99**'unu yanlış sınıflıyor (n = 9 386). Sınıf bazında %0.5–1.5.
- Ön-kayıtlı beklenti: kart §E.5'te "aşama 0 … kandırma oranı [0.03, 0.40]", kart Beklenen etki satırında 0.05 … 0.35.
- Aynı ölçümde H01 satırları 0.998 (tanım gereği ≈1), özgün metinler 0.000 (özgün doğru oranı 1.000).
- Ortalama kayıp: özgün 0.023, H04 0.048, H01 1.18.

## Hata hipotezleri ve sınamaları
| # | Hipotez | Sınama | Sonuç |
|---|---|---|---|
| 1 | Kaggle'da yanlış dosya ya da H01 dosyası kullanıldı | ada_denetim sha 6fbf7671… (yerel üretimle aynı), plasebo: eğitim dosyası H04 ile yeniden kurulana eşit, H01'den farklı (s0, s1) | Elendi |
| 2 | İkameler uygulanmadı, metin = özgün | ada_ozgun_ayni_oran 0.000; eşleşme Σk 1.000; kayıp 0.023 → 0.048 (2×); oran 0 değil 0.0099 | Elendi |
| 3 | Kandırma ölçümünün kendisi bozuk | Aynı betik H01'de 0.998, özgünde 0.000 veriyor; ckpt köken ve metrics sha ✓ | Elendi |
| 4 | Gerçek etki: kısıtlı (cos ≥ 0.5, USE ≥ 0.84) rastgele eş-anlamlı ikame, B'nin üzerinde eğitildiği ve kayıp 0.023 ile oturttuğu train örneklerini neredeyse hiç devirmiyor | Diğer üç hipotez elendi; kartın kendi Hs mekanizması bunu öngörüyor ("Rastgele ikameler çoğunlukla modeli kandırmaz") | **Kabul (en olası)** |

## Beklentinin dayanağı
Kartta [0.03, 0.40] için sayısal kaynak yok (tasarımcı tahmini). Kartın §E.4 maddesi bu ölçümü "Yalnız tanıdır, üretimde kullanılmaz" diye tanımlıyor. Kill satırındaki DUR kuralları (sorgu, eşleşme, plasebo, 6.5 sa, n<3) arasında kandırma oranı **yok**. Buna karşın §E.5 aynı aralığı bir aşama kapısı olarak yazıyor; kart kendi içinde çelişkili. Yürütücü kapı yorumunu uyguladı (aralık dışı → rc=2 → mekanik İHLAL).

## Seçenekler (kullanıcı kararı)
- **(a) `tur3-h04-v2`:** Aralık **değiştirilmez**. Satır, sonucu ve `kandirma_beklenti_ok=0` bayrağını kaydeder, ama kuyruğu durdurmaz (rc=0). Gerekçe: §E.4 ve kill satırı. Aşama 1 duman'dan yeniden koşar, ardından aşama 3 gelir. Maliyet ≈5.8 sa (bu oturumun 0.2 sa'i dahil toplam ≈6.0; 6.5 sınırı içinde). İhlal makalede ve H04-sonuc'ta açıkça raporlanır. Gözlem kendi başına Hs'nin ön koşulunu destekler, sınıf vermez.
- **(b) H04'ü burada kapat:** K0 (n<3), mekanizma sorusu makalede sınırlılık olarak kalır; ≈5.8 sa tasarruf.
