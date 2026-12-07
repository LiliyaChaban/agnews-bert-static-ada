# H04_rastgele_ikame — Mekanizma kontrolü: H01'in 9 386 ADA satırının modelden bağımsız, eşleştirilmiş rastgele eş-anlamlı ikamesi

**Ebeveynden fark (tek cümle):** eğitim kümesi = train_fit (114 000) + 9 386 satır; satırlar H01 ADA dosyasıyla aynı kaynak, sıra,
özgün etiket ve değişen kelime sayısı k_i'yi taşır, ama ikameler TextFooler'ın kendi aday uzayı ve kısıtlarından **model sorgusu
olmadan tekdüze rastgele** seçilmiştir (E1). Model, lr, epoch, batch, seed'ler {0,1,2}, epoch seçimi, eğitim betiği
(`varyantlar/H01_ada10/kos.py`, değişmeden, yalnız `--ada-dosya`) ve saldırı değerlendirmesi H01 ile aynıdır.

| | |
|---|---|
| Kart | `hipotezler/H04.md` + `hipotezler/SIRALAMA-ek-H04.md` — ön-kayıt `hipotezler/ONKAYIT-H04.sha256` (bafcff51… / 35c53f82…). Kullanıcı onayı 2026-11-05, §F (2. bölüm) düzeltmeleri bağlayıcı |
| Ebeveyn | K3 baseline (aynı seed): s0 `20261014-175107_baseline_s0`, s1 `20261014-193251_baseline_s1`, s2 `20261014-211400_baseline_s2` |
| Kıyas kolu | H01 `20261016-173414/-191512/-205539_H01_ada10_s{0,1,2}` (TF), tur2-pwws `pwws_H01_ada10_s{0,1,2}` (PWWS). Yeniden koşulmaz |
| Test | **YOK** — yalnız validation; `-test` varyantı yok; test parquet'i hiçbir adımda okunmaz/indirilmez (§F.4, §G) |
| Kuyruklar | `kuyruk/tur3-h04.jsonl` (aşama 1 duman + aşama 3 tam 3 seed) · `kuyruk/tur3-h04p.jsonl` (PWWS-500 × 3) — Kaggle oturum E |

## Dosyalar
- `uret_rastgele.py` — E1 üretici (kart §B). TA 0.3.10 `TextFoolerJin2019.build(SorguBekcisi())`; `attack.get_indices_to_order`
  (ön-dönüşüm kısıtları) → `rng = default_rng([2026, 4, kaynak_idx])`, `rng.permutation(sorted(uygun))`; her konumda
  `attack.get_transformations(güncel, original_text=özgün, indices_to_modify=[j])` (dönüşüm + tüm kısıtlar, TA'nın kendi kodu);
  geçerli aday varsa `rng.integers(len(adaylar))`, her ikame kabul, k_i'de dur. `SorguBekcisi.__call__` sayaç + `RuntimeError`.
  Parçalı/devam ettirilebilir (≤5 dk'lık `kosum.py` çağrıları); kayıtlar `kayitlar/uretim.<oturum>.parca<i>.jsonl` (salt ekleme).
  Bitişte kart DUR kuralları (§F.1–§F.3) → rc 2/4. `dogrula` alt komutu ikameleri TA ile yeniden oynatır.
- `ada_ornekleri.jsonl` / `ada_meta.json` / `ada_ornekleri.sha256` — tam üretim çıktısı (yerel CPU). `uretim_onucus/` kart ön-uçuşu (200 satır).
- `denetim.py ada|plasebo` — §F bekçileri kuyruk satırı olarak (rc kapısı): ADA sha/hiza/eşikler/sızıntı; duman eğitim dosyası sha'sı
  H04 satırlarıyla yeniden kurulana eşit ve H01 satırlarıyla kurulandan farklı (Y13 dersi).
- `kandirma.py` — B s0 ileri geçişi: H04 / H01 / özgün metinlerde kandırma oranı ve kayıp (tanı; ön-kayıtlı aralık [0.03, 0.40]).
- `pwws_kos.py` — aynı oturumdaki H04 eğitim koşumunu (kuyruk + varyant + seed) bulup `scripts/pwws_olc.py olc`'yi değiştirmeden çağırır.
- Karar: `scripts/h04_karar.py` (kart §C + §F mekanik; K0–K5), sınaması `scripts/h04_karar_sina.py` (sahte H04 koşumları).

## Koşma
```bash
# yerel CPU üretim (≤5 dk'lık parçalar; aynı komut tekrarlanır, biten satırlar atlanır)
python SK/kosum.py --kok WS --varyant H04_rastgele_ikame_uretim --seed 0 --hipotez H04 --zaman-siniri-dk 5 -- \
    python varyantlar/H04_rastgele_ikame/uret_rastgele.py --paralel 1 --sure-butce-sn 240 --out {RUN_DIR}/metrics.json
python varyantlar/H04_rastgele_ikame/uret_rastgele.py dogrula --cikti-dizin varyantlar/H04_rastgele_ikame --ornek 100
# Kaggle oturum E: colab/k4_tur3_kaggle_E.ipynb → kaggle_k4.py (K4_OTURUM=E) → kuyruk tur3-h04 (+ tur3-h04p)
python varyantlar/H01_ada10/kos.py --ada-dosya varyantlar/H04_rastgele_ikame/ada_ornekleri.jsonl --seed 0 --epoch 3 \
    --saldiri-n 1000 --model-sakla 1 --saldiri-bol otomatik --tahmini-dk 115 --out {RUN_DIR}/metrics.json
# karar (yerel, CPU; runs_k4t3_E.zip WS köküne açıldıktan sonra)
python scripts/h04_karar.py
```

## Notlar ve sapmalar (kart Uygulama notuna göre)
1. **Adlandırma (orkestratör talimatı):** dizin/varyant `H04_rastgele_es` yerine `H04_rastgele_ikame`; kuyruk `k5ek-h04` yerine
   `tur3-h04` (+ PWWS için ayrı `tur3-h04p`: beklenti dosyası tek ana metrik taşır; tur2-pwws ile aynı yapı). Tarif, eşikler ve
   karar kuralı değişmedi.
2. **USE karşılaştırması:** kart §B "USE özgüne karşı … ardışık, TF'deki gibi" der. TA 0.3.10 tarifinde USE
   `compare_against_original=False`'tur (pencere, bir önceki metne karşı); E1 TA'nın kendi `get_transformations` yolunu kullandığı
   için davranış TF'deki ile birebir aynıdır (kartın "TA'nın kendi koduyla, TF'deki gibi" hükmü). POS ve cos kısıtları özgüne karşıdır.
3. **Konum sırası:** `get_indices_to_order` bir küme döndürür; tekrarlanabilirlik için `sorted()` sonra permütasyon (kart §B'de belirsizdi).
4. **Üretim yeri:** yerel CPU (kart §E). Kaggle oturumuna konmadı: oturum süresi GPU bütçesinden düşer (6.5 sa DUR) ve DUR kuralları
   (eşleşme/özdeşlik) GPU oturumundan ÖNCE görülmeli. Paralellik çıktıyı değiştirmez (20 satırda tek süreç = 2 süreç + devam, bayt-bayt).
5. **Kandırma oranı** kart aşama 0 beklentisidir; GPU gerektirdiği için tur3-h04 aşama 1 satırı (`h04_kandirma`, aralık dışı rc=2).
6. **Aşama 2 yok** (kart Uygulama notu 5: aşama 0 → 1 → 3). `kos.py` tam ölçekte tur1-h01'de doğrulandı; veri yolu aşama 1 plasebo
   denetimiyle sınanır.
7. **Kümülatif 6.5 sa DUR (§F.5):** `K3_SON_TARIH` = oturum başı + 6.5 sa (defter hücresi 0); rakip_kos/pwws_olc `--tahmini-dk × 1.15`
   sınıra sığmıyorsa yeni koşumu rc=75 ile başlatmaz (öngörülü uygulama: sınır hiç aşılmaz).
8. **Önbellek dosya adı** `onbellek/agnews_json/train_n114000_ada9386.json` H01 ile aynıdır; `kos.py` sha farkında yeniden yazar.
   H04 aynı oturumda H01 ile paralel koşmaz (oturum E'de H01 satırı yok).
9. `kos.py` değişmediği için log satırları `[h01]`, `kopru_config.json` alanları `h01_*` adını taşır; değerler H04 dosyasınındır
   (`ada_dosya_sha256`, `train_ada_dosya_sha256`).
