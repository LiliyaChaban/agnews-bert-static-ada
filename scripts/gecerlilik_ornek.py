"""K5 sonrası elle etiket-geçerlilik örneklemi (kullanıcı onayı 2026-11-04).
Test kilidi K5'te açıldı (sonuclar/test-kilit-acma.json); bu betik seçim/ayar yapmaz,
yalnız mevcut test saldırı kayıtlarından seed'li 50 başarılı örnek çeker
(25 baseline s0'a, 25 H01 s0'a karşı), kaynağı gizleyip karıştırır.
Çıktı: sonuclar/gecerlilik/isaretleme.csv (işaretleyici) + anahtar.json (gizli)."""
import json, random, pathlib, pandas as pd
WS = pathlib.Path(__file__).resolve().parents[1]
KAY = {"baseline_s0": "runs/20261028-162852_k5_test_baseline-test_s0/textfooler/saldiri_sonuclari.jsonl",
       "H01_s0": "runs/20261028-164444_k5_test_H01_ada10-test_s0/textfooler/saldiri_sonuclari.jsonl"}
AD = ["World", "Sports", "Business", "SciTech"]
test = pd.read_parquet(WS / "data/test_locked/ag_news/data/test-00000-of-00001.parquet")
rng = random.Random(2026)
satir = []
for kol, p in KAY.items():
    r = [json.loads(l) for l in open(WS / p, encoding="utf-8")]
    b = sorted([x for x in r if x["sonuc"] == "SuccessfulAttackResult"], key=lambda x: x["idx"])
    for x in rng.sample(b, 25):
        satir.append({"kol": kol, "idx": x["idx"], "etiket": AD[x["etiket"]], "model_tahmin": AD[x["saldiri_tahmin"]],
                      "degisen_kelime": x["degisen_kelime"], "kelime_sayisi": x["kelime_sayisi"],
                      "orijinal": test.loc[x["idx"], "text"], "saldirilmis": x["saldirilmis_metin"]})
rng.shuffle(satir)
cik = WS / "sonuclar/gecerlilik"; cik.mkdir(exist_ok=True)
for i, s in enumerate(satir, 1): s["no"] = i
pd.DataFrame([{"no": s["no"], "saldirilmis_metin": s["saldirilmis"], "orijinal_metin": s["orijinal"],
               "senin_etiketin (World/Sports/Business/SciTech)": "", "anlam_korundu (evet/kismen/hayir)": "",
               "dogal_mi (evet/kismen/hayir)": "", "not": ""} for s in satir]
             ).to_csv(cik / "isaretleme.csv", index=False, encoding="utf-8-sig")
json.dump(satir, open(cik / "anahtar.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(len(satir), "örnek →", cik)
