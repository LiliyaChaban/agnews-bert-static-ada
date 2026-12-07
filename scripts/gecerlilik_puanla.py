"""50 örneklik insan geçerlilik işaretlemesini anahtarla eşleyip kol bazında puanlar."""
import csv, json, math, sys
from pathlib import Path
WS = Path(__file__).resolve().parents[1]
G = WS / "sonuclar/gecerlilik"
anahtar = {a["no"]: a for a in json.loads((G / "anahtar.json").read_text(encoding="utf-8"))}
with open(G / "isaretleme.csv", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.reader(f, delimiter=";"))
hdr, rows = rows[0], [r for r in rows[1:] if r and r[0].strip()]
def norm(s): return s.strip().lower().replace("ı", "i").replace("ş", "s")
LAB = {"world": "World", "sports": "Sports", "sport": "Sports", "business": "Business", "scitech": "SciTech", "sci/tech": "SciTech"}
def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 2
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)
kol = {}; eksik = []
for r in rows:
    no = int(r[0]); a = anahtar[no]
    lab = LAB.get(norm(r[3]).replace(" ", ""), None); an = norm(r[4]); do = norm(r[5])
    if lab is None or an not in ("evet", "kismen", "hayir") or do not in ("evet", "kismen", "hayir"):
        eksik.append((no, r[3], r[4], r[5]))
    k = kol.setdefault(a["kol"], {"n": 0, "etiket_ok": 0, "model_tahmin_ile_ayni": 0, "anlam": {"evet": 0, "kismen": 0, "hayir": 0},
                                  "dogal": {"evet": 0, "kismen": 0, "hayir": 0}, "gecerli_siki": 0, "gecerli_gevsek": 0, "oran_degisen": []})
    k["n"] += 1
    ok = lab == a["etiket"]; k["etiket_ok"] += ok; k["model_tahmin_ile_ayni"] += lab == a["model_tahmin"]
    if an in k["anlam"]: k["anlam"][an] += 1
    if do in k["dogal"]: k["dogal"][do] += 1
    k["gecerli_siki"] += ok and an == "evet"
    k["gecerli_gevsek"] += ok and an in ("evet", "kismen")
    k["oran_degisen"].append(a["degisen_kelime"] / a["kelime_sayisi"])
out = {"n_satir": len(rows), "eksik_veya_gecersiz": eksik, "kollar": {}}
for name, k in sorted(kol.items()):
    n = k["n"]; d = {"n": n}
    for key in ("etiket_ok", "model_tahmin_ile_ayni", "gecerli_siki", "gecerli_gevsek"):
        lo, hi = wilson(k[key], n); d[key] = {"k": k[key], "oran": round(k[key] / n, 3), "wilson95": [round(lo, 3), round(hi, 3)]}
    d["anlam"] = k["anlam"]; d["dogal"] = k["dogal"]
    d["ort_degisen_oran"] = round(sum(k["oran_degisen"]) / n, 3)
    out["kollar"][name] = d
# kollar arası fark: Fisher exact (etiket_ok)
try:
    from scipy.stats import fisher_exact
    b, h = out["kollar"]["baseline_s0"], out["kollar"]["H01_s0"]
    for key in ("etiket_ok", "gecerli_gevsek"):
        t = [[b[key]["k"], b["n"] - b[key]["k"]], [h[key]["k"], h["n"] - h[key]["k"]]]
        out[f"fisher_{key}_p"] = round(fisher_exact(t)[1], 4)
except Exception as e:
    out["fisher_hata"] = str(e)
(G / "gecerlilik-sonuc.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
