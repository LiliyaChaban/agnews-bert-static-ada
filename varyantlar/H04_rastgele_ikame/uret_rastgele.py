#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
uret_rastgele.py — H04 (kart hipotezler/H04.md, ön-kayıt hipotezler/ONKAYIT-H04.sha256) üretim adımı, eşleme E1 (§B):
H01'in 9 386 ADA satırının (varyantlar/H01_ada10/ada_ornekleri.jsonl, sha 47583f91…) her biri için AYNI kaynak, AYNI sıra,
AYNI özgün etiket ve AYNI değişen kelime sayısı k_i (= H01 `degisen_kelime`); ikameler TextAttack 0.3.10 TextFoolerJin2019.build
nesnelerinin KENDİ dönüşüm + kısıt kodu ile (counter-fitted top-50, cos ≥ 0.5, Repeat/Stopword, POS fiil↔isim serbest,
USE pencere 15 / 0.8408 açısal — tarifteki compare_against_original=False ayarıyla, TF'deki gibi ardışık); konum ve aday
MODEL SORGUSUZ, tekdüze rastgele.

Satır i (kaynak k = kaynak_idx) için:
  rng = numpy.random.default_rng([2026, 4, k])                       (kart §B; sıra bağımsız, paralel güvenli)
  özgün = AttackedText(train_metni[k]);  uygun = sorted(attack.get_indices_to_order(özgün)[1])
  sıra  = rng.permutation(uygun)                                       (konum: tekdüze rastgele permütasyon)
  her j ∈ sıra (k_i ikameye ulaşınca dur):
     adaylar = attack.get_transformations(güncel, original_text=özgün, indices_to_modify=[j])   (TA dönüşüm + tüm kısıtlar)
     boşsa sonraki konum; değilse güncel = adaylar[rng.integers(len(adaylar))]   (aday: tekdüze; her ikame kabul)
  (TA adayları metne göre sıralar → aynı girdi aynı aday listesi; çıktı süreç sayısından ve parçalamadan bağımsızdır.)
Model: SorguBekcisi — __call__ sayacı artırır ve RuntimeError fırlatır; sayaç ≠ 0 → rc=2, üretim geçersiz (kart §F.1).

Parçalı/devam ettirilebilir (yerel CPU, ≤5 dk'lık kosum.py çağrıları): her satırın sonucu <cikti>/kayitlar/uretim.<oturum>.parca<i>.jsonl'a
anında yazılır; yeniden çağrı biten satırları atlar (H01 satır konumu `h01_satir` anahtarıyla, kaynak_idx denetimli). --sure-butce-sn
dolunca yeni satıra başlanmaz, temiz çıkılır (rc=0, metrics: uretim_tamam=0). Tüm satırlar bitince birleştirilir ve DUR kuralları
uygulanır (kart §F.1–§F.3):
  sorgu ≠ 0 → rc=2 · Σk_gerçek/Σk_hedef < 0.98 veya eksik satır > %5 veya özgünle aynı metin > %1 veya H01 metniyle aynı > %1
  veya çıktı sha = H01 sha → rc=4 (DUR: eğitim başlamaz; H04b / E1-yedek kullanıcıya sorulur).
Çıktı (<cikti>/): ada_ornekleri.jsonl (H01 şeması: kaynak_idx, sira, label, text + degisen_kelime_hedef, degisen_kelime,
ikame_n, kelime_sayisi, eksik, uygun_konum_n, ikameler [[indeks, eski, yeni]]), ada_meta.json (kos.py'nin okuduğu
ada_ornekleri_sha256 + §E/§F istatistikleri), ada_ornekleri.sha256.

  python varyantlar/H04_rastgele_ikame/uret_rastgele.py --n 20 --cikti-dizin <scratch> --paralel 2 --out {RUN_DIR}/metrics.json
  python varyantlar/H04_rastgele_ikame/uret_rastgele.py --n 200 --cikti-dizin varyantlar/H04_rastgele_ikame/uretim_onucus \
      --sure-butce-sn 200 --out {RUN_DIR}/metrics.json                                                         # kart ön-uçuşu
  python varyantlar/H04_rastgele_ikame/uret_rastgele.py --paralel 3 --sure-butce-sn 200 --out {RUN_DIR}/metrics.json   # tam (tekrarla)
  python varyantlar/H04_rastgele_ikame/uret_rastgele.py dogrula --cikti-dizin D [--ornek 100]   # ikameleri TA ile yeniden sına
Çıkış: 0 tamam (parça veya bütün) · 2 kurulum/bekçi/denetim · 4 kart DUR (eşleşme/özdeşlik/sha) · 1 beklenmeyen hata.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
import k4_ortak as K  # noqa: E402

VAR = WS / "varyantlar" / "H04_rastgele_ikame"
H01_ADA = WS / "varyantlar" / "H01_ada10" / "ada_ornekleri.jsonl"
H01_SHA = "47583f91f213dd4d7ff4dfe37a05f83bb9ce8880978c7916c4e63c1df76a65cc"
N_TAM = 9386
RNG_TARIF = "numpy.random.default_rng([2026, 4, kaynak_idx]); permutation(sorted(uygun)) sonra her geçerli konumda integers(len(adaylar))"
ESIK = {"eslesme_min": 0.98, "eksik_maks": 0.05, "ozgun_ayni_maks": 0.01, "h01_ayni_maks": 0.01}


class SorguBekcisi:
    """Sahte model sarmalayıcısı (kart §F.1): her çağrı sayılır ve reddedilir. textattack ModelWrapper sözleşmesinin
    yalnız GoalFunction.__init__'in baktığı `.model` alanı vardır; ileri geçiş yoktur."""
    sayac = 0

    class _Yok:
        pass

    def __init__(self):
        self.model = SorguBekcisi._Yok()

    def __call__(self, text_input_list, *a, **k):
        SorguBekcisi.sayac += 1
        raise RuntimeError(f"SORGU BEKÇİSİ: model sorgusu yasak (çağrı #{SorguBekcisi.sayac}, {len(text_input_list)} girdi)")

    def get_grad(self, *a, **k):
        SorguBekcisi.sayac += 1
        raise RuntimeError("SORGU BEKÇİSİ: gradyan sorgusu yasak")


def h01_oku(yol=H01_ADA):
    ham = Path(yol).read_bytes()
    sha = hashlib.sha256(ham).hexdigest()
    if sha != H01_SHA:
        raise SystemExit(f"HATA: H01 ADA sha {sha[:16]}… ≠ {H01_SHA[:16]}… (kart: aynı kaynak dosya)")
    return [json.loads(s) for s in ham.decode("utf-8").splitlines() if s.strip()], sha


def jsonl_oku(p):
    out = []
    if Path(p).exists():
        for s in Path(p).read_text(encoding="utf-8").splitlines():
            if s.strip():
                try:
                    out.append(json.loads(s))
                except json.JSONDecodeError:   # yarım son satır (süreç öldürüldüyse)
                    break
    return out


def ta_kur():
    """saldiri_degerlendir.py'nin ortam yardımcıları (Y1–Y3, Y9; değiştirilmeden) + TF tarifi sahte modelle."""
    import saldiri_degerlendir as SD
    ta_dir, nd = SD.ortam_hazirla()
    dolgu = SD.editdistance_dolgu()
    tf_surum = SD.tf_cpu()
    nltk_surum, _ = SD.nltk_hazirla(nd)
    import textattack
    from textattack.attack_recipes import TextFoolerJin2019
    from importlib.metadata import version
    ta_surum = getattr(textattack, "__version__", None) or version("textattack")
    if ta_surum != SD.TEXTATTACK_SURUM:
        raise SystemExit(f"HATA: textattack {ta_surum} ≠ pin {SD.TEXTATTACK_SURUM}")
    attack = TextFoolerJin2019.build(SorguBekcisi())
    use = [c for c in attack.constraints if hasattr(c, "encode") and hasattr(c, "_tfhub_url")]
    for c in use:
        c.encode(["isitma cumlesi"])
    emb = [c for c in attack.constraints if type(c).__name__ == "WordEmbeddingDistance"][0].embedding
    ortam = {"textattack": ta_surum, "tensorflow": tf_surum, "nltk": nltk_surum, "editdistance_dolgu": dolgu, "ta_cache": ta_dir,
             "use_url": use[0]._tfhub_url if use else None, "tarif": "TextFoolerJin2019.build(SorguBekcisi()) — dönüşüm+kısıtlar",
             "kisitlar": [type(c).__name__ for c in attack.constraints],
             "on_kisitlar": [type(c).__name__ for c in attack.pre_transformation_constraints]}
    return attack, emb, ortam


def satir_uret(attack, emb, metin, r, satir):
    import numpy as np
    from textattack.shared import AttackedText
    t0 = time.time()
    k = int(r["kaynak_idx"])
    hedef = int(r["degisen_kelime"])
    ozgun = AttackedText(metin)
    rng = np.random.default_rng([2026, 4, k])
    _, uygun = attack.get_indices_to_order(ozgun)
    uygun = sorted(int(j) for j in uygun)
    sira = [int(j) for j in rng.permutation(np.array(uygun, dtype=np.int64))] if uygun else []
    cur, ikame, denenen, bos = ozgun, [], 0, 0
    for j in sira:
        if len(ikame) >= hedef:
            break
        denenen += 1
        aday = attack.get_transformations(cur, original_text=ozgun, indices_to_modify=[j])
        if not aday:
            bos += 1
            continue
        s = int(rng.integers(len(aday)))
        yeni = aday[s]
        eski_k = cur.words[j] if j < len(cur.words) else None
        yeni_k = yeni.words[j] if j < len(yeni.words) else None
        try:
            cos = float(emb.get_cos_sim(eski_k.lower(), yeni_k.lower()))
        except Exception:   # noqa: BLE001  (gömmede yoksa — tarif kısıtı geçtiyse olmaz)
            cos = None
        ikame.append([j, eski_k, yeni_k, len(aday), float(yeni.attack_attrs.get("similarity_score", float("nan"))), cos])
        cur = yeni
    attack.clear_cache()
    degisen = len(ozgun.all_words_diff(cur))
    return {"h01_satir": satir, "kaynak_idx": k, "sira": int(r["sira"]), "label": int(r["label"]), "text": cur.text,
            "degisen_kelime_hedef": hedef, "degisen_kelime": degisen, "ikame_n": len(ikame),
            "kelime_sayisi": len(ozgun.words), "eksik": int(len(ikame) < hedef), "uygun_konum_n": len(uygun),
            "denenen_konum": denenen, "bos_konum": bos, "ikameler": ikame, "sure_sn": round(time.time() - t0, 3)}


def parca_kos(a, i_p, P, kayit_dizin):
    """Tek süreç: konum p % P == i_p olan H01 satırları; bütçe dolunca temiz çıkış."""
    t0 = time.time()
    durum = {"parca": f"{i_p}/{P}", "sorgu_sayaci": 0, "yeni": 0, "hata": None}
    out = Path(a.durum_yaz) if a.durum_yaz else kayit_dizin / f"durum.parca{i_p}.json"
    try:
        h01, _ = h01_oku(a.kaynak)
        n = min(a.n, len(h01))
        poz = [p for p in range(n) if p % P == i_p]
        pset = set(poz)
        # biten satırlar: TÜM önceki kayıt dosyaları (salt okunur; parçalama değişse de güvenli). Yeni satırlar bu oturumun
        # kendi dosyasına eklenir (önceki dosyalar yeniden yazılmaz; yarım son satırı jsonl_oku atlar).
        onceki = {}
        for f_ in sorted(kayit_dizin.glob("uretim*.jsonl")):
            for x in jsonl_oku(f_):
                p = int(x["h01_satir"])
                if p in pset and int(x["kaynak_idx"]) == int(h01[p]["kaynak_idx"]):
                    onceki[p] = x
        yol = kayit_dizin / f"uretim.{a.oturum or 'tek'}.parca{i_p}.jsonl"
        kalan = [p for p in poz if p not in onceki]
        durum.update({"n_pozisyon": len(poz), "onceden": len(onceki)})
        if not kalan:
            durum["hazirlik_sn"] = 0.0
            durum["dongu_sn"] = 0.0
            return 0
        metin_all, _lab = K.metin_sozluk()
        attack, emb, ortam = ta_kur()
        durum["hazirlik_sn"] = round(time.time() - t0, 1)
        durum["ortam"] = ortam
        if a.bekci_sina:   # duman: bekçi gerçekten yakalıyor mu (bilerek bir model sorgusu)
            attack.goal_function.init_attack_example(__import__("textattack").shared.AttackedText("bekci sinamasi"), 0)
        print(f"[h04-uret] parça {i_p}/{P}: {len(poz)} konum, {len(onceki)} önceden bitmiş, hazırlık {durum['hazirlik_sn']}s",
              flush=True)
        td = time.time()
        with open(yol, "a", encoding="utf-8") as f:
            for p in kalan:
                if a.sure_butce_sn and time.time() - t0 > a.sure_butce_sn:
                    break
                r = h01[p]
                kay = satir_uret(attack, emb, metin_all[int(r["kaynak_idx"])], r, p)
                f.write(json.dumps(kay, ensure_ascii=False) + "\n")
                f.flush()
                durum["yeni"] += 1
                if durum["yeni"] % 50 == 0:
                    print(f"[h04-uret] parça {i_p}: +{durum['yeni']} ({(time.time() - td) / durum['yeni']:.3f} sn/satır)", flush=True)
        durum["dongu_sn"] = round(time.time() - td, 1)
        return 0
    except RuntimeError as e:
        durum["hata"] = str(e)
        print(f"[h04-uret] HATA (bekçi?): {e}", flush=True)
        return 2
    finally:
        durum["sorgu_sayaci"] = SorguBekcisi.sayac
        durum["toplam_sn"] = round(time.time() - t0, 1)
        K.atomik_json(out, durum)


def birlestir(a, cikti, kayit_dizin, P_list):
    import numpy as np
    h01, h01_sha = h01_oku(a.kaynak)
    n = min(a.n, len(h01))
    kay = {}
    for f in sorted(kayit_dizin.glob("uretim*.jsonl")):
        for x in jsonl_oku(f):
            p = int(x["h01_satir"])
            if p < n:
                if p in kay and kay[p] != x:
                    raise SystemExit(f"HATA: satır {p} iki kayıt dosyasında farklı (determinizm ihlali)")
                kay[p] = x
    if sorted(kay) != list(range(n)):
        return None
    satirlar = [kay[p] for p in range(n)]
    for p, (x, r) in enumerate(zip(satirlar, h01)):
        assert (x["kaynak_idx"], x["sira"], x["label"], x["degisen_kelime_hedef"]) == (
            r["kaynak_idx"], r["sira"], r["label"], r["degisen_kelime"]), f"satır {p} H01 ile hizalı değil"
    metin_all, lab_all = K.metin_sozluk()
    alan = ["kaynak_idx", "sira", "label", "text", "degisen_kelime_hedef", "degisen_kelime", "ikame_n", "kelime_sayisi",
            "eksik", "uygun_konum_n"]
    cikis = [{**{k_: x[k_] for k_ in alan}, "ikameler": [[i[0], i[1], i[2]] for i in x["ikameler"]]} for x in satirlar]
    icerik = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in cikis)
    sha = hashlib.sha256(icerik.encode("utf-8")).hexdigest()
    hk = np.array([x["degisen_kelime_hedef"] for x in satirlar], float)
    gk = np.array([x["degisen_kelime"] for x in satirlar], float)
    ik = np.array([x["ikame_n"] for x in satirlar], float)
    ks = np.array([x["kelime_sayisi"] for x in satirlar], float)
    ozgun_ayni = sum(x["text"] == metin_all[x["kaynak_idx"]] for x in satirlar)
    h01_ayni = sum(x["text"] == r["text"] for x, r in zip(satirlar, h01))
    etiket_ok = all(int(x["label"]) == int(lab_all[x["kaynak_idx"]]) for x in satirlar)
    cift_h04 = [(x["kaynak_idx"], i[0], str(i[1]).lower(), str(i[2]).lower()) for x in satirlar for i in x["ikameler"]]
    use = np.array([i[4] for x in satirlar for i in x["ikameler"]], float)
    cos = np.array([i[5] for x in satirlar for i in x["ikameler"] if i[5] is not None], float)
    aday = np.array([i[3] for x in satirlar for i in x["ikameler"]], float)
    durumlar = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(kayit_dizin.glob("durum.parca*.json"))]
    oturum = jsonl_oku(kayit_dizin / "oturumlar.jsonl")
    sorgu = int(sum(d.get("sorgu_sayaci", 0) for d in durumlar)) + int(sum(o.get("sorgu_sayaci", 0) for o in oturum))
    ss = np.array([x["sure_sn"] for x in satirlar], float)
    uyku = ss >= 60.0   # yerel makine uykusu/askısı satır süresine karışır (tek satır normalde < 6 sn); istatistikte dışlanır
    sure_satir = float(ss[~uyku].sum())
    sure_duvar = float(sum(o.get("duvar_sn", 0.0) for o in oturum))
    sure_hazirlik = float(sum(o.get("hazirlik_sn_maks", 0.0) for o in oturum))   # duvar süresi makine uykusunu içerebilir
    sinif = {c: sum(x["label"] == c for x in satirlar) for c in range(4)}
    eslesme = float(gk.sum() / max(1.0, hk.sum()))
    stat = {
        "sorgu_sayaci": sorgu, "n_satir": n, "k_hedef_toplam": int(hk.sum()), "k_gercek_toplam": int(gk.sum()),
        "ikame_toplam": int(ik.sum()), "eslesme_orani": eslesme, "eslesme_orani_ikame": float(ik.sum() / max(1.0, hk.sum())),
        "eksik_satir": int(sum(x["eksik"] for x in satirlar)), "eksik_oran": float(np.mean([x["eksik"] for x in satirlar])),
        "eksik_satir_k_acigi": int((hk - ik)[ik < hk].sum()),
        "degisen_ikame_farkli_satir": int((gk != ik).sum()),
        "ozgun_ayni_satir": int(ozgun_ayni), "ozgun_ayni_oran": ozgun_ayni / n,
        "h01_ayni_satir": int(h01_ayni), "h01_ayni_oran": h01_ayni / n, "etiket_ozgun_ok": int(etiket_ok),
        "uygun_konum_ort": float(np.mean([x["uygun_konum_n"] for x in satirlar])),
        "uygun_konum_medyan": float(np.median([x["uygun_konum_n"] for x in satirlar])),
        "denenen_konum_ort": float(np.mean([x["denenen_konum"] for x in satirlar])),
        "bos_konum_ort": float(np.mean([x["bos_konum"] for x in satirlar])),
        "k_hedef_ort": float(hk.mean()), "k_gercek_ort": float(gk.mean()), "kelime_sayisi_ort": float(ks.mean()),
        "rho_hedef_ort": float((hk / ks).mean()), "rho_gercek_ort": float((gk / ks).mean()),
        "rho_hedef_gt03_oran": float((hk / ks > 0.3).mean()),
        "aday_n_ort": float(aday.mean()) if len(aday) else float("nan"),
        "use_pencere_benzerlik_ort": float(np.nanmean(use)) if len(use) else float("nan"),
        "cos_ort": float(cos.mean()) if len(cos) else float("nan"), "cos_min": float(cos.min()) if len(cos) else float("nan"),
        "sinif_dagilimi": {K.SINIF_AD[c]: v for c, v in sinif.items()},
        "sure_satir_toplam_sn": sure_satir, "sure_duvar_toplam_sn": sure_duvar, "sure_hazirlik_toplam_sn": sure_hazirlik,
        "oturum_n": len(oturum),
        "ornek_basi_sn": sure_satir / max(1, int((~uyku).sum())), "ornek_basi_sn_medyan": float(np.median(ss)),
        "uyku_satir_n": int(uyku.sum()), "uyku_satir_sn": float(ss[uyku].sum()),
        "projeksiyon_tek_sa_9386": sure_satir / max(1, int((~uyku).sum())) * N_TAM / 3600,
    }
    meta = {"kart": "hipotezler/H04.md", "eslem": "E1 (kısıt-eşleşmeli rastgele, model sorgusuz)", "rng_tarif": RNG_TARIF,
            "kaynak_ada_dosya": Path(a.kaynak).resolve().relative_to(WS).as_posix() if str(Path(a.kaynak).resolve()).startswith(str(WS))
            else str(a.kaynak), "h01_ada_sha256": h01_sha,
            "kaynak_sha256_sira": json.loads((H01_ADA.parent / "ada_meta.json").read_text(encoding="utf-8")).get("kaynak_sha256_sira"),
            "ada_ornekleri_sha256": sha, "n_eklenen": n, "asr": None, "uretim_sure_sn": round(sure_satir + sure_hazirlik, 1), "uretim_sure_tanim": "Σ satır süresi (≥ 60 sn süren uyku/askı satırları hariç) + Σ oturum hazırlığı; duvar süresi yerel makine uykusunu içerdiği için kullanılmadı",
            "bolme": max(P_list) if P_list else 1, "parcalama_gecmisi": sorted(set(P_list)),
            "tarif": "TextFoolerJin2019 (TA 0.3.10) dönüşüm+kısıtları, SorguBekcisi", "esikler": ESIK,
            "ortam": next((o.get("ortam") for o in reversed(oturum) if o.get("ortam")), None),
            **stat, "tarih": time.strftime("%Y-%m-%dT%H:%M:%S")}
    # DUR kuralları (kart §F.1–§F.3)
    dur = []
    if sorgu != 0:
        dur.append(("sorgu", 2, f"sorgu sayacı {sorgu} ≠ 0"))
    if eslesme < ESIK["eslesme_min"]:
        dur.append(("eslesme", 4, f"Σk_gerçek/Σk_hedef {eslesme:.4f} < {ESIK['eslesme_min']}"))
    if stat["eksik_oran"] > ESIK["eksik_maks"]:
        dur.append(("eksik", 4, f"eksik satır oranı {stat['eksik_oran']:.4f} > {ESIK['eksik_maks']}"))
    if stat["ozgun_ayni_oran"] > ESIK["ozgun_ayni_maks"]:
        dur.append(("ozgun_ayni", 4, f"özgünle aynı metin {stat['ozgun_ayni_oran']:.4f} > {ESIK['ozgun_ayni_maks']}"))
    if stat["h01_ayni_oran"] > ESIK["h01_ayni_maks"]:
        dur.append(("h01_ayni", 4, f"H01 metniyle aynı satır {stat['h01_ayni_oran']:.4f} > {ESIK['h01_ayni_maks']}"))
    if sha == H01_SHA:
        dur.append(("sha", 4, "çıktı sha = H01 sha (plasebo)"))
    if not etiket_ok:
        dur.append(("etiket", 2, "etiket özgünle aynı değil"))
    meta["dur"] = [{"kural": k_, "rc": rc_, "neden": m_} for k_, rc_, m_ in dur]
    cikti.mkdir(parents=True, exist_ok=True)
    (cikti / "ada_ornekleri.jsonl").write_text(icerik, encoding="utf-8", newline="\n")
    (cikti / "ada_ornekleri.sha256").write_text(f"{sha}  ada_ornekleri.jsonl\n", encoding="utf-8", newline="\n")
    K.atomik_json(cikti / "ada_meta.json", meta)
    return meta, cift_h04


def ana(a):
    t0 = time.time()
    out = Path(a.out).resolve()
    rd = out.parent
    rd.mkdir(parents=True, exist_ok=True)
    cikti = Path(a.cikti_dizin)
    if not cikti.is_absolute():
        cikti = WS / cikti
    kayit_dizin = cikti / "kayitlar"
    kayit_dizin.mkdir(parents=True, exist_ok=True)
    if a.parca:
        i_p, P = (int(x) for x in a.parca.split("/"))
        return parca_kos(a, i_p, P, kayit_dizin)
    P = max(1, a.paralel)
    oncekiler = jsonl_oku(kayit_dizin / "oturumlar.jsonl")
    P_gecmis = sorted({int(o["paralel"]) for o in oncekiler})
    a.oturum = rd.name
    rcs = []
    if P == 1:
        rcs = [parca_kos(a, 0, 1, kayit_dizin)]
    else:
        betik = Path(__file__).resolve()
        procs = []
        for i in range(P):
            cmd = [sys.executable, str(betik), "--parca", f"{i}/{P}", "--oturum", a.oturum, "--n", str(a.n), "--kaynak", str(a.kaynak),
                   "--cikti-dizin", str(cikti), "--sure-butce-sn", str(a.sure_butce_sn), "--out", str(rd / f"parca{i}.json")]
            if a.bekci_sina:
                cmd.append("--bekci-sina")
            log = open(rd / f"uretim_parca{i}.log", "w", encoding="utf-8", errors="replace")
            env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": str(a.thread),
                   "TF_NUM_INTRAOP_THREADS": str(a.thread), "TF_NUM_INTEROP_THREADS": "1"}
            procs.append((subprocess.Popen(cmd, cwd=str(WS), stdout=log, stderr=subprocess.STDOUT, env=env), log))
        for p_, log in procs:
            rcs.append(p_.wait())
            log.close()
        for i in range(P):
            print(f"--- parça {i} log sonu ---\n" + "".join((rd / f"uretim_parca{i}.log").read_text(
                encoding="utf-8", errors="replace").splitlines(True)[-6:]), flush=True)
    durumlar = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(kayit_dizin.glob("durum.parca*.json"))]
    sorgu_oturum = int(sum(d.get("sorgu_sayaci", 0) for d in durumlar))
    oturum = {"run_dir": rd.name, "paralel": P, "rcs": rcs, "duvar_sn": round(time.time() - t0, 1), "sorgu_sayaci": sorgu_oturum,
              "yeni": int(sum(d.get("yeni", 0) for d in durumlar)), "tarih": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "hazirlik_sn_maks": max([d.get("hazirlik_sn", 0) for d in durumlar] or [0]),
              "ortam": next((d.get("ortam") for d in durumlar if d.get("ortam")), None)}
    with open(kayit_dizin / "oturumlar.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(oturum, ensure_ascii=False) + "\n")
    for d in kayit_dizin.glob("durum.parca*.json"):   # oturum kaydına geçti; sonraki oturum sıfırdan sayar
        d.unlink()
    n = min(a.n, N_TAM)
    biten = set()
    for f in kayit_dizin.glob("uretim*.jsonl"):
        biten |= {int(x["h01_satir"]) for x in jsonl_oku(f) if int(x["h01_satir"]) < n}
    m = {"uretim_parca_yeni": oturum["yeni"], "uretim_biten": len(biten), "uretim_n": n, "uretim_kalan": n - len(biten),
         "uretim_oturum_duvar_sn": oturum["duvar_sn"], "uretim_paralel": P, "sorgu_sayaci_oturum": sorgu_oturum,
         "egitim_sure_sn": 0.0, "param_sayisi": 0, "cihaz": K.cihaz_str("cpu"), "m4_testsiz": 1,
         "alt_grup": {}, "uretim_tamam": 0}
    if sorgu_oturum or any(rc == 2 for rc in rcs):
        m["uretim_gecersiz"] = 1
        K.atomik_json(out, m)
        print(f"[h04-uret] DUR rc=2: sorgu bekçisi {sorgu_oturum} çağrı / parça rc {rcs} → üretim GEÇERSİZ (kart §F.1)")
        return 2
    if any(rc not in (0,) for rc in rcs):
        K.atomik_json(out, m)
        print(f"[h04-uret] HATA: parça rc {rcs}")
        return 1
    if len(biten) < n:
        K.atomik_json(out, m)
        print(f"[h04-uret] parça bitti: {len(biten)}/{n} satır ({oturum['yeni']} yeni, {oturum['duvar_sn']}s) → devam için aynı "
              f"komutu yeniden çağır", flush=True)
        return 0
    sonuc = birlestir(a, cikti, kayit_dizin, P_gecmis + [P])
    meta, _ = sonuc
    m.update({"uretim_tamam": 1, "ada_dosya_sha256": meta["ada_ornekleri_sha256"], "ada_n_eklenen": meta["n_eklenen"],
              **{f"ada_{k}": meta[k] for k in ("sorgu_sayaci", "eslesme_orani", "eksik_oran", "eksik_satir", "ozgun_ayni_oran",
                                               "h01_ayni_oran", "uygun_konum_ort", "k_hedef_ort", "k_gercek_ort",
                                               "use_pencere_benzerlik_ort", "cos_ort", "ornek_basi_sn",
                                               "projeksiyon_tek_sa_9386", "rho_gercek_ort")},
              "ada_dur": int(bool(meta["dur"])),
              "alt_grup": {f"eksik_oran_sinif_{c}_{K.SINIF_AD[c]}": None for c in range(4)}})
    for f in ("ada_meta.json", "ada_ornekleri.jsonl", "ada_ornekleri.sha256"):
        (rd / f).write_bytes((cikti / f).read_bytes())
    K.atomik_json(out, m)
    print(f"[h04-uret] TAMAM {n} satır · sorgu {meta['sorgu_sayaci']} · eşleşme {meta['eslesme_orani']:.4f} · eksik "
          f"{meta['eksik_satir']} ({meta['eksik_oran']:.4f}) · özgünle aynı {meta['ozgun_ayni_satir']} · H01 ile aynı "
          f"{meta['h01_ayni_satir']} · {meta['ornek_basi_sn']:.3f} sn/satır → tek süreç projeksiyonu {meta['projeksiyon_tek_sa_9386']:.2f}"
          f" sa · sha {meta['ada_ornekleri_sha256'][:16]}…", flush=True)
    if meta["dur"]:
        rc = max(d["rc"] for d in meta["dur"])
        print(f"[h04-uret] KART DUR rc={rc}: {[d['neden'] for d in meta['dur']]} → eğitim BAŞLAMAZ; H04b (E1-yedek) kullanıcıya "
              "sorulur (kart §B, §F.2)", flush=True)
        return rc
    return 0


def dogrula(a):
    """Çıktıdaki ikameleri TA'nın kendi koduyla yeniden oynat: her adımın metni, o adımda get_transformations'ın döndürdüğü
    geçerli adaylar arasında olmalı; son metin dosyadakiyle aynı; ikame sayısı ≤ hedef; eksik satırda daha fazla geçerli
    konum kalmamış olmalı (bilgi: rastgele sırada tükenme). Sorgu bekçisi 0 kalmalı."""
    import numpy as np
    cikti = Path(a.cikti_dizin)
    if not cikti.is_absolute():
        cikti = WS / cikti
    satirlar = jsonl_oku(cikti / "ada_ornekleri.jsonl")
    metin_all, _ = K.metin_sozluk()
    attack, emb, _ = ta_kur()
    from textattack.shared import AttackedText as AT
    rng = np.random.default_rng(2026)
    sec = sorted(rng.choice(len(satirlar), size=min(a.ornek, len(satirlar)), replace=False).tolist()) if a.ornek else range(len(satirlar))
    hata = []
    for p in sec:
        x = satirlar[p]
        oz = AT(metin_all[x["kaynak_idx"]])
        cur = oz
        for j, eski, yeni in x["ikameler"]:
            aday = attack.get_transformations(cur, original_text=oz, indices_to_modify=[j])
            bul = [t for t in aday if t.words[j] == yeni]
            if cur.words[j] != eski or not bul:
                hata.append({"satir": p, "j": j, "eski": eski, "yeni": yeni, "neden": "geçerli aday değil" if not bul else "eski kelime"})
                break
            cur = bul[0]
        attack.clear_cache()
        if cur.text != x["text"]:
            hata.append({"satir": p, "neden": "son metin farklı"})
        if len(x["ikameler"]) > x["degisen_kelime_hedef"] or (not x["eksik"] and len(x["ikameler"]) != x["degisen_kelime_hedef"]):
            hata.append({"satir": p, "neden": "ikame sayısı ≠ hedef"})
    r = {"dogrulanan": len(list(sec)), "hata_n": len(hata), "hatalar": hata[:20], "sorgu_sayaci": SorguBekcisi.sayac}
    print(json.dumps(r, ensure_ascii=False, indent=1))
    if a.out:
        K.atomik_json(Path(a.out), {**r, "egitim_sure_sn": 0.0, "m4_testsiz": 1, "cihaz": K.cihaz_str("cpu"), "param_sayisi": 0,
                                     "alt_grup": {}, "dogrulama_gecti": int(not hata and SorguBekcisi.sayac == 0)})
    return 0 if not hata and SorguBekcisi.sayac == 0 else 2


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("komut", nargs="?", default="uret", choices=["uret", "dogrula"])
    p.add_argument("--n", type=int, default=N_TAM)
    p.add_argument("--kaynak", default=str(H01_ADA))
    p.add_argument("--cikti-dizin", default=str(VAR))
    p.add_argument("--out")
    p.add_argument("--paralel", type=int, default=1)
    p.add_argument("--thread", type=int, default=2, help="alt süreç başına TF/OMP iş parçacığı")
    p.add_argument("--sure-butce-sn", type=float, default=0.0, help="bu süreden sonra yeni satıra başlanmaz (0 = sınırsız)")
    p.add_argument("--parca", default=None, help="(iç kullanım) 'i/P'")
    p.add_argument("--durum-yaz", default=None, help="(iç kullanım)")
    p.add_argument("--oturum", default=None, help="(iç kullanım) kayıt dosyası adı eki")
    p.add_argument("--bekci-sina", action="store_true", help="DUMAN: bilerek bir model sorgusu → rc=2 beklenir")
    p.add_argument("--ornek", type=int, default=0, help="dogrula: rastgele örnek satır sayısı (0 = hepsi)")
    p.add_argument("--duman-esik-eslesme", type=float, default=None,
                   help="YALNIZ DUMAN (çıktı WS dışında): DUR yolunu sınamak için eşleşme eşiğini değiştir")
    a = p.parse_args()
    if a.komut == "dogrula":
        return dogrula(a)
    if not a.out:
        p.error("--out zorunlu")
    if a.duman_esik_eslesme is not None:
        if str(Path(a.cikti_dizin).resolve()).startswith(str(WS)):
            p.error("--duman-esik-eslesme yalnız WS dışındaki duman çıktısında kullanılabilir")
        ESIK["eslesme_min"] = a.duman_esik_eslesme
    if a.parca:
        a.durum_yaz = None
    return ana(a)


if __name__ == "__main__":
    sys.exit(main())
