# -*- coding: utf-8 -*-
"""K3.5 — Rakibin (BERT-base baseline) hata analizi. Yalnız CPU; yalnız val + val saldırı çıktıları.

Kullanım (WS kökünden):
    PYTHONIOENCODING=utf-8 env/.venv-cpu/Scripts/python.exe -I scripts/k35_hata_analizi.py --ws . \
        [--runs 20261014-175107_baseline_s0,20261014-193251_baseline_s1,20261014-211400_baseline_s2] \
        [--etiket baseline]

Çıktılar: sonuclar/hata-analizi-*.csv (kırılım tabloları) + sonuclar/hata-analizi-sayilar.json
(md raporundaki her sayı buradan). TEST KİLİTLİ: data/test_locked okunmaz.
K5'te kazanan varyant için aynı betik `--runs <kazanan koşumlar> --etiket <ad>` ile koşar → önce/sonra.
"""
import argparse, json, math, os, re, zlib, difflib
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, f1_score

SINIF = ["World", "Sports", "Business", "SciTech"]
VARSAYILAN_RUNS = "20261014-175107_baseline_s0,20261014-193251_baseline_s1,20261014-211400_baseline_s2"
STOP = set("""a an the of to in on for at by with from and or but is are was were be been being it its this that these
those as into than then so if not no up out over after before about against between under he she they we you i his her
their our your them him us has have had do does did will would can could may might shall should s t said says say
new also more most two one three year years week monday tuesday wednesday thursday friday saturday sunday""".split())


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ece(prob, y, n_bin=15):
    conf = prob.max(1); pred = prob.argmax(1); acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bin + 1); e = 0.0; rows = []
    for b in range(n_bin):
        m = (conf > edges[b]) & (conf <= edges[b + 1]) if b > 0 else (conf >= edges[b]) & (conf <= edges[b + 1])
        n = int(m.sum())
        if n:
            e += n / len(y) * abs(acc[m].mean() - conf[m].mean())
        rows.append((edges[b], edges[b + 1], n, float(acc[m].mean()) if n else np.nan, float(conf[m].mean()) if n else np.nan))
    return e, rows


def nll(prob, y):
    return float(-np.log(np.clip(prob[np.arange(len(y)), y], 1e-12, 1)).mean())


# ---- yakın kopya (veri_analiz.py ile aynı norm + shingle; tam Jaccard, prefix filtreleme) ----
_nonalnum = re.compile(r"[^0-9a-z]+")


def norm_strong(t):
    return _nonalnum.sub(" ", t.lower()).split()


def shingles(words):
    if len(words) < 3:
        grams = words or [""]
    else:
        grams = [" ".join(words[i:i + 3]) for i in range(len(words) - 2)]
    return {zlib.crc32(g.encode("utf-8")) for g in grams}


def yakin_kopya(val_sh, tr_sh, t):
    """Her val örneği için J>=t olan train komşuları [(train_pos, J)] — kesin (prefix filtreleme + tam Jaccard)."""
    freq = Counter()
    for s in tr_sh: freq.update(s)
    for s in val_sh: freq.update(s)
    def sirala(s): return sorted(s, key=lambda x: (freq[x], x))
    def plen(n): return n - math.ceil(t * n - 1e-9) + 1
    inv = defaultdict(list)
    for j, s in enumerate(tr_sh):
        o = sirala(s)
        for x in o[:plen(len(o))]:
            inv[x].append(j)
    out = []
    for s in val_sh:
        o = sirala(s); cand = set()
        for x in o[:plen(len(o))]:
            cand.update(inv.get(x, ()))
        res = []
        for j in cand:
            b = tr_sh[j]
            if not (t * len(s) <= len(b) <= len(s) / t + 1e-9):
                continue
            jac = len(s & b) / len(s | b)
            if jac >= t:
                res.append((j, jac))
        out.append(res)
    return out


def kelimeler(t):
    return re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", t or "")


def mde(sd, n, alpha=0.05, guc=0.8, rho=0.0):
    """Eşleştirilmiş t-testi (n çift seed), fark std = sd*sqrt(2(1-rho))."""
    sdd = sd * math.sqrt(2 * (1 - rho)); df = n - 1
    return (stats.t.ppf(1 - alpha / 2, df) + stats.t.ppf(guc, df)) * sdd / math.sqrt(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", default=".")
    ap.add_argument("--runs", default=VARSAYILAN_RUNS)
    ap.add_argument("--etiket", default="baseline")
    ap.add_argument("--ornek-seed", type=int, default=35)
    a = ap.parse_args()
    WS = os.path.abspath(a.ws); OUT = os.path.join(WS, "sonuclar"); pre = "hata-analizi" + ("" if a.etiket == "baseline" else "-" + a.etiket)
    runs = a.runs.split(","); S = {}  # sayılar

    # ---- veri ----
    df = pd.read_parquet(os.path.join(WS, "data/ag_news/data/train-00000-of-00001.parquet"))
    sp = json.load(open(os.path.join(WS, "data/splits/ag_news_seed2026.json"), encoding="utf-8"))
    val_idx = np.array(sp["val_idx"]); tr_idx = np.array(sp["train_idx"])
    sal = json.load(open(os.path.join(WS, "data/splits/ag_news_val_saldiri1000_seed2026.json"), encoding="utf-8"))
    sal_idx = np.array(sal["idx"])
    texts = df["text"].tolist(); labels = df["label"].to_numpy()

    # ---- tahminler ----
    L, P = [], []
    for r in runs:
        d = np.load(os.path.join(WS, "runs", r, "preds_val.npz"))
        if not L:
            idx0, y = d["idx"], d["label"]
        assert np.array_equal(d["idx"], idx0) and np.array_equal(d["label"], y)
        assert np.array_equal(d["logits"].argmax(1), d["pred"])
        L.append(d["logits"].astype(np.float64)); P.append(d["pred"])
    L = np.stack(L); P = np.stack(P); K = len(runs); n = len(y)
    pos = {int(i): k for k, i in enumerate(idx0)}
    # kırmızı bayrak denetimleri
    rb = {}
    rb["preds_idx_eq_val_idx_kume"] = bool(set(idx0.tolist()) == set(val_idx.tolist()))
    rb["preds_label_eq_parquet"] = bool(np.array_equal(labels[idx0], y))
    rb["val_kesisim_train"] = int(len(set(val_idx.tolist()) & set(tr_idx.tolist())))
    rb["saldiri_idx_val_icinde"] = bool(set(sal_idx.tolist()) <= set(val_idx.tolist()))
    rb["seed_ciftleri_logit_bitbit_ayni"] = [bool(np.array_equal(L[i], L[j])) for i in range(K) for j in range(i + 1, K)]
    rb["seed_ciftleri_logit_maks_fark"] = [float(np.abs(L[i] - L[j]).max()) for i in range(K) for j in range(i + 1, K)]
    met = [json.load(open(os.path.join(WS, "runs", r, "metrics.json"), encoding="utf-8")) for r in runs]
    rb["preds_acc_eq_metrics_val_acc"] = [abs(float((P[k] == y).mean()) - met[k]["val_accuracy"]) < 1e-9 for k in range(K)]

    prob = softmax(L.reshape(-1, 4)).reshape(K, n, 4)
    acc = (P == y).mean(1)
    S["val_acc_seed"] = acc.tolist(); S["val_acc_ort"] = float(acc.mean()); S["val_acc_std"] = float(acc.std(ddof=1))
    S["val_macro_f1_seed"] = [float(f1_score(y, P[k], average="macro")) for k in range(K)]

    # ---- 1. temiz hata: sınıf, karışıklık, uyuşmazlık, ensemble, oracle ----
    cm = np.zeros((K, 4, 4))
    for k in range(K):
        for t_, p_ in zip(y, P[k]): cm[k, t_, p_] += 1
    cmm = cm.mean(0)
    pd.DataFrame(cmm, index=["gercek_" + s for s in SINIF], columns=["tahmin_" + s for s in SINIF]).round(2) \
        .to_csv(os.path.join(OUT, pre + "-karisiklik.csv"), encoding="utf-8")
    off = [(SINIF[i], SINIF[j], float(cmm[i, j])) for i in range(4) for j in range(4) if i != j]
    off.sort(key=lambda x: -x[2])
    S["karisiklik_ort_ilk6"] = off[:6]
    tot_err = float(cmm.sum() - np.trace(cmm))
    S["hata_ort_sayi"] = tot_err
    bs = float(cmm[2, 3] + cmm[3, 2]); S["business_scitech_cift_hata"] = bs; S["business_scitech_pay"] = bs / tot_err
    wb = float(cmm[0, 2] + cmm[2, 0]); S["world_business_cift_hata"] = wb; S["world_business_pay"] = wb / tot_err
    ws_ = float(cmm[0, 3] + cmm[3, 0]); S["world_scitech_cift_hata"] = ws_; S["world_scitech_pay"] = ws_ / tot_err
    sports = float(cmm[1].sum() - cmm[1, 1] + cmm[:, 1].sum() - cmm[1, 1]); S["sports_ilgili_hata"] = sports

    tum_ayni = (P == P[0]).all(0)
    S["seed_tahmin_tam_uyumsuz_ornek"] = int((~tum_ayni).sum())
    S["seed_tahmin_tam_uyumsuz_oran"] = float((~tum_ayni).mean())
    S["seed_cift_uyumsuzluk"] = [float((P[i] != P[j]).mean()) for i in range(K) for j in range(i + 1, K)]
    ucu_farkli = np.array([len(set(P[:, i])) == K for i in range(n)])
    S["uc_seed_uc_farkli_tahmin"] = int(ucu_farkli.sum())
    dogru_say = (P == y).sum(0)
    S["dogru_seed_sayisi_dagilimi"] = {str(c): int((dogru_say == c).sum()) for c in range(K + 1)}
    S["oracle_en_az_bir_seed_dogru"] = float((dogru_say >= 1).mean())
    S["hep_yanlis_ornek"] = int((dogru_say == 0).sum())
    # çoğunluk oyu (eşitlikte logit-ortalama)
    ens_logit = L.mean(0); ens_pred = ens_logit.argmax(1)
    oy = []
    for i in range(n):
        c = Counter(P[:, i].tolist()).most_common()
        oy.append(c[0][0] if (len(c) == 1 or c[0][1] > c[1][1]) else ens_pred[i])
    oy = np.array(oy)
    S["ensemble_logit_ort_acc"] = float((ens_pred == y).mean())
    S["ensemble_cogunluk_oy_acc"] = float((oy == y).mean())
    ens_prob = softmax(ens_logit); S["ensemble_prob_ort_acc"] = float((prob.mean(0).argmax(1) == y).mean())
    S["ensemble_kazanc_puan_vs_seed_ort"] = float(((ens_pred == y).mean() - acc.mean()) * 100)
    # sınıf tablosu
    rows = []
    for c in range(4):
        m = y == c
        r_ = {"sinif": SINIF[c], "n_val": int(m.sum())}
        for k in range(K):
            r_[f"acc_s{k}"] = float((P[k][m] == c).mean())
        r_["acc_ort"] = float(np.mean([r_[f"acc_s{k}"] for k in range(K)]))
        r_["acc_std"] = float(np.std([r_[f"acc_s{k}"] for k in range(K)], ddof=1))
        r_["acc_ensemble_logit"] = float((ens_pred[m] == c).mean())
        r_["acc_oracle"] = float((dogru_say[m] >= 1).mean())
        r_["precision_ort"] = float(np.mean([(y[P[k] == c] == c).mean() for k in range(K)]))
        r_["hata_payi_toplam_hatada"] = float((cmm[c].sum() - cmm[c, c]) / tot_err)
        rows.append(r_)
    sinif_df = pd.DataFrame(rows)

    # ---- 2. etiket gürültüsü / yakın kopya ----
    tr_sh = [shingles(norm_strong(texts[i])) for i in tr_idx]
    val_sh = [shingles(norm_strong(texts[i])) for i in idx0]
    yk = {}
    for t in (0.9, 0.7, 0.5):
        nb = yakin_kopya(val_sh, tr_sh, t)
        has = np.array([len(x) > 0 for x in nb])
        conf_ = np.array([any(labels[tr_idx[j]] != y[i] for j, _ in x) for i, x in enumerate(nb)])
        # komşu çoğunluk etiketi = model tahmini? (hata anında komşu etiketini mi taklit ediyor)
        err_any = (P != y).any(0); err_ens = ens_pred != y
        yk[str(t)] = {
            "val_komsulu_ornek": int(has.sum()),
            "etiket_celiskili_komsulu": int(conf_.sum()),
            "komsulu_ornek_acc_ort": float((P[:, has] == y[has]).mean()) if has.any() else None,
            "komsusuz_ornek_acc_ort": float((P[:, ~has] == y[~has]).mean()),
            "celiskili_ornek_acc_ort": float((P[:, conf_] == y[conf_]).mean()) if conf_.any() else None,
            "ens_hatalarinin_komsulu_payi": float((err_ens & has).sum() / err_ens.sum()),
            "ens_hatalarinin_celiskili_payi": float((err_ens & conf_).sum() / err_ens.sum()),
            "ens_hata_komsulu_sayi": int((err_ens & has).sum()),
            "ens_hata_celiskili_sayi": int((err_ens & conf_).sum()),
        }
        if t == 0.9:
            nb09, has09, conf09 = nb, has, conf_
        if t == 0.5:
            nb05, conf05 = nb, conf_
    S["yakin_kopya_val_x_trainfit"] = yk
    # çelişkili komşularda model hangi etiketi veriyor?
    ci = np.where(conf05)[0]
    taklit = []
    for i in ci:
        komsu_et = Counter(int(labels[tr_idx[j]]) for j, _ in nb05[i] if labels[tr_idx[j]] != y[i]).most_common(1)[0][0]
        taklit.append(ens_pred[i] == komsu_et)
    S["celiskili05_ens_komsu_etiketini_verdi"] = int(np.sum(taklit)); S["celiskili05_n"] = int(len(ci))
    # güvenli yanlış (confident-learning vekili): 3 seed aynı yanlış sınıf ve ens prob >= 0.9
    ens_p = prob.mean(0)
    guvenli_yanlis = (dogru_say == 0) & tum_ayni & (ens_p.max(1) >= 0.9)
    S["guvenli_yanlis_3seed_ayni_p09"] = int(guvenli_yanlis.sum())
    S["guvenli_yanlis_oran_val"] = float(guvenli_yanlis.mean())
    S["hep_yanlis_3seed_ayni_sinif"] = int(((dogru_say == 0) & tum_ayni).sum())
    # elle inceleme için 20 örnek: ensemble hataları arasından seed'li rastgele
    rng = np.random.default_rng(a.ornek_seed)
    hata_pos = np.where(ens_pred != y)[0]
    sec = np.sort(rng.choice(hata_pos, 20, replace=False))
    orn = []
    for i in sec:
        orn.append({"val_pos": int(i), "idx": int(idx0[i]), "etiket": SINIF[y[i]], "ens_tahmin": SINIF[ens_pred[i]],
                    "seed_tahmin": "/".join(SINIF[p] for p in P[:, i]), "ens_p_tahmin": round(float(ens_p[i].max()), 3),
                    "ens_p_etiket": round(float(ens_p[i, y[i]]), 3), "yakin_kopya_J09": int(has09[i]),
                    "celiskili_J05": int(conf05[i]), "metin": texts[idx0[i]]})
    pd.DataFrame(orn).to_csv(os.path.join(OUT, pre + "-ornek20.csv"), index=False, encoding="utf-8")
    S["ens_hata_sayisi"] = int(len(hata_pos))

    # ---- 3. kalibrasyon ----
    kal = {}; kal_rows = []
    for k in range(K):
        e, rws = ece(prob[k], y); kal[f"s{k}"] = {"ece15": e, "nll": nll(prob[k], y),
                                                  "yanlis_guven_ort": float(prob[k].max(1)[P[k] != y].mean()),
                                                  "yanlis_guven_medyan": float(np.median(prob[k].max(1)[P[k] != y])),
                                                  "yanlis_p_ge_09_oran": float((prob[k].max(1)[P[k] != y] >= 0.9).mean()),
                                                  "dogru_guven_ort": float(prob[k].max(1)[P[k] == y].mean()),
                                                  "guven_ge_099_oran": float((prob[k].max(1) >= 0.99).mean()),
                                                  "guven_ge_099_acc": float((P[k] == y)[prob[k].max(1) >= 0.99].mean())}
        for (lo, hi, nn, aa, cc) in rws:
            kal_rows.append({"model": f"s{k}", "bin_alt": round(lo, 4), "bin_ust": round(hi, 4), "n": nn, "acc": aa, "guven_ort": cc})
    e, rws = ece(ens_prob, y); kal["ens_logit"] = {"ece15": e, "nll": nll(ens_prob, y)}
    for (lo, hi, nn, aa, cc) in rws:
        kal_rows.append({"model": "ens_logit", "bin_alt": round(lo, 4), "bin_ust": round(hi, 4), "n": nn, "acc": aa, "guven_ort": cc})
    # sıcaklık (bilgi: val'in kendisinde uydurulur → iyimser; K4'te ayrı bölmede yapılmalı)
    Ts = np.round(np.arange(0.5, 3.01, 0.05), 2); tbest = []
    for k in range(K):
        nl = [nll(softmax(L[k] / T), y) for T in Ts]; tb = Ts[int(np.argmin(nl))]
        tbest.append({"T": float(tb), "nll_T": float(min(nl)), "ece15_T": ece(softmax(L[k] / tb), y)[0]})
    kal["sicaklik_val_uzerinde"] = tbest
    S["kalibrasyon"] = kal
    pd.DataFrame(kal_rows).to_csv(os.path.join(OUT, pre + "-kalibrasyon.csv"), index=False, encoding="utf-8")

    # ---- 4. uzunluk / kesme ----
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(WS, "data/tokenizer/bert-base-uncased/tokenizer.json"))
    tok.no_truncation(); tok.no_padding()
    val_len = np.array([len(e.ids) for e in tok.encode_batch([texts[i] for i in idx0])])
    tr_len = np.array([len(e.ids) for e in tok.encode_batch([texts[i] for i in tr_idx])])
    S["val_token_ort"] = float(val_len.mean()); S["val_kesilen_gt128"] = int((val_len > 128).sum())
    S["trainfit_pad128_dolgu_orani"] = float(1 - np.minimum(tr_len, 128).mean() / 128)
    S["trainfit_token_ort_kesik"] = float(np.minimum(tr_len, 128).mean())

    # ---- 5. saldırı ----
    att = []
    for k, r in enumerate(runs):
        with open(os.path.join(WS, "runs", r, "saldiri_sonuclari.jsonl"), encoding="utf-8") as f:
            for line in f:
                o = json.loads(line); o["seed_k"] = k; att.append(o)
    A = pd.DataFrame(att)
    A["sonuc"] = A["sonuc"].str.replace("AttackResult", "")
    A["vpos"] = A["idx"].map(pos)
    A["tok_len"] = val_len[A["vpos"]]
    lg = L[A["seed_k"].to_numpy(), A["vpos"].to_numpy()]
    srt = np.sort(lg, 1); A["marj_logit"] = srt[:, -1] - srt[:, -2]
    pr = prob[A["seed_k"].to_numpy(), A["vpos"].to_numpy()]; A["p_maks"] = pr.max(1)
    A["temiz_pred_npz"] = P[A["seed_k"].to_numpy(), A["vpos"].to_numpy()]
    rb["saldiri_orijinal_tahmin_eq_npz_pred"] = float((A["orijinal_tahmin"] == A["temiz_pred_npz"]).mean())
    rb["saldiri_atlanan_eq_npz_yanlis"] = float(((A["sonuc"] == "Skipped") == (A["temiz_pred_npz"] != A["etiket"])).mean())
    rb["saldiri_metni_bitbit_ayni_seed_cifti"] = []
    for i in range(K):
        for j in range(i + 1, K):
            ai = A[A.seed_k == i].set_index("idx"); aj = A[A.seed_k == j].set_index("idx")
            both = ai.index[(ai.sonuc == "Successful") & (aj.loc[ai.index, "sonuc"] == "Successful")]
            rb["saldiri_metni_bitbit_ayni_seed_cifti"].append(
                {"cift": f"s{i}-s{j}", "ikisi_basarili": int(len(both)),
                 "ayni_saldirilmis_metin": int((ai.loc[both, "saldirilmis_metin"] == aj.loc[both, "saldirilmis_metin"]).sum())})
    S["saldiri_sonuc_sayim"] = {f"s{k}": A[A.seed_k == k].sonuc.value_counts().to_dict() for k in range(K)}
    # sınıf bazında AuA/ASR
    for c in range(4):
        aua, asr = [], []
        for k in range(K):
            m = (A.seed_k == k) & (A.etiket == c)
            aua.append(float((A[m].sonuc == "Failed").mean()))
            sa = A[m & (A.sonuc != "Skipped")]; asr.append(float((sa.sonuc == "Successful").mean()))
        rows[c].update({**{f"aua_s{k}": aua[k] for k in range(K)}, "aua_ort": float(np.mean(aua)), "aua_std": float(np.std(aua, ddof=1)),
                        **{f"asr_s{k}": asr[k] for k in range(K)}, "asr_ort": float(np.mean(asr))})
        rows[c]["sorgu_ort_saldirilan"] = float(A[(A.etiket == c) & (A.sonuc != "Skipped")].sorgu.mean())
        rows[c]["degisen_kelime_pct_basarili"] = float((A[(A.etiket == c) & (A.sonuc == "Successful")].degisen_kelime /
                                                        A[(A.etiket == c) & (A.sonuc == "Successful")].kelime_sayisi).mean() * 100)
    sinif_df = pd.DataFrame(rows)
    sinif_df.to_csv(os.path.join(OUT, pre + "-sinif.csv"), index=False, encoding="utf-8")
    # akış kaynak→hedef (başarılı)
    B = A[A.sonuc == "Successful"]
    akis = pd.crosstab(B.orijinal_tahmin.map(lambda x: SINIF[x]), B.saldiri_tahmin.map(lambda x: SINIF[x])) / K
    akis.round(2).to_csv(os.path.join(OUT, pre + "-saldiri-akis.csv"), encoding="utf-8")
    akis_pay = (pd.crosstab(B.orijinal_tahmin, B.saldiri_tahmin, normalize="index") * 100).round(1)
    S["saldiri_akis_satir_pct"] = {SINIF[i]: {SINIF[j]: float(akis_pay.loc[i, j]) for j in akis_pay.columns} for i in akis_pay.index}
    hedef_pay = (B.saldiri_tahmin.value_counts(normalize=True) * 100).round(1)
    S["saldiri_hedef_sinif_pct"] = {SINIF[i]: float(v) for i, v in hedef_pay.items()}
    # marj ↔ başarı
    Sa = A[A.sonuc != "Skipped"].copy(); Sa["sag"] = (Sa.sonuc == "Failed").astype(int)
    auc_m = [float(roc_auc_score(Sa[Sa.seed_k == k].sag, Sa[Sa.seed_k == k].marj_logit)) for k in range(K)]
    auc_l = [float(roc_auc_score(Sa[Sa.seed_k == k].sag, Sa[Sa.seed_k == k].tok_len)) for k in range(K)]
    auc_p = [float(roc_auc_score(Sa[Sa.seed_k == k].sag, Sa[Sa.seed_k == k].p_maks)) for k in range(K)]
    S["auc_marj_sagkalim"] = auc_m; S["auc_uzunluk_sagkalim"] = auc_l; S["auc_pmaks_sagkalim"] = auc_p
    S["sagkalan_vs_dusen"] = {
        "marj_medyan_sag": float(Sa[Sa.sag == 1].marj_logit.median()), "marj_medyan_dusen": float(Sa[Sa.sag == 0].marj_logit.median()),
        "tok_medyan_sag": float(Sa[Sa.sag == 1].tok_len.median()), "tok_medyan_dusen": float(Sa[Sa.sag == 0].tok_len.median()),
        "pmaks_ge_0999_oran_sag": float((Sa[Sa.sag == 1].p_maks >= 0.999).mean()),
        "pmaks_ge_0999_oran_dusen": float((Sa[Sa.sag == 0].p_maks >= 0.999).mean()),
        "sorgu_ort_sag": float(Sa[Sa.sag == 1].sorgu.mean()), "sorgu_ort_dusen": float(Sa[Sa.sag == 0].sorgu.mean())}
    # marj çeyrekleri
    Sa["marj_q"] = Sa.groupby("seed_k").marj_logit.transform(lambda s: pd.qcut(s, 4, labels=["Q1(dusuk)", "Q2", "Q3", "Q4(yuksek)"]))
    S["marj_ceyrek_sagkalim"] = Sa.groupby("marj_q", observed=True).sag.mean().round(4).to_dict()
    # uzunluk dilimleri: acc (6000) ve AuA (1000)
    bins = [0, 32, 48, 64, 96, 128, 10_000]; adlar = ["<=32", "33-48", "49-64", "65-96", "97-128", ">128(kesik)"]
    vb = pd.cut(val_len, bins, labels=adlar)
    uz = []
    for b in adlar:
        m = np.asarray(vb == b)
        r_ = {"token_dilim": b, "n_val": int(m.sum()), "acc_ort": float((P[:, m] == y[m]).mean()) if m.any() else None,
              "acc_ens": float((ens_pred[m] == y[m]).mean()) if m.any() else None,
              "hata_payi_ort": float((P[:, m] != y[m]).sum() / (P != y).sum())}
        ma = A.tok_len.pipe(lambda s: pd.cut(s, bins, labels=adlar)) == b
        r_["n_saldiri_seed_basi"] = int(ma.sum() / K)
        r_["aua_ort"] = float((A[ma].sonuc == "Failed").mean()) if ma.any() else None
        sa = A[ma & (A.sonuc != "Skipped")]
        r_["asr_ort"] = float((sa.sonuc == "Successful").mean()) if len(sa) else None
        r_["sorgu_ort"] = float(sa.sorgu.mean()) if len(sa) else None
        uz.append(r_)
    pd.DataFrame(uz).to_csv(os.path.join(OUT, pre + "-uzunluk.csv"), index=False, encoding="utf-8")
    S["uzunluk"] = uz
    # seed örtüşmesi
    sag = np.zeros((K, len(sal_idx)), bool); spos = {int(i): k for k, i in enumerate(sal_idx)}
    for _, o in A[A.sonuc == "Failed"].iterrows(): sag[o.seed_k, spos[o.idx]] = True
    say = sag.sum(0)
    S["sagkalim_seed_sayisi_dagilimi"] = {str(c): int((say == c).sum()) for c in range(K + 1)}
    S["sagkalim_jaccard_cift"] = [float((sag[i] & sag[j]).sum() / (sag[i] | sag[j]).sum()) for i in range(K) for j in range(i + 1, K)]
    S["sagkalim_ust_sinir_birlesim"] = float((say >= 1).mean()); S["sagkalim_3seed_kesisim"] = float((say == K).mean())
    S["sagkalim_en_az2"] = float((say >= 2).mean())
    # bağımsızlık varsayımında beklenen kesişim
    pk = sag.mean(1); S["sagkalim_3seed_bagimsiz_beklenen"] = float(np.prod(pk))
    pd.DataFrame({"idx": sal_idx, "etiket": [SINIF[labels[i]] for i in sal_idx], **{f"sag_s{k}": sag[k].astype(int) for k in range(K)},
                  "sag_seed_sayisi": say, "tok_len": val_len[[pos[int(i)] for i in sal_idx]]}) \
        .to_csv(os.path.join(OUT, pre + "-saldiri-seed-ortusme.csv"), index=False, encoding="utf-8")

    # değişen kelime türü
    df_tr_words = defaultdict(lambda: np.zeros(4)); cap = Counter(); tot = Counter()
    for i in tr_idx:
        ws = kelimeler(texts[i])
        for w in set(x.lower() for x in ws): df_tr_words[w][labels[i]] += 1
        for w in ws[1:]:  # ilk kelime hariç büyük harf oranı
            tot[w.lower()] += 1; cap[w.lower()] += w[0].isupper()
    def tur(w):
        lw = w.lower(); d = df_tr_words.get(lw); dfn = d.sum() if d is not None else 0
        if any(ch.isdigit() for ch in w): return "sayi"
        if lw in STOP: return "islev/sik_kelime"
        if tot[lw] >= 5 and cap[lw] / tot[lw] >= 0.9: return "ozel_ad(varlik_vekili)"
        if dfn >= 20 and d.max() / dfn >= 0.6: return "alan_terimi(sinif_belirteci)"
        return "genel_icerik"
    kw = []; hizali = 0; deg_say = 0
    for _, o in B.iterrows():
        orj = kelimeler(texts[o.idx]); ys = kelimeler(o.saldirilmis_metin)
        sm = difflib.SequenceMatcher(a=[x.lower() for x in orj], b=[x.lower() for x in ys], autojunk=False)
        ciftler = []
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "replace":
                for q in range(min(i2 - i1, j2 - j1)): ciftler.append((i1 + q, orj[i1 + q], ys[j1 + q]))
        deg_say += 1; hizali += int(len(ciftler) == o.degisen_kelime)
        for r_, (p_, w, w2) in enumerate(ciftler):
            lw = w.lower(); d = df_tr_words.get(lw); dfn = d.sum() if d is not None else 0
            kw.append({"seed_k": o.seed_k, "idx": o.idx, "ilk": int(r_ == 0), "konum_orani": p_ / max(len(orj), 1),
                       "kelime": w, "yerine": w2, "tur": tur(w), "kaynak_sinif": SINIF[o.orijinal_tahmin],
                       "kaynak_sinif_payi_train": float(d[o.orijinal_tahmin] / dfn) if dfn else np.nan})
    K_ = pd.DataFrame(kw)
    S["kelime_hizalama_degisen_kelime_eslesme_orani"] = hizali / deg_say
    tt = []
    for kapsam, sub in (("ilk_degisen", K_[K_.ilk == 1]), ("tum_degisen", K_)):
        vc = sub.tur.value_counts(normalize=True) * 100
        for t_, v in vc.items(): tt.append({"kapsam": kapsam, "tur": t_, "pct": round(float(v), 2), "n": int((sub.tur == t_).sum())})
    pd.DataFrame(tt).to_csv(os.path.join(OUT, pre + "-kelime-turu.csv"), index=False, encoding="utf-8")
    S["kelime_turu"] = tt
    S["degisen_kelime_kaynak_sinif_payi_medyan"] = float(K_.kaynak_sinif_payi_train.median())
    S["degisen_kelime_kaynak_sinif_payi_ge06_oran"] = float((K_.kaynak_sinif_payi_train >= 0.6).mean())
    S["ilk_degisen_konum_orani_medyan"] = float(K_[K_.ilk == 1].konum_orani.median())
    S["en_sik_degisen_kelime_ilk15"] = K_.kelime.str.lower().value_counts().head(15).to_dict()

    # kaynak-şablon artefaktları (HTML işaretleme, ajans etiketi) — temiz acc ve AuA
    def artefakt(t):
        tl = t.lower()
        if "&lt;" in tl or "href" in tl: return "html_isaretleme"
        if re.search(r"\((reuters|ap|afp|ap photo)\)|reuters -|\bap -|afp -", tl): return "ajans_etiketi"
        return "yok"
    val_art = np.array([artefakt(texts[i]) for i in idx0])
    A["artefakt"] = val_art[A["vpos"]]
    art = []
    for g in ("html_isaretleme", "ajans_etiketi", "yok"):
        m = val_art == g; ma = A.artefakt == g; sa = A[ma & (A.sonuc != "Skipped")]
        art.append({"grup": g, "n_val": int(m.sum()), "acc_ort": float((P[:, m] == y[m]).mean()),
                    "sinif_dagilimi": {SINIF[c]: int((y[m] == c).sum()) for c in range(4)},
                    "n_saldiri_seed_basi": int(ma.sum() / K), "aua_ort": float((A[ma].sonuc == "Failed").mean()),
                    "asr_ort": float((sa.sonuc == "Successful").mean()), "tok_medyan": float(np.median(val_len[m]))})
    S["artefakt"] = art
    pd.DataFrame(art).to_csv(os.path.join(OUT, pre + "-artefakt.csv"), index=False, encoding="utf-8")

    # elle etiketlenen 20 örnek (sonuclar/hata-analizi-ornek20-etiket.csv, tahlilci notu) → oranlar + Wilson CI + tavan
    ep = os.path.join(OUT, "hata-analizi-ornek20-etiket.csv")
    if os.path.exists(ep) and a.etiket == "baseline":
        E = pd.read_csv(ep); nE = len(E)
        def wilson(k_, n_, z=1.96):
            p0 = k_ / n_; c0 = (p0 + z * z / (2 * n_)) / (1 + z * z / n_)
            h = z * math.sqrt(p0 * (1 - p0) / n_ + z * z / (4 * n_ * n_)) / (1 + z * z / n_); return [c0 - h, c0 + h]
        el = {}
        for t_, k_ in E.nitel_tur.value_counts().items():
            el[t_] = {"n": int(k_), "oran": k_ / nE, "wilson95": wilson(k_, nE),
                      "val_puan_tahmini": k_ / nE * len(hata_pos) / n * 100,
                      "val_puan_wilson95": [w * len(hata_pos) / n * 100 for w in wilson(k_, nE)]}
        S["elle_20"] = el
        S["tavan_yanlis_etiket_haric_val_acc"] = 1 - el.get("yanlis_etiket", {"oran": 0})["oran"] * len(hata_pos) / n
        S["ulasilabilir_kazanc_gercek_hata_puan"] = el.get("gercek_hata", {"val_puan_tahmini": 0})["val_puan_tahmini"]

    # ---- 6. varyans / MDE ----
    aua = np.array([m_["val_aua_textfooler"] for m_ in met])
    S["aua_seed"] = aua.tolist(); S["aua_ort"] = float(aua.mean()); S["aua_std"] = float(aua.std(ddof=1))
    p_ = aua.mean(); S["aua_binom_se_1000"] = float(math.sqrt(p_ * (1 - p_) / 1000))
    S["acc_binom_se_6000"] = float(math.sqrt(acc.mean() * (1 - acc.mean()) / 6000))
    md = []
    for metr, sd in (("val_acc", acc.std(ddof=1)), ("val_aua", aua.std(ddof=1))):
        for nn in (3, 5):
            for rho in (0.0, 0.5):
                md.append({"metrik": metr, "seed_std": float(sd), "n_seed": nn, "rho_esleme": rho, "mde_puan": float(mde(sd, nn, rho=rho) * 100)})
    S["mde"] = md
    pd.DataFrame(md).to_csv(os.path.join(OUT, pre + "-mde.csv"), index=False, encoding="utf-8")

    # ---- 7. eğri ----
    eg = []
    for k, r in enumerate(runs):
        e_ = pd.read_csv(os.path.join(WS, "runs", r, "egri_val.csv")); e_["seed_k"] = k; eg.append(e_)
    eg = pd.concat(eg); S["egri"] = eg.to_dict("records")
    S["en_iyi_epoch"] = [m_["en_iyi_epoch"] for m_ in met]
    S["kayip_ilk_son"] = [(m_["kayip_ilk"], m_["kayip_son"]) for m_ in met]

    # ---- 8. hız/bellek ----
    S["egitim_sure_sn"] = [m_["egitim_sure_sn"] for m_ in met]; S["saldiri_sure_sn"] = [m_["saldiri_sure_sn"] for m_ in met]
    S["toplam_sure_sn"] = [m_["toplam_sure_sn"] for m_ in met]; S["egitim_ornek_sn"] = [m_["egitim_ornek_sn"] for m_ in met]
    S["gpu_tepe_mib"] = [m_["gpu_tepe_bellek_mib_gpu0"] for m_ in met]; S["saldiri_ornek_basi_sn"] = [m_["saldiri_ornek_basi_sn"] for m_ in met]
    S["saldiri_sorgu_ort"] = [m_["val_sorgu_ort"] for m_ in met]
    t3 = 3 * np.mean(S["toplam_sure_sn"]) / 3600; S["varyant_3seed_saat"] = float(t3)
    S["butce25_varyant_3seed_sigar"] = float(25 / t3)
    sps = np.mean(S["saldiri_ornek_basi_sn"])
    S["offline_tf_uretim_saat"] = {f"{int(f*100)}pct_trainfit": float(f * 114000 * sps / 3600) for f in (0.05, 0.1, 0.2, 1.0)}

    tr_h = np.mean(S["egitim_sure_sn"]) / 3600; at_h = np.mean(S["saldiri_sure_sn"]) / 3600
    S["egitim_saat_seed"] = float(tr_h); S["saldiri_saat_seed"] = float(at_h)
    # TAHMİN (ölçülmedi): eğitim süresi örnek sayısı / ileri-geri sayısıyla doğrusal varsayılır
    S["tahmin_3seed_saat"] = {
        "offline_TF_%10_statik(tek_uretim)": float(0.1 * 114000 * sps / 3600 + 3 * (1.1 * tr_h + at_h)),
        "offline_TF_%10_seed_basi_uretim": float(3 * (0.1 * 114000 * sps / 3600 + 1.1 * tr_h + at_h)),
        "offline_TF_%20_statik": float(0.2 * 114000 * sps / 3600 + 3 * (1.2 * tr_h + at_h)),
        "FreeLB/PGD_K2": float(3 * (2 * tr_h + at_h)), "FreeLB/PGD_K3": float(3 * (3 * tr_h + at_h)),
        "dinamik_dolgu_ust_sinir_egitim_hizlanma_x": float(1 / (1 - S["trainfit_pad128_dolgu_orani"]))}
    S["kirmizi_bayrak"] = rb
    S["n_seed"] = K; S["runs"] = runs
    with open(os.path.join(OUT, pre + "-sayilar.json"), "w", encoding="utf-8") as f:
        json.dump(S, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    # özet döküm
    for k_ in ["val_acc_seed", "ensemble_logit_ort_acc", "ensemble_cogunluk_oy_acc", "oracle_en_az_bir_seed_dogru",
               "seed_tahmin_tam_uyumsuz_ornek", "karisiklik_ort_ilk6", "business_scitech_pay", "yakin_kopya_val_x_trainfit",
               "guvenli_yanlis_3seed_ayni_p09", "kalibrasyon", "auc_marj_sagkalim", "sagkalim_seed_sayisi_dagilimi",
               "sagkalim_3seed_bagimsiz_beklenen", "kelime_hizalama_degisen_kelime_eslesme_orani", "kirmizi_bayrak"]:
        print(k_, "=", json.dumps(S[k_], ensure_ascii=False, default=str))
    print("YAZILDI:", pre + "-*.csv", pre + "-sayilar.json")


if __name__ == "__main__":
    main()
