"""AG News K2 analizi: sayılar, sınıf dağılımı, uzunluk/token, seed'li val ayırma, sızıntı denetimi.

Kullanım (WS kökünden, veri_indir.py sonrasında):
    python scripts/veri_analiz.py --ws . [--seed 2026 --val-per-class 1500]

Çıktılar:
    data/splits/ag_news_seed2026.json        train_idx / val_idx (HF train içindeki satır indisleri)
    data/splits/ag_news_test_temiz_idx.json  train(120k) ile tam/yakın kopyası OLMAYAN test indisleri (opsiyonel rapor)
    data/data_manifest.json                  tüm sayılar

TEST KİLİDİ: test dosyası yalnız sayım/dağılım/uzunluk ve train ile çakışma için okunur; hiçbir test
metni yazdırılmaz, test üzerinde seçim/artırma/temizleme yapılmaz.
"""
import argparse
import hashlib
import json
import re
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

LABELS = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}
TRAIN_FN = "data/ag_news/data/train-00000-of-00001.parquet"
TEST_FN = "data/test_locked/ag_news/data/test-00000-of-00001.parquet"
TOK_FN = "data/tokenizer/bert-base-uncased/tokenizer.json"

NUM_PERM, BANDS, ROWS = 128, 16, 8
JACC_T = 0.9
PREFIX_K = 10


def idx_hash(idx):
    """İndis listesinin kanonik hash'i: sha256(ascii(','.join(sorted(idx))))."""
    return hashlib.sha256(",".join(str(int(i)) for i in sorted(idx)).encode("ascii")).hexdigest()


def norm_exact(t):  # görev tanımı: lowercase + boşluk normalizasyonu
    return " ".join(t.lower().split())


_nonalnum = re.compile(r"[^0-9a-z]+")


def norm_strong(t):  # yakın-kopya için: lowercase, alfanümerik olmayan -> boşluk
    return _nonalnum.sub(" ", t.lower()).split()


def shingles(words):
    if len(words) < 3:
        grams = words or [""]
    else:
        grams = [" ".join(words[i:i + 3]) for i in range(len(words) - 2)]
    return np.array(sorted({zlib.crc32(g.encode("utf-8")) for g in grams}), dtype=np.uint64)


def describe(arr):
    a = np.asarray(arr)
    return {"min": int(a.min()), "ort": round(float(a.mean()), 2), "medyan": float(np.median(a)),
            "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)), "max": int(a.max())}


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", default=".")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--val-per-class", type=int, default=1500)
    ap.add_argument("--max-length", type=int, default=128)
    a = ap.parse_args()
    ws = Path(a.ws).resolve()
    t0 = time.time()
    R = {"olusturma": time.strftime("%Y-%m-%dT%H:%M:%S%z")}

    def _sha(p):
        return hashlib.sha256((ws / p).read_bytes()).hexdigest()
    R["kaynak"] = {
        "hf_repo": "fancyzhx/ag_news", "hf_revizyon": "eb185aade064a813bc0b7f42de02595523103ca4",
        "dosyalar": {s_: {"yol": f_, "bytes": (ws / f_).stat().st_size, "sha256": _sha(f_)}
                     for s_, f_ in (("train", TRAIN_FN), ("test", TEST_FN), ("tokenizer", TOK_FN))},
        "resmi_sha256_hf_lfs": {"train": "fc508d6d9868594e3da960a8cfeb63ab5a4746598b93428c224397080c1f52ee",
                                "test": "71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb"},
        "komutlar": ["HF_HOME=data/hf_cache env/.venv-veri/Scripts/python.exe -I scripts/veri_indir.py --ws . --tokenizer",
                     "env/.venv-veri/Scripts/python.exe -I scripts/veri_analiz.py --ws . --seed 2026 --val-per-class 1500",
                     "env/.venv-veri/Scripts/python.exe -I scripts/veri_dogrula.py --ws . --yeniden-uret"],
    }
    tr = pq.read_table(ws / TRAIN_FN)
    te = pq.read_table(ws / TEST_FN)
    R["sema"] = {"train": str(tr.schema).replace("\n", "; "), "test": str(te.schema).replace("\n", "; ")}
    tr_text, tr_lab = tr.column("text").to_pylist(), np.array(tr.column("label").to_pylist())
    te_text, te_lab = te.column("text").to_pylist(), np.array(te.column("label").to_pylist())

    # --- sayılar / dağılım ---
    R["sayilar"] = {"train_resmi": len(tr_text), "test_resmi": len(te_text)}
    R["bos_metin"] = {"train": sum(1 for t in tr_text if not t.strip()),
                      "test": sum(1 for t in te_text if not t.strip())}
    R["etiket_kumesi"] = {"train": sorted(set(tr_lab.tolist())), "test": sorted(set(te_lab.tolist()))}

    def dist(lab):
        c = Counter(lab.tolist())
        d = {f"{k} {LABELS[k]}": c.get(k, 0) for k in LABELS}
        v = [c.get(k, 0) for k in LABELS]
        return {"sinif": d, "dengesizlik_orani_max_min": round(max(v) / max(1, min(v)), 4)}

    # --- seed'li sınıf-katmanlı val ayırma (yalnız train) ---
    rng = np.random.default_rng(a.seed)
    val_idx = []
    for k in sorted(LABELS):
        ids = np.flatnonzero(tr_lab == k)
        perm = rng.permutation(ids)
        val_idx.extend(perm[: a.val_per_class].tolist())
    val_idx = sorted(int(i) for i in val_idx)
    vset = set(val_idx)
    train_idx = [i for i in range(len(tr_text)) if i not in vset]
    split = {
        "veri": "fancyzhx/ag_news@eb185aade064a813bc0b7f42de02595523103ca4 (HF train split satır indisleri, 0-tabanlı)",
        "yontem": "sinif-katmanli; numpy.random.default_rng(seed) ile sinif 0,1,2,3 sirasiyla rng.permutation(sinif_indisleri)[:val_per_class] -> val; kalan -> train",
        "seed": a.seed, "val_per_class": a.val_per_class,
        "oran_val": round(len(val_idx) / len(tr_text), 6),
        "n_train": len(train_idx), "n_val": len(val_idx),
        "train_idx_sha256": idx_hash(train_idx), "val_idx_sha256": idx_hash(val_idx),
        "hash_tanimi": "sha256(ascii(','.join(str(i) for i in sorted(idx))))",
        "numpy": np.__version__,
        "train_idx": train_idx, "val_idx": val_idx,
    }
    sp_dir = ws / "data" / "splits"
    sp_dir.mkdir(parents=True, exist_ok=True)
    sp_path = sp_dir / f"ag_news_seed{a.seed}.json"
    sp_path.write_text(json.dumps(split, separators=(",", ":")), encoding="utf-8")
    R["split"] = {k: v for k, v in split.items() if not k.endswith("_idx")}
    R["split"]["dosya"] = str(sp_path.relative_to(ws)).replace("\\", "/")
    R["split"]["dosya_sha256"] = hashlib.sha256(sp_path.read_bytes()).hexdigest()

    tr_lab_fit = tr_lab[train_idx]
    va_lab = tr_lab[val_idx]
    R["dagilim"] = {"train_resmi_120k": dist(tr_lab), "train_fit": dist(tr_lab_fit),
                    "val": dist(va_lab), "test": dist(te_lab)}

    # --- uzunluk istatistikleri ---
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(ws / TOK_FN))
    tok.no_truncation()
    tok.no_padding()
    L = {}
    for name, texts in (("train_resmi_120k", tr_text), ("test", te_text)):
        w = np.array([len(t.split()) for t in texts])
        c = np.array([len(t) for t in texts])
        enc = tok.encode_batch(texts, add_special_tokens=True)
        n = np.array([len(e.ids) for e in enc])
        L[name] = {"kelime": describe(w), "karakter": describe(c),
                   "bert_token_ozel_dahil": describe(n),
                   f"kesilen_ornek_>{a.max_length}": int((n > a.max_length).sum()),
                   f"kesme_orani_>{a.max_length}": round(float((n > a.max_length).mean()), 6),
                   "kesilen_>64": int((n > 64).sum()), "kesme_orani_>64": round(float((n > 64).mean()), 6)}
        if name == "train_resmi_120k":
            for sub, ids in (("train_fit", train_idx), ("val", val_idx)):
                L[sub] = {f"kesilen_ornek_>{a.max_length}": int((n[ids] > a.max_length).sum()),
                          f"kesme_orani_>{a.max_length}": round(float((n[ids] > a.max_length).mean()), 6),
                          "bert_token_ozel_dahil": describe(n[ids])}
    R["uzunluk"] = L
    R["uzunluk"]["tokenizer"] = "google-bert/bert-base-uncased@86b5e0934494bd15c9632b12f734a8a67f723594 tokenizer.json ([CLS]/[SEP] dahil, kesmesiz)"

    # --- sızıntı: tam eşleşme (lowercase + boşluk) ---
    grp = {}  # global id -> (split, local idx); train local idx = HF train indeksi
    texts = []
    for i in train_idx:
        grp[len(texts)] = ("train", i); texts.append(tr_text[i])
    for i in val_idx:
        grp[len(texts)] = ("val", i); texts.append(tr_text[i])
    for i in range(len(te_text)):
        grp[len(texts)] = ("test", i); texts.append(te_text[i])
    labs = [tr_lab[grp[g][1]] if grp[g][0] != "test" else te_lab[grp[g][1]] for g in range(len(texts))]

    ex = defaultdict(list)
    for g, t in enumerate(texts):
        ex[norm_exact(t)].append(g)

    def cross_exact(A, B):
        """A kümesindeki örneklerden B'de tam kopyası olanların sayısı + etiket çatışması."""
        n_a, conflict, pairs = 0, 0, 0
        hitA = set()
        for key, gs in ex.items():
            a_ = [g for g in gs if grp[g][0] in A]
            b_ = [g for g in gs if grp[g][0] in B]
            if a_ and b_:
                hitA.update(a_)
                pairs += len(a_) * len(b_) if A != B else len(a_) * (len(a_) - 1) // 2
                if len({labs[g] for g in a_ + b_}) > 1:
                    conflict += 1
        return hitA, pairs, conflict

    S = {}
    within = {}
    for s in ("train", "val", "test"):
        gs_by = [gs for gs in ex.values() if sum(1 for g in gs if grp[g][0] == s) > 1]
        extra = sum(sum(1 for g in gs if grp[g][0] == s) - 1 for gs in gs_by)
        conf = sum(1 for gs in gs_by if len({labs[g] for g in gs if grp[g][0] == s}) > 1)
        within[s] = {"kopya_grubu": len(gs_by), "fazladan_ornek": extra, "etiket_catisan_grup": conf}
    S["ic_kopya_tam"] = within
    test_hit_exact_full = set()
    exact_hits = {}
    for A, B, name in ((("test",), ("train",), "test_x_trainfit"), (("test",), ("val",), "test_x_val"),
                       (("val",), ("train",), "val_x_trainfit"), (("test",), ("train", "val"), "test_x_train120k")):
        hitA, pairs, conf = cross_exact(set(A), set(B))
        exact_hits[name] = hitA
        S.setdefault("tam_eslesme", {})[name] = {"A_tarafinda_cakisan_ornek": len(hitA), "cift": pairs,
                                                "etiket_catisan_grup": conf}
        if name == "test_x_train120k":
            test_hit_exact_full = {grp[g][1] for g in hitA}

    # --- ön-ek (ilk K kelime) eşleşmesi: başlık-benzeri gevşek gösterge ---
    pre = defaultdict(set)
    for g, t in enumerate(texts):
        w = norm_strong(t)
        if len(w) >= PREFIX_K:
            pre[" ".join(w[:PREFIX_K])].add(grp[g][0])
    pre_test = 0
    for g, t in enumerate(texts):
        if grp[g][0] != "test":
            continue
        w = norm_strong(t)
        if len(w) >= PREFIX_K and pre[" ".join(w[:PREFIX_K])] & {"train", "val"}:
            pre_test += 1
    S["onek_ilk10_kelime_test_x_train120k"] = pre_test

    # --- yakın kopya: MinHash-LSH (kelime 3-gram, 128 perm, 16 bant x 8 satır), doğrulama: tam Jaccard >= 0.9 ---
    prs = np.random.default_rng(12345)
    P = np.uint64((1 << 61) - 1)
    A_ = prs.integers(1, 1 << 31, NUM_PERM, dtype=np.uint64)
    B_ = prs.integers(0, (1 << 61) - 1, NUM_PERM, dtype=np.uint64)
    sh = [shingles(norm_strong(t)) for t in texts]
    sig = np.empty((len(texts), NUM_PERM), dtype=np.uint64)
    for g, x in enumerate(sh):
        sig[g] = ((np.outer(x, A_) + B_) % P).min(axis=0)
    shs = [set(x.tolist()) for x in sh]
    cand = set()
    max_bucket = 0
    for b in range(BANDS):
        buckets = defaultdict(list)
        blk = np.ascontiguousarray(sig[:, b * ROWS:(b + 1) * ROWS])
        for g in range(len(texts)):
            buckets[blk[g].tobytes()].append(g)
        for gs in buckets.values():
            if len(gs) < 2:
                continue
            max_bucket = max(max_bucket, len(gs))
            sp = {grp[g][0] for g in gs}
            if len(sp) < 2:
                continue  # yalnız split'ler arası çiftler
            for i in range(len(gs)):
                for j in range(i + 1, len(gs)):
                    if grp[gs[i]][0] != grp[gs[j]][0]:
                        cand.add((gs[i], gs[j]) if gs[i] < gs[j] else (gs[j], gs[i]))
    near = []
    for i, j in cand:
        si, sj = shs[i], shs[j]
        jac = len(si & sj) / len(si | sj)
        if jac >= JACC_T:
            near.append((i, j, jac))

    def near_count(Aset, Bset):
        hit, lab_conf = set(), set()
        for i, j, jac in near:
            for x, y in ((i, j), (j, i)):
                if grp[x][0] in Aset and grp[y][0] in Bset:
                    hit.add(x)
                    if labs[x] != labs[y]:
                        lab_conf.add(x)
        return hit, lab_conf

    NR = {}
    test_hit_near_full = set()
    for A, B, name in ((("test",), ("train",), "test_x_trainfit"), (("test",), ("val",), "test_x_val"),
                       (("val",), ("train",), "val_x_trainfit"), (("test",), ("train", "val"), "test_x_train120k")):
        hit, lc = near_count(set(A), set(B))
        NR[name] = {"A_tarafinda_J>=0.9_ornek": len(hit),
                    "bunlardan_tam_eslesmesi_olmayan": len(hit - exact_hits[name]),
                    "tam_eslesip_J<0.9_kalan": len(exact_hits[name] - hit),
                    "etiket_farkli_komsulu_ornek": len(lc)}
        if name == "test_x_train120k":
            test_hit_near_full = {grp[g][1] for g in hit}
    S["yakin_kopya"] = {"yontem": f"MinHash-LSH kelime-3gram (norm: lowercase, alfanumerik-disi->bosluk), {NUM_PERM} perm, {BANDS}x{ROWS} bant, aday ciftler tam Jaccard ile dogrulandi, esik {JACC_T}",
                        "lsh_aday_cift": len(cand), "dogrulanmis_cift": len(near), "max_bucket": max_bucket,
                        **NR}
    # not: tam-eşleşme normu (lowercase+boşluk) yakın-kopya normundan (noktalama silinir) daha katıdır;
    # bir test örneği yalnız noktalama farkıyla tam eşleşme dışında kalıp J=1.0 yakın-kopya olabilir.

    dirty = test_hit_exact_full | test_hit_near_full
    clean = [i for i in range(len(te_text)) if i not in dirty]
    cl = {"tanim": "train(120k = train_fit + val) ile tam eslesme (lowercase+bosluk) VEYA yakin kopya (J>=0.9) olmayan test indisleri",
          "n_temiz": len(clean), "n_cikarilan": len(dirty), "temiz_idx_sha256": idx_hash(clean),
          "temiz_dagilim": dist(te_lab[clean])["sinif"], "test_idx": clean}
    cp = sp_dir / "ag_news_test_temiz_idx.json"
    cp.write_text(json.dumps(cl, separators=(",", ":")), encoding="utf-8")
    S["temiz_test"] = {k: v for k, v in cl.items() if k != "test_idx"}
    S["temiz_test"]["dosya"] = str(cp.relative_to(ws)).replace("\\", "/")
    S["temiz_test"]["dosya_sha256"] = hashlib.sha256(cp.read_bytes()).hexdigest()
    R["sizinti"] = S
    R["sure_sn"] = round(time.time() - t0, 1)
    (ws / "data" / "data_manifest.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(R, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
