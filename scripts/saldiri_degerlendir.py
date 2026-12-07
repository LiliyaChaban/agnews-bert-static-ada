#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
saldiri_degerlendir.py — TextFooler (Jin 2019) saldırı değerlendirmesi, VAL üzerinde (test kilitli; ikincil kapı).
Saldırı kodu = TextAttack 0.3.10 (QData/TextAttack@b2344a3) `TextFoolerJin2019.build` tarifi, DEĞİŞTİRİLMEDEN.
Yalnız çalışma zamanı ayarları (rakip/YAMALAR.md Y1–Y5): USE'nin TensorFlow'u CPU'da (GPU görünmez), NLTK kaynak adları,
editdistance yoksa saf-Python dolgusu (tarifte kullanılmaz), tokenizer.model_max_length = eğitim max_len (128),
model çağrısı CUDA'da fp16 autocast (Trainer değerlendirmesiyle aynı sayısal rejim), model batch = --batch.

Örnekler: data/splits/ag_news_val_saldiri1000_seed2026.json `idx` listesinin İLK N'i (sınıf-dengeli önekler;
dosya hash'i ALT_KUME_SHA ile denetlenir). Literatür protokolü (Jin 2020, Li 2021): yalnız doğru sınıflanan örneklere
saldırılır; yanlışlar "atlanan" sayılır.
Metrikler (paydalar):
  val_aua_textfooler = başarısız saldırı / N            (saldırı altında doğruluk; N = toplam örnek)
  val_asr            = başarılı / (başarılı + başarısız) (saldırılan örnekler)
  val_pert_kelime_pct= başarılı saldırılarda değişen kelime % ortalaması (TextAttack WordsPerturbed)
  val_sorgu_ort      = saldırılan örneklerde ortalama model sorgusu (TextAttack AttackQueries)
  val_saldiri_temiz_acc = (başarılı + başarısız) / N ;  saldiri_dusus_puan = temiz − AuA (yön kuralı: > 0)

  python scripts/saldiri_degerlendir.py --model-dir RUN/ckpt --n 1000 --out RUN/saldiri_metrics.json --run-dir RUN
Çıktılar: --out (düz JSON) · {run-dir}/saldiri_sonuclari.jsonl (örnek başı: idx, etiket, sonuç, sorgu, değişen kelime,
saldırılmış metin) · {run-dir}/progress.json (örnek başı). Çıkış: 0 tamam · 2 kurulum/veri hatası · 1 beklenmeyen hata.

K4 EKLERİ (2026-10-15; hepsi VARSAYILANI KAPALI bayrak — hiçbiri verilmezse yürütme aşağıdaki K3 gövdesine birebir düşer,
`genis_ana` hiç çağrılmaz; gerekçe ve regresyon kanıtı rakip/YAMALAR.md Y10–Y11):
  --saldiri pwws     TextAttack 0.3.10 `PWWSRen2019.build` (K5 transfer saldırısı; tarif değiştirilmez). AuA anahtarı val_aua_pwws.
  --bol 2|otomatik   saldırıyı 2 sürece böl (alt kümenin k%2 konumları; CUDA_VISIBLE_DEVICES=0/1), sonra deterministik birleştir
                     (sira'ya göre; metrikler birleşik kayıtlardan, TextAttack formülleriyle aynı). 'otomatik' = env/kaggle/
                     bolme_karari.json (scripts/bolme_esdegerlik.py; K3 kayıtlarıyla birebir eşdeğerlik geçtiyse 2, yoksa 1).
  --ornek-dosya F    alt küme yerine kayıtlı kaynak listesi (H01 ADA üretimi; train_fit idx, sha denetimli, val ∩ = ∅).
  --jsonl-dizin D / --devam   kayıt dizini; biten konumları atla (kaldığı yerden devam).
  main(argv, sarmalayici_kur=f): çağıran betik kendi ModelWrapper'ını verir (H02 EnsembleSarmalayici).
"""
import argparse
import hashlib
import json
import os
import sys
import time
import types
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
WS = Path(__file__).resolve().parents[1]
ALT_KUME = WS / "data" / "splits" / "ag_news_val_saldiri1000_seed2026.json"
ALT_KUME_SHA = {"sirali": "ef8a6d5a209b12002a5c005712a62372f4dce0cec058c2af2fb325e13c7607cc",
                "sira": "f02048e94757edbbb69d970393a9134250ae908f92701ab3e149ec027fc797ef"}
SPLIT = WS / "data" / "splits" / "ag_news_seed2026.json"
TRAIN_PARQUET = WS / "data" / "ag_news" / "data" / "train-00000-of-00001.parquet"
TEXTATTACK_SURUM = "0.3.10"
NLTK_KAYNAK = ["averaged_perceptron_tagger_eng", "averaged_perceptron_tagger", "universal_tagset", "stopwords",
               "wordnet", "omw-1.4", "punkt"]
NLTK_KATEGORI = {"averaged_perceptron_tagger_eng": "taggers", "averaged_perceptron_tagger": "taggers",
                 "universal_tagset": "taggers", "stopwords": "corpora", "wordnet": "corpora", "omw-1.4": "corpora",
                 "punkt": "tokenizers"}
NLTK_ZIP_KALIR = {"wordnet", "omw-1.4"}  # nltk.download bunları açmaz; NLTK zip içinden okur
NLTK_PAKET = WS / "env" / "nltk_paket"


def ortam_hazirla():
    """Y1/Y2: önbellek ve NLTK dizinleri (TextAttack import'undan ÖNCE)."""
    varsayilan = "/tmp/ta_cache" if Path("/kaggle").exists() else str(WS / "env" / "ta_cache")
    ta = os.environ.setdefault("TA_CACHE_DIR", varsayilan)
    nd = os.environ.setdefault("NLTK_DATA", str(Path(ta) / "nltk_data"))
    Path(nd).mkdir(parents=True, exist_ok=True)
    # TFHUB_CACHE_DIR / HF_HOME / XDG_CACHE_HOME: TextAttack import'u TA_CACHE_DIR'e eşitler (set_cache_dir)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    return ta, nd


def editdistance_dolgu():
    """Y3: editdistance'ın cp313 tekerleği yok; derlenemezse saf-Python eşdeğeri. TextFooler tarifi kullanmaz."""
    try:
        import editdistance  # noqa: F401
        return 0
    except ImportError:
        def eval_(a, b):
            a, b = list(a), list(b)
            onceki = list(range(len(b) + 1))
            for i, x in enumerate(a, 1):
                cur = [i]
                for j, y in enumerate(b, 1):
                    cur.append(min(onceki[j] + 1, cur[j - 1] + 1, onceki[j - 1] + (x != y)))
                onceki = cur
            return onceki[-1]
        m = types.ModuleType("editdistance")
        m.eval = eval_
        m.distance = eval_
        m.__version__ = "0+dolgu"
        sys.modules["editdistance"] = m
        print("[saldiri] UYARI: editdistance yok → saf-Python dolgu (TextFooler tarifinde kullanılmaz; YAMALAR.md Y3)")
        return 1


def tf_cpu():
    """Y1: USE (tensorflow_hub) CPU'da; TF GPU belleğini kapmaz, torch ile CUDA kitaplığı çakışması olmaz."""
    import tensorflow as tf
    try:
        tf.config.set_visible_devices([], "GPU")
    except Exception as e:  # noqa: BLE001
        print(f"[saldiri] UYARI: TF GPU gizlenemedi: {e}")
    return tf.__version__


def nltk_paketten_kur(nd):
    """Y9: NLTK kaynakları env/nltk_paket/'ten (sha256 denetimli) kurulur; Kaggle'da nltk 3.10.3 proxy'li indirmeyi
    reddediyor (pathsec, CWE-918). Yerleşim nltk.download'unkiyle aynı: zip + (taggers/tokenizers/stopwords) açılmış dizin."""
    import zipfile
    sums = json.loads((NLTK_PAKET / "SHA256SUMS.json").read_text(encoding="utf-8"))["sha256"]
    eksik = []
    for k in NLTK_KAYNAK:
        rel = f"{NLTK_KATEGORI[k]}/{k}.zip"
        hedef = Path(nd) / rel
        if not hedef.exists():
            kaynak = NLTK_PAKET / f"{rel}.paket"  # .paket uzantısı: Kaggle Dataset iç içe zip'leri açmasın
            if not kaynak.exists():
                eksik.append(k)
                continue
            veri = kaynak.read_bytes()
            if hashlib.sha256(veri).hexdigest() != sums[rel]:
                raise SystemExit(f"HATA: NLTK paketi hash'i tutmuyor: {rel}")
            hedef.parent.mkdir(parents=True, exist_ok=True)
            hedef.write_bytes(veri)
        if k not in NLTK_ZIP_KALIR and not (hedef.parent / k).exists():
            with zipfile.ZipFile(hedef) as z:
                z.extractall(hedef.parent)
    return eksik


def nltk_hazirla(nd):
    """Y2: NLTK ≥3.9 'averaged_perceptron_tagger_eng' ister; TextAttack 0.3.10 post-install eski adı indirir.
    Y9: önce env/nltk_paket/'ten kurulur; yalnız pakette olmayan kaynak indirilmeye çalışılır."""
    import nltk
    if nd not in nltk.data.path:
        nltk.data.path.insert(0, nd)
    for k in nltk_paketten_kur(nd):
        nltk.download(k, download_dir=nd, quiet=True)
    tag = nltk.pos_tag(["markets", "rallied", "today"], tagset="universal")
    return nltk.__version__, tag


def alt_kume(n):
    d = json.loads(ALT_KUME.read_text(encoding="utf-8"))
    idx = d["idx"]
    sirali = hashlib.sha256(",".join(str(i) for i in sorted(idx)).encode("ascii")).hexdigest()
    sira = hashlib.sha256(",".join(str(i) for i in idx).encode("ascii")).hexdigest()
    if (sirali, sira) != (ALT_KUME_SHA["sirali"], ALT_KUME_SHA["sira"]):
        raise SystemExit(f"HATA: saldırı alt kümesi hash'i tutmuyor ({sirali[:12]}/{sira[:12]})")
    val = set(json.loads(SPLIT.read_text(encoding="utf-8"))["val_idx"])
    if not set(idx) <= val:
        raise SystemExit("HATA: saldırı alt kümesi val ⊄")
    if not 0 < n <= len(idx):
        raise SystemExit(f"HATA: n={n} ∉ (0, {len(idx)}]")
    return idx[:n]


def main(argv=None, sarmalayici_kur=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir")
    p.add_argument("--n", type=int)
    p.add_argument("--out")
    p.add_argument("--isit", action="store_true",
                   help="yalnız önbellek ısıtma: NLTK + counter-fitted gömmeler + USE indirilir/yüklenir, saldırı yok")
    p.add_argument("--run-dir", default=None)
    p.add_argument("--cihaz", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--fp16", type=int, default=1)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--preds-npz", default=None, help="eğitim köprüsünün val tahminleri (temiz uyum denetimi)")
    p.add_argument("--adim-taban", type=int, default=0, help="progress.json 'adim' ofseti (eğitim adımları)")
    p.add_argument("--val-accuracy", type=float, default=None, help="progress.json'da korunacak val_accuracy")
    # ── K4 ekleri: varsayılanların hepsi KAPALI (K3 gövdesi aynen) ──
    p.add_argument("--saldiri", choices=["textfooler", "pwws"], default="textfooler",
                   help="tarif: textfooler (varsayılan; TextFoolerJin2019) | pwws (PWWSRen2019, K5 transfer)")
    p.add_argument("--bol", default=None, help="'2' veya 'otomatik' (K4 eşdeğerlik kararı); verilmezse tek süreç")
    p.add_argument("--parca", default=None, help="(iç kullanım) alt süreç 'i/K'")
    p.add_argument("--ornek-dosya", default=None, help="alt küme yerine kaynak idx listesi (JSON; H01 ADA üretimi)")
    p.add_argument("--jsonl-dizin", default=None, help="saldiri_sonuclari*.jsonl dizini (vars. run-dir)")
    p.add_argument("--devam", action="store_true", help="kayıt dosyasındaki biten konumları atla")
    a = p.parse_args(argv)
    if not a.isit and not (a.model_dir and a.n and a.out):
        p.error("--model-dir, --n ve --out zorunlu (ya da --isit)")
    rd = Path(a.run_dir) if a.run_dir else (Path(a.out).parent if a.out else None)
    t0 = time.time()
    if not a.isit and (a.saldiri != "textfooler" or a.bol or a.parca or a.ornek_dosya or a.jsonl_dizin or a.devam
                       or sarmalayici_kur is not None):
        return genis_ana(a, rd, t0, sarmalayici_kur)   # K4 yolu; aşağıdaki K3 gövdesi değişmedi

    ta_dir, nd = ortam_hazirla()
    import numpy as np
    import torch
    import transformers
    if a.cihaz == "cuda" and not torch.cuda.is_available():
        print("[saldiri] HATA: CUDA istendi ama yok (sessiz CPU düşüşü yasak)")
        return 2
    dolgu = editdistance_dolgu()
    tf_surum = tf_cpu()
    nltk_surum, tag = nltk_hazirla(nd)
    print(f"[saldiri] TA_CACHE_DIR={ta_dir} NLTK_DATA={nd} tf={tf_surum} nltk={nltk_surum} pos_test={tag}")

    import textattack
    from textattack.attack_recipes import TextFoolerJin2019
    from textattack.attack_results import FailedAttackResult, SkippedAttackResult, SuccessfulAttackResult
    from textattack.metrics.attack_metrics import AttackQueries, AttackSuccessRate, WordsPerturbed
    from textattack.models.wrappers import HuggingFaceModelWrapper
    ta_surum = getattr(textattack, "__version__", None)
    if ta_surum is None:
        from importlib.metadata import version
        ta_surum = version("textattack")
    if ta_surum != TEXTATTACK_SURUM:
        print(f"[saldiri] HATA: textattack {ta_surum} ≠ pin {TEXTATTACK_SURUM}")
        return 2
    if a.isit:
        from textattack.constraints.semantics.sentence_encoders import UniversalSentenceEncoder
        from textattack.shared import WordEmbedding
        th = time.time()
        emb = WordEmbedding.counterfitted_GLOVE_embedding()
        use = UniversalSentenceEncoder(threshold=0.840845057, metric="angular")
        e = use.encode(["markets rallied today", "stocks fell"])
        print(f"[saldiri] ISITMA tamam: textattack {ta_surum}, gömme sözlüğü {len(emb._word2index)} kelime, "
              f"USE {use._tfhub_url} çıktı {tuple(e.shape)}, {time.time() - th:.1f}s")
        return 0
    textattack.shared.utils.set_seed(0)

    cihaz = torch.device(a.cihaz)
    tok = transformers.AutoTokenizer.from_pretrained(a.model_dir)
    tok.model_max_length = a.max_len  # Y4: sarmalayıcı model_max_length'e (512) doldurur; eğitimle aynı 128
    model = transformers.AutoModelForSequenceClassification.from_pretrained(a.model_dir).to(cihaz).eval()
    fp16 = bool(a.fp16) and a.cihaz == "cuda"

    class Sarmalayici(HuggingFaceModelWrapper):
        """Y5: yalnız sayısal rejim (fp16 autocast, Trainer değerlendirmesiyle aynı); girdi/çıktı sözleşmesi aynı."""
        def __call__(self, text_input_list):
            if fp16:
                with torch.autocast("cuda", dtype=torch.float16):
                    return super().__call__(text_input_list).float()
            return super().__call__(text_input_list)

    sar = Sarmalayici(model, tok)
    attack = TextFoolerJin2019.build(sar)
    attack.goal_function.batch_size = a.batch
    print(attack, flush=True)

    import pyarrow.parquet as pq
    idx = alt_kume(a.n)
    t = pq.read_table(TRAIN_PARQUET)
    text_all, lab_all = t.column("text").to_pylist(), t.column("label").to_pylist()
    metin = [text_all[i] for i in idx]
    y = np.array([int(lab_all[i]) for i in idx])

    # temiz tahmin + eğitim köprüsüyle uyum
    temiz = []
    for i in range(0, len(metin), a.batch):
        temiz.append(sar(metin[i:i + a.batch]).float().cpu().numpy())
    temiz_pred = np.concatenate(temiz).argmax(1)
    uyum, uyum_n = float("nan"), 0
    if a.preds_npz and Path(a.preds_npz).exists():
        pz = np.load(a.preds_npz)
        konum = {int(v): k for k, v in enumerate(pz["idx"])}
        ort = [(j, konum[i]) for j, i in enumerate(idx) if i in konum]
        if ort:
            uyum_n = len(ort)
            uyum = float(np.mean([temiz_pred[j] == pz["pred"][k] for j, k in ort]))
    print(f"[saldiri] n={len(idx)} temiz_acc={float((temiz_pred == y).mean()):.4f} köprü uyumu={uyum} (n={uyum_n})", flush=True)

    # USE (TF-Hub) ve gömmeler tembel yüklenir; ilk örneğin süresine karışmasın diye önceden ısıtılır
    th = time.time()
    for c in attack.constraints:
        if hasattr(c, "encode") and hasattr(c, "_tfhub_url"):
            c.encode(["isitma cumlesi"])
    hazirlik_sn = round(time.time() - t0, 1)
    print(f"[saldiri] hazırlık (import+model+USE) {hazirlik_sn}s (USE ısıtma {time.time() - th:.1f}s)", flush=True)
    sonuclar, sureler = [], []
    jl = open(rd / "saldiri_sonuclari.jsonl", "w", encoding="utf-8")
    basarisiz_say = 0
    for k, (i, x, yy) in enumerate(zip(idx, metin, y)):
        ts = time.time()
        r = attack.attack(x, int(yy))
        sureler.append(time.time() - ts)
        sonuclar.append(r)
        tur = type(r).__name__
        if isinstance(r, FailedAttackResult):
            basarisiz_say += 1
        degisen = 0
        if isinstance(r, SuccessfulAttackResult):
            degisen = len(r.original_result.attacked_text.all_words_diff(r.perturbed_result.attacked_text))
        jl.write(json.dumps({"sira": k, "idx": int(i), "etiket": int(yy), "sonuc": tur,
                             "orijinal_tahmin": int(r.original_result.output),
                             "saldiri_tahmin": int(r.perturbed_result.output),
                             "sorgu": int(r.perturbed_result.num_queries),
                             "kelime_sayisi": len(r.original_result.attacked_text.words), "degisen_kelime": degisen,
                             "sure_sn": round(sureler[-1], 3),
                             "saldirilmis_metin": r.perturbed_result.attacked_text.text if tur == "SuccessfulAttackResult" else None},
                            ensure_ascii=False) + "\n")
        jl.flush()
        pr = {"adim": a.adim_taban + k + 1, "asama": "saldiri", "saldiri_i": k + 1, "saldiri_n": len(idx),
              "aua_simdiye": basarisiz_say / (k + 1)}
        if a.val_accuracy is not None:
            pr["val_accuracy"] = a.val_accuracy
        tmp = rd / "progress.json.tmp"
        tmp.write_text(json.dumps(pr), encoding="utf-8")
        os.replace(tmp, rd / "progress.json")
        if (k + 1) % 10 == 0 or k + 1 == len(idx):
            print(f"[saldiri] {k + 1}/{len(idx)} AuA şimdiye {basarisiz_say / (k + 1):.3f} ort {np.mean(sureler):.2f} sn/örnek", flush=True)
    jl.close()

    asr = AttackSuccessRate().calculate(sonuclar)
    wp = WordsPerturbed().calculate(sonuclar)
    aq = AttackQueries().calculate(sonuclar)
    n_b = sum(isinstance(r, SuccessfulAttackResult) for r in sonuclar)
    n_f = sum(isinstance(r, FailedAttackResult) for r in sonuclar)
    n_s = sum(isinstance(r, SkippedAttackResult) for r in sonuclar)
    N = len(sonuclar)
    aua = n_f / N
    # TextAttack yüzdeyi 2 ondalığa yuvarlar → tolerans 0.006 puan
    if abs(aua * 100 - float(asr["attack_accuracy_perc"])) > 0.006 or (n_b, n_f, n_s) != (
            asr["successful_attacks"], asr["failed_attacks"], asr["skipped_attacks"]):
        print(f"[saldiri] HATA: kendi sayımım TextAttack metrikleriyle uyuşmuyor {asr}")
        return 1
    temiz_acc = (n_b + n_f) / N
    sinif_aua = {}
    for c in range(4):
        sel = [j for j in range(N) if y[j] == c]
        sinif_aua[f"val_aua_sinif_{c}"] = sum(isinstance(sonuclar[j], FailedAttackResult) for j in sel) / max(1, len(sel))
    m = {
        "val_aua_textfooler": aua,
        "val_asr": n_b / max(1, n_b + n_f),
        "val_pert_kelime_pct": float(wp.get("avg_word_perturbed_perc", float("nan"))),
        "val_sorgu_ort": float(aq.get("avg_num_queries", float("nan"))),
        "val_saldiri_temiz_acc": temiz_acc,
        "saldiri_dusus_puan": temiz_acc - aua,
        **sinif_aua,
        "saldiri_n": N, "saldiri_basarili": n_b, "saldiri_basarisiz": n_f, "saldiri_atlanan": n_s,
        **({"saldiri_temiz_uyum": uyum} if uyum_n else {}), "saldiri_temiz_uyum_n": uyum_n,
        "saldiri_hazirlik_sn": hazirlik_sn,
        "saldiri_ort_kelime": float(np.mean([len(r.original_result.attacked_text.words) for r in sonuclar])),
        "saldiri_sure_sn": round(time.time() - t0, 1),
        "saldiri_ornek_basi_sn": float(np.mean(sureler)),
        "saldiri_fp16": int(fp16), "saldiri_model_batch": a.batch, "saldiri_max_len": a.max_len,
        "saldiri_editdistance_dolgu": dolgu,
    }
    (Path(a.out)).write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    (rd / "saldiri_ortam.json").write_text(json.dumps(
        {"textattack": ta_surum, "tensorflow": tf_surum, "nltk": nltk_surum, "transformers": transformers.__version__,
         "torch": torch.__version__, "tarif": "TextFoolerJin2019 (textattack.attack_recipes)",
         "use_url": getattr(attack.constraints[-1], "_tfhub_url", "?"), "alt_kume": str(ALT_KUME.name),
         "alt_kume_sha": ALT_KUME_SHA, "ta_cache": ta_dir,
         "textattack_metrikleri": {k: v for k, v in {**asr, **wp, **aq}.items() if k != "num_words_changed_until_success"}},
        ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"[saldiri] AuA={aua:.4f} ASR={m['val_asr']:.4f} pert%={m['val_pert_kelime_pct']:.2f} "
          f"sorgu={m['val_sorgu_ort']:.1f} süre={m['saldiri_sure_sn']}s", flush=True)
    return 0


# ═════════════════════════ K4 ekleri (yalnız yeni bayraklarla erişilir) ═════════════════════════
BOLME_KARARI = WS / "env" / "kaggle" / "bolme_karari.json"
SONUC_TURLERI = ("SuccessfulAttackResult", "FailedAttackResult", "SkippedAttackResult")


def ornek_dosyasi(yol, n):
    """Kayıtlı kaynak listesi (H01: train_fit'ten sınıf-katmanlı). Sha + ayrıklık denetimi; ilk n konum."""
    yol = Path(yol)
    if not yol.is_absolute():
        yol = WS / yol
    d = json.loads(yol.read_text(encoding="utf-8"))
    idx = [int(i) for i in d["idx"]]
    sirali = hashlib.sha256(",".join(str(i) for i in sorted(idx)).encode("ascii")).hexdigest()
    sira = hashlib.sha256(",".join(str(i) for i in idx).encode("ascii")).hexdigest()
    if (sirali, sira) != (d.get("sha256_sirali"), d.get("sha256_sira")):
        raise SystemExit(f"HATA: örnek dosyası hash'i tutmuyor ({yol.name}: {sirali[:12]}/{sira[:12]})")
    sp = json.loads(SPLIT.read_text(encoding="utf-8"))
    if not set(idx) <= set(sp["train_idx"]) or set(idx) & set(sp["val_idx"]):
        raise SystemExit("HATA: örnek dosyası train_fit ⊄ veya val ile kesişiyor")
    if not 0 < n <= len(idx):
        raise SystemExit(f"HATA: n={n} ∉ (0, {len(idx)}]")
    return idx[:n]


def ornekler(a):
    import pyarrow.parquet as pq
    idx = ornek_dosyasi(a.ornek_dosya, a.n) if a.ornek_dosya else alt_kume(a.n)
    t = pq.read_table(TRAIN_PARQUET)
    text_all, lab_all = t.column("text").to_pylist(), t.column("label").to_pylist()
    return idx, [text_all[i] for i in idx], [int(lab_all[i]) for i in idx]


def kayit_olustur(k, i, yy, r, sure):
    """K3 gövdesindeki jsonl satırıyla BİREBİR aynı alanlar ve sıra."""
    tur = type(r).__name__
    degisen = 0
    if tur == "SuccessfulAttackResult":
        degisen = len(r.original_result.attacked_text.all_words_diff(r.perturbed_result.attacked_text))
    return {"sira": k, "idx": int(i), "etiket": int(yy), "sonuc": tur,
            "orijinal_tahmin": int(r.original_result.output),
            "saldiri_tahmin": int(r.perturbed_result.output),
            "sorgu": int(r.perturbed_result.num_queries),
            "kelime_sayisi": len(r.original_result.attacked_text.words), "degisen_kelime": degisen,
            "sure_sn": round(sure, 3),
            "saldirilmis_metin": r.perturbed_result.attacked_text.text if tur == "SuccessfulAttackResult" else None}


def kayitlardan_metrikler(kayitlar, y, tarif="textfooler"):
    """Örnek başı kayıtlardan K3 metrik sözlüğü (aynı anahtar ve sıra). Formüller TextAttack 0.3.10 ile aynı:
    WordsPerturbed.avg_perturbation_perc (başarılılarda değişen%·, >0 süzgeci, round 2), AttackQueries (atlanmayan, round 2)."""
    import numpy as np
    N = len(kayitlar)
    assert [r["sira"] for r in kayitlar] == list(range(N)), "kayıtlar sira 0..N-1 olmalı"
    tur = [r["sonuc"] for r in kayitlar]
    n_b, n_f, n_s = (sum(t == s for t in tur) for s in SONUC_TURLERI)
    if n_b + n_f + n_s != N:
        raise SystemExit("HATA: bilinmeyen sonuç türü")
    pert = np.zeros(N)
    for j, r in enumerate(kayitlar):
        if r["sonuc"] == "SuccessfulAttackResult" and r["kelime_sayisi"] > 0:
            pert[j] = r["degisen_kelime"] * 100.0 / r["kelime_sayisi"]
    pert = pert[pert > 0]
    pert_ort = round(pert.mean(), 2) if len(pert) else float("nan")
    sorgu = np.array([r["sorgu"] for r in kayitlar if r["sonuc"] != "SkippedAttackResult"])
    sorgu_ort = round(sorgu.mean(), 2) if len(sorgu) else float("nan")
    aua = n_f / N
    temiz_acc = (n_b + n_f) / N
    sinif_aua = {}
    for c in range(4):
        sel = [j for j in range(N) if y[j] == c]
        sinif_aua[f"val_aua_sinif_{c}"] = sum(kayitlar[j]["sonuc"] == "FailedAttackResult" for j in sel) / max(1, len(sel))
    m = {
        ("val_aua_textfooler" if tarif == "textfooler" else f"val_aua_{tarif}"): aua,
        "val_asr": n_b / max(1, n_b + n_f),
        "val_pert_kelime_pct": float(pert_ort),
        "val_sorgu_ort": float(sorgu_ort),
        "val_saldiri_temiz_acc": temiz_acc,
        "saldiri_dusus_puan": temiz_acc - aua,
        **sinif_aua,
        "saldiri_n": N, "saldiri_basarili": n_b, "saldiri_basarisiz": n_f, "saldiri_atlanan": n_s,
    }
    if tarif != "textfooler":
        m["saldiri_tarif"] = tarif
    return m


def jsonl_oku(yol):
    out = []
    if Path(yol).exists():
        for satir in Path(yol).read_text(encoding="utf-8").splitlines():
            if satir.strip():
                try:
                    out.append(json.loads(satir))
                except json.JSONDecodeError:   # yarım yazılmış son satır (süreç öldürüldüyse)
                    break
    return out


def bolme_cozumle(a):
    """--bol → süreç sayısı. 'otomatik': eşdeğerlik kararı geçerli + (CUDA'da) ≥2 GPU ise 2; aksi hâlde 1 (güvenli)."""
    if a.bol is None:
        return 1, "yok"
    if str(a.bol).isdigit():
        return max(1, int(a.bol)), "elle"
    if a.bol != "otomatik":
        raise SystemExit(f"HATA: --bol '{a.bol}' (2 | otomatik)")
    yol = Path(os.environ.get("K4_BOLME_KARARI") or BOLME_KARARI)
    if not yol.exists():
        print(f"[saldiri] bölme kararı yok ({yol}) → TEK süreç (güvenli varsayılan)")
        return 1, "karar-yok"
    k = json.loads(yol.read_text(encoding="utf-8"))
    n_gpu = 0
    if a.cihaz == "cuda":
        import torch
        n_gpu = torch.cuda.device_count()
    if k.get("gecerli") and (a.cihaz != "cuda" or n_gpu >= 2):
        return 2, f"karar:{k.get('run_id', '?')}"
    print(f"[saldiri] bölme kararı geçersiz/1 GPU (gecerli={k.get('gecerli')}, n_gpu={n_gpu}) → TEK süreç")
    return 1, f"karar-gecersiz:{k.get('run_id', '?')}"


def _arguman_cikar(argv, adlar):
    out, atla = [], False
    for x in argv:
        if atla:
            atla = False
            continue
        if x in adlar:
            atla = True
            continue
        if any(x.startswith(ad + "=") for ad in adlar):
            continue
        out.append(x)
    return out


def bolunmus_kos(a, rd, t0, K, kaynak):
    """Ana süreç: model/TF YÜKLEMEZ. K alt süreci başlatır (aynı betik + aynı argümanlar, --parca i/K), progress.json'u
    yazar, biri hata verirse diğerlerini durdurur; bitince kayıtları sira'ya göre birleştirir ve metrikleri hesaplar."""
    import subprocess
    import numpy as np
    jd = Path(a.jsonl_dizin) if a.jsonl_dizin else rd
    jd.mkdir(parents=True, exist_ok=True)
    rd.mkdir(parents=True, exist_ok=True)
    idx, _metin, y = ornekler(a)
    N = len(idx)
    gorunur = os.environ.get("CUDA_VISIBLE_DEVICES")
    if a.cihaz == "cuda":
        import torch
        gpular = [g.strip() for g in gorunur.split(",")] if gorunur else [str(i) for i in range(torch.cuda.device_count())]
    else:
        gpular = []
    betik = Path(sys.argv[0]).resolve()
    taban = [sys.executable, str(betik)] + _arguman_cikar(sys.argv[1:], {"--bol", "--out", "--parca"})
    procs = []
    for i in range(K):
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
        if gpular:
            env["CUDA_VISIBLE_DEVICES"] = gpular[i % len(gpular)]
        cmd = taban + ["--parca", f"{i}/{K}", "--out", str(rd / f"saldiri_parca{i}.json")]
        log = open(rd / f"saldiri_parca{i}.log", "w", encoding="utf-8", errors="replace")
        print(f"[saldiri] bölme {i}/{K} (CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', '-')}) $ " + " ".join(cmd),
              flush=True)
        procs.append((subprocess.Popen(cmd, cwd=str(WS), stdout=log, stderr=subprocess.STDOUT, env=env), log))
    parca_yol = [jd / f"saldiri_sonuclari.parca{i}.jsonl" for i in range(K)]
    son, t_son_yazdir = -1, 0.0
    try:
        while True:
            rcs = [p.poll() for p, _ in procs]
            kay = [jsonl_oku(f) for f in parca_yol]
            n_bitti = sum(len(k) for k in kay)
            if n_bitti != son:
                n_f = sum(r["sonuc"] == "FailedAttackResult" for k in kay for r in k)
                pr = {"adim": a.adim_taban + n_bitti, "asama": "saldiri", "saldiri_i": n_bitti, "saldiri_n": N,
                      "aua_simdiye": n_f / max(1, n_bitti), "bolme": K}
                if a.val_accuracy is not None:
                    pr["val_accuracy"] = a.val_accuracy
                tmp = rd / "progress.json.tmp"
                tmp.write_text(json.dumps(pr), encoding="utf-8")
                os.replace(tmp, rd / "progress.json")
                son = n_bitti
                if time.time() - t_son_yazdir > 60 or n_bitti == N:
                    print(f"[saldiri] {n_bitti}/{N} (bölme {K}: {[len(k) for k in kay]}) AuA şimdiye "
                          f"{n_f / max(1, n_bitti):.3f} geçen {time.time() - t0:.0f}s", flush=True)
                    t_son_yazdir = time.time()
            hatali = [i for i, rc in enumerate(rcs) if rc not in (None, 0)]
            if hatali:
                for p, _ in procs:
                    if p.poll() is None:
                        p.kill()
                for i in hatali:
                    print(f"[saldiri] HATA: alt süreç {i} rc={rcs[i]} — log sonu:\n" +
                          "".join((rd / f"saldiri_parca{i}.log").read_text(encoding="utf-8", errors="replace")
                                  .splitlines(True)[-25:]), flush=True)
                return 1
            if all(rc == 0 for rc in rcs):
                break
            time.sleep(5)
    finally:
        for p, log in procs:
            if p.poll() is None:
                p.kill()
            log.close()
    # ── deterministik birleştirme
    birlesik = {}
    for i, f in enumerate(parca_yol):
        for r in jsonl_oku(f):
            k = int(r["sira"])
            if k % K != i or k in birlesik:
                raise SystemExit(f"HATA: birleştirme: sira {k} parça {i}'ye ait değil veya tekrar")
            if int(r["idx"]) != int(idx[k]) or int(r["etiket"]) != int(y[k]):
                raise SystemExit(f"HATA: birleştirme: sira {k} idx/etiket alt kümeyle uyuşmuyor")
            birlesik[k] = r
    if sorted(birlesik) != list(range(N)):
        raise SystemExit(f"HATA: birleştirme eksik: {N - len(birlesik)} konum yok")
    kayitlar = [birlesik[k] for k in range(N)]
    with open(jd / "saldiri_sonuclari.jsonl", "w", encoding="utf-8") as jl:
        for r in kayitlar:
            jl.write(json.dumps(r, ensure_ascii=False) + "\n")
    parcalar = [json.loads((rd / f"saldiri_parca{i}.json").read_text(encoding="utf-8")) for i in range(K)]
    m = kayitlardan_metrikler(kayitlar, y, a.saldiri)
    uyum, uyum_n = float("nan"), 0
    if a.preds_npz and Path(a.preds_npz).exists():
        pz = np.load(a.preds_npz)
        konum = {int(v): k for k, v in enumerate(pz["idx"])}
        ort = [(j, konum[int(r["idx"])]) for j, r in enumerate(kayitlar) if int(r["idx"]) in konum]
        if ort:
            uyum_n = len(ort)
            uyum = float(np.mean([kayitlar[j]["orijinal_tahmin"] == pz["pred"][k] for j, k in ort]))
    m.update({
        **({"saldiri_temiz_uyum": uyum} if uyum_n else {}), "saldiri_temiz_uyum_n": uyum_n,
        "saldiri_hazirlik_sn": max(p_["hazirlik_sn"] for p_ in parcalar),
        "saldiri_ort_kelime": float(np.mean([r["kelime_sayisi"] for r in kayitlar])),
        "saldiri_sure_sn": round(time.time() - t0, 1),
        "saldiri_ornek_basi_sn": float(np.mean([r["sure_sn"] for r in kayitlar])),
        "saldiri_fp16": parcalar[0]["fp16"], "saldiri_model_batch": a.batch, "saldiri_max_len": a.max_len,
        "saldiri_editdistance_dolgu": parcalar[0]["editdistance_dolgu"],
        "saldiri_bolme": K, "saldiri_bolme_kaynak": kaynak,
        "saldiri_parca_dongu_sn_maks": max(p_["dongu_sn"] for p_ in parcalar),
    })
    Path(a.out).write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    ort0 = json.loads((rd / "saldiri_ortam.parca0.json").read_text(encoding="utf-8"))
    ort0.update({"bolme": K, "bolme_kaynak": kaynak, "birlestirme": "sira'ya göre; metrikler kayıtlardan "
                 "(kayitlardan_metrikler = TextAttack 0.3.10 formülleri)",
                 "parca_sayimlari": [p_["sayim"] for p_ in parcalar]})
    (rd / "saldiri_ortam.json").write_text(json.dumps(ort0, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    aua_k = "val_aua_textfooler" if a.saldiri == "textfooler" else f"val_aua_{a.saldiri}"
    print(f"[saldiri] BİRLEŞTİ ({K} parça) AuA={m[aua_k]:.4f} ASR={m['val_asr']:.4f} pert%={m['val_pert_kelime_pct']:.2f} "
          f"sorgu={m['val_sorgu_ort']:.1f} süre={m['saldiri_sure_sn']}s", flush=True)
    return 0


def genis_ana(a, rd, t0, sarmalayici_kur):
    """K4 yolu: tek süreç (bölme 1) veya alt süreç (--parca). Döngü ve kayıt biçimi K3 gövdesiyle aynı."""
    if a.parca:
        i_p, K = (int(x) for x in a.parca.split("/"))
        kaynak = "parca"
    else:
        K, kaynak = bolme_cozumle(a)
        if K > 1:
            return bolunmus_kos(a, rd, t0, K, kaynak)
        i_p = 0
    ta_dir, nd = ortam_hazirla()
    import numpy as np
    import torch
    import transformers
    if a.cihaz == "cuda" and not torch.cuda.is_available():
        print("[saldiri] HATA: CUDA istendi ama yok (sessiz CPU düşüşü yasak)")
        return 2
    dolgu = editdistance_dolgu()
    tf_surum = tf_cpu()
    nltk_surum, tag = nltk_hazirla(nd)
    print(f"[saldiri] TA_CACHE_DIR={ta_dir} NLTK_DATA={nd} tf={tf_surum} nltk={nltk_surum} pos_test={tag} "
          f"(K4 yolu: tarif={a.saldiri} parca={a.parca} bolme={K}/{kaynak})")
    import textattack
    from textattack.attack_recipes import PWWSRen2019, TextFoolerJin2019
    from textattack.attack_results import FailedAttackResult, SkippedAttackResult, SuccessfulAttackResult
    from textattack.metrics.attack_metrics import AttackSuccessRate
    from textattack.models.wrappers import HuggingFaceModelWrapper
    ta_surum = getattr(textattack, "__version__", None)
    if ta_surum is None:
        from importlib.metadata import version
        ta_surum = version("textattack")
    if ta_surum != TEXTATTACK_SURUM:
        print(f"[saldiri] HATA: textattack {ta_surum} ≠ pin {TEXTATTACK_SURUM}")
        return 2
    textattack.shared.utils.set_seed(0)
    cihaz = torch.device(a.cihaz)
    fp16 = bool(a.fp16) and a.cihaz == "cuda"
    if sarmalayici_kur is None:
        tok = transformers.AutoTokenizer.from_pretrained(a.model_dir)
        tok.model_max_length = a.max_len  # Y4
        model = transformers.AutoModelForSequenceClassification.from_pretrained(a.model_dir).to(cihaz).eval()

        class Sarmalayici(HuggingFaceModelWrapper):
            """Y5 (K3 gövdesindekiyle aynı)."""
            def __call__(self, text_input_list):
                if fp16:
                    with torch.autocast("cuda", dtype=torch.float16):
                        return super().__call__(text_input_list).float()
                return super().__call__(text_input_list)

        sar = Sarmalayici(model, tok)
    else:
        sar = sarmalayici_kur(a, cihaz, fp16)
    tarif = TextFoolerJin2019 if a.saldiri == "textfooler" else PWWSRen2019
    attack = tarif.build(sar)
    attack.goal_function.batch_size = a.batch
    print(attack, flush=True)

    idx, metin, y = ornekler(a)
    y = np.array(y)
    N = len(idx)
    poz = [k for k in range(N) if k % K == i_p]
    jd = Path(a.jsonl_dizin) if a.jsonl_dizin else rd
    jd.mkdir(parents=True, exist_ok=True)
    jl_yol = jd / (f"saldiri_sonuclari.parca{i_p}.jsonl" if a.parca else "saldiri_sonuclari.jsonl")
    onceki = {}
    if a.devam:
        for r in jsonl_oku(jl_yol):
            k = int(r["sira"])
            if k in poz and int(r["idx"]) == int(idx[k]) and int(r["etiket"]) == int(y[k]):
                onceki[k] = r
        # yarım son satır vb. temizlensin: geçerli kayıtlarla yeniden yaz
        with open(jl_yol, "w", encoding="utf-8") as f:
            for k in sorted(onceki):
                f.write(json.dumps(onceki[k], ensure_ascii=False) + "\n")
        print(f"[saldiri] devam: {len(onceki)}/{len(poz)} konum önceden bitmiş ({jl_yol})", flush=True)

    uyum, uyum_n = float("nan"), 0
    if not a.parca:  # temiz tahmin + köprü uyumu (K3 gövdesiyle aynı; alt süreçte ana süreç kayıtlardan hesaplar)
        temiz = []
        for i in range(0, len(metin), a.batch):
            temiz.append(sar(metin[i:i + a.batch]).float().cpu().numpy())
        temiz_pred = np.concatenate(temiz).argmax(1)
        if a.preds_npz and Path(a.preds_npz).exists():
            pz = np.load(a.preds_npz)
            konum = {int(v): k for k, v in enumerate(pz["idx"])}
            ort = [(j, konum[i]) for j, i in enumerate(idx) if i in konum]
            if ort:
                uyum_n = len(ort)
                uyum = float(np.mean([temiz_pred[j] == pz["pred"][k] for j, k in ort]))
        print(f"[saldiri] n={N} temiz_acc={float((temiz_pred == y).mean()):.4f} köprü uyumu={uyum} (n={uyum_n})", flush=True)
    th = time.time()
    for c in attack.constraints:
        if hasattr(c, "encode") and hasattr(c, "_tfhub_url"):
            c.encode(["isitma cumlesi"])
    hazirlik_sn = round(time.time() - t0, 1)
    print(f"[saldiri] hazırlık {hazirlik_sn}s (USE ısıtma {time.time() - th:.1f}s) · {len(poz)} konum "
          f"({len(poz) - len(onceki)} yeni)", flush=True)
    t_dongu = time.time()
    yeni_sonuc = []
    jl = open(jl_yol, "a" if a.devam else "w", encoding="utf-8")
    yapildi = len(onceki)
    for k in poz:
        if k in onceki:
            continue
        ts = time.time()
        r = attack.attack(metin[k], int(y[k]))
        kay = kayit_olustur(k, idx[k], y[k], r, time.time() - ts)
        yeni_sonuc.append(r)
        onceki[k] = kay
        jl.write(json.dumps(kay, ensure_ascii=False) + "\n")
        jl.flush()
        yapildi += 1
        if not a.parca:
            n_f = sum(v["sonuc"] == "FailedAttackResult" for v in onceki.values())
            pr = {"adim": a.adim_taban + yapildi, "asama": "saldiri", "saldiri_i": yapildi, "saldiri_n": N,
                  "aua_simdiye": n_f / yapildi}
            if a.val_accuracy is not None:
                pr["val_accuracy"] = a.val_accuracy
            tmp = rd / "progress.json.tmp"
            tmp.write_text(json.dumps(pr), encoding="utf-8")
            os.replace(tmp, rd / "progress.json")
        if yapildi % 10 == 0 or yapildi == len(poz):
            print(f"[saldiri] {yapildi}/{len(poz)} ort {(time.time() - t_dongu) / max(1, len(yeni_sonuc)):.2f} sn/örnek",
                  flush=True)
    jl.close()
    dongu_sn = round(time.time() - t_dongu, 1)
    kendi = [onceki[k] for k in sorted(onceki)]
    # TextAttack kendi sayımıyla tutarlılık (yeni sonuçlar üzerinde)
    if yeni_sonuc:
        asr = AttackSuccessRate().calculate(yeni_sonuc)
        say = (sum(isinstance(r, SuccessfulAttackResult) for r in yeni_sonuc),
               sum(isinstance(r, FailedAttackResult) for r in yeni_sonuc),
               sum(isinstance(r, SkippedAttackResult) for r in yeni_sonuc))
        if say != (asr["successful_attacks"], asr["failed_attacks"], asr["skipped_attacks"]):
            print(f"[saldiri] HATA: kendi sayımım TextAttack metrikleriyle uyuşmuyor {asr}")
            return 1
    ortam = {"textattack": ta_surum, "tensorflow": tf_surum, "nltk": nltk_surum, "transformers": transformers.__version__,
             "torch": torch.__version__, "tarif": f"{tarif.__name__} (textattack.attack_recipes)",
             "use_url": getattr(attack.constraints[-1], "_tfhub_url", "?") if attack.constraints else None,
             "alt_kume": str(Path(a.ornek_dosya).name if a.ornek_dosya else ALT_KUME.name),
             "alt_kume_sha": None if a.ornek_dosya else ALT_KUME_SHA, "ta_cache": ta_dir,
             "sarmalayici": "varsayilan (Y4/Y5)" if sarmalayici_kur is None else type(sar).__name__,
             "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    if a.parca:
        sayim = {s: sum(r["sonuc"] == s for r in kendi) for s in SONUC_TURLERI}
        Path(a.out).write_text(json.dumps({"parca": a.parca, "n_pozisyon": len(poz), "n_yeni": len(yeni_sonuc),
                                           "hazirlik_sn": hazirlik_sn, "dongu_sn": dongu_sn, "fp16": int(fp16),
                                           "editdistance_dolgu": dolgu, "sayim": sayim}, ensure_ascii=False, indent=1),
                               encoding="utf-8")
        (rd / f"saldiri_ortam.parca{i_p}.json").write_text(json.dumps(ortam, ensure_ascii=False, indent=1, default=str),
                                                          encoding="utf-8")
        print(f"[saldiri] parça {a.parca} bitti: {sayim} döngü {dongu_sn}s", flush=True)
        return 0
    m = kayitlardan_metrikler(kendi, y, a.saldiri)
    m.update({
        **({"saldiri_temiz_uyum": uyum} if uyum_n else {}), "saldiri_temiz_uyum_n": uyum_n,
        "saldiri_hazirlik_sn": hazirlik_sn,
        "saldiri_ort_kelime": float(np.mean([r["kelime_sayisi"] for r in kendi])),
        "saldiri_sure_sn": round(time.time() - t0, 1),
        "saldiri_ornek_basi_sn": float(np.mean([r["sure_sn"] for r in kendi])),
        "saldiri_fp16": int(fp16), "saldiri_model_batch": a.batch, "saldiri_max_len": a.max_len,
        "saldiri_editdistance_dolgu": dolgu,
    })
    if a.bol is not None:
        m.update({"saldiri_bolme": 1, "saldiri_bolme_kaynak": kaynak})
    Path(a.out).write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    (rd / "saldiri_ortam.json").write_text(json.dumps(ortam, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    aua_k = "val_aua_textfooler" if a.saldiri == "textfooler" else f"val_aua_{a.saldiri}"
    print(f"[saldiri] AuA={m[aua_k]:.4f} ASR={m['val_asr']:.4f} pert%={m['val_pert_kelime_pct']:.2f} "
          f"sorgu={m['val_sorgu_ort']:.1f} süre={m['saldiri_sure_sn']}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
