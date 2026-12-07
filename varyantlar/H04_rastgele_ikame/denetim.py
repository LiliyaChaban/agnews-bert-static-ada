#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
denetim.py — H04 (hipotezler/H04.md) kart §F bekçileri, kuyruk satırı olarak (CPU; ana metrik taşımaz → kapıya rc ile bağlı).

  python varyantlar/H04_rastgele_ikame/denetim.py ada --out {RUN_DIR}/metrics.json
      ADA dosyası (varyantlar/H04_rastgele_ikame/ada_ornekleri.jsonl): sha = ada_meta.json = .sha256 ve ≠ H01 sha (47583f91…);
      9 386 satır; her satır H01 ile aynı kaynak_idx / sira / özgün etiket / k_i hedefi (aynı sırada); meta'da sorgu_sayaci = 0 ve
      DUR listesi boş; dosyadan yeniden hesap: Σk_gerçek/Σk_hedef ≥ 0.98, eksik satır ≤ %5, özgünle aynı ≤ %1, H01 metniyle aynı
      ≤ %1 (§F.1–§F.3); sızıntı: kaynak ∩ val = ∅, kaynak ∩ TF 1 000 / PWWS 500 alt kümeleri = ∅ (§F.4). Tutmazsa rc=2.
  python varyantlar/H04_rastgele_ikame/denetim.py plasebo --varyant H04_rastgele_ikame_duman --out {RUN_DIR}/metrics.json
      Aynı kuyruktaki (bu satırın config.json'undaki kuyruk) eğitim koşumları: metrics.json ada_dosya_sha256 = H04 sha ve
      train_ada_dosya_sha256 = taban train dosyası + H04 satırlarıyla YENİDEN kurulan dosyanın sha'sı ve ≠ aynı taban + H01
      satırlarıyla kurulanın sha'sı (Y13 dersi: değişiklik gerçekten devrede mi). Tutmazsa rc=2.
Test dosyası açılmaz; test_ anahtarı yazılmaz.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
import k4_ortak as K  # noqa: E402

VAR = WS / "varyantlar" / "H04_rastgele_ikame"
H01_ADA = WS / "varyantlar" / "H01_ada10" / "ada_ornekleri.jsonl"
H01_SHA = "47583f91f213dd4d7ff4dfe37a05f83bb9ce8880978c7916c4e63c1df76a65cc"
PWWS500 = WS / "data" / "splits" / "ag_news_val_saldiri500_pwws_seed2026.json"
N_TAM, N_TRAIN_TAM = 9386, 114000


def satirlar(yol):
    ham = Path(yol).read_bytes()
    return [json.loads(s) for s in ham.decode("utf-8").splitlines() if s.strip()], hashlib.sha256(ham).hexdigest()


def bitir(out, m, sorun):
    m.update({"denetim_gecti": int(not sorun), "denetim_sorun_n": len(sorun), "egitim_sure_sn": 0.0, "param_sayisi": 0,
              "m4_testsiz": 1, "cihaz": "cpu", "alt_grup": {}})
    m["denetim_sorunlar"] = sorun[:30]
    assert not any(str(k).startswith("test_") for k in m)
    K.atomik_json(out, m)
    for s in sorun:
        print(f"[h04-denetim] SORUN: {s}")
    print(f"[h04-denetim] {'GEÇTİ' if not sorun else 'TUTMADI → rc=2 (kart §F DUR)'}", flush=True)
    return 0 if not sorun else 2


def cmd_ada(a):
    out = Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    yol = Path(a.ada_dosya) if a.ada_dosya else VAR / "ada_ornekleri.jsonl"
    sorun, m = [], {}
    if not yol.exists():
        return bitir(out, m, [f"ADA dosyası yok: {yol} (ws_kod.zip eski sürüm?)"])
    h04, sha = satirlar(yol)
    meta = json.loads((yol.parent / "ada_meta.json").read_text(encoding="utf-8"))
    sha_dosya = (yol.parent / "ada_ornekleri.sha256").read_text(encoding="utf-8").split()[0]
    h01, sha01 = satirlar(H01_ADA)
    m.update({"ada_dosya_sha256": sha, "ada_n": len(h04), "h01_sha_ayni": int(sha01 == H01_SHA)})
    if sha01 != H01_SHA:
        sorun.append(f"H01 ADA sha {sha01[:16]} ≠ 47583f91")
    if not (sha == meta.get("ada_ornekleri_sha256") == sha_dosya):
        sorun.append(f"sha uyuşmuyor: dosya {sha[:16]} meta {str(meta.get('ada_ornekleri_sha256'))[:16]} .sha256 {sha_dosya[:16]}")
    if sha == H01_SHA:
        sorun.append("H04 ADA sha = H01 sha (plasebo)")
    n_bek = a.n or N_TAM
    if len(h04) != n_bek:
        sorun.append(f"satır sayısı {len(h04)} ≠ {n_bek}")
    hiza = sum((x["kaynak_idx"], x["sira"], x["label"], x["degisen_kelime_hedef"]) ==
               (r["kaynak_idx"], r["sira"], r["label"], r["degisen_kelime"]) for x, r in zip(h04, h01))
    if hiza != len(h04):
        sorun.append(f"H01 ile hizalı olmayan satır {len(h04) - hiza}")
    metin, lab = K.metin_sozluk()
    hk = sum(x["degisen_kelime_hedef"] for x in h04)
    gk = sum(x["degisen_kelime"] for x in h04)
    eksik = sum(int(x["degisen_kelime"] < x["degisen_kelime_hedef"]) for x in h04)
    oz = sum(x["text"] == metin[x["kaynak_idx"]] for x in h04)
    h1 = sum(x["text"] == r["text"] for x, r in zip(h04, h01))
    et = sum(int(x["label"]) == int(lab[x["kaynak_idx"]]) for x in h04)
    m.update({"ada_eslesme_orani": gk / max(1, hk), "ada_eksik_oran": eksik / max(1, len(h04)),
              "ada_ozgun_ayni_oran": oz / max(1, len(h04)), "ada_h01_ayni_oran": h1 / max(1, len(h04)),
              "ada_etiket_ozgun_oran": et / max(1, len(h04)), "ada_sorgu_sayaci": int(meta.get("sorgu_sayaci", -1)),
              "ada_meta_dur_n": len(meta.get("dur", [])), "ada_h01_hiza_oran": hiza / max(1, len(h04))})
    if m["ada_sorgu_sayaci"] != 0:
        sorun.append(f"sorgu sayacı {m['ada_sorgu_sayaci']} ≠ 0 (§F.1)")
    if meta.get("dur"):
        sorun.append(f"üretim DUR kaydı: {meta['dur']}")
    if m["ada_eslesme_orani"] < 0.98:
        sorun.append(f"eşleşme {m['ada_eslesme_orani']:.4f} < 0.98 (§F.2)")
    if m["ada_eksik_oran"] > 0.05:
        sorun.append(f"eksik satır {m['ada_eksik_oran']:.4f} > 0.05 (§F.2)")
    if m["ada_ozgun_ayni_oran"] > 0.01:
        sorun.append(f"özgünle aynı {m['ada_ozgun_ayni_oran']:.4f} > 0.01 (§F.2)")
    if m["ada_h01_ayni_oran"] > 0.01:
        sorun.append(f"H01 metniyle aynı {m['ada_h01_ayni_oran']:.4f} > 0.01 (§F.3)")
    if et != len(h04):
        sorun.append(f"özgün etiketle uyuşmayan {len(h04) - et} satır")
    sp = json.loads(K.SPLIT.read_text(encoding="utf-8"))
    kay = {int(x["kaynak_idx"]) for x in h04}
    tf1000 = set(json.loads(K.ALT_KUME.read_text(encoding="utf-8"))["idx"])
    p500 = set(json.loads(PWWS500.read_text(encoding="utf-8"))["idx"]) if PWWS500.exists() else set()
    m.update({"sizinti_val_kesisim": len(kay & set(sp["val_idx"])), "sizinti_tf1000_kesisim": len(kay & tf1000),
              "sizinti_pwws500_kesisim": len(kay & p500), "kaynak_train_fit_ici": int(kay <= set(sp["train_idx"]))})
    if m["sizinti_val_kesisim"] or m["sizinti_tf1000_kesisim"] or m["sizinti_pwws500_kesisim"] or not m["kaynak_train_fit_ici"]:
        sorun.append(f"sızıntı: val∩ {m['sizinti_val_kesisim']}, TF1000∩ {m['sizinti_tf1000_kesisim']}, PWWS500∩ "
                     f"{m['sizinti_pwws500_kesisim']}, ⊂train_fit {m['kaynak_train_fit_ici']} (§F.4)")
    print(f"[h04-denetim] ada: {len(h04)} satır sha {sha[:16]}… eşleşme {m['ada_eslesme_orani']:.4f} eksik {m['ada_eksik_oran']:.4f} "
          f"özgün-aynı {m['ada_ozgun_ayni_oran']:.4f} H01-aynı {m['ada_h01_ayni_oran']:.4f} sorgu {m['ada_sorgu_sayaci']}")
    return bitir(out, m, sorun)


def egitim_dosyasi_sha(taban, ada):
    """kos.py ada_veri_hazirla ile BİREBİR aynı birleştirme (dosya içeriği → sha)."""
    icerik = taban + "".join(json.dumps({"text": x["text"], "label": int(x["label"])}, ensure_ascii=False) + "\n" for x in ada)
    return hashlib.sha256(icerik.encode("utf-8")).hexdigest()


def cmd_plasebo(a):
    out = Path(a.out).resolve()
    rd = out.parent
    rd.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((rd / "config.json").read_text(encoding="utf-8")) if (rd / "config.json").exists() else {}
    kuyruk = a.kuyruk or cfg.get("kuyruk")
    h04, sha04 = satirlar(Path(a.ada_dosya) if a.ada_dosya else VAR / "ada_ornekleri.jsonl")
    h01, sha01 = satirlar(H01_ADA)
    sorun, m, n_kontrol = [], {"plasebo_kuyruk": kuyruk}, 0
    for d in sorted((WS / "runs").glob("*/")):
        c, dn = d / "config.json", d / ".done"
        if d.resolve() == rd.resolve() or not (c.exists() and dn.exists()):
            continue
        cj, dj = json.loads(c.read_text(encoding="utf-8")), json.loads(dn.read_text(encoding="utf-8"))
        if cj.get("kuyruk") != kuyruk or cj.get("varyant") != a.varyant:
            continue
        if dj.get("rc") != 0:
            sorun.append(f"{d.name}: rc={dj.get('rc')}")
            continue
        mm = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        n_tr, n_ada = int(mm.get("n_train_ozgun", 0)), int(mm.get("ada_n_eklenen", -1))
        taban_yol = WS / "onbellek" / "agnews_json" / f"train_n{n_tr}.json"   # rakip_kos.veri_hazirla adı
        if not taban_yol.exists():
            sorun.append(f"{d.name}: taban train dosyası yok ({taban_yol.name})")
            continue
        taban = taban_yol.read_text(encoding="utf-8")
        beklenen_n = int(round(len(h04) * n_tr / N_TRAIN_TAM)) if n_tr < N_TRAIN_TAM else len(h04)
        s04 = egitim_dosyasi_sha(taban, h04[:n_ada])
        s01 = egitim_dosyasi_sha(taban, h01[:n_ada])
        n_kontrol += 1
        m[f"plasebo_{d.name}"] = {"ada_dosya_sha_ok": int(mm.get("ada_dosya_sha256") == sha04),
                                  "train_sha_h04_yeniden": int(mm.get("train_ada_dosya_sha256") == s04),
                                  "train_sha_h01_farkli": int(mm.get("train_ada_dosya_sha256") != s01 and s04 != s01),
                                  "ada_n_ok": int(n_ada == beklenen_n)}
        for k_, v in m[f"plasebo_{d.name}"].items():
            if not v:
                sorun.append(f"{d.name}: {k_} tutmadı")
    m["plasebo_kontrol_n"] = n_kontrol
    if n_kontrol < a.min_n:
        sorun.append(f"denetlenen koşum {n_kontrol} < {a.min_n} (varyant {a.varyant}, kuyruk {kuyruk})")
    m["plasebo_h04_sha"], m["plasebo_h01_sha"] = sha04, sha01
    print(f"[h04-denetim] plasebo: {n_kontrol} koşum ({a.varyant} / {kuyruk})")
    return bitir(out, m, sorun)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("ada")
    s.add_argument("--out", required=True)
    s.add_argument("--ada-dosya", default=None)
    s.add_argument("--n", type=int, default=0, help="beklenen satır (0 = 9 386; duman için küçük)")
    s = sp.add_parser("plasebo")
    s.add_argument("--out", required=True)
    s.add_argument("--varyant", required=True)
    s.add_argument("--kuyruk", default=None)
    s.add_argument("--ada-dosya", default=None)
    s.add_argument("--min-n", type=int, default=1)
    a = p.parse_args()
    return {"ada": cmd_ada, "plasebo": cmd_plasebo}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
