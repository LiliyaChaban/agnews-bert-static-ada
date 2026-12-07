#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
pwws_kos.py — H04 PWWS-500 satırı (kart uygulama notu 3; §F.3: her H04 seed'i KENDİ modeline uyarlamalı): eğitim koşumunun
run_id'si kuyruk yazılırken bilinmediği için, aynı Kaggle oturumunda biten H04 eğitim koşumunu (kuyruk adı + varyant + seed +
aşama; rc=0, metrics var, ckpt var) bulur ve scripts/pwws_olc.py olc'yi o run_id ile DEĞİŞTİRMEDEN çağırır (alt süreç; rc aynen).
pwws_olc'nin kendisi ckpt kökenini (config run_id + metrics.json sha) denetler.

  python varyantlar/H04_rastgele_ikame/pwws_kos.py --egitim-kuyruk tur3-h04 --egitim-varyant H04_rastgele_ikame --seed 0 \
      --egitim-asama 3 -- --n 500 --bol otomatik --transfer-kaynak 20261014-175107_baseline_s0 --pwws-ref-varyant pwws_baseline \
      --tahmini-dk 8 --out {RUN_DIR}/metrics.json
Eşleşme: config.json kuyruk == egitim-kuyruk veya onun devam/yeniden adları (<ad>-devamN, <ad>-rN); birden çok aday varsa en
yenisi (run_id zaman damgası). Bulunamazsa rc=2 (metrics.json'a neden yazılır).
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
WS = Path(__file__).resolve().parents[2]


def bul(kuyruk, varyant, seed, asama):
    desen = re.compile(rf"^{re.escape(kuyruk)}(-devam\d+|-r\d+)?$")
    aday = []
    for d in (WS / "runs").glob("*/"):
        c, dn = d / "config.json", d / ".done"
        if not (c.exists() and dn.exists()):
            continue
        cj, dj = json.loads(c.read_text(encoding="utf-8")), json.loads(dn.read_text(encoding="utf-8"))
        if (desen.match(str(cj.get("kuyruk", ""))) and cj.get("varyant") == varyant and str(cj.get("seed")) == str(seed)
                and int(cj.get("asama", 3)) == int(asama) and dj.get("rc") == 0 and dj.get("metrics_var")
                and (d / "ckpt" / "config.json").exists()):
            aday.append(d.name)
    return sorted(aday)


def main():
    argv = sys.argv[1:]
    if "--" not in argv:
        print(__doc__)
        return 2
    i = argv.index("--")
    p = argparse.ArgumentParser()
    p.add_argument("--egitim-kuyruk", required=True)
    p.add_argument("--egitim-varyant", required=True)
    p.add_argument("--egitim-asama", type=int, default=3)
    p.add_argument("--seed", required=True)
    a = p.parse_args(argv[:i])
    kalan = argv[i + 1:]
    aday = bul(a.egitim_kuyruk, a.egitim_varyant, a.seed, a.egitim_asama)
    out = Path(kalan[kalan.index("--out") + 1]) if "--out" in kalan else None
    if not aday:
        msg = (f"eğitim koşumu bulunamadı: kuyruk {a.egitim_kuyruk}(-devamN|-rN), varyant {a.egitim_varyant}, seed {a.seed}, "
               f"aşama {a.egitim_asama}, rc=0 + ckpt")
        print(f"[h04-pwws] HATA: {msg}")
        if out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"saldiri_tamam": 0, "pwws_egitim_run_bulundu": 0, "hata": msg, "m4_testsiz": 1},
                                      ensure_ascii=False), encoding="utf-8")
        return 2
    run = aday[-1]
    if len(aday) > 1:
        print(f"[h04-pwws] UYARI: {len(aday)} aday {aday} → en yenisi {run}")
    cmd = [sys.executable, str(WS / "scripts" / "pwws_olc.py"), "olc", "--run", run] + kalan
    print(f"[h04-pwws] eğitim koşumu {run} → $ " + " ".join(cmd), flush=True)
    rc = subprocess.run(cmd, cwd=str(WS)).returncode
    if out is not None and out.exists():
        m = json.loads(out.read_text(encoding="utf-8"))
        m.update({"pwws_egitim_run_bulundu": 1, "pwws_egitim_run": run, "pwws_egitim_aday_n": len(aday)})
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(out)
    return rc


if __name__ == "__main__":
    sys.exit(main())
