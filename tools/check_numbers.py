"""Recompute the paper's main numbers from the recorded per-seed results.

Reads sonuclar/k5-karar-sayilar.json (final test, 3 seeds per model) and
sonuclar/h04-karar.json (validation-only mechanism control H04), recomputes
means, standard deviations, paired differences and paired t-test p values,
and compares them with expected_numbers.json. No GPU and no data are needed.

Usage:  python tools/check_numbers.py
Requires numpy and scipy.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]


def paired(rec: dict) -> dict:
    h, b = np.array(rec["H"]) * 100, np.array(rec["B"]) * 100
    out = {"H_mean": h.mean(), "H_sd": h.std(ddof=1), "B_mean": b.mean(), "B_sd": b.std(ddof=1),
           "D_pp": (h - b).mean(), "p": stats.ttest_rel(h, b).pvalue}
    if "bootstrap" in rec:  # [mean, lower, upper] of the sample bootstrap, stored by the pre-registered script
        out["ci95_pp"] = [rec["bootstrap"][1] * 100, rec["bootstrap"][2] * 100]
    return out


def main() -> int:
    k5 = json.loads((ROOT / "sonuclar/k5-karar-sayilar.json").read_text(encoding="utf-8"))
    h04 = json.loads((ROOT / "sonuclar/h04-karar.json").read_text(encoding="utf-8"))
    exp = json.loads((ROOT / "expected_numbers.json").read_text(encoding="utf-8"))

    tf, pw = paired(k5["birincil"]), paired(k5["ikincil"]["S1_pwws"])
    acc = paired(k5["temiz"]["7600"])
    h03 = paired(k5["ikincil"]["S4_H03"])
    ens = k5["ikincil"]["S4_H02_ens3"]
    got = {
        "test_textfooler_aua": {"B_mean": tf["B_mean"], "B_sd": tf["B_sd"], "H01_mean": tf["H_mean"], "H01_sd": tf["H_sd"],
                                "D_pp": tf["D_pp"], "ci95_pp": tf["ci95_pp"], "p": tf["p"]},
        "test_pwws_aua": {"B_mean": pw["B_mean"], "B_sd": pw["B_sd"], "H01_mean": pw["H_mean"], "H01_sd": pw["H_sd"],
                          "D_pp": pw["D_pp"], "ci95_pp": pw["ci95_pp"], "p": pw["p"]},
        "test_clean_accuracy": {"B_mean": acc["B_mean"], "H01_mean": acc["H_mean"], "D_pp": acc["D_pp"], "p": acc["p"]},
        "test_freelb_textfooler_aua": {"H03_mean": h03["H_mean"], "H03_sd": h03["H_sd"], "D_pp": h03["D_pp"], "p": h03["p"]},
        "test_ensemble_textfooler_aua": {"H02": ens["aua"] * 100, "D_pp": ens["delta"] * 100},
        "val_mechanism_control_h04": {"R_textfooler": h04["tf"]["R"], "R_pwws": h04["pwws"]["R"],
                                      "D4_pp": h04["tf"]["D4"], "D_pp": h04["tf"]["D"], "D1_pp": h04["tf"]["D1"]},
    }

    bad = 0
    print(f"{'quantity':<44}{'recomputed':>18}{'paper':>18}")
    for group, refs in exp.items():
        if group.startswith("_"):
            continue
        for q, ref in refs.items():
            val = got[group][q]
            vals, rs = (val, ref) if isinstance(ref, list) else ([val], [ref])
            # the paper rounds to the printed number of decimals
            dec = [len(str(r).split(".")[1]) if "." in str(r) else 0 for r in rs]
            ok = all(round(v, d) == r or abs(v - r) <= 0.5 * 10 ** -d + 1e-9 for v, r, d in zip(vals, rs, dec))
            bad += not ok
            show = lambda xs, ds: "[" + ", ".join(f"{x:.{d}f}" for x, d in zip(xs, ds)) + "]" if isinstance(ref, list) else f"{xs[0]:.{ds[0]}f}"
            print(f"{group + '.' + q:<44}{show(vals, dec):>18}{show(rs, dec):>18}  {'ok' if ok else 'MISMATCH'}")
    print("\nAll numbers match the paper." if bad == 0 else f"\n{bad} mismatch(es).")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
