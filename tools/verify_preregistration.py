"""Verify the pre-registration records of this repository.

hipotezler/ONKAYIT.sha256 (hypothesis cards H01-H03 and the run order),
hipotezler/ONKAYIT-H04.sha256 (mechanism control H04) and
sonuclar/K5-ONKAYIT.sha256 (final test plan, test subset indices, analysis
scripts and the final-test queue) were written before the corresponding runs.
The script recomputes the SHA-256 of every listed file and compares it with
the recorded value. Files written on Windows may have CRLF line endings that
git normalises on checkout, so both line-ending forms are tried.

Usage:  python tools/verify_preregistration.py
Exit code 0 when every entry verifies, 1 otherwise. Standard library only.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ["hipotezler/ONKAYIT.sha256", "hipotezler/ONKAYIT-H04.sha256", "sonuclar/K5-ONKAYIT.sha256"]


def forms(data: bytes):
    lf = data.replace(b"\r\n", b"\n")
    return {data, lf, lf.replace(b"\n", b"\r\n")}


def main() -> int:
    failures = 0
    for m in MANIFESTS:
        print(f"\n{m}")
        for line in (ROOT / m).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            expected, rel = line.split(maxsplit=1)
            rel = rel.lstrip("*")
            path = ROOT / rel
            if not path.exists():
                print(f"  MISSING  {rel}")
                failures += 1
            elif any(hashlib.sha256(d).hexdigest() == expected for d in forms(path.read_bytes())):
                print(f"  OK       {rel}")
            else:
                print(f"  FAIL     {rel}")
                failures += 1
    print("\nAll pre-registration records verify." if failures == 0 else f"\n{failures} record(s) failed.")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
