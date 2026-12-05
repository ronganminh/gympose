"""Hoc phong cach edit tu video mau (nhip cat, chuyen canh, nhac) -> EDITSTYLE.md + style.json.

  python scripts/learn_style.py --dir /content/drive/MyDrive/VideoFactory/reference \
                                --out /content/drive/MyDrive/VideoFactory/state/style
Sau do dat  style_profile: <out>/style.json  (notebook tu lam) de pipeline edit theo phong cach nay.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.style_learner import learn  # noqa: E402
from src.utils import setup_logging  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="thu muc video mau")
    ap.add_argument("--out", required=True, help="thu muc ghi EDITSTYLE.md + style.json")
    ap.add_argument("--threshold", type=float, default=0.3, help="do nhay phat hien cat (thap = nhieu cat hon)")
    a = ap.parse_args(argv)
    setup_logging()
    res = learn(a.dir, a.out, a.threshold)
    print(json.dumps(res["style"], indent=2, ensure_ascii=False))
    print("\n".join("- " + w for w in res["reasons"]))
    print("OK", res["md_path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
