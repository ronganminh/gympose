"""
Train model cuoi tren TOAN BO du lieu theo cau hinh da chon o evaluate.py -> models/gympose_rf.joblib

Chay:  python train_kp/train_final.py --fset v2ub --train aug --model rf

Luu kem: feature_cols, classes, scale_ratios + fallback_order (BAT BUOC khi suy dien),
feature_version, train_mode. In top dac trung + importance cua nhom cot can hong.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import CLASSES, META, build_model, feature_cols, load_tables  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
MODELS = ROOT / "models"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fset", default="v2ub", choices=["v1", "v2", "v2ub", "hipfree"])
    ap.add_argument("--train", default="aug", choices=["normal", "aug"])
    ap.add_argument("--model", default="rf", choices=["rf", "et", "hgb"])
    ap.add_argument("--out", default=str(MODELS / "gympose_rf.joblib"))
    args = ap.parse_args()

    tables = load_tables()
    base, mask = ("v1", "v1_hipmask") if args.fset == "v1" else ("v2", "v2_hipmask")
    dfn, dfm = tables[base], tables[mask]
    cols = feature_cols(dfn, args.fset)
    X = dfn[cols].astype("float32").values
    y = dfn["label"].values
    if args.train == "aug":
        X = np.vstack([X, dfm[cols].astype("float32").values])
        y = np.concatenate([y, y])
    print(f"Train {args.fset}/{args.train}/{args.model}: X={X.shape}")
    print(pd.Series(y).value_counts().to_string())

    pipe = build_model(args.model).fit(X, y)

    sr = json.loads((MODELS / "scale_ratios.json").read_text(encoding="utf-8"))
    bundle = {
        "pipeline": pipe,
        "feature_cols": cols,
        "classes": CLASSES,
        "scale_ratios": sr["ratios"],
        "fallback_order": sr["order"],
        "feature_version": "v1_torso_only" if args.fset == "v1" else f"v2_scale_fallback+{args.fset}",
        "train_mode": args.train,
        "model": args.model,
        "n_train": int(len(y)),
    }
    joblib.dump(bundle, args.out)
    print(f"\nLuu -> {args.out}")

    m = pipe.named_steps["m"]
    if hasattr(m, "feature_importances_"):
        imp = pd.Series(m.feature_importances_, index=cols).sort_values(ascending=False)
        print("\nTop 20 dac trung:")
        print(imp.head(20).round(4).to_string())
        need_hip = [c for c in cols if any(k in c for k in ("hip", "kne", "ank"))]
        ub = [c for c in cols if c.startswith("ub_")]
        print(f"\nImportance nhom cot CAN hong/chan: {100*imp[need_hip].sum():.1f}%  ({len(need_hip)} cot)")
        if ub:
            print(f"Importance nhom cot ub_ (nua tren): {100*imp[ub].sum():.1f}%  ({len(ub)} cot)")
        imp.to_csv(OUT / "feature_importance.csv", header=["importance"])


if __name__ == "__main__":
    sys.exit(main())
