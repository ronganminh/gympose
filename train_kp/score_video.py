"""
Cham diem model tren 1 file keypoint (.npz) theo ground truth gan tay.

Chay:  python train_kp/score_video.py outputs/<ten>_kp.npz [outputs/<ten>_kp640.npz ...] [--old path.joblib]

GT cho video "TK jordan cao ... part16": POSE 0-80s, (bo 80-88s chuyen canh), NGHI 88-128s.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
from gympose import config as C                                   # noqa: E402
from gympose import pose_features as pf                           # noqa: E402
from gympose.infer import predict_windows, smooth_and_segment    # noqa: E402

GT = [(0, 80, "POSE"), (88, 128, "NGHI")]


def gt_label(t):
    for a, b, lab in GT:
        if a <= t <= b:
            return lab
    return None


def score(preds, segments, tag):
    rows = [(c / fps_g, lab) for c, lab, _ in preds]
    win = [(gt_label(t), lab) for t, lab in rows if gt_label(t)]
    acc = np.mean([g == p for g, p in win])
    known = [(g, p) for g, p in win if p != C.LABEL_UNKNOWN]
    acc_known = np.mean([g == p for g, p in known]) if known else float("nan")
    ct = pd.crosstab(pd.Series([g for g, _ in win], name="GT"), pd.Series([p for _, p in win], name="du doan"))
    print(f"\n[{tag}] acc theo cua so = {acc:.2f}  ({len(win)} cua so co GT) | "
          f"KHONG_RO {len(win)-len(known)} cua so | acc tren cua so con lai = {acc_known:.2f}")
    print(ct.to_string())
    print("  timeline:", " | ".join(f"{s['start_sec']:.0f}-{s['end_sec']:.0f} {s['label']}" for s in segments))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", nargs="+")
    ap.add_argument("--old", default="C:/Users/ADMIN/Downloads/gympose_rf (2).joblib")
    args = ap.parse_args()
    global fps_g
    new = joblib.load(C.RF_MODEL)
    old = joblib.load(args.old) if Path(args.old).exists() else None
    for p in args.npz:
        d = np.load(p)
        kp, fps_g = d["kp"], float(d["fps"])
        conf = kp[:, :, 2]
        vis = lambda idx: float((conf[:, idx] >= C.KP_CONF_MIN).all(axis=1).mean())
        print(f"\n{'='*80}\n{Path(p).name}: {kp.shape}  thay 2 vai {100*vis([C.L_SHO,C.R_SHO]):.0f}% | 2 hong {100*vis([C.L_HIP,C.R_HIP]):.0f}% | conf vai {conf[:,[C.L_SHO,C.R_SHO]].mean():.2f}")
        pr = predict_windows(kp, fps_g, new["pipeline"], new["feature_cols"])
        score(pr, smooth_and_segment(pr, fps_g), "MOI v2ub/aug/hgb")
        if old is not None:
            orig = pf.normalized_keypoints
            pf.normalized_keypoints = pf.normalized_keypoints_torso
            try:
                pr = predict_windows(kp, fps_g, old["pipeline"], old["feature_cols"])
            finally:
                pf.normalized_keypoints = orig
            score(pr, smooth_and_segment(pr, fps_g), "CU v1/rf")


if __name__ == "__main__":
    main()
