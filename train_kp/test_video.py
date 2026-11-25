"""
Test model tren 1 video that: trich keypoint 1 lan (cache), chay sliding-window
voi model MOI (models/gympose_rf.joblib) va model CU (v1), in timeline 2 ben,
xuat video co ve khung xuong + nhan cua model moi.

Chay:  python train_kp/test_video.py --video "duong_dan.mp4" [--old "C:/.../gympose_rf.joblib"]
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
from gympose import config as C                       # noqa: E402
from gympose import pose_features as pf               # noqa: E402
from gympose.infer import predict_windows, smooth_and_segment, label_per_frame  # noqa: E402
from gympose.segment_video import _draw_frame         # noqa: E402

OUT = ROOT / "outputs"


def timeline(segments):
    return "\n".join(f"  [{s['start_sec']:6.1f} - {s['end_sec']:6.1f}]  {s['label']:5s} conf={s['confidence']:.2f}"
                     for s in segments)


def share(segments):
    tot = {k: 0.0 for k in C.OUTPUT_LABELS}
    for s in segments:
        tot[s["label"]] += s["end_sec"] - s["start_sec"]
    T = sum(tot.values()) or 1.0
    return {k: f"{100*v/T:.0f}%" for k, v in tot.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--old", default=None, help="file joblib model cu (mac dinh: file moi nhat trong Downloads)")
    ap.add_argument("--no-annotate", action="store_true")
    args = ap.parse_args()
    src = Path(args.video)
    OUT.mkdir(exist_ok=True)

    # ---- 1. keypoint (cache) ----
    kp_file = OUT / f"{src.stem}_kp.npz"
    if kp_file.exists():
        d = np.load(kp_file)
        kp_all, fps = d["kp"], float(d["fps"])
        print(f"Keypoint tu cache: {kp_all.shape}")
    else:
        t0 = time.time()
        print("Trich keypoint (yolov8n-pose, imgsz 384, CPU)...", flush=True)
        kp_all, fps = pf.extract_keypoints_streaming(src, batch=16, log_every=500)
        np.savez_compressed(kp_file, kp=kp_all.astype(np.float32), fps=np.float32(fps))
        print(f"  {kp_all.shape} @ {fps:.1f}fps  [{time.time()-t0:.0f}s] -> {kp_file.name}")

    # ---- 2. thong ke khung hinh ----
    conf = kp_all[:, :, 2]
    vis = lambda idx: float((conf[:, idx] >= C.KP_CONF_MIN).all(axis=1).mean())
    print(f"\nKhung hinh: {len(kp_all)} frame, co nguoi {100*(conf.sum(1)>0).mean():.0f}% | "
          f"thay 2 vai {100*vis([C.L_SHO, C.R_SHO]):.0f}% | thay 2 hong {100*vis([C.L_HIP, C.R_HIP]):.0f}% | "
          f"thay 2 goi {100*vis([C.L_KNE, C.R_KNE]):.0f}%")

    # ---- 3. model moi ----
    new = joblib.load(C.RF_MODEL)
    pipe_new, cols_new = new["pipeline"], new["feature_cols"]
    print(f"\nModel MOI: {new.get('feature_version')} / {new.get('train_mode')} / {new.get('model')} ({len(cols_new)} cot)")
    t0 = time.time()
    preds_new = predict_windows(kp_all, fps, pipe_new, cols_new)
    seg_new = smooth_and_segment(preds_new, fps)
    print(f"  {len(preds_new)} cua so [{time.time()-t0:.0f}s]  ti le thoi luong: {share(seg_new)}")
    print(timeline(seg_new))

    # ---- 4. model cu (v1): dung chuan hoa torso-only nhu code cu ----
    old_path = args.old
    if old_path is None:
        cands = sorted(Path("C:/Users/ADMIN/Downloads").glob("gympose_rf*.joblib"), key=lambda p: p.stat().st_mtime)
        old_path = str(cands[-1]) if cands else None
    seg_old = None
    if old_path and Path(old_path).exists():
        old = joblib.load(old_path)
        pipe_old, cols_old = old["pipeline"], old["feature_cols"]
        meta = {k: v for k, v in old.items() if k not in ("pipeline", "feature_cols", "classes", "scale_ratios", "fallback_order")}
        print(f"\nModel CU: {Path(old_path).name} ({len(cols_old)} cot) {meta}")
        _orig_norm = pf.normalized_keypoints
        pf.normalized_keypoints = pf.normalized_keypoints_torso
        try:
            preds_old = predict_windows(kp_all, fps, pipe_old, cols_old)
        finally:
            pf.normalized_keypoints = _orig_norm
        seg_old = smooth_and_segment(preds_old, fps)
        print(f"  ti le thoi luong: {share(seg_old)}")
        print(timeline(seg_old))

        # so sanh theo cua so
        a = [p[1] for p in preds_old]; b = [p[1] for p in preds_new]
        ct = pd.crosstab(pd.Series(a, name="CU"), pd.Series(b, name="MOI"))
        print("\nSo cua so: hang = model CU, cot = model MOI")
        print(ct.to_string())

    pd.DataFrame(seg_new).to_csv(OUT / f"{src.stem}_timeline_new.csv", index=False)
    if seg_old is not None:
        pd.DataFrame(seg_old).to_csv(OUT / f"{src.stem}_timeline_old.csv", index=False)

    # ---- 5. video annotate (model moi, ben trai) + model cu (ben phai neu co) ----
    if args.no_annotate:
        return
    per_new = label_per_frame(seg_new, len(kp_all), fps)
    per_old = label_per_frame(seg_old, len(kp_all), fps) if seg_old is not None else None
    cap = cv2.VideoCapture(str(src))
    w, h = int(cap.get(3)), int(cap.get(4))
    scale = min(1.0, 720 / h)
    ow, oh = round(w * scale), round(h * scale)
    out_path = OUT / f"{src.stem}_annotated.mp4"
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow * (2 if per_old else 1), oh))
    thick, radius, fscale = max(2, round(h / 500)), max(2, round(h / 350)), max(0.6, h / 900.0)
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok or i >= len(kp_all):
            break
        kp = kp_all[i]
        left = _draw_frame(fr.copy(), kp, per_new[i], thick, radius, fscale)
        cv2.putText(left, "MOI", (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, fscale, (255, 255, 255), thick, cv2.LINE_AA)
        left = cv2.resize(left, (ow, oh), interpolation=cv2.INTER_AREA)
        if per_old:
            right = _draw_frame(fr.copy(), kp, per_old[i], thick, radius, fscale)
            cv2.putText(right, "CU", (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, fscale, (255, 255, 255), thick, cv2.LINE_AA)
            right = cv2.resize(right, (ow, oh), interpolation=cv2.INTER_AREA)
            left = np.hstack([left, right])
        vw.write(left)
        i += 1
    cap.release(); vw.release()
    print(f"\nVideo -> {out_path}")


if __name__ == "__main__":
    main()
