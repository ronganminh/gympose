"""
Inference: sliding-window tren video dai -> timeline cac doan co nhan
+ video co ve nhan & bo xuong pose.

Chay:
  python -m gympose.infer --video duong_dan.mp4
  python -m gympose.infer --video in.mp4 --no-video   (chi xuat timeline)
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

from . import config as C
from . import pose_features as pf

COLORS = {"NGHI": (180, 180, 180), "POSE": (0, 200, 255), "TAP": (0, 0, 255),
          C.LABEL_UNKNOWN: (60, 60, 60)}  # BGR


def load_model():
    obj = joblib.load(C.RF_MODEL)
    return obj["pipeline"], obj["feature_cols"], obj["classes"]


def _vector_for_window(kp_seq, fps, feat_cols):
    feats = pf.clip_feature_vector(kp_seq, fps)
    return np.array([feats.get(c, 0.0) for c in feat_cols], dtype="float32")[None, :]


def predict_windows(kp_all, fps, pipeline, feat_cols, unknown=None):
    """Tra list (center_frame, label, prob) cho moi cua so truot.
    unknown=True: cua so keypoint khong tin cay (pf.is_unreliable) -> nhan KHONG_RO, prob 0.
    Mac dinh theo C.UNKNOWN_ENABLED."""
    unknown = C.UNKNOWN_ENABLED if unknown is None else unknown
    T = len(kp_all)
    out = []
    w, s = C.WINDOW_FRAMES, C.STRIDE_FRAMES
    for start in range(0, max(1, T - w + 1), s):
        win = kp_all[start:start + w]
        if len(win) < w // 2:
            break
        if unknown and pf.is_unreliable(pf.window_quality(win)):
            out.append((start + w // 2, C.LABEL_UNKNOWN, 0.0))
            continue
        x = _vector_for_window(win, fps, feat_cols)
        proba = pipeline.predict_proba(x)[0]
        k = int(np.argmax(proba))
        label = pipeline.classes_[k]
        out.append((start + w // 2, str(label), float(proba[k])))
    return out


def smooth_and_segment(preds, fps, min_seg_sec=None):
    """Lam muot (median nhan tren K cua so) + gop thanh doan timeline.
    min_seg_sec: do dai doan toi thieu (giay); mac dinh C.MIN_SEGMENT_SEC."""
    if not preds:
        return []
    if min_seg_sec is None:
        min_seg_sec = C.MIN_SEGMENT_SEC
    labels = [p[1] for p in preds]
    k = C.SMOOTH_K
    sm = []
    for i in range(len(labels)):
        lo, hi = max(0, i - k // 2), min(len(labels), i + k // 2 + 1)
        sm.append(Counter(labels[lo:hi]).most_common(1)[0][0])

    # gop cua so lien tiep cung nhan -> doan [start_frame, end_frame]
    segs = []
    cur_label = sm[0]; start_f = preds[0][0]; confs = [preds[0][2]]
    for i in range(1, len(sm)):
        if sm[i] == cur_label:
            confs.append(preds[i][2])
        else:
            segs.append([start_f, preds[i][0], cur_label, float(np.mean(confs))])
            cur_label = sm[i]; start_f = preds[i][0]; confs = [preds[i][2]]
    segs.append([start_f, preds[-1][0], cur_label, float(np.mean(confs))])

    # bo doan qua ngan, doi sang giay
    min_frames = min_seg_sec * fps
    result = []
    for sf, ef, lab, cf in segs:
        if ef - sf < min_frames and result:
            # gop vao doan truoc (giu nhan doan truoc)
            result[-1]["end_sec"] = round(ef / fps, 2)
            continue
        result.append({"start_sec": round(sf / fps, 2), "end_sec": round(ef / fps, 2),
                       "label": lab, "confidence": round(cf, 3)})
    return result


def label_per_frame(segments, n_frames, fps):
    """Map moi frame -> nhan (de ve len video)."""
    arr = [None] * n_frames
    for s in segments:
        a = int(s["start_sec"] * fps); b = int(s["end_sec"] * fps)
        for f in range(max(0, a), min(n_frames, b + 1)):
            arr[f] = (s["label"], s["confidence"])
    return arr


def draw_overlay(frame, kp, label_conf):
    """Ve bo xuong + nhan lop len frame."""
    if kp is not None and kp[:, 2].max() > C.KP_CONF_MIN:
        for a, b in C.SKELETON:
            if kp[a, 2] >= C.KP_CONF_MIN and kp[b, 2] >= C.KP_CONF_MIN:
                pa = (int(kp[a, 0]), int(kp[a, 1])); pb = (int(kp[b, 0]), int(kp[b, 1]))
                cv2.line(frame, pa, pb, (0, 255, 0), 2)
        for i in range(17):
            if kp[i, 2] >= C.KP_CONF_MIN:
                cv2.circle(frame, (int(kp[i, 0]), int(kp[i, 1])), 3, (0, 255, 0), -1)
    if label_conf is not None:
        lab, cf = label_conf
        color = COLORS.get(lab, (255, 255, 255))
        txt = f"{lab} {cf:.2f}"
        cv2.rectangle(frame, (0, 0), (10 + 12 * len(txt), 34), color, -1)
        cv2.putText(frame, txt, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--no-video", action="store_true", help="chi xuat timeline, khong ghi video")
    args = ap.parse_args()

    in_path = Path(args.video)
    pipeline, feat_cols, classes = load_model()

    print(f"Doc video {in_path} ...")
    frames, fps = pf.read_video_frames(in_path)
    print(f"  {len(frames)} frame @ {fps:.1f} fps")
    print("Trich keypoint (YOLOv8-pose) ...")
    kp_all = pf.extract_keypoints_from_frames(frames)

    print("Du doan sliding-window ...")
    preds = predict_windows(kp_all, fps, pipeline, feat_cols)
    segments = smooth_and_segment(preds, fps)

    # --- xuat timeline ---
    C.OUTPUTS_DIR.mkdir(exist_ok=True)
    stem = in_path.stem
    seg_csv = C.OUTPUTS_DIR / f"{stem}_segments.csv"
    seg_json = C.OUTPUTS_DIR / f"{stem}_segments.json"
    pd.DataFrame(segments).to_csv(seg_csv, index=False)
    seg_json.write_text(json.dumps(segments, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== TIMELINE ===")
    for s in segments:
        print(f"  [{s['start_sec']:6.2f} - {s['end_sec']:6.2f}]  {s['label']:5s}  conf={s['confidence']}")
    print(f"Luu {seg_csv}")

    # --- ghi video annotated ---
    if not args.no_video and frames:
        out_path = C.OUTPUTS_DIR / f"{stem}_annotated.mp4"
        h, w = frames[0].shape[:2]
        vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        per_frame = label_per_frame(segments, len(frames), fps)
        for i, fr in enumerate(frames):
            kp = kp_all[i] if i < len(kp_all) else None
            vw.write(draw_overlay(fr.copy(), kp, per_frame[i]))
        vw.release()
        print(f"Luu video -> {out_path}")


if __name__ == "__main__":
    main()
