"""
Quet 3 thu muc NGHI/POSE/TAP -> trich dac trung moi clip -> outputs/features.csv

Cot 'group' = dinh danh nguon (TK_<account>) de tach train/test khong ro ri.
Chay:  python -m gympose.build_dataset
"""
from __future__ import annotations

import re
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")   # bo RuntimeWarning nanmean/nanmin (vo hai) cho log gon

from . import config as C
from . import pose_features as pf


def source_group(filename: str, label: str) -> str:
    """Trich dinh danh nguon tu ten file de nhom clip cung video goc.
    VD 'clips-03-06__TK_aiden_wiesner__2026...__clip_917.mp4' -> 'TK_aiden_wiesner'.
    File khong co TK_ (vd 'clip_007.mp4') -> nhom rieng theo (label+ten)."""
    m = re.search(r"(TK_[A-Za-z0-9._]+)", filename)
    if m:
        return m.group(1)
    return f"{label}__{filename}"


def main():
    C.OUTPUTS_DIR.mkdir(exist_ok=True)
    rows = []
    no_person = []
    t0 = time.time()

    for label, dirs in C.DATA_DIRS.items():
        # ho tro 1 thu muc HOAC danh sach nhieu thu muc cho moi nhan
        dirs = dirs if isinstance(dirs, (list, tuple)) else [dirs]
        clips = []
        for d in dirs:
            if Path(d).is_dir():
                clips += [(Path(d).name, c) for c in sorted(Path(d).glob("*.mp4"))]
            else:
                print(f"   (bo qua thu muc khong ton tai: {d})", flush=True)
        # loai file trong danh sach EXCLUDE (theo ten file)
        before = len(clips)
        clips = [(sd, c) for (sd, c) in clips if c.name not in getattr(C, "EXCLUDE_FILES", set())]
        skipped = before - len(clips)
        print(f"[{label}] {len(clips)} clip tu {len(dirs)} thu muc"
              + (f" (loai {skipped} file trong EXCLUDE)" if skipped else ""), flush=True)
        for i, (srcdir, clip) in enumerate(clips, 1):
            # streaming: chi giu 1 batch frame trong RAM (clip dai khong lam dung may)
            kp, fps = pf.extract_keypoints_streaming(clip, batch=16, log_every=0)
            if len(kp) < 8:
                print(f"   BO QUA (qua ngan, {len(kp)} frame): {srcdir}/{clip.name}", flush=True)
                continue
            feats = pf.clip_feature_vector(kp, fps)
            feats["label"] = label
            # group theo TK_ neu co, neu khong lay ten thu muc nguon (tranh ro ri)
            feats["group"] = source_group(clip.name, srcdir)
            feats["file"] = f"{srcdir}/{clip.name}"
            rows.append(feats)
            if feats["detect_rate"] < 0.05:
                no_person.append(f"{label}/{clip.name}")
            if i % 25 == 0 or i == len(clips):
                dt = time.time() - t0
                print(f"   {label}: {i}/{len(clips)}  ({dt:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    # dua label/group/file ve cuoi cho de doc
    meta = ["label", "group", "file"]
    cols = [c for c in df.columns if c not in meta] + meta
    df = df[cols]
    df.to_csv(C.FEATURES_CSV, index=False)

    print(f"\nLuu {C.FEATURES_CSV}  shape={df.shape}")
    print("Phan bo nhan:\n", df["label"].value_counts().to_string())
    print(f"So clip gan nhu khong co nguoi (detect_rate<0.05): {len(no_person)}")
    for x in no_person[:20]:
        print("   -", x)
    nan_cols = df.drop(columns=meta).isna().sum()
    bad = nan_cols[nan_cols > 0]
    if len(bad):
        print("CANH BAO cot co NaN:\n", bad.to_string())
    else:
        print("Khong co NaN trong cot dac trung. OK.")


if __name__ == "__main__":
    sys.exit(main())
