"""Trich keypoint trong TIEN TRINH CON, tu khoi dong lai khi RAM phinh.

Tren may Linux cua GitHub, YOLO/torch thinh thoang ro RAM (~0.24 MB/frame, co video len
14 GB roi may bi tat - exit 143). Doi phien ban khong het han, nen gioi han RAM: worker vuot
nguong -> luu ket qua, thoat (tra het RAM), worker moi chay tiep dung frame dang do.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def extract_guarded(path, batch, max_frames, log_every, ram_limit_gb):
    """Giong pose_features.extract_keypoints_streaming -> (kp_seq, fps), RAM co tran."""
    parts, start, fps = [], 0, 24.0
    with tempfile.TemporaryDirectory(prefix="gympose_kp_") as td:
        while True:
            out = Path(td) / f"part{len(parts)}.npz"
            r = subprocess.run([sys.executable, "-m", "gympose.kp_worker", str(path), str(out), str(start),
                                str(batch), str(max_frames or 0), str(log_every), str(ram_limit_gb)],
                               cwd=Path(__file__).resolve().parents[1])
            if r.returncode or not out.exists():
                raise RuntimeError(f"kp_worker loi (exit {r.returncode}) tu frame {start}: {path}")
            with np.load(out) as z:
                kp, fps, done = z["kp"], float(z["fps"]), bool(z["done"])
            parts.append(kp)
            start += len(kp)
            if done:
                return np.concatenate(parts), fps
            print(f"   [RAM > {ram_limit_gb:g} GB] khoi dong lai bo nhan dien, chay tiep tu frame {start}", flush=True)


def main():
    from . import pose_features as pf
    path, out, start, batch, max_frames, log_every, limit = sys.argv[1:8]
    kp, fps, done = pf._stream(path, int(batch), int(max_frames) or None, int(log_every),
                               start=int(start), ram_limit_gb=float(limit))
    np.savez(out, kp=kp, fps=fps, done=done)


if __name__ == "__main__":
    main()
