"""Trich 1-3 frame dai dien / scene (seek, khong doc ca video vao RAM) + chi so hinh anh:
do sang, do tuong phan, do net (Laplacian), chuyen dong (sai khac 2 frame gan nhau), dHash (chong trung),
vi tri chu the uoc luong (trong tam nang luong canh) de crop 9:16 khong mat chu the."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .scene_detector import Scene


def dhash(gray: np.ndarray, size: int = 8) -> str:
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return f"{v:016x}"


def _read_at(cap: cv2.VideoCapture, t: float) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000.0)
    ok, fr = cap.read()
    return fr if ok and fr is not None and fr.size else None


def _apply_crop(fr: np.ndarray, crop_frac: tuple[float, float, float, float] | None) -> np.ndarray:
    if not crop_frac:
        return fr
    h, w = fr.shape[:2]
    x0, y0, cw, ch = crop_frac
    x, y = int(x0 * w), int(y0 * h)
    return fr[y:y + max(2, int(ch * h)), x:x + max(2, int(cw * w))]


def _subject_x(gray: np.ndarray) -> float:
    """Trong tam theo chieu ngang cua nang luong canh (Sobel) - uoc luong vi tri chu the, 0..1."""
    small = cv2.resize(gray, (160, max(2, int(160 * gray.shape[0] / gray.shape[1]))))
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    col = np.sqrt(gx ** 2 + gy ** 2).sum(axis=0)
    if col.sum() <= 1e-6:
        return 0.5
    xs = np.arange(len(col)) / max(1, len(col) - 1)
    return float((col * xs).sum() / col.sum())


def resize_max(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def extract_for_scenes(video: Path, scenes: list[Scene], out_dir: Path, frames_per_scene: int,
                       image_max_side: int, crop_frac: tuple[float, float, float, float] | None = None) -> None:
    """Ghi metrics + duong dan frame vao scene.metrics. Bo qua scene da co skip_reason."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    try:
        for sc in scenes:
            if sc.skip_reason:
                continue
            k = max(1, min(3, frames_per_scene))
            d = sc.duration
            # 2 frame sat nhau (0.2s) o giua scene de do chuyen dong
            mid = sc.start + d / 2
            a, b = _read_at(cap, mid - 0.1), _read_at(cap, mid + 0.1)
            motion = 0.0
            if a is not None and b is not None:
                ga = cv2.cvtColor(resize_max(_apply_crop(a, crop_frac), 320), cv2.COLOR_BGR2GRAY)
                gb = cv2.cvtColor(resize_max(_apply_crop(b, crop_frac), 320), cv2.COLOR_BGR2GRAY)
                if ga.shape == gb.shape:
                    motion = float(cv2.absdiff(ga, gb).mean() / 255.0)
            if motion > 0.08 and k < 3:          # canh phuc tap / nhieu chuyen dong -> them 1 frame
                k += 1
            times = [sc.start + d * (i + 1) / (k + 1) for i in range(k)]
            paths, briers, stds, sharps, hashes, subj = [], [], [], [], [], []
            for i, t in enumerate(times):
                fr = _read_at(cap, t)
                if fr is None:
                    continue
                fr = _apply_crop(fr, crop_frac)
                gray = cv2.cvtColor(resize_max(fr, 360), cv2.COLOR_BGR2GRAY)
                briers.append(float(gray.mean()))
                stds.append(float(gray.std()))
                sharps.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
                hashes.append(dhash(gray))
                subj.append(_subject_x(gray))
                p = out_dir / f"{sc.scene_id}_{i}.jpg"
                cv2.imwrite(str(p), resize_max(fr, image_max_side), [cv2.IMWRITE_JPEG_QUALITY, 85])
                paths.append(str(p))
                del fr
            sc.metrics = {
                "frames": paths,
                "frames_ok": len(paths),
                "brightness": round(float(np.mean(briers)), 2) if briers else 0.0,
                "std": round(float(np.mean(stds)), 2) if stds else 0.0,
                "sharpness": round(float(np.median(sharps)), 2) if sharps else 0.0,
                "motion": round(motion, 4),
                "dhash": hashes[len(hashes) // 2] if hashes else None,
                "subject_x": round(float(np.median(subj)), 3) if subj else 0.5,
            }
    finally:
        cap.release()


def heuristic_quality(m: dict) -> float:
    """Diem chat luong 0-10 tu chi so (dung cho xep hang + fallback khi khong co AI)."""
    if not m or not m.get("frames_ok"):
        return 0.0
    sharp = min(1.0, (m.get("sharpness", 0) / 300.0) ** 0.5)
    b = m.get("brightness", 0)
    expo = 1.0 - min(1.0, abs(b - 125) / 125)
    contrast = min(1.0, m.get("std", 0) / 60.0)
    return round(10 * (0.5 * sharp + 0.3 * expo + 0.2 * contrast), 2)
