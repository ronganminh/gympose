"""Coi ao hay mac ao: ti le diem anh mau da trong vung NGUC-BUNG (khoanh bang khop vai + hong).

Do tren anh that (2026-12-25): coi tran 0.71-1.00, ao kin (ao do, ao khoac) 0.00-0.03.
Ao ba lo keo len khoe bung ~0.7-0.9 (thay co -> tinh la coi). Yeu: ao mau da/be, den tim/do,
nguoi khac dung sat (do nham nguoi).
"""
from __future__ import annotations

import numpy as np

SKIN_MIN = 0.4               # < nguong -> mac ao (pose khong thay co)
_LO, _HI = (40, 135, 85), (255, 180, 135)   # YCrCb da nguoi (Y, Cr, Cb)


def skin_ratio(img, kp) -> float | None:
    """img BGR, kp (17,3) [x,y,conf] cung he toa do -> ti le da 0..1, None neu khong do duoc."""
    import cv2
    if img is None or kp is None or kp[5, 2] < 0.4 or kp[6, 2] < 0.4:
        return None
    sh = kp[[5, 6], :2].astype(float)
    sw = float(np.linalg.norm(sh[0] - sh[1]))
    if sw < 8:
        return None
    top = sh[:, 1].mean() + 0.15 * sw               # duoi xuong don mot chut (bo co, vai)
    if kp[11, 2] > 0.3 and kp[12, 2] > 0.3:
        bot = float(kp[[11, 12], 1].mean())
    else:
        bot = top + 1.3 * sw                        # khong thay hong: lay ~ chieu dai than
    x0, x1 = sorted(sh[:, 0])
    if x1 - x0 < 0.5 * sw:                          # dung nghieng han: lay quanh giua vai
        cx = (x0 + x1) / 2
        x0, x1 = cx - 0.35 * sw, cx + 0.35 * sw
    else:
        x0, x1 = x0 + 0.15 * sw, x1 - 0.15 * sw     # bo canh tay
    H, W = img.shape[:2]
    y0, y1 = int(max(0, top)), int(min(H, bot))
    x0, x1 = int(max(0, x0)), int(min(W, x1))
    if y1 - y0 < 6 or x1 - x0 < 6:
        return None
    roi = img[y0:y1, x0:x1]
    m = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb), _LO, _HI)
    return float(m.mean() / 255.0)


def is_shirt(img, kp, thr: float = SKIN_MIN) -> bool:
    """True chi khi DO DUOC va ro rang mac ao (khong do duoc -> False, khong loai)."""
    r = skin_ratio(img, kp)
    return r is not None and r < thr


def clip_skin(path: str, model, n: int = 6) -> float | None:
    """Trung vi ti le da cua n frame rai deu trong clip (None neu < 3 frame do duoc)."""
    import cv2
    from gympose import pose_features as pf
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames = []
    for i in range(n):
        if total > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * (i + 0.5) / n))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    cap.release()
    if not frames:
        return None
    vals = []
    for f, r in zip(frames, model.predict(frames, imgsz=640, verbose=False)):
        v = skin_ratio(f, pf._primary_person(r))
        if v is not None:
            vals.append(v)
    return float(np.median(vals)) if len(vals) >= 3 else None
