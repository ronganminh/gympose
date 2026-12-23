"""Nhan dien pose lung (scripts/back_photos.py) tren keypoint gia lap (COCO 17 diem, x y conf)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import back_photos as bp  # noqa: E402


def _kp(back=True, face=0.0, stand=True, arms_up=False, w=100.0):
    """Nguoi dung giua anh 400 px, vai rong w px. back=True: vai trai cua nguoi o BEN TRAI anh."""
    kp = np.zeros((17, 3))
    kp[:, 2] = 0.9
    cx, sy = 200.0, 200.0
    l, r = (cx - w / 2, cx + w / 2) if back else (cx + w / 2, cx - w / 2)
    kp[5, :2], kp[6, :2] = (l, sy), (r, sy)
    hy = sy + (1.6 * w if stand else 0.2 * w)
    kp[11, :2], kp[12, :2] = (l + 10 if back else l - 10, hy), (r - 10 if back else r + 10, hy)
    ey = sy - 0.5 * w if arms_up else sy + 0.8 * w
    kp[7, :2], kp[8, :2] = (kp[5, 0], ey), (kp[6, 0], ey)
    wy = sy - 1.0 * w if arms_up else sy + 1.5 * w               # co tay theo khuyu
    kp[9, :2], kp[10, :2] = (kp[5, 0] + 0.2 * w, wy), (kp[6, 0] - 0.2 * w, wy)
    kp[[3, 4, 13, 14, 15, 16], 2] = 0.0                          # tai, goi, co chan: khong thay
    kp[[0, 1, 2], 2] = face
    return kp


def test_back_standing_detected():
    sc, info = bp.back_score(_kp(), 400)
    assert sc > 0.5 and info["swap"] > 0.3


def test_front_or_face_rejected():
    assert bp.back_score(_kp(back=False), 400) is None          # vai khong dao -> nhin thang
    assert bp.back_score(_kp(face=0.9), 400) is None            # thay mui / mat


def test_lying_and_small_rejected():
    assert bp.back_score(_kp(stand=False), 400) is None         # hit dat / nam sap
    assert bp.back_score(_kp(w=40), 400) is None                # nguoi qua nho trong khung


def test_arms_up_scores_higher():
    a, ia = bp.back_score(_kp(arms_up=True), 400)
    b, ib = bp.back_score(_kp(arms_up=False), 400)
    assert ia["arms"] == 2 and ib["arms"] == 0 and a > b


def test_moments_merge_close_frames():
    c = [{"t": 1.0, "score": 0.5}, {"t": 1.5, "score": 0.9}, {"t": 2.0, "score": 0.6}, {"t": 10.0, "score": 0.7}]
    m = bp.moments(c)
    assert [x["t"] for x in m] == [1.5, 10.0]


def test_same_pose():
    a = _kp()
    b = a.copy()
    b[:, :2] += 30                                              # chi dich chuyen -> cung tu the
    assert bp.same_pose(a, b)
    assert not bp.same_pose(a, _kp(arms_up=True))
