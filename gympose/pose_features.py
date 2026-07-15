"""
Module COT LOI - dung chung cho ca train va infer.

Trich keypoint bang YOLOv8n-pose, chuan hoa, va tinh vector dac trung
co dinh (tinh + dong) cho moi clip / moi cua so truot.

Quan trong: train va infer PHAI goi cung cac ham o day de tranh train/serve skew.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import cv2

from . import config as C


def stage_local(src):
    """Neu OpenCV doc truc tiep that bai (hay gap khi video nam tren Google Drive
    mount /content/drive - FUSE tra du lieu tung phan -> loi 'partial file' / NAL),
    copy ra file tam tren o local roi tra ve de doc/cat on dinh.
    Tra (path_de_dung, is_temp). Nho xoa file tam khi xong neu is_temp=True."""
    s = str(src)
    cap = cv2.VideoCapture(s)
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    if ok:
        return Path(s), False
    fd, tmp = tempfile.mkstemp(suffix=(os.path.splitext(s)[1] or ".mp4"))
    os.close(fd)
    shutil.copy(s, tmp)
    return Path(tmp), True

# ----------------------------------------------------------------------------
# 1. YOLO model (lazy singleton)
# ----------------------------------------------------------------------------
_MODEL = None


def get_model():
    global _MODEL
    if _MODEL is None:
        from ultralytics import YOLO
        # ultralytics tu tai weight neu chua co; luu vao thu muc models/
        weights = str(C.YOLO_WEIGHTS) if C.YOLO_WEIGHTS.exists() else "yolov8n-pose.pt"
        _MODEL = YOLO(weights)
    return _MODEL


# ----------------------------------------------------------------------------
# 2. Trich keypoint
# ----------------------------------------------------------------------------
def _primary_person(result) -> np.ndarray | None:
    """Chon nguoi chinh trong 1 frame -> (17,3) [x,y,conf], hoac None."""
    if result.keypoints is None or result.boxes is None or len(result.boxes) == 0:
        return None
    box_conf = result.boxes.conf.cpu().numpy()
    kps = result.keypoints.data.cpu().numpy()  # (n,17,3)
    if kps.shape[0] == 0:
        return None
    # uu tien box conf cao; loc nguong
    order = np.argsort(-box_conf)
    for idx in order:
        if box_conf[idx] >= C.PERSON_CONF_MIN:
            return kps[idx]
    return None  # khong co nguoi du tin cay


def extract_keypoints_from_frames(frames, batch=16) -> np.ndarray:
    """frames: list anh BGR -> mang (T,17,3). Frame missing -> conf=0."""
    model = get_model()
    seq = []
    for i in range(0, len(frames), batch):
        chunk = frames[i:i + batch]
        results = model.predict(chunk, imgsz=C.YOLO_IMGSZ, verbose=False,
                                 conf=C.PERSON_CONF_MIN)
        for r in results:
            kp = _primary_person(r)
            if kp is None:
                kp = np.zeros((17, 3), dtype=np.float32)
            seq.append(kp.astype(np.float32))
    return np.asarray(seq, dtype=np.float32) if seq else np.zeros((0, 17, 3), np.float32)


def read_video_frames(path, max_frames=None):
    """Doc toan bo frame BGR cua 1 video. Tra (frames, fps)."""
    local, is_temp = stage_local(path)
    try:
        cap = cv2.VideoCapture(str(local))
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
            if max_frames and len(frames) >= max_frames:
                break
        cap.release()
    finally:
        if is_temp:
            try:
                os.remove(local)
            except OSError:
                pass
    return frames, float(fps)


def extract_keypoints_from_video(path):
    frames, fps = read_video_frames(path)
    return extract_keypoints_from_frames(frames), fps


def extract_keypoints_streaming(path, batch=16, max_frames=None, log_every=2000):
    """Trich keypoint theo luong (KHONG giu toan bo frame trong RAM).
    Dung cho video dai. Tra (kp_seq (T,17,3), fps)."""
    model = get_model()
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    seq, buf, n = [], [], 0

    def _flush():
        if not buf:
            return
        results = model.predict(buf, imgsz=C.YOLO_IMGSZ, verbose=False,
                                conf=C.PERSON_CONF_MIN)
        for r in results:
            kp = _primary_person(r)
            seq.append(np.zeros((17, 3), np.float32) if kp is None else kp.astype(np.float32))
        buf.clear()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        buf.append(frame)
        n += 1
        if len(buf) >= batch:
            _flush()
            if log_every and n % log_every < batch:
                print(f"   ...{n} frame", flush=True)
        if max_frames and n >= max_frames:
            break
    _flush()
    cap.release()
    return (np.asarray(seq, np.float32) if seq else np.zeros((0, 17, 3), np.float32)), float(fps)


# ----------------------------------------------------------------------------
# 3. Chuan hoa + dac trung tinh moi frame
# ----------------------------------------------------------------------------
def _valid(kp_row):
    """kp_row: (3,) -> True neu keypoint dang tin cay."""
    return kp_row[2] >= C.KP_CONF_MIN


def _pt(kp, i):
    """Tra (x,y) neu hop le, else None."""
    return kp[i, :2] if _valid(kp[i]) else None


def _midpoint(a, b):
    if a is None or b is None:
        return None
    return (a + b) / 2.0


def _angle(a, b, c):
    """Goc tai b tao boi a-b-c (do). None neu thieu diem."""
    if a is None or b is None or c is None:
        return np.nan
    v1, v2 = a - b, c - b
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return np.nan
    cos = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


# Ten cac dac trung tinh moi frame (thu tu co dinh).
# Chi APPEND cuoi danh sach de khong xao tron thu tu cu.
STATIC_NAMES = [
    "elbow_L", "elbow_R", "shoulder_L", "shoulder_R",
    "hip_L", "hip_R", "knee_L", "knee_R",
    "wrist_above_sho_L", "wrist_above_sho_R",
    "wrist_above_head_L", "wrist_above_head_R",
    "hand_head_L", "hand_head_R",
    "hands_dist", "arm_ext_L", "arm_ext_R",
    # --- dac trung tu the tao dang (POSE) ---
    "sho_width", "wrist_span_x", "elbow_out_L", "elbow_out_R",
    "wrist_hip_L", "wrist_hip_R", "wristY_asym", "elbow_sym",
    "hands_above_head_both",
]


def normalized_keypoints(kp):
    """Chuan hoa 1 frame: doi goc ve mid-hip, chia ti le torso.
    Tra (norm_xy (17,2), torso_scale) hoac (None, None) neu frame khong dung."""
    l_hip, r_hip = _pt(kp, C.L_HIP), _pt(kp, C.R_HIP)
    l_sho, r_sho = _pt(kp, C.L_SHO), _pt(kp, C.R_SHO)
    mid_hip = _midpoint(l_hip, r_hip)
    mid_sho = _midpoint(l_sho, r_sho)
    if mid_hip is None or mid_sho is None:
        return None, None
    torso = np.linalg.norm(mid_sho - mid_hip)
    if torso < 1e-3:
        return None, None
    norm = np.full((17, 2), np.nan, dtype=np.float32)
    for i in range(17):
        if _valid(kp[i]):
            norm[i] = (kp[i, :2] - mid_hip) / torso
    return norm, torso


def static_features_frame(kp) -> np.ndarray:
    """Tra vector dac trung tinh (len = len(STATIC_NAMES)) cho 1 frame.
    NaN neu khong tinh duoc."""
    out = np.full(len(STATIC_NAMES), np.nan, dtype=np.float32)
    norm, torso = normalized_keypoints(kp)
    if norm is None:
        return out

    def p(i):
        v = norm[i]
        return None if np.isnan(v).any() else v

    nose = p(C.NOSE)
    l_sho, r_sho = p(C.L_SHO), p(C.R_SHO)
    l_elb, r_elb = p(C.L_ELB), p(C.R_ELB)
    l_wri, r_wri = p(C.L_WRI), p(C.R_WRI)
    l_hip, r_hip = p(C.L_HIP), p(C.R_HIP)
    l_kne, r_kne = p(C.L_KNE), p(C.R_KNE)
    l_ank, r_ank = p(C.L_ANK), p(C.R_ANK)

    out[0] = _angle(l_sho, l_elb, l_wri)   # elbow_L
    out[1] = _angle(r_sho, r_elb, r_wri)   # elbow_R
    out[2] = _angle(l_elb, l_sho, l_hip)   # shoulder_L
    out[3] = _angle(r_elb, r_sho, r_hip)   # shoulder_R
    out[4] = _angle(l_sho, l_hip, l_kne)   # hip_L
    out[5] = _angle(r_sho, r_hip, r_kne)   # hip_R
    out[6] = _angle(l_hip, l_kne, l_ank)   # knee_L
    out[7] = _angle(r_hip, r_kne, r_ank)   # knee_R

    # y tang xuong duoi -> "cao" = y nho. wrist_above = sho_y - wri_y (>0: tay cao hon vai)
    if l_sho is not None and l_wri is not None:
        out[8] = l_sho[1] - l_wri[1]
    if r_sho is not None and r_wri is not None:
        out[9] = r_sho[1] - r_wri[1]
    if nose is not None and l_wri is not None:
        out[10] = nose[1] - l_wri[1]
        out[12] = float(np.linalg.norm(l_wri - nose))
    if nose is not None and r_wri is not None:
        out[11] = nose[1] - r_wri[1]
        out[13] = float(np.linalg.norm(r_wri - nose))
    if l_wri is not None and r_wri is not None:
        out[14] = float(np.linalg.norm(l_wri - r_wri))
    if l_sho is not None and l_wri is not None:
        out[15] = float(np.linalg.norm(l_wri - l_sho))
    if r_sho is not None and r_wri is not None:
        out[16] = float(np.linalg.norm(r_wri - r_sho))

    # --- dac trung tu the tao dang (POSE), index 17..25 ---
    if l_sho is not None and r_sho is not None:
        out[17] = float(abs(l_sho[0] - r_sho[0]))           # sho_width (chinh dien)
    if l_wri is not None and r_wri is not None:
        out[18] = float(abs(l_wri[0] - r_wri[0]))           # wrist_span_x (dang tay rong)
    if l_elb is not None and l_sho is not None:
        out[19] = float(abs(l_elb[0] - l_sho[0]))           # elbow_out_L (khuyu xoe ngang)
    if r_elb is not None and r_sho is not None:
        out[20] = float(abs(r_elb[0] - r_sho[0]))           # elbow_out_R
    if l_wri is not None and l_hip is not None:
        out[21] = float(np.linalg.norm(l_wri - l_hip))      # wrist_hip_L (chong hong -> nho)
    if r_wri is not None and r_hip is not None:
        out[22] = float(np.linalg.norm(r_wri - r_hip))      # wrist_hip_R
    if not np.isnan(out[8]) and not np.isnan(out[9]):
        out[23] = float(abs(out[8] - out[9]))               # wristY_asym (le trai-phai)
    if not np.isnan(out[0]) and not np.isnan(out[1]):
        out[24] = float(abs(out[0] - out[1]))               # elbow_sym (|elbowL-elbowR|)
    if not np.isnan(out[10]) and not np.isnan(out[11]):
        out[25] = float(min(out[10], out[11]))              # hands_above_head_both
    return out


# ----------------------------------------------------------------------------
# 4. Gop cap clip -> vector dac trung co dinh
# ----------------------------------------------------------------------------
def _agg(signal, prefix, feats):
    """Gop 1 tin hieu thoi gian -> mean/std/min/max/median (bo qua NaN)."""
    s = np.asarray(signal, dtype=np.float64)
    valid = s[~np.isnan(s)]
    if valid.size == 0:
        for k in ("mean", "std", "min", "max", "med"):
            feats[f"{prefix}_{k}"] = 0.0
        feats[f"{prefix}_valid"] = 0.0
        return
    feats[f"{prefix}_mean"] = float(np.mean(valid))
    feats[f"{prefix}_std"] = float(np.std(valid))
    feats[f"{prefix}_min"] = float(np.min(valid))
    feats[f"{prefix}_max"] = float(np.max(valid))
    feats[f"{prefix}_med"] = float(np.median(valid))
    feats[f"{prefix}_valid"] = float(valid.size / s.size)


def _normalized_series(kp_seq):
    """Tra mang (T,17,2) toa do da chuan hoa (NaN neu thieu) + mask frame hop le."""
    T = len(kp_seq)
    norm = np.full((T, 17, 2), np.nan, dtype=np.float32)
    ok = np.zeros(T, dtype=bool)
    for t in range(T):
        n, _ = normalized_keypoints(kp_seq[t])
        if n is not None:
            norm[t] = n
            ok[t] = True
    return norm, ok


def _motion_features(norm, ok, fps, feats):
    """Dac trung dong: van toc khop + chu ky (reps) tu tin hieu co tay."""
    T = norm.shape[0]
    # --- van toc cac khop (chuan hoa) giua cac frame lien tiep hop le ---
    upper = [C.L_WRI, C.R_WRI, C.L_ELB, C.R_ELB]
    speeds = []
    wrist_y = np.full(T, np.nan, dtype=np.float32)  # tin hieu doc co tay (trung binh L,R)
    for t in range(T):
        ys = [norm[t, j, 1] for j in (C.L_WRI, C.R_WRI) if not np.isnan(norm[t, j, 1])]
        if ys:
            wrist_y[t] = np.mean(ys)
    for t in range(1, T):
        if ok[t] and ok[t - 1]:
            d = []
            for j in upper:
                if not np.isnan(norm[t, j]).any() and not np.isnan(norm[t - 1, j]).any():
                    d.append(np.linalg.norm(norm[t, j] - norm[t - 1, j]))
            if d:
                speeds.append(np.mean(d))
    speeds = np.asarray(speeds, dtype=np.float64) if speeds else np.array([0.0])
    feats["speed_mean"] = float(np.mean(speeds))
    feats["speed_std"] = float(np.std(speeds))
    feats["speed_max"] = float(np.max(speeds))
    feats["speed_p90"] = float(np.percentile(speeds, 90))

    # --- chu ky (reps): FFT tren tin hieu doc co tay sau khi noi suy + detrend ---
    sig = _interp_nan(wrist_y)
    feats["rep_peak_power"] = 0.0
    feats["rep_peak_freq"] = 0.0
    feats["rep_count_est"] = 0.0
    feats["wristY_range"] = 0.0
    if sig is not None and sig.size >= 8:
        sig = sig - np.mean(sig)
        feats["wristY_range"] = float(np.max(sig) - np.min(sig))
        # FFT
        spec = np.abs(np.fft.rfft(sig * np.hanning(sig.size)))
        freqs = np.fft.rfftfreq(sig.size, d=1.0 / max(fps, 1e-3))
        if spec.size > 1:
            spec[0] = 0.0  # bo DC
            k = int(np.argmax(spec))
            total = float(np.sum(spec) + 1e-9)
            feats["rep_peak_power"] = float(spec[k] / total)   # ti le nang luong dinh
            feats["rep_peak_freq"] = float(freqs[k])           # Hz
            feats["rep_count_est"] = float(freqs[k] * (T / max(fps, 1e-3)))

    # --- ti le frame phat hien duoc nguoi ---
    feats["detect_rate"] = float(np.mean(ok)) if T > 0 else 0.0


def _pose_dynamics(static, norm, ok, fps, feats):
    """Dac trung 'giu tu the / tinh-dong' ket hop tu the tay voi muc tinh/dong.
    static: (T, len(STATIC_NAMES)) da tinh san. Tai dung de khoi tinh lai goc."""
    T = norm.shape[0]
    upper = [C.L_WRI, C.R_WRI, C.L_ELB, C.R_ELB]

    # toc do moi frame (so voi frame truoc), NaN neu khong tinh duoc
    speed = np.full(T, np.nan, dtype=np.float64)
    for t in range(1, T):
        if ok[t] and ok[t - 1]:
            d = [np.linalg.norm(norm[t, j] - norm[t - 1, j])
                 for j in upper
                 if not np.isnan(norm[t, j]).any() and not np.isnan(norm[t - 1, j]).any()]
            if d:
                speed[t] = float(np.mean(d))

    # tu the moi frame (gop trai-phai)
    wrist_above = np.nanmean(static[:, [8, 9]], axis=1)     # >0: tay tren vai
    elbow_min = np.nanmin(static[:, [0, 1]], axis=1)        # goc khuyu nho nhat
    wrist_hip_min = np.nanmin(static[:, [21, 22]], axis=1)  # tay gan hong nhat

    evalmask = ok & ~np.isnan(speed)
    denom = max(1, int(evalmask.sum()))
    still = speed < C.SPEED_STILL                          # NaN -> False

    arm_up = wrist_above > 0
    flexed = elbow_min < C.ELBOW_FLEX_DEG
    arms_down = wrist_above < 0
    near_hip = wrist_hip_min < 0.5                         # trong vong nua than tu hong

    def _ratio(mask):
        return float(np.sum(mask & evalmask) / denom)

    feats["held_armup_ratio"] = _ratio(arm_up & still)
    feats["flex_steady_ratio"] = _ratio(flexed & still)
    feats["arms_down_relax_ratio"] = _ratio(arms_down & near_hip & still)
    feats["motion_duty"] = _ratio(speed > C.SPEED_STILL)

    # doan lien tuc "dung yen" dai nhat (giay)
    longest = cur = 0
    for t in range(T):
        if evalmask[t] and still[t]:
            cur += 1
            longest = max(longest, cur)
        else:
            cur = 0
    feats["longest_still_sec"] = float(longest / max(fps, 1e-3))


def _interp_nan(sig):
    """Noi suy tuyen tinh cac NaN trong 1D. None neu toan NaN."""
    sig = np.asarray(sig, dtype=np.float64)
    mask = ~np.isnan(sig)
    if mask.sum() < 2:
        return None
    idx = np.arange(sig.size)
    return np.interp(idx, idx[mask], sig[mask])


def clip_feature_vector(kp_seq, fps) -> dict:
    """kp_seq: (T,17,3) -> dict {ten_cot: gia_tri} (thu tu co dinh)."""
    feats: dict[str, float] = {}
    T = len(kp_seq)
    if T == 0:
        # clip rong -> tat ca 0 (van giu dung tap cot nho goi voi 1 frame gia)
        kp_seq = np.zeros((1, 17, 3), np.float32)
        T = 1

    # dac trung tinh theo thoi gian
    static = np.stack([static_features_frame(kp_seq[t]) for t in range(T)], axis=0)
    for i, name in enumerate(STATIC_NAMES):
        _agg(static[:, i], name, feats)

    # dac trung dong
    norm, ok = _normalized_series(kp_seq)
    _motion_features(norm, ok, fps, feats)

    # dac trung 'giu tu the / tinh-dong' (tach POSE)
    _pose_dynamics(static, norm, ok, fps, feats)

    feats["n_frames"] = float(T)
    return feats


def feature_columns(fps_ref=24.0) -> list[str]:
    """Tra danh sach ten cot dac trung (de dam bao thu tu khop train/infer)."""
    dummy = np.zeros((2, 17, 3), np.float32)
    return list(clip_feature_vector(dummy, fps_ref).keys())
