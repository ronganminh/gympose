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


def _rss_gb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**30
    except Exception:
        return 0.0


def _ram_note():
    """' | RAM 1.2 GB, may con 9.8/15.6 GB' de thay ro ro ri bo nho trong log; '' neu thieu psutil."""
    try:
        import psutil
        rss, vm = psutil.Process().memory_info().rss, psutil.virtual_memory()
        return f" | RAM {rss / 2**30:.1f} GB, may con {vm.available / 2**30:.1f}/{vm.total / 2**30:.1f} GB"
    except Exception:
        return ""


def extract_keypoints_streaming(path, batch=16, max_frames=None, log_every=2000):
    """Trich keypoint theo luong (KHONG giu toan bo frame trong RAM).
    Dung cho video dai. Tra (kp_seq (T,17,3), fps).
    Dat bien moi truong GYMPOSE_RAM_LIMIT_GB de chay o tien trinh con co tran RAM (CI)."""
    limit = float(os.environ.get("GYMPOSE_RAM_LIMIT_GB") or 0)
    if limit > 0:
        from .kp_worker import extract_guarded
        return extract_guarded(path, batch, max_frames, log_every, limit)
    kp, fps, _done = _stream(path, batch, max_frames, log_every)
    return kp, fps


def _stream(path, batch, max_frames, log_every, start=0, ram_limit_gb=0.0):
    """Doc tu frame `start`. Tra (kp, fps, done); done=False khi dung som vi RAM vuot tran."""
    model = get_model()
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    seq, buf, n = [], [], 0
    while n < start and cap.grab():             # bo qua phan da xu ly
        n += 1
    done = True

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
                print(f"   ...{n} frame{_ram_note()}", flush=True)
            if ram_limit_gb and n - start >= 1000 and _rss_gb() > ram_limit_gb:
                done = bool(max_frames and n >= max_frames)
                break
        if max_frames and n >= max_frames:
            break
    _flush()
    cap.release()
    return (np.asarray(seq, np.float32) if seq else np.zeros((0, 17, 3), np.float32)), float(fps), done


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


def normalized_keypoints_torso(kp):
    """(v1 - CODE CU) Chuan hoa 1 frame: doi goc ve mid-hip, chia ti le torso.
    Tra (norm_xy (17,2), torso_scale) hoac (None, None) neu thieu hong/vai."""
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


# ----------------------------------------------------------------------------
# 3b. Thang do DU PHONG khi khong thay hong (v2)
#     Thay ca 2 hong -> y nguyen v1 (goc mid_hip, thang do torso).
#     Khong thay hong -> goc mid_sho, thang do = moc nua tren x ti le (quy ve don vi torso).
#     Ti le doc tu models/scale_ratios.json (hieu chinh tu data train - PHAI khop luc train).
# ----------------------------------------------------------------------------
_SCALE_RATIOS = None
_FALLBACK_ORDER = None


def set_scale_ratios(ratios, order):
    """Dat ti le thang do (dung khi train / hieu chinh). None -> doc lai tu file."""
    global _SCALE_RATIOS, _FALLBACK_ORDER
    _SCALE_RATIOS = dict(ratios) if ratios is not None else None
    _FALLBACK_ORDER = list(order) if order is not None else None


def _load_scale_ratios():
    global _SCALE_RATIOS, _FALLBACK_ORDER
    if _SCALE_RATIOS is None:
        import json
        p = C.MODELS_DIR / "scale_ratios.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            _SCALE_RATIOS, _FALLBACK_ORDER = d.get("ratios", {}), d.get("order", [])
        else:
            _SCALE_RATIOS, _FALLBACK_ORDER = {}, []
    return _SCALE_RATIOS, _FALLBACK_ORDER


def measure_refs(kp):
    """Do cac moc nua tren tinh duoc o 1 frame (px): sho_width, upper_arm, sho_to_nose.
    Tra (dict, mid_sho) - mid_sho None neu khong thay vai."""
    out = {}
    ls, rs = _pt(kp, C.L_SHO), _pt(kp, C.R_SHO)
    mid_s = _midpoint(ls, rs)
    if mid_s is None:
        return out, None
    w = float(np.linalg.norm(rs - ls))
    if w >= 1e-3:
        out["sho_width"] = w
    arms = [float(np.linalg.norm(kp[s, :2] - kp[e, :2]))
            for s, e in ((C.L_SHO, C.L_ELB), (C.R_SHO, C.R_ELB))
            if _valid(kp[s]) and _valid(kp[e])]
    if arms:
        ua = float(np.mean(arms))
        if ua >= 1e-3:
            out["upper_arm"] = ua
    nose = _pt(kp, C.NOSE)
    if nose is not None:
        d = float(np.linalg.norm(nose - mid_s))
        if d >= 1e-3:
            out["sho_to_nose"] = d
    return out, mid_s


def scale_and_origin(kp):
    """Tra (goc_toa_do, thang_do theo don vi torso, ten_moc) hoac (None, None, None)."""
    lh, rh = _pt(kp, C.L_HIP), _pt(kp, C.R_HIP)
    ls, rs = _pt(kp, C.L_SHO), _pt(kp, C.R_SHO)
    mid_h, mid_s = _midpoint(lh, rh), _midpoint(ls, rs)
    if mid_h is not None and mid_s is not None:
        torso = float(np.linalg.norm(mid_s - mid_h))
        if torso >= 1e-3:
            return mid_h, torso, "torso"
    if mid_s is None:
        return None, None, None
    ratios, order = _load_scale_ratios()
    refs, _ = measure_refs(kp)
    for name in order:
        if name in refs and name in ratios:
            return mid_s, refs[name] * ratios[name], name
    return None, None, None


def normalized_keypoints(kp):
    """Chuan hoa 1 frame (v2): goc + thang do tu scale_and_origin().
    Frame thay ca 2 hong -> ket qua GIONG HET normalized_keypoints_torso()."""
    origin, scale, _ = scale_and_origin(kp)
    if origin is None:
        return None, None
    norm = np.full((17, 2), np.nan, dtype=np.float32)
    for i in range(17):
        if _valid(kp[i]):
            norm[i] = (kp[i, :2] - origin) / scale
    return norm, scale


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


# ----------------------------------------------------------------------------
# 4b. Dac trung NUA TREN (ub_*): khong can hong/goi -> van tinh duoc khi quay can nguoi
# ----------------------------------------------------------------------------
UB_NAMES = [
    "ub_sho_tilt",         # do nghieng duong vai (do)
    "ub_nose_dx",          # mui lech ngang so voi giua vai (don vi thang do)
    "ub_nose_dy",          # mui cao hon giua vai bao nhieu
    "ub_uarm_vert_L",      # goc canh tay tren so voi phuong thang dung (0=buong thong, 180=gio len)
    "ub_uarm_vert_R",
    "ub_farm_vert_L",      # goc cang tay so voi phuong thang dung
    "ub_farm_vert_R",
    "ub_elb_above_sho_L",  # khuyu cao hon vai (>0: khuyu gio ngang/len - tu the gong)
    "ub_elb_above_sho_R",
    "ub_wrist_out_L",      # co tay xoe ra ngoai vai theo truc x
    "ub_wrist_out_R",
    "ub_elb_sho_dist_L",   # khoang cach khuyu-vai (don vi thang do)
    "ub_elb_sho_dist_R",
    "ub_double_flex",      # ca 2 khuyu < 100 do VA ca 2 khuyu cao hon vai (double biceps)
    "ub_sho_sym",          # |y_vai_trai - y_vai_phai|
]


def _ang_vert(a, b):
    """Goc cua vector a->b so voi phuong thang dung huong xuong (0 = thang xuong, 180 = thang len)."""
    if a is None or b is None:
        return np.nan
    v = b - a
    n = np.linalg.norm(v)
    if n < 1e-6:
        return np.nan
    cos = np.clip(v[1] / n, -1.0, 1.0)    # y tang xuong duoi
    return float(np.degrees(np.arccos(cos)))


def ub_features_frame(kp) -> np.ndarray:
    out = np.full(len(UB_NAMES), np.nan, dtype=np.float32)
    origin, scale, _ = scale_and_origin(kp)
    if origin is None:
        return out
    ls, rs = _pt(kp, C.L_SHO), _pt(kp, C.R_SHO)
    if ls is None or rs is None:
        return out
    ls, rs = (ls - origin) / scale, (rs - origin) / scale
    mid_s = (ls + rs) / 2

    def q(i):
        p = _pt(kp, i)
        return None if p is None else (p - origin) / scale

    nose, le, re_, lw, rw = q(C.NOSE), q(C.L_ELB), q(C.R_ELB), q(C.L_WRI), q(C.R_WRI)
    d = rs - ls
    out[0] = float(np.degrees(np.arctan2(abs(d[1]), abs(d[0]) + 1e-6)))
    if nose is not None:
        out[1] = float(nose[0] - mid_s[0])
        out[2] = float(mid_s[1] - nose[1])
    out[3] = _ang_vert(ls, le)
    out[4] = _ang_vert(rs, re_)
    out[5] = _ang_vert(le, lw)
    out[6] = _ang_vert(re_, rw)
    if le is not None:
        out[7] = float(ls[1] - le[1])
        out[11] = float(np.linalg.norm(le - ls))
    if re_ is not None:
        out[8] = float(rs[1] - re_[1])
        out[12] = float(np.linalg.norm(re_ - rs))
    if lw is not None:
        out[9] = float(abs(lw[0] - ls[0]))
    if rw is not None:
        out[10] = float(abs(rw[0] - rs[0]))
    eL, eR = _angle(ls, le, lw), _angle(rs, re_, rw)
    if not np.isnan(eL) and not np.isnan(eR) and le is not None and re_ is not None:
        out[13] = float(eL < 100 and eR < 100 and out[7] > 0 and out[8] > 0)
    out[14] = float(abs(ls[1] - rs[1]))
    return out


def _extended_features(kp_seq, feats):
    """Cot v2: thang do dang dung + do tin cay keypoint + ub_* (gop mean/std/min/max/med/valid)."""
    T = max(1, len(kp_seq))
    refs = [scale_and_origin(k)[2] for k in kp_seq]
    hip2 = [1.0 if (_valid(k[C.L_HIP]) and _valid(k[C.R_HIP])) else 0.0 for k in kp_seq]
    feats["scale_torso_frac"] = refs.count("torso") / T
    feats["scale_fallback_frac"] = sum(1 for r in refs if r and r != "torso") / T
    feats["hip_visible_rate"] = float(np.mean(hip2)) if len(kp_seq) else 0.0

    arr = (np.stack([ub_features_frame(k) for k in kp_seq], axis=0) if len(kp_seq)
           else np.full((1, len(UB_NAMES)), np.nan))
    for i, n in enumerate(UB_NAMES):
        _agg(arr[:, i], n, feats)
    conf = np.asarray(kp_seq)[:, :, 2] if len(kp_seq) else np.zeros((1, 17))
    feats["kpconf_sho"] = float(conf[:, [C.L_SHO, C.R_SHO]].mean())
    feats["kpconf_hip"] = float(conf[:, [C.L_HIP, C.R_HIP]].mean())
    feats["kpconf_knee"] = float(conf[:, [C.L_KNE, C.R_KNE]].mean())
    feats["kpconf_wrist"] = float(conf[:, [C.L_WRI, C.R_WRI]].mean())
    feats["person_rate"] = float((conf.sum(axis=1) > 0).mean())


def clip_feature_vector(kp_seq, fps, extended=True) -> dict:
    """kp_seq: (T,17,3) -> dict {ten_cot: gia_tri} (thu tu co dinh).
    extended=True: them cac cot v2 (scale_*, hip_visible_rate, ub_*, kpconf_*, person_rate).
    Model chon cot theo ten (feature_cols trong file joblib) nen them cot khong anh huong model cu."""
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
    if extended:
        _extended_features(kp_seq, feats)
    return feats


# ----------------------------------------------------------------------------
# 5. Do tin cay keypoint cua 1 cua so -> quyet dinh KHONG_RO khi suy dien
# ----------------------------------------------------------------------------
def window_quality(kp_seq) -> dict:
    """jitter: median ti le thay doi thang do giua 2 frame lien tiep (keypoint nhieu -> lon),
    sho_conf: conf vai trung binh, detect: ti le frame chuan hoa duoc."""
    scales, refs = [], []
    for k in kp_seq:
        _, sc, ref = scale_and_origin(k)
        scales.append(sc)
        refs.append(ref)
    j = [abs(scales[t] - scales[t - 1]) / scales[t - 1]
         for t in range(1, len(kp_seq)) if refs[t] is not None and refs[t - 1] is not None]
    conf = np.asarray(kp_seq)[:, :, 2] if len(kp_seq) else np.zeros((1, 17), np.float32)
    return {
        "jitter": float(np.median(j)) if j else 1.0,
        "sho_conf": float(conf[:, [C.L_SHO, C.R_SHO]].mean()),
        "detect": float(np.mean([r is not None for r in refs])) if len(kp_seq) else 0.0,
    }


def is_unreliable(q: dict) -> bool:
    """True neu cua so nen gan KHONG_RO (nguong trong config)."""
    return (q["jitter"] > C.UNRELIABLE_JITTER
            or q["sho_conf"] < C.UNRELIABLE_SHO_CONF
            or q["detect"] < C.UNRELIABLE_DETECT)


def feature_columns(fps_ref=24.0) -> list[str]:
    """Tra danh sach ten cot dac trung (de dam bao thu tu khop train/infer)."""
    dummy = np.zeros((2, 17, 3), np.float32)
    return list(clip_feature_vector(dummy, fps_ref).keys())
