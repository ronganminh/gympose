"""
Chon frame DEP NHAT trong clip roi xuat ra anh (phong to + lam net).

Dung cho clip POSE cat ra tu segment_video: moi clip -> N anh tot nhat, de dang.

Cham diem 7 tieu chi roi cong co trong so (xem WEIGHTS):
  net    - variance of Laplacian TRONG VUNG NGUOI (do ca khung thi nen nhieu chi
           tiet se lan, chon ra frame net NEN ma mo NGUOI)
  mat    - conf mui + 2 mat -> dang huong may anh
  kp     - ti le keypoint nhin thay -> nguoi khong bi cat khoi khung
  yen    - van toc keypoint giua 2 frame (chuan hoa theo chieu cao box, KHONG can
           hong) -> tranh frame nhoe do rung
  khung  - nguoi chiem khung va o giua
  sang   - khong chay sang / khong toi den
  can    - |elbow_L - elbow_R|

CHAN THEO THOI GIAN: 2 anh phai cach nhau >= --min-gap giay. Khong chan thi top-3
hay ra 3 frame cach nhau 0.16s - cung mot tam anh.

LOAI THANG theo --muc (khong phai diem cong, vi diem khong du suc chan):
  toan_than  dung + cao >= 45% khung + 2 hong + 2 goi
  co_hong    dung + cao >= 45% khung + 2 hong
  nua_tren   dung + cao >= 45% khung            (mac dinh)
  bat_ky     khong loc
Clip khong co frame nao dat -> TU HA BAC, va anh do duoc them hau to _<muc> vao ten.
Dieu kien "dung" loai duoc anh nguoi NAM day ta / tap bung tren ghe - loai anh truoc
day van lot vi chi doi thay 2 vai + 2 khuyu tay.

CAN BIET: "dep" la phan xet cua con nguoi, o day chi toi uu duoc dai luong DO DUOC.
Tren video doc quay can, 3 tieu chi net/yen/can la quyet dinh; mat/kp/sang gan nhu
hang so nen chi dong vai phanh cho video khac. Rieng 'mat' KHONG biet mat co bi
sticker hay khau trang che hay khong - no chi do conf keypoint mui/mat.

Chay:
  python -m gympose.pick_photos --dir outputs                    # moi segments_*/POSE
  python -m gympose.pick_photos --pose-dir outputs/segments_X/POSE
  python -m gympose.pick_photos --clip mot_clip.mp4 --top 5
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np

warnings.filterwarnings("ignore")

from . import config as C
from . import pose_features as pf

WEIGHTS = {"sharp": 0.30, "face": 0.20, "kp": 0.15, "still": 0.15,
           "frame": 0.10, "expo": 0.05, "sym": 0.05}
EDGE_SKIP = 0.08        # bo 8% frame dau/cuoi clip (doan chuyen tiep)
EDGE_PENALTY = 0.85

# --- Dieu kien LOAI THANG (khong phai diem cong) ---
# Diem so khong du suc chan: 'frame' chi co trong so 0.10 nen frame nguoi nam
# day ta van thang neu no net. Do tren 117 anh that:
#     2 vai + 2 khuyu           91% dat   <- qua long, nguoi NAM cung dat
#   + nguoi DUNG                74%
#   + cao >= 45% khung          68%
#   + thay 2 hong               50%
#   + thay 2 goi (toan than)    19%
MIN_FILL = 0.45         # nguoi phai cao >= 45% chieu cao khung
MUC_BAC = ("toan_than", "co_hong", "nua_tren", "bat_ky")   # chat -> long


def _dat_muc(r, muc):
    if muc == "bat_ky":
        return True
    if not (r.get("vai_khuyu") and r.get("dung") and r.get("du_to")):
        return False
    if muc == "nua_tren":
        return True
    if not r.get("co_hong"):
        return False
    if muc == "co_hong":
        return True
    return bool(r.get("co_goi"))


def _n01(a):
    a = np.asarray(a, dtype=np.float64)
    lo, hi = np.nanmin(a), np.nanmax(a)
    if not np.isfinite(lo) or hi - lo < 1e-9:
        return np.full(a.shape, 0.5)
    return (a - lo) / (hi - lo)


def _angle(kp, a, b, c):
    if min(kp[a, 2], kp[b, 2], kp[c, 2]) < C.KP_CONF_MIN:
        return np.nan
    v1, v2 = kp[a, :2] - kp[b, :2], kp[c, :2] - kp[b, :2]
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1))))


def measure(clip_path, batch=8):
    """Chay YOLO tren tung frame -> (rows, frames, fps)."""
    local, is_temp = pf.stage_local(clip_path)
    try:
        cap = cv2.VideoCapture(str(local))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
    finally:
        if is_temp:
            try:
                local.unlink()
            except OSError:
                pass
    return measure_frames(frames, fps, batch), frames, fps


def measure_frames(frames, fps, batch=8):
    """Cham diem tung frame (da doc san) -> rows. Dung khi chi can 1 doan cua clip."""
    if not frames:
        return []
    H, W = frames[0].shape[:2]
    model = pf.get_model()
    rows = []
    for i in range(0, len(frames), batch):
        results = model.predict(frames[i:i + batch], imgsz=C.YOLO_IMGSZ,
                                verbose=False, conf=C.PERSON_CONF_MIN)
        for k, r in enumerate(results):
            idx = i + k
            d = {"idx": idx, "t": idx / fps, "valid": False}
            kp = pf._primary_person(r)
            if kp is None or r.boxes is None or not len(r.boxes):
                rows.append(d)
                continue
            b = r.boxes.xyxy.cpu().numpy()
            cf = r.boxes.conf.cpu().numpy()
            j = int(np.argmax(cf))
            x1, y1 = max(0, int(b[j][0])), max(0, int(b[j][1]))
            x2, y2 = min(W, int(b[j][2])), min(H, int(b[j][3]))
            if x2 - x1 < 20 or y2 - y1 < 20:
                rows.append(d)
                continue
            g = cv2.cvtColor(frames[idx][y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            d["sharp_raw"] = float(cv2.Laplacian(g, cv2.CV_64F).var())
            d["kp"] = kp
            d["kp_ok"] = float(np.mean(kp[:, 2] >= C.KP_CONF_MIN))
            d["face"] = float(np.mean([kp[m, 2] for m in (C.NOSE, C.L_EYE, C.R_EYE)]))
            bh = (y2 - y1) / H
            cx = ((x1 + x2) / 2) / W
            d["fill"] = bh
            d["frame"] = (float(np.clip((bh - 0.35) / 0.35, 0, 1))
                          * float(1 - min(1.0, abs(cx - 0.5) / 0.35)))
            d["expo"] = float(np.clip(
                1 - 6 * (float(np.mean(g > 250)) + float(np.mean(g < 5))), 0, 1))
            eL = _angle(kp, C.L_SHO, C.L_ELB, C.L_WRI)
            eR = _angle(kp, C.R_SHO, C.R_ELB, C.R_WRI)
            d["sym"] = (float(np.clip(1 - abs(eL - eR) / 90.0, 0, 1))
                        if not (np.isnan(eL) or np.isnan(eR)) else 0.3)
            # --- cac dieu kien loai thang ---
            ok_ = lambda m: kp[m, 2] >= C.KP_CONF_MIN
            d["vai_khuyu"] = bool(ok_(C.L_SHO) and ok_(C.R_SHO)
                                  and ok_(C.L_ELB) and ok_(C.R_ELB))
            d["complete"] = d["vai_khuyu"]          # ten cu, giu cho tuong thich
            d["co_hong"] = bool(ok_(C.L_HIP) and ok_(C.R_HIP))
            d["co_goi"] = bool(ok_(C.L_KNE) and ok_(C.R_KNE))
            d["du_to"] = bool(bh >= MIN_FILL)
            # Nguoi DUNG hay dang nam/nga? Vector vai->hong phai nghieng ve phuong
            # DOC. Khong thay hong thi tam dung ti le box (cao hon rong).
            # Chinh cho nay loai duoc anh nam day ta / tap bung tren ghe.
            if d["co_hong"] and ok_(C.L_SHO) and ok_(C.R_SHO):
                _ms = (kp[C.L_SHO, :2] + kp[C.R_SHO, :2]) / 2.0
                _mh = (kp[C.L_HIP, :2] + kp[C.R_HIP, :2]) / 2.0
                _v = _mh - _ms
                d["dung"] = bool(abs(_v[1]) > abs(_v[0]))
            else:
                d["dung"] = bool((y2 - y1) > (x2 - x1))
            d["valid"] = True
            rows.append(d)

    for a, b2 in zip(rows, rows[1:]):
        if not (a.get("valid") and b2.get("valid")):
            continue
        ka, kb = a["kp"], b2["kp"]
        m = (ka[:, 2] >= C.KP_CONF_MIN) & (kb[:, 2] >= C.KP_CONF_MIN)
        if m.sum() >= 4:
            b2["motion_raw"] = float(
                np.mean(np.linalg.norm(kb[m, :2] - ka[m, :2], axis=1))
                / (max(1e-6, b2["fill"]) * 1000))
    return rows


def rank(rows, n_frames, muc="nua_tren"):
    """Tra (danh_sach_da_xep, muc_thuc_su_dung).

    Loc theo `muc`; neu clip khong co frame nao dat thi TU HA BAC xuong muc long
    hon, va bao lai muc da dung de goi y biet chat luong anh."""
    ok = [r for r in rows if r.get("valid")]
    if not ok:
        return [], None
    if muc not in MUC_BAC:
        raise ValueError("muc phai la mot trong %s" % (MUC_BAC,))

    muc_dung = None
    for m in MUC_BAC[MUC_BAC.index(muc):]:      # tu muc yeu cau xuong dan
        loc = [r for r in ok if _dat_muc(r, m)]
        if loc:
            ok, muc_dung = loc, m
            break
    if muc_dung is None:
        muc_dung = "bat_ky"
    lo, hi = int(n_frames * EDGE_SKIP), int(n_frames * (1 - EDGE_SKIP))
    sharp_n = _n01([r["sharp_raw"] for r in ok])
    mot = np.asarray([r.get("motion_raw", np.nan) for r in ok], dtype=np.float64)
    if np.all(np.isnan(mot)):
        still_n = np.full(len(ok), 0.5)
    else:
        mot = np.where(np.isnan(mot), np.nanmax(mot), mot)
        still_n = 1.0 - _n01(mot)
    for r, s, st in zip(ok, sharp_n, still_n):
        r["sharp"], r["still"] = float(s), float(st)
        r["total"] = float(sum(WEIGHTS[k] * r[v] for k, v in (
            ("sharp", "sharp"), ("face", "face"), ("kp", "kp_ok"), ("still", "still"),
            ("frame", "frame"), ("expo", "expo"), ("sym", "sym"))))
        if not (lo <= r["idx"] <= hi):
            r["total"] *= EDGE_PENALTY
            r["edge"] = True
    return sorted(ok, key=lambda r: -r["total"]), muc_dung


def select(ranked, top_n, min_gap):
    """NMS theo thoi gian: giu frame diem cao nhat, loai frame cach no < min_gap giay."""
    picked = []
    for r in ranked:
        if all(abs(r["t"] - p["t"]) >= min_gap for p in picked):
            picked.append(r)
            if len(picked) >= top_n:
                break
    return picked


def enhance(img, width=1080, height=1920, sharpen=0.9):
    """Phong to + lam net. GIU NGUYEN ti le khung hinh (khong keo gian, khong cat).

    Ep dung (width, height) se lam meo anh: nguon 640x1280 (ti le 0.500) ep sang
    1080x1920 (0.5625) bi keo ngang +12.5%. Nen o day phong VUA KHIT ben trong
    khung dich -> 640x1280 ra 960x1920, ti le giu nguyen."""
    h, w = img.shape[:2]
    if width and height and w > 0 and h > 0:
        s = min(width / w, height / h)
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))),
                         interpolation=cv2.INTER_LANCZOS4)
    if sharpen and sharpen > 0:
        blur = cv2.GaussianBlur(img, (0, 0), 2.0)
        img = cv2.addWeighted(img, 1 + sharpen, blur, -sharpen, 0)
    return img


def photos_from_clip(clip, out_dir, top_n=3, min_gap=1.0, width=1080, height=1920,
                     sharpen=0.9, quality=95, verbose=True, muc="nua_tren"):
    """Xuat top_n anh tu 1 clip. Tra list duong dan anh.

    Anh nao phai HA BAC (clip khong co frame dat `muc`) se co hau to _<muc> trong
    ten file, de loc lai sau."""
    clip, out_dir = Path(clip), Path(out_dir)
    rows, frames, _fps = measure(clip)
    if not frames:
        if verbose:
            print(f"   {clip.name}: khong doc duoc frame", flush=True)
        return []
    ranked, muc_dung = rank(rows, len(frames), muc=muc)
    if not ranked:
        if verbose:
            print(f"   {clip.name}: khong frame nao thay nguoi -> bo qua", flush=True)
        return []
    ha_bac = muc_dung != muc
    picked = select(ranked, top_n, min_gap)
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for i, p in enumerate(picked, 1):
        hau_to = f"_{muc_dung}" if ha_bac else ""
        dst = out_dir / f"{clip.stem}__anh{i}_{p['t']:.2f}s{hau_to}.jpg"
        cv2.imwrite(str(dst), enhance(frames[p["idx"]], width, height, sharpen),
                    [cv2.IMWRITE_JPEG_QUALITY, quality])
        made.append(dst)
    if verbose:
        canh_bao = f"  [!] ha bac -> {muc_dung}" if ha_bac else ""
        print(f"   {clip.name[:46]:46s} {len(frames):4d} frame -> {len(made)} anh @ "
              + " ".join(f"{p['t']:.2f}s" for p in picked) + canh_bao, flush=True)
    return made


def photos_from_pose_dir(pose_dir, out_dir=None, **kw):
    """Quet moi *.mp4 trong pose_dir. out_dir mac dinh: <cha cua pose_dir>/anh_pose."""
    pose_dir = Path(pose_dir)
    clips = sorted(pose_dir.glob("*.mp4"))
    if not clips:
        return []
    out_dir = Path(out_dir) if out_dir else pose_dir.parent / "anh_pose"
    made = []
    for c in clips:
        made += photos_from_clip(c, out_dir, **kw)
    return made


def main():
    ap = argparse.ArgumentParser(description="Chon frame dep nhat trong clip -> anh")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dir", help="thu muc outputs/ -> quet moi segments_*/POSE")
    g.add_argument("--pose-dir", help="1 thu muc chua clip (vd .../segments_X/POSE)")
    g.add_argument("--clip", help="1 clip .mp4")
    ap.add_argument("--label", default="POSE",
                    help="[--dir] ten thu muc nhan can quet (mac dinh POSE)")
    ap.add_argument("--out", default=None, help="thu muc xuat anh")
    ap.add_argument("--top", type=int, default=3, help="so anh moi clip (mac dinh 3)")
    ap.add_argument("--min-gap", type=float, default=1.0,
                    help="2 anh phai cach nhau >= N giay (mac dinh 1.0)")
    ap.add_argument("--width", type=int, default=1080, help="0 = giu nguyen co")
    ap.add_argument("--height", type=int, default=1920, help="0 = giu nguyen co")
    ap.add_argument("--sharpen", type=float, default=0.9, help="0 = khong lam net")
    ap.add_argument("--quality", type=int, default=95, help="chat luong JPEG")
    ap.add_argument("--muc", default="nua_tren", choices=list(MUC_BAC),
                    help="dieu kien toi thieu cua frame. toan_than = dung+to+hong+goi;"
                         " co_hong = dung+to+hong; nua_tren = dung+to (mac dinh);"
                         " bat_ky = khong loc. Clip khong co frame dat -> tu ha bac.")
    a = ap.parse_args()

    kw = dict(top_n=a.top, min_gap=a.min_gap, width=a.width, height=a.height,
              sharpen=a.sharpen, quality=a.quality, muc=a.muc)
    print(f"top={a.top} min-gap={a.min_gap}s co={a.width}x{a.height} "
          f"lam-net={a.sharpen} muc={a.muc}", flush=True)

    total = 0
    if a.clip:
        out = Path(a.out) if a.out else Path(a.clip).parent / "anh_pose"
        total = len(photos_from_clip(a.clip, out, **kw))
    elif a.pose_dir:
        total = len(photos_from_pose_dir(a.pose_dir, a.out, **kw))
    else:
        root = Path(a.dir)
        segs = sorted(d for d in root.glob("segments_*") if (d / a.label).is_dir())
        if not segs:
            print(f"khong thay segments_*/{a.label} nao trong {root}")
            return 1
        for d in segs:
            print(f"\n[{d.name}]", flush=True)
            total += len(photos_from_pose_dir(d / a.label,
                                              Path(a.out) if a.out else None, **kw))
    print(f"\nXONG: {total} anh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
