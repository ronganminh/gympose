"""Phase 1-2: quet thu muc input, bo qua file dang upload do, doc metadata (ffprobe), hash chong trung,
phat hien huong video / letterbox / black bars, tao proxy nhe khi OpenCV khong doc duoc nguon.

Video goc KHONG bi encode lai o buoc nay: render cuoi doc thang file goc (chi encode 1 lan).
Proxy (540p, khong tieng) chi dung cho scene detection + trich frame khi can."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

import cv2

from .utils import LOG, MediaInfo, ffprobe, file_hash, run


@dataclass
class ScanItem:
    path: Path
    size: int
    mtime: float
    status: str             # ready | uploading | invalid
    reason: str = ""


def list_candidates(folder: Path, exts: list[str]) -> list[Path]:
    exts_l = {e.lower() for e in exts}
    if not folder.is_dir():
        return []
    out = []
    for p in sorted(folder.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in exts_l:
            continue
        if p.name.startswith(".") or p.name.endswith((".part", ".tmp", ".crdownload")):
            continue
        out.append(p)
    return out


def check_stable(paths: list[Path], stable_seconds: float, recheck_wait: float = 2.0) -> list[ScanItem]:
    """File 'ready' khi: mtime cu hon stable_seconds VA kich thuoc khong doi qua 1 lan kiem tra lai."""
    first = {}
    for p in paths:
        try:
            st = p.stat()
            first[p] = (st.st_size, st.st_mtime)
        except OSError:
            continue
    if first and recheck_wait > 0:
        time.sleep(recheck_wait)
    items = []
    now = time.time()
    for p, (size, mtime) in first.items():
        try:
            st = p.stat()
        except OSError:
            continue
        if st.st_size != size or st.st_mtime != mtime:
            items.append(ScanItem(p, st.st_size, st.st_mtime, "uploading", "kich thuoc dang thay doi"))
        elif now - mtime < stable_seconds:
            items.append(ScanItem(p, size, mtime, "uploading", f"moi sua {now - mtime:.0f}s truoc"))
        elif size == 0:
            items.append(ScanItem(p, size, mtime, "invalid", "file rong"))
        else:
            items.append(ScanItem(p, size, mtime, "ready"))
    return items


def probe_video(path: Path, min_duration: float) -> tuple[MediaInfo | None, str]:
    try:
        info = ffprobe(path)
    except ValueError as e:
        return None, str(e)
    if info.duration < min_duration:
        return None, f"qua ngan ({info.duration:.2f}s)"
    if info.width <= 0 or info.height <= 0:
        return None, "khong doc duoc kich thuoc"
    return info, ""


# ------------------------------------------------------------------ letterbox / black bars
_CROP_RE = re.compile(r"crop=(\d+):(\d+):(\d+):(\d+)")


def detect_letterbox(path: Path, info: MediaInfo, samples: int = 4) -> dict | None:
    """cropdetect o vai diem trong video. Tra {w,h,x,y} (toa do hien thi) neu vien den >= 3% moi chieu."""
    W, H = info.display_wh
    boxes = []
    for i in range(samples):
        t = info.duration * (i + 1) / (samples + 1)
        r = run(["ffmpeg", "-hide_banner", "-nostats", "-ss", f"{t:.2f}", "-i", str(path), "-t", "1.5",
                 "-vf", "cropdetect=limit=24:round=2:reset=0", "-an", "-f", "null", "-"], timeout=120)
        m = _CROP_RE.findall(r.stderr)
        if m:
            boxes.append(tuple(int(v) for v in m[-1]))
    if not boxes:
        return None
    # lay khung LON NHAT (an toan: khong cat mat noi dung co o 1 diem)
    w = max(b[0] for b in boxes)
    h = max(b[1] for b in boxes)
    x = min(b[2] for b in boxes)
    y = min(b[3] for b in boxes)
    w, h = min(w, W - x), min(h, H - y)
    if w >= W * 0.97 and h >= H * 0.97:
        return None
    if w < W * 0.3 or h < H * 0.3:      # gan nhu toan man den -> khong tin
        return None
    kind = "letterbox" if h < H * 0.97 and w >= W * 0.97 else ("pillarbox" if w < W * 0.97 and h >= H * 0.97 else "windowbox")
    return {"w": w - w % 2, "h": h - h % 2, "x": x, "y": y, "kind": kind}


def content_shape(info: MediaInfo, crop: dict | None) -> str:
    w, h = (crop["w"], crop["h"]) if crop else info.display_wh
    r = w / h
    return "landscape" if r > 1.1 else ("portrait" if r < 0.9 else "square")


# ------------------------------------------------------------------ proxy
def opencv_readable(path: Path) -> bool:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return False
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        ok, _ = cap.read()
        if not ok:
            return False
        if n > 10:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * 0.6))
            ok, _ = cap.read()
        return ok
    finally:
        cap.release()


def make_proxy(path: Path, out: Path, short_side: int = 540) -> Path:
    """Ban nhe de phan tich (khong dung de render). Xoay theo metadata, fps giu nguyen."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size > 0:
        return out
    vf = f"scale='if(gt(iw,ih),-2,{short_side})':'if(gt(iw,ih),{short_side},-2)'"
    r = run(["ffmpeg", "-y", "-v", "error", "-i", str(path), "-vf", vf, "-an", "-c:v", "libx264",
             "-preset", "ultrafast", "-crf", "28", "-pix_fmt", "yuv420p", str(out)], timeout=3600)
    if not r.ok:
        raise RuntimeError(f"tao proxy loi: {r.tail(8)}")
    return out


def analysis_source(path: Path, info: MediaInfo, proxy_dir: Path, vid: str) -> Path:
    """File dung cho OpenCV/PySceneDetect: file goc neu doc duoc, khong thi proxy."""
    if opencv_readable(path):
        return path
    LOG.info("  OpenCV khong doc duoc %s (%s) -> tao proxy", path.name, info.vcodec)
    return make_proxy(path, proxy_dir / f"{vid}.mp4")


def hash_file(path: Path) -> str:
    return file_hash(path)
