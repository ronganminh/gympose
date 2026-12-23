"""Lam net anh thumbnail tu video livestream (nen manh, do phan giai thap).

4 buoc, theo thu tu:
  1. GHEP NHIEU FRAME: doc ~5 frame lien ke tu VIDEO GOC, can chinh theo optical flow roi lay trung binh
     co trong so (pixel lech nhieu -> nguoi dang cu dong -> bo qua) -> giam nhieu / khoi nen that su.
  2. KHU NHIEU NHE + khu khoi nen (fastNlMeans) - phan nhieu con lai sau buoc 1.
  3. PHONG TO bang Real-ESRGAN `realesr-general-x4v3` (CPU, chi khi anh nho hon khung dich).
  4. HOAN THIEN: tuong phan cuc bo nhe (CLAHE tren kenh sang), mau nhe, lam net nhe, JPEG chat luong cao.

Moi buoc loi -> bo qua buoc do, khong lam hong anh. Khong dung AI tao mat / ve them chi tiet khuon mat (GFPGAN).
"""
from __future__ import annotations

import hashlib
import os
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ESRGAN_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth"
ESRGAN_SHA256 = "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292"


# ------------------------------------------------------------------ 1. doc + ghep nhieu frame
def video_info(src: str) -> tuple[int, int, float]:
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        return 0, 0, 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    return w, h, fps


def read_frames(src: str, t0: float, n: int, size: tuple[int, int] | None = None) -> list[np.ndarray]:
    """n frame lien tiep bat dau tu giay t0. Tua bang FFmpeg theo THOI GIAN (-ss truoc -i, giai ma chinh
    xac) - giong het cach gympose cat clip. Khong dung cv2 CAP_PROP_POS_FRAMES: video livestream thuong co
    fps thay doi -> tua lech frame."""
    import subprocess
    w, h = size or video_info(src)[:2]
    if w <= 0 or h <= 0:
        return []
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, t0):.3f}", "-i", str(src), "-frames:v", str(n),
                        "-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, timeout=180)
    k = len(r.stdout) // (w * h * 3)
    return list(np.frombuffer(r.stdout[: k * w * h * 3], np.uint8).reshape(k, h, w, 3).copy()) if k else []


def read_burst(src: str, t: float, radius: int = 2) -> tuple[np.ndarray | None, list[np.ndarray]]:
    """Frame tai giay t cua video + toi da `radius` frame moi ben. -> (frame_giua, cac_frame_ben)."""
    w, h, fps = video_info(src)
    t0 = max(0.0, t - radius / fps)
    k = int(round((t - t0) * fps))
    frames = read_frames(src, t0, k + radius + 1, (w, h))
    if not frames:
        return None, []
    k = min(k, len(frames) - 1)
    return frames[k], frames[:k] + frames[k + 1:]


def same_frame(a: np.ndarray, b: np.ndarray, tol: float = 6.0) -> bool:
    """2 anh co phai cung 1 khoanh khac khong (so ban thu nho, lech sang trung binh < tol)."""
    if a is None or b is None:
        return False
    sa = cv2.resize(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (90, 160), interpolation=cv2.INTER_AREA)
    sb = cv2.resize(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (90, 160), interpolation=cv2.INTER_AREA)
    return float(np.mean(cv2.absdiff(sa, sb))) < tol


def merge_burst(center: np.ndarray, others: list[np.ndarray], thr: float = 10.0) -> tuple[np.ndarray, float]:
    """Can chinh tung frame ben vao frame giua (DIS optical flow) roi trung binh co trong so.
    Pixel con lech > thr sau can chinh (tay dang cu dong, che khuat) -> trong so 0 -> giu frame giua.
    Tra (anh, ti_le_pixel_duoc_ghep_trung_binh)."""
    if not others:
        return center, 0.0
    g0 = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)
    h, w = g0.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    acc = center.astype(np.float32)
    wsum = np.ones((h, w), np.float32)
    used = []
    c_blur = cv2.GaussianBlur(center, (0, 0), 1.5).astype(np.float32)
    for f in others:
        if f.shape != center.shape:
            continue
        flow = dis.calc(g0, cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), None)
        warped = cv2.remap(f, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
        diff = np.abs(cv2.GaussianBlur(warped, (0, 0), 1.5).astype(np.float32) - c_blur).max(axis=2)
        wt = np.clip(1.0 - diff / thr, 0.0, 1.0)
        wt = cv2.GaussianBlur(wt, (0, 0), 2.0)                 # bien mem, khong lo vet ghep
        acc += warped.astype(np.float32) * wt[..., None]
        wsum += wt
        used.append(float(wt.mean()))
    out = np.clip(acc / wsum[..., None] + 0.5, 0, 255).astype(np.uint8)
    return out, (float(np.mean(used)) if used else 0.0)


# ------------------------------------------------------------------ 2. khu nhieu
def denoise(img: np.ndarray, h: float = 3.0) -> np.ndarray:
    if h <= 0:
        return img
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, 5, 15)


# ------------------------------------------------------------------ 3. Real-ESRGAN (SRVGGNetCompact)
_SR = None


def _weights(cache: Path | None = None) -> Path | None:
    p = Path(os.environ.get("ESRGAN_WEIGHTS") or (cache or Path.home() / ".cache" / "gympose")
             / "realesr-general-x4v3.pth")
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".part")
        try:
            urllib.request.urlretrieve(ESRGAN_URL, tmp)
        except OSError:
            return None
        tmp.replace(p)
    if hashlib.sha256(p.read_bytes()).hexdigest() != ESRGAN_SHA256:
        p.unlink(missing_ok=True)
        return None
    return p


def _load_sr():
    """Model 1.2M tham so, kien truc SRVGGNetCompact cua Real-ESRGAN (khong can goi realesrgan/basicsr)."""
    global _SR
    if _SR is not None:
        return _SR or None
    try:
        import torch
        from torch import nn
        w = _weights()
        if w is None:
            _SR = False
            return None

        class SRVGG(nn.Module):
            def __init__(self, feat=64, conv=32, scale=4):
                super().__init__()
                self.scale = scale
                body = [nn.Conv2d(3, feat, 3, 1, 1), nn.PReLU(feat)]
                for _ in range(conv):
                    body += [nn.Conv2d(feat, feat, 3, 1, 1), nn.PReLU(feat)]
                body.append(nn.Conv2d(feat, 3 * scale * scale, 3, 1, 1))
                self.body = nn.ModuleList(body)
                self.up = nn.PixelShuffle(scale)

            def forward(self, x):
                y = x
                for m in self.body:
                    y = m(y)
                return self.up(y) + nn.functional.interpolate(x, scale_factor=self.scale, mode="nearest")

        net = SRVGG()
        net.load_state_dict(torch.load(str(w), map_location="cpu", weights_only=True)["params"])
        net.eval()
        _SR = net
        return net
    except Exception:                                    # noqa: BLE001
        _SR = False
        return None


def upscale4(img: np.ndarray, tile: int = 400, pad: int = 12) -> np.ndarray | None:
    """x4 bang Real-ESRGAN, chia o de khong ton RAM. None neu khong co model."""
    net = _load_sr()
    if net is None:
        return None
    import torch
    h, w = img.shape[:2]
    x = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div(255)[None]
    out = torch.zeros((1, 3, h * 4, w * 4))
    with torch.inference_mode():
        for y0 in range(0, h, tile):
            for x0 in range(0, w, tile):
                y1, x1 = min(h, y0 + tile), min(w, x0 + tile)
                ya, xa = max(0, y0 - pad), max(0, x0 - pad)
                yb, xb = min(h, y1 + pad), min(w, x1 + pad)
                o = net(x[:, :, ya:yb, xa:xb])
                out[:, :, y0 * 4:y1 * 4, x0 * 4:x1 * 4] = \
                    o[:, :, (y0 - ya) * 4:(y0 - ya + y1 - y0) * 4, (x0 - xa) * 4:(x0 - xa + x1 - x0) * 4]
    res = out[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).numpy()
    return cv2.cvtColor(res, cv2.COLOR_RGB2BGR)


# ------------------------------------------------------------------ 4. hoan thien
def finish(img: np.ndarray, tw: int, th: int, contrast: float = 0.3, sat: float = 1.05,
           sharpen: float = 0.25) -> np.ndarray:
    """Vua khit (tw, th) giu ti le; tuong phan cuc bo nhe; mau nhe; lam net nhe."""
    h, w = img.shape[:2]
    if tw and th:
        s = min(tw / w, th / h)
        if abs(s - 1) > 1e-3:
            img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))),
                             interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4)
    if contrast > 0:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        L = lab[..., 0]
        L2 = cv2.createCLAHE(clipLimit=1.3, tileGridSize=(6, 6)).apply(L)
        lab[..., 0] = cv2.addWeighted(L, 1 - contrast, L2, contrast, 0)
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    if abs(sat - 1) > 1e-3:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * sat, 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if sharpen > 0:
        blur = cv2.GaussianBlur(img, (0, 0), 1.2)
        img = cv2.addWeighted(img, 1 + sharpen, blur, -sharpen, 0)
    return img


def write_jpg(path: Path, img: np.ndarray, quality: int = 96) -> None:
    params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    if hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR"):            # 4:4:4 -> vien mau sac net hon
        params += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    cv2.imwrite(str(path), img, params)


def enhance(center: np.ndarray, others: list[np.ndarray], tw: int = 1080, th: int = 1920,
            use_sr: bool = True) -> tuple[np.ndarray, dict]:
    """Ca 4 buoc. Tra (anh, info) - info ghi buoc nao da chay de dua vao log."""
    info: dict = {}
    t0 = time.time()
    try:
        img, used = merge_burst(center, others)
        info["ghep"] = f"{len(others)} frame, {used * 100:.0f}% diem anh"
    except cv2.error:
        img = center
    img = denoise(img, 2.0 if info.get("ghep") else 3.5)
    h, w = img.shape[:2]
    if use_sr and tw and th and min(tw / w, th / h) > 1.05:     # anh nho hon khung dich -> phong to AI
        try:
            up = upscale4(img)
        except Exception:                                       # noqa: BLE001 - het RAM, ... -> bo buoc nay
            up = None
        if up is not None:
            img = up
            info["esrgan"] = f"{w}x{h} -> x4"
    out = finish(img, tw, th, sharpen=0.15 if "esrgan" in info else 0.35)
    info["giay"] = round(time.time() - t0, 1)
    return out, info
