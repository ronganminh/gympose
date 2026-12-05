"""Tim beat (nhip) cua nhac: chi dung numpy + FFmpeg (khong can librosa).

onset envelope (spectral flux tren log-magnitude) -> tempo bang tu tuong quan (70-180 BPM, uu tien ~120)
-> chon pha luoi beat co tong nang luong lon nhat -> tinh chinh tung beat vao dinh onset gan nhat.
Ket qua cache theo (duong dan, kich thuoc, mtime) de render lai khong phai tinh lai.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from .utils import LOG, text_hash

SR = 11025
HOP = 256
NFFT = 1024


def load_audio(path: str | Path, sr: int = SR, max_seconds: float | None = 600) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr)]
    if max_seconds:
        cmd += ["-t", f"{max_seconds:.3f}"]
    cmd += ["-f", "f32le", "-"]
    r = subprocess.run(cmd, capture_output=True, timeout=600)
    if r.returncode != 0:
        raise ValueError(f"khong doc duoc audio: {r.stderr.decode(errors='ignore')[-300:]}")
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


def onset_envelope(y: np.ndarray, sr: int = SR, hop: int = HOP, n_fft: int = NFFT) -> tuple[np.ndarray, float]:
    """Tra (envelope >= 0, so khung/giay). Tinh theo tung khoi -> RAM it ca voi bai nhac dai."""
    fps = sr / hop
    if len(y) < n_fft * 2:
        return np.zeros(0, np.float32), fps
    win = np.hanning(n_fft).astype(np.float32)
    n_frames = 1 + (len(y) - n_fft) // hop
    flux = np.zeros(n_frames, np.float32)
    prev = None
    step = 2048
    for s in range(0, n_frames, step):
        idx = np.arange(s, min(n_frames, s + step))[:, None] * hop + np.arange(n_fft)[None, :]
        mag = np.log1p(10.0 * np.abs(np.fft.rfft(y[idx] * win, axis=1))).astype(np.float32)
        if prev is not None:
            mag_all = np.vstack([prev[None, :], mag])
        else:
            mag_all = np.vstack([mag[:1], mag])
        d = np.maximum(0.0, np.diff(mag_all, axis=0)).sum(axis=1)
        flux[s:s + len(d)] = d
        prev = mag[-1]
    # bo xu huong cham (trung binh truot ~0.5s) -> chi giu "cu dap"
    k = max(1, int(fps * 0.5))
    local = np.convolve(flux, np.ones(k, np.float32) / k, mode="same")
    env = np.maximum(0.0, flux - local)
    m = env.max()
    return (env / m if m > 0 else env).astype(np.float32), fps


def estimate_tempo(env: np.ndarray, fps: float, lo: float = 70, hi: float = 180) -> tuple[float, float]:
    """Tra (bpm, do tin cay 0..1)."""
    if len(env) < fps * 4:
        return 0.0, 0.0
    e = env - env.mean()
    n = len(e)
    f = np.fft.rfft(e, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    if ac[0] <= 0:
        return 0.0, 0.0
    ac = ac / ac[0]
    lag_min, lag_max = int(fps * 60 / hi), int(fps * 60 / lo) + 1
    lags = np.arange(lag_min, min(lag_max, n - 1))
    if len(lags) < 3:
        return 0.0, 0.0
    bpm = 60 * fps / lags
    prior = np.exp(-0.5 * (np.log2(bpm / 120.0) / 0.9) ** 2)     # uu tien quanh 120 BPM
    score = ac[lags] * prior
    i = int(np.argmax(score))
    lag = float(lags[i])
    if 0 < i < len(lags) - 1:                                     # noi suy parabol cho lag chinh xac hon
        a, b, c = score[i - 1], score[i], score[i + 1]
        den = a - 2 * b + c
        if abs(den) > 1e-9:
            lag += 0.5 * (a - c) / den
    conf = float(np.clip(ac[lags[i]], 0, 1))
    return 60 * fps / lag, conf


def track_beats(env: np.ndarray, fps: float, bpm: float) -> list[float]:
    if bpm <= 0 or len(env) == 0:
        return []
    period = 60 * fps / bpm
    best, best_off = -1.0, 0.0
    for off in np.arange(0, period, 0.5):
        pos = np.arange(off, len(env) - 1, period).round().astype(int)
        s = float(env[pos].sum())
        if s > best:
            best, best_off = s, off
    beats = []
    w = max(1, int(period * 0.12))
    for p in np.arange(best_off, len(env) - 1, period):
        c = int(round(p))
        a, b = max(0, c - w), min(len(env), c + w + 1)
        j = a + int(np.argmax(env[a:b])) if env[a:b].max() > 0.05 else c
        beats.append(j / fps)
    return beats


def detect_beats(path: str | Path, cache_dir: str | Path | None = None, max_seconds: float = 600) -> dict:
    """{'bpm', 'confidence', 'beats': [giay...], 'duration'}. Loi -> bpm 0, beats rong."""
    p = Path(path)
    key = None
    if cache_dir:
        try:
            st = p.stat()
            key = Path(cache_dir) / f"beats_{text_hash(str(p.resolve()), st.st_size, st.st_mtime)}.json"
            if key.exists():
                return json.loads(key.read_text(encoding="utf-8"))
        except OSError:
            key = None
    try:
        y = load_audio(p, max_seconds=max_seconds)
        env, fps = onset_envelope(y)
        bpm, conf = estimate_tempo(env, fps)
        beats = track_beats(env, fps, bpm)
        out = {"bpm": round(bpm, 2), "confidence": round(conf, 3), "beats": [round(b, 3) for b in beats],
               "duration": round(len(y) / SR, 3)}
    except Exception as e:  # noqa: BLE001
        LOG.warning("Khong tim duoc beat cho %s: %s", p.name, e)
        return {"bpm": 0.0, "confidence": 0.0, "beats": [], "duration": 0.0}
    if key:
        try:
            key.parent.mkdir(parents=True, exist_ok=True)
            key.write_text(json.dumps(out), encoding="utf-8")
        except OSError:
            pass
    return out


def beat_grid(info: dict, total: float, offset: float = 0.0, every: int = 1) -> list[float]:
    """Moc beat tren timeline video (nhac bat dau tu `offset` giay, lap lai khi het bai)."""
    beats, dur = info.get("beats") or [], float(info.get("duration") or 0)
    if not beats or dur <= 0:
        return []
    every = max(1, int(every))
    out, k = [], 0
    while True:
        base = k * dur - offset
        if base > total + 1:
            break
        out += [base + b for b in beats if 0 <= base + b <= total + 1]
        k += 1
    out.sort()
    return out[::every]
