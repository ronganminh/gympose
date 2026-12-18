"""Hieu ung kieu edit gym/flex: zoom giat theo beat (punch zoom) + sound effect (whoosh / hit).

- Punch zoom: ngay khi vao clip (diem cat da roi dung beat) va moi N beat ben trong clip, khung hinh phong to
  nhanh len 1+amount roi tro ve 1 trong `duration` giay (duong cong (1-x)^2). Render bang zoompan cua FFmpeg.
- Sound effect: whoosh truoc moi chuyen canh dang flash/fade, hit (bass + click) dung diem flash, mo dau
  video, va moi N lan cat thang. Am thanh TU TONG HOP bang numpy (khong ban quyen) hoac lay tu thu muc sfx
  cua ban (ten file bat dau bang whoosh / hit). Tat ca SFX ghep san thanh 1 file WAV -> FFmpeg chi them 1 input
  (RAM gan nhu khong doi).

Thoi diem su kien luu theo (clip, giay trong clip) -> render che do an toan (bo chuyen canh) van khop hinh.
"""
from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np

from .utils import LOG, text_hash

SR = 48000
WHOOSH_PEAK = 0.32      # giay tu dau file whoosh toi dinh (dat dinh dung diem cat)
SFX_KINDS = ("whoosh", "hit")


# ------------------------------------------------------------------ timeline
def clip_starts(clips: list[dict], transitions: bool = True) -> tuple[list[float], float]:
    """Moc bat dau (giay 0 cua clip) tren timeline video + tong thoi luong, giong cach renderer noi clip."""
    if not clips:
        return [], 0.0
    starts, L = [0.0], float(clips[0]["duration"])
    for c in clips[1:]:
        T = float(c.get("transition_duration", 0)) if transitions else 0.0
        if T <= 0.05 or c.get("transition", "cut") == "cut":
            T = 0.0
        s = L - T
        starts.append(s)
        L = s + float(c["duration"])
    return starts, L


def _cut_local(c: dict, i: int) -> float:
    """Giay (trong clip) cua diem cat vao clip: giua chuyen canh (dinh flash), cat thang = 0."""
    if i == 0 or c.get("transition", "cut") == "cut":
        return 0.0
    return float(c.get("transition_duration", 0)) / 2


# ------------------------------------------------------------------ punch zoom
def punch_times(clips: list[dict], beats: list[float] | None, e) -> list[list[float]]:
    """Moc punch (giay trong clip) cho tung clip."""
    if not e.get("punch_zoom"):
        return [[] for _ in clips]
    dur = float(e.get("punch_zoom_duration", 0.3))
    every = int(e.get("punch_every_beats", 2) or 0)
    on_cut = bool(e.get("punch_on_cut", True))
    starts, _ = clip_starts(clips)
    out = []
    for i, c in enumerate(clips):
        if c.get("cover"):                      # doan anh bia: frame dau phai khop anh -> khong punch
            out.append([])
            continue
        D = float(c["duration"])
        hits = [_cut_local(c, i)] if on_cut else []
        if beats and every > 0:
            for k, b in enumerate(beats):
                t = b - starts[i]
                if k % every or t < 0.05 or t > D - dur * 0.6:
                    continue
                if any(abs(t - h) < dur * 1.2 for h in hits):
                    continue
                hits.append(t)
        out.append(sorted(round(h, 3) for h in hits if 0 <= h < D - 0.05))
    return out


def zoom_expr(punch: list[float], amount: float, dur: float, fps: int,
              kenburns: float = 0.0, frames: int = 1) -> str | None:
    """Bieu thuc z cho zoompan (bien `on` = so thu tu khung hinh ra). None = khong can zoom."""
    parts = []
    if kenburns > 0:
        parts.append(f"min({kenburns:.4f}*on/{max(1, frames)},{kenburns:.4f})")
    T = f"(on/{fps})"
    for h in punch:
        parts.append(f"{amount:.4f}*if(between({T},{h:.3f},{h + dur:.3f}),pow(1-({T}-{h:.3f})/{dur:.3f},2),0)")
    if not parts:
        return None
    return "1+" + "+".join(parts)


# ------------------------------------------------------------------ sound effects
def sfx_events(clips: list[dict], s: dict, seed: str) -> list[dict]:
    """[{clip, at, kind, gain}] - at: giay tinh tu dau clip (co the am: whoosh bat dau truoc diem cat)."""
    if not s.get("enabled") or not clips:
        return []
    ev = []
    whoosh_on = set(s.get("whoosh_on") or ["fadewhite", "fadeblack", "fade", "dissolve"])
    hit_every = int(s.get("hit_every_cuts", 4) or 0)
    if s.get("hit_on_start", True):
        ev.append({"clip": 0, "at": 0.0, "kind": "hit", "gain": 1.0})
    n_cut = 0
    for i, c in enumerate(clips[1:], 1):
        name = c.get("transition", "cut")
        at = _cut_local(c, i)
        if name in whoosh_on:
            ev.append({"clip": i, "at": round(at - WHOOSH_PEAK, 3), "kind": "whoosh", "gain": 0.8})
        if name in ("fadewhite", "fadeblack") and s.get("hit_on_flash", True):
            ev.append({"clip": i, "at": round(at, 3), "kind": "hit", "gain": 0.9})
        elif name == "cut":
            n_cut += 1
            if hit_every and n_cut % hit_every == 0:
                ev.append({"clip": i, "at": 0.0, "kind": "hit", "gain": 0.55})
    for k, e_ in enumerate(ev):          # bien the (do cao) co dinh theo seed -> render lai giong het
        e_["variant"] = int(text_hash(seed, k)[:4], 16) % 3
    return ev


def synth(kind: str, variant: int = 0, sr: int = SR) -> np.ndarray:
    """Tong hop SFX mono float32 [-1, 1]."""
    rng = np.random.default_rng(1234 + variant)
    if kind == "whoosh":
        n = int(sr * 0.5)
        t = np.arange(n) / sr
        noise = rng.standard_normal(n).astype(np.float32)
        # loc thong thap 1 cuc co tan so cat quet len (nghe nhu gio vut qua) - lam bang cumsum theo khoi
        fc = 300 + 5200 * np.sin(np.pi * np.clip(t / 0.5, 0, 1)) ** 2 * (1 + 0.15 * variant)
        a = np.exp(-2 * np.pi * fc / sr).astype(np.float32)
        y = np.empty(n, np.float32)
        acc = 0.0
        for j in range(n):            # 24k mau -> nhanh, chi chay khi tao file
            acc = a[j] * acc + (1 - a[j]) * noise[j]
            y[j] = acc
        env = np.exp(-((t - WHOOSH_PEAK) / 0.11) ** 2)
        y = y * env
    elif kind == "hit":
        n = int(sr * 0.45)
        t = np.arange(n) / sr
        f0 = (62, 55, 70)[variant % 3]
        f = f0 + 90 * np.exp(-t / 0.03)                       # pitch drop -> cu "dap" bass
        phase = 2 * np.pi * np.cumsum(f) / sr
        body = np.sin(phase) * np.exp(-t / 0.16)
        click = rng.standard_normal(n) * np.exp(-t / 0.006) * 0.5
        y = np.tanh(1.8 * (body + click))
    else:
        raise ValueError(f"khong biet SFX '{kind}'")
    m = float(np.max(np.abs(y))) or 1.0
    return (y / m).astype(np.float32)


def _load_file(path: Path, sr: int = SR) -> np.ndarray | None:
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-t", "3", "-vn", "-ac", "1",
                        "-ar", str(sr), "-f", "f32le", "-"], capture_output=True, timeout=120)
    if r.returncode != 0 or not r.stdout:
        LOG.warning("Bo qua file SFX khong doc duoc: %s", path.name)
        return None
    y = np.frombuffer(r.stdout, dtype=np.float32).copy()
    m = float(np.max(np.abs(y))) or 1.0
    return y / m


def user_sfx(folder: str | Path | None) -> dict[str, list[Path]]:
    """File SFX cua ban: whoosh*.wav|mp3..., hit*.wav... (khong phan biet hoa thuong)."""
    out: dict[str, list[Path]] = {k: [] for k in SFX_KINDS}
    if not folder or not Path(folder).is_dir():
        return out
    for p in sorted(Path(folder).iterdir()):
        if p.suffix.lower() in (".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac"):
            for k in SFX_KINDS:
                if p.name.lower().startswith(k):
                    out[k].append(p)
    return out


def build_sfx_track(events: list[dict], starts: list[float], total: float, out: Path,
                    folder: str | Path | None = None, volume: float = 0.5) -> Path | None:
    """Ghep tat ca SFX vao 1 file WAV stereo 48 kHz dai dung `total`. Khong co su kien -> None."""
    if not events or total <= 0:
        return None
    n = int(round(total * SR))
    buf = np.zeros(n, np.float32)
    files = user_sfx(folder)
    cache: dict[tuple, np.ndarray | None] = {}
    placed = 0
    for e in events:
        ci = int(e["clip"])
        if ci >= len(starts):
            continue
        kind, var = e["kind"], int(e.get("variant", 0))
        lib = files.get(kind) or []
        key = (kind, var, bool(lib))
        if key not in cache:
            cache[key] = _load_file(lib[var % len(lib)]) if lib else synth(kind, var)
            if cache[key] is None:
                cache[key] = synth(kind, var)
        y = cache[key]
        if lib and kind == "whoosh":
            pk = int(np.argmax(np.abs(y)))                      # file cua ban: dat dinh am dung diem cat
            pos = int(round((starts[ci] + float(e["at"]) + WHOOSH_PEAK) * SR)) - pk
        else:
            pos = int(round((starts[ci] + float(e["at"])) * SR))
        a, b = max(0, pos), min(n, pos + len(y))
        if b <= a:
            continue
        buf[a:b] += y[a - pos:b - pos] * float(e.get("gain", 1.0))
        placed += 1
    if not placed:
        return None
    peak = float(np.max(np.abs(buf))) or 1.0
    buf = buf / max(1.0, peak) * float(volume)
    pcm = (np.clip(buf, -1, 1) * 32767).astype("<i2")
    stereo = np.repeat(pcm[:, None], 2, axis=1)
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(stereo.tobytes())
    return out
