"""Tien ich dung chung: chay lenh, ffprobe, hash, ghi file nguyen tu, logging."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

LOG = logging.getLogger("vf")


# ------------------------------------------------------------------ logging
def setup_logging(log_file: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    root = logging.getLogger("vf")
    root.setLevel(level)
    root.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S")
    for h in list(root.handlers):
        root.removeHandler(h)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    root.addHandler(sh)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
    return root


# ------------------------------------------------------------------ commands
@dataclass
class CmdResult:
    returncode: int
    stdout: str
    stderr: str
    seconds: float
    cmd: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    def tail(self, n: int = 25) -> str:
        return "\n".join((self.stderr or self.stdout).strip().splitlines()[-n:])


def run(cmd: Sequence[str], timeout: float | None = None, check: bool = False,
        cwd: str | Path | None = None, env: dict | None = None) -> CmdResult:
    cmd = [str(c) for c in cmd]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=timeout, cwd=cwd, env=env)
        res = CmdResult(p.returncode, p.stdout, p.stderr, time.time() - t0, cmd)
    except subprocess.TimeoutExpired as e:
        res = CmdResult(124, e.stdout or "" if isinstance(e.stdout, str) else "",
                        f"TIMEOUT sau {timeout}s", time.time() - t0, cmd)
    except FileNotFoundError as e:
        res = CmdResult(127, "", f"Khong tim thay chuong trinh: {e}", time.time() - t0, cmd)
    if check and not res.ok:
        raise RuntimeError(f"Lenh loi ({res.returncode}): {' '.join(cmd[:6])}...\n{res.tail()}")
    return res


def which(name: str) -> str | None:
    return shutil.which(name)


# ------------------------------------------------------------------ ffprobe
@dataclass
class MediaInfo:
    path: str
    duration: float
    width: int
    height: int
    fps: float
    vcodec: str
    has_audio: bool
    acodec: str | None
    audio_channels: int
    rotation: int
    size_bytes: int
    pix_fmt: str | None = None

    @property
    def display_wh(self) -> tuple[int, int]:
        if abs(self.rotation) % 180 == 90:
            return self.height, self.width
        return self.width, self.height

    @property
    def orientation(self) -> str:
        w, h = self.display_wh
        r = w / h if h else 1.0
        if r > 1.1:
            return "landscape"
        if r < 0.9:
            return "portrait"
        return "square"

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["orientation"] = self.orientation
        return d


def _parse_rate(s: str | None) -> float:
    if not s or s in ("0/0", "N/A"):
        return 0.0
    if "/" in s:
        a, b = s.split("/", 1)
        try:
            return float(a) / float(b) if float(b) else 0.0
        except ValueError:
            return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def ffprobe(path: str | Path, timeout: float = 60) -> MediaInfo:
    """Doc metadata. Raise ValueError neu file hong / khong co video stream."""
    r = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
            timeout=timeout)
    if not r.ok:
        raise ValueError(f"ffprobe loi: {r.tail(5)}")
    try:
        d = json.loads(r.stdout or "{}")
    except json.JSONDecodeError as e:
        raise ValueError(f"ffprobe tra JSON hong: {e}") from e
    streams = d.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"
              and s.get("disposition", {}).get("attached_pic", 0) == 0), None)
    if v is None:
        raise ValueError("khong co video stream")
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fmt = d.get("format", {})
    dur = float(fmt.get("duration") or v.get("duration") or 0.0)
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            try:
                rot = int(float(sd["rotation"]))
            except (TypeError, ValueError):
                pass
    if not rot and "rotate" in (v.get("tags") or {}):
        try:
            rot = int(v["tags"]["rotate"])
        except ValueError:
            pass
    fps = _parse_rate(v.get("avg_frame_rate")) or _parse_rate(v.get("r_frame_rate"))
    return MediaInfo(
        path=str(path), duration=dur, width=int(v.get("width") or 0), height=int(v.get("height") or 0),
        fps=round(fps, 3), vcodec=v.get("codec_name", "?"), has_audio=a is not None,
        acodec=a.get("codec_name") if a else None, audio_channels=int(a.get("channels") or 0) if a else 0,
        rotation=rot, size_bytes=int(fmt.get("size") or Path(path).stat().st_size), pix_fmt=v.get("pix_fmt"),
    )


# ------------------------------------------------------------------ hash
def file_hash(path: str | Path, chunk: int = 4 * 1024 * 1024) -> str:
    """Hash nhanh, on dinh: kich thuoc + 4MB dau + 4MB giua + 4MB cuoi (sha1).
    Doc ca file 2GB qua Drive FUSE qua cham; 3 manh + size du phan biet video trong thuc te."""
    p = Path(path)
    size = p.stat().st_size
    h = hashlib.sha1(str(size).encode())
    with open(p, "rb") as f:
        offsets = [0] if size <= 3 * chunk else [0, max(0, size // 2 - chunk // 2), max(0, size - chunk)]
        for off in offsets:
            f.seek(off)
            h.update(f.read(chunk if size > 3 * chunk else size))
    return h.hexdigest()[:16]


def text_hash(*parts: Any) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


# ------------------------------------------------------------------ files
def atomic_write_text(path: str | Path, text: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=f".{p.name}.", suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, p)


def atomic_copy(src: str | Path, dst: str | Path) -> None:
    """Copy qua file tam roi doi ten - an toan voi Drive FUSE (khong de lai file do dang)."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.part")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def ensure_dirs(*paths: str | Path) -> None:
    for p in paths:
        if p:
            Path(p).mkdir(parents=True, exist_ok=True)


def chunked(seq: Sequence, n: int) -> Iterable[Sequence]:
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def safe_name(s: str, maxlen: int = 60) -> str:
    keep = "".join(c if c.isalnum() or c in "-_" else "_" for c in s)
    while "__" in keep:
        keep = keep.replace("__", "_")
    return keep.strip("_")[:maxlen] or "video"


def fmt_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    return f"{int(sec // 60)}:{sec % 60:05.2f}"
