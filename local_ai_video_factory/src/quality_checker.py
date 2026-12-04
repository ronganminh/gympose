"""Phase 12: QC sau render (ffprobe + ffmpeg), khong can nguoi duyet.

Kiem: file ton tai & decode duoc, duration hop le, dung 1080x1920 / H.264 / yuv420p, co audio AAC (neu yeu cau),
khong den toan bo (blackdetect), khong mat frame (so frame ~ duration*fps), khong clipping nang (volumedetect),
faststart (moov truoc mdat)."""
from __future__ import annotations

import re
from pathlib import Path

from .utils import ffprobe, run


def _black_ratio(path: Path, duration: float) -> float:
    r = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vf",
             "blackdetect=d=0.1:pic_th=0.98:pix_th=0.10", "-an", "-f", "null", "-"], timeout=900)
    total = sum(float(m) for m in re.findall(r"black_duration:([\d.]+)", r.stderr))
    return total / duration if duration > 0 else 1.0


def _decode_errors(path: Path) -> tuple[int, int]:
    """(so dong loi khi giai ma, so frame video doc duoc)."""
    r = run(["ffmpeg", "-hide_banner", "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "null", "-"],
            timeout=900)
    errs = [ln for ln in r.stderr.splitlines() if ln.strip()]
    c = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
             "stream=nb_read_packets", "-of", "csv=p=0", str(path)], timeout=300)
    try:
        frames = int((c.stdout or "0").strip().split(",")[0] or 0)
    except ValueError:
        frames = 0
    return (len(errs) + (0 if r.ok else 1)), frames


def _audio_stats(path: Path) -> dict:
    r = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-map", "0:a:0",
             "-af", "volumedetect", "-f", "null", "-"], timeout=900)
    out = {}
    m = re.search(r"max_volume:\s*(-?[\d.]+|-inf) dB", r.stderr)
    if m:
        out["max_volume_db"] = float(m.group(1)) if m.group(1) != "-inf" else -99.0
    m = re.search(r"mean_volume:\s*(-?[\d.]+|-inf) dB", r.stderr)
    if m:
        out["mean_volume_db"] = float(m.group(1)) if m.group(1) != "-inf" else -99.0
    hist = re.search(r"histogram_0db:\s*(\d+)", r.stderr)
    n = re.search(r"n_samples:\s*(\d+)", r.stderr)
    if hist and n and int(n.group(1)):
        out["clipped_ratio"] = int(hist.group(1)) / int(n.group(1))
    else:
        out["clipped_ratio"] = 0.0
    return out


def _faststart(path: Path) -> bool:
    with open(path, "rb") as f:
        head = f.read(1 << 20)
    i_moov, i_mdat = head.find(b"moov"), head.find(b"mdat")
    return i_moov != -1 and (i_mdat == -1 or i_moov < i_mdat)


def check(path: Path, plan: dict, cfg, require_audio: bool = True) -> dict:
    q = cfg["qc"]
    W, H = (int(x) for x in str(plan["resolution"]).lower().split("x"))
    res: dict = {"file": str(path), "checks": {}, "problems": []}

    def chk(name: str, ok: bool, detail: str = ""):
        res["checks"][name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            res["problems"].append(f"{name}: {detail}")

    if not path.exists() or path.stat().st_size < 1000:
        chk("file_exists", False, "khong co file hoac qua nho")
        res["ok"] = False
        return res
    chk("file_exists", True, f"{path.stat().st_size / 2**20:.1f} MB")
    try:
        info = ffprobe(path)
    except ValueError as e:
        chk("decodable", False, str(e))
        res["ok"] = False
        return res
    exp = float(plan.get("estimated_duration") or 0)
    tol = float(q["duration_tolerance"])
    chk("duration", info.duration > 0.5 and (not exp or abs(info.duration - exp) <= tol),
        f"{info.duration:.2f}s (du kien {exp:.2f}s)")
    chk("duration_limits", plan.get("min_duration", 0) - tol <= info.duration <= plan.get("max_duration", 1e9) + tol,
        f"{info.duration:.2f}s trong [{plan.get('min_duration')}, {plan.get('max_duration')}]")
    chk("resolution", (info.width, info.height) == (W, H), f"{info.width}x{info.height}")
    chk("codec_video", info.vcodec == "h264" and info.pix_fmt == "yuv420p", f"{info.vcodec}/{info.pix_fmt}")
    if require_audio:
        chk("audio_stream", info.has_audio and info.acodec == "aac", f"{info.acodec}")
    errs, frames = _decode_errors(path)
    chk("decode_errors", errs <= int(q["max_decode_errors"]), f"{errs} loi")
    exp_frames = info.duration * float(plan.get("fps", 30))
    chk("frames", frames >= 0.9 * exp_frames and frames > 0, f"{frames} frame / ~{exp_frames:.0f}")
    br = _black_ratio(path, info.duration)
    chk("not_black", br <= float(q["max_black_ratio"]), f"{100 * br:.0f}% thoi luong den")
    if info.has_audio:
        st = _audio_stats(path)
        res["audio"] = st
        peak = st.get("max_volume_db", -99)
        clipped = st.get("clipped_ratio", 0.0)
        chk("audio_clipping", not (peak >= float(q["clip_peak_db"]) and clipped > float(q["max_clipped_ratio"])),
            f"peak {peak} dB, {100 * clipped:.3f}% mau o 0 dB")
    chk("faststart", _faststart(path), "moov truoc mdat")
    res["duration"] = info.duration
    res["ok"] = not res["problems"]
    return res
