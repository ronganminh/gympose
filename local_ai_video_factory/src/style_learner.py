"""Hoc phong cach edit (nhip cat, chuyen canh, nhac) tu cac video mau -> EDITSTYLE.md + style.json.

Chi DO so lieu tu video mau, khong lay hinh / nhac / chu cua video mau vao video thanh pham.
Cach do nhip cat (FFmpeg scene score, gop cat sat nhau < 0.25s, phan vi do dai shot) phong theo
open-edits/skills/reverse-engineer/scripts/study.py (MIT License, Copyright (c) 2026 Kevin Bahrabadi).

Do duoc:
  - nhip cat: so shot, cat/phut, do dai shot trung vi / p10 / p90, hook (shot dau)
  - kieu chuyen canh tai moi diem cat: cut (cat thang) / flash (chop trang) / black (chop den) / dissolve (hoa tan)
  - nhac: BPM, ti le diem cat roi dung beat (so voi xac suat trung ngau nhien), so beat moi lan cat
  - do to (LUFS), thoi luong
Khong do (ghi 'chua do' trong EDITSTYLE.md): zoom/whip, speed ramp, hieu ung chu, sound effect, mau.
"""
from __future__ import annotations

import json
import re
import statistics
import subprocess
from pathlib import Path

import numpy as np

from .beat_detector import detect_beats
from .utils import LOG, atomic_write_text, clamp, ffprobe

VEXT = (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi")
FPS = 10.0            # tan so lay mau khung hinh de xet chuyen canh
MAX_SECONDS = 180.0   # video mau chi xet toi da 3 phut dau (video viral thuong < 90s)
ON_BEAT_TOL = 0.08    # diem cat cach beat <= 80ms -> tinh la "dung beat"
MAX_CLIPS = 24        # tran so clip / video. Do RAM FFmpeg render 1080x1920 (Windows): 15 clip 2.4 GB, 24 clip 3.4 GB


# ------------------------------------------------------------------ do tung video
def detect_cut_clusters(path: str, threshold: float = 0.3, max_seconds: float = MAX_SECONDS) -> list[tuple[float, float]]:
    """Diem cat (bat dau, ket thuc cum). Cac lan doi canh cach nhau < 0.25s (vd chop flash: vao trang roi ra)
    gop thanh 1 cum."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-t", f"{max_seconds:.1f}", "-i", path,
                        "-vf", f"select='gt(scene,{threshold})',showinfo", "-an", "-f", "null", "-"],
                       capture_output=True, text=True, timeout=900)
    ts = [float(m.group(1)) for m in re.finditer(r"pts_time:([0-9.]+)", r.stderr)]
    out: list[list[float]] = []
    for t in ts:
        if out and t - out[-1][1] <= 0.25:
            out[-1][1] = t
        else:
            out.append([t, t])
    return [(round(a, 3), round(b, 3)) for a, b in out]


def detect_cuts(path: str, threshold: float = 0.3, max_seconds: float = MAX_SECONDS) -> list[float]:
    return [a for a, _ in detect_cut_clusters(path, threshold, max_seconds)]


def luma_series(path: str, max_seconds: float = MAX_SECONDS, fps: float = FPS) -> tuple[np.ndarray, np.ndarray]:
    """(do sang trung binh moi khung, do khac biet voi khung truoc) o `fps` khung/giay, anh xam 96px."""
    w, h = 96, 160
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-t", f"{max_seconds:.1f}", "-i", path,
                        "-vf", f"fps={fps},scale={w}:{h},format=gray", "-f", "rawvideo", "-"],
                       capture_output=True, timeout=900)
    a = np.frombuffer(r.stdout, dtype=np.uint8)
    n = len(a) // (w * h)
    if n == 0:
        return np.zeros(0), np.zeros(0)
    fr = a[: n * w * h].reshape(n, h, w).astype(np.float32)
    lum = fr.mean(axis=(1, 2))
    diff = np.zeros(n, np.float32)
    diff[1:] = np.abs(fr[1:] - fr[:-1]).mean(axis=(1, 2))
    return lum, diff


def classify_transition(t: float, lum: np.ndarray, diff: np.ndarray, fps: float = FPS) -> str:
    k = int(round(t * fps))
    n = len(lum)
    if n < 8 or k <= 0 or k >= n - 1:
        return "cut"
    before = lum[max(0, k - 6): max(1, k - 3)]
    after = lum[min(n - 1, k + 3): min(n, k + 7)]
    lb = float(np.median(before)) if len(before) else float(lum[max(0, k - 1)])
    la = float(np.median(after)) if len(after) else float(lum[min(n - 1, k + 1)])
    win = lum[max(0, k - 2): min(n, k + 3)]
    if win.max() > max(lb, la) + 45 and win.max() > 170:
        return "flash"
    if win.min() < 25 and win.min() < min(lb, la) - 30:
        return "black"
    d = diff[max(1, k - 3): min(n, k + 4)]
    if len(d) >= 3 and d.max() > 0:
        strong = int((d > 0.35 * d.max()).sum())
        top2 = np.sort(d)[-2:]
        if strong >= 3 and top2[-1] < 2.2 * top2[0]:
            return "dissolve"
    return "cut"


def loudness_lufs(path: str, max_seconds: float = MAX_SECONDS) -> float | None:
    r = subprocess.run(["ffmpeg", "-nostats", "-nostdin", "-t", f"{max_seconds:.1f}", "-i", path,
                        "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True, timeout=900)
    m = re.findall(r"^\s+I:\s+(-?[0-9.]+) LUFS", r.stderr, re.M)
    return float(m[-1]) if m else None


def _pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    return s[min(len(s) - 1, int(p * (len(s) - 1)))] if s else 0.0


def analyze_reference(path: str | Path, threshold: float = 0.3) -> dict:
    path = str(path)
    info = ffprobe(path)
    dur = min(float(info.duration), MAX_SECONDS)
    clusters = [(a, b) for a, b in detect_cut_clusters(path, threshold) if 0.15 < a < dur - 0.15]
    cuts = [a for a, _ in clusters]
    edges = [0.0] + cuts + [dur]
    shots = [edges[i + 1] - edges[i] for i in range(len(edges) - 1) if edges[i + 1] - edges[i] > 0.04]
    lum, diff = luma_series(path)
    kinds = [classify_transition(c, lum, diff) for c in cuts]
    out = {
        "file": Path(path).name,
        "duration": round(dur, 2),
        "width": info.width, "height": info.height,
        "shots": len(shots),
        "cuts_per_min": round(len(cuts) / dur * 60, 1) if dur > 0 else 0,
        "shot_median": round(statistics.median(shots), 2) if shots else dur,
        "shot_p10": round(_pct(shots, 0.1), 2),
        "shot_p90": round(_pct(shots, 0.9), 2),
        "hook": round(shots[0], 2) if shots else dur,
        "cuts_first_3s": sum(1 for c in cuts if c <= 3.0),
        "transitions": {k: kinds.count(k) for k in ("cut", "flash", "black", "dissolve")},
        "has_audio": bool(info.has_audio),
        "bpm": None, "beat_conf": None, "on_beat_ratio": None, "on_beat_chance": None, "beats_per_cut": None,
        "lufs": None,
    }
    if info.has_audio:
        b = detect_beats(path, max_seconds=MAX_SECONDS)
        out["lufs"] = loudness_lufs(path)
        if b["beats"] and b["bpm"] > 0:
            beats = np.asarray(b["beats"])
            period = 60.0 / b["bpm"]
            # chop flash: beat co the roi vao dau hoac cuoi cum -> lay khoang cach nho nhat
            near = [min(float(np.min(np.abs(beats - a))), float(np.min(np.abs(beats - b)))) for a, b in clusters]
            out["bpm"] = b["bpm"]
            out["beat_conf"] = b["confidence"]
            out["on_beat_ratio"] = round(sum(1 for x in near if x <= ON_BEAT_TOL) / len(near), 2) if near else None
            out["on_beat_chance"] = round(min(1.0, 2 * ON_BEAT_TOL / period), 2)
            if shots:
                out["beats_per_cut"] = round(statistics.median(shots) / period, 2)
    return out


# ------------------------------------------------------------------ tong hop + suy ra cau hinh
def _med(rows: list[dict], key: str) -> float | None:
    v = [r[key] for r in rows if r.get(key) is not None]
    return round(float(statistics.median(v)), 2) if v else None


def summarize(rows: list[dict]) -> dict:
    tr = {k: sum(r["transitions"][k] for r in rows) for k in ("cut", "flash", "black", "dissolve")}
    n_cuts = sum(tr.values())
    s = {k: _med(rows, k) for k in ("duration", "cuts_per_min", "shot_median", "shot_p10", "shot_p90", "hook",
                                    "bpm", "on_beat_ratio", "on_beat_chance", "beats_per_cut", "lufs")}
    s["videos"] = len(rows)
    s["cuts_total"] = n_cuts
    s["transition_share"] = {k: round(v / n_cuts, 2) for k, v in tr.items()} if n_cuts else {}
    return s


def derive_settings(s: dict) -> tuple[dict, list[str]]:
    """Tra (style dict de ghi de cau hinh, ly do tung muc)."""
    st: dict = {"video": {}, "editing": {}, "audio": {}}
    why: list[str] = []
    if s.get("duration"):
        t = clamp(s["duration"], 15, 60)
        st["video"].update(target_duration=round(t, 1), min_duration=round(max(10, t * 0.6), 1),
                           max_duration=round(min(90, max(t * 1.4, t + 5)), 1))
        why.append(f"Thoi luong muc tieu {t:.0f}s = trung vi thoi luong video mau ({s['duration']}s), kep 15-60s")
    if s.get("shot_median"):
        lo = clamp(s.get("shot_p10") or s["shot_median"] * 0.5, 0.4, 3.0)
        hi = clamp(max(s.get("shot_p90") or s["shot_median"] * 2, lo + 0.3), 0.8, 8.0)
        st["editing"].update(min_clip_duration=round(lo, 2), max_clip_duration=round(hi, 2))
        why.append(f"Do dai clip {lo:.2f}-{hi:.2f}s = phan vi 10-90 do dai shot (trung vi {s['shot_median']}s)")
    if s.get("shot_median"):
        t = st["video"].get("target_duration", 35.0)
        avg = (st["editing"]["min_clip_duration"] + st["editing"]["max_clip_duration"]) / 2
        need = int(-(-t // avg)) + 2
        if need > MAX_CLIPS:                       # cat qua day cho thoi luong nay -> rut ngan video (giu RAM an toan)
            t = round(max(10.0, (MAX_CLIPS - 2) * avg), 1)
            st["video"].update(target_duration=t, min_duration=round(max(8, t * 0.6), 1),
                               max_duration=round(max(t + 5, t * 1.4), 1))
            why.append(f"Rut thoi luong con {t}s: nhip {avg:.2f}s/clip can > {MAX_CLIPS} clip (gioi han RAM khi render)")
            need = MAX_CLIPS
        st["editing"]["max_scenes"] = int(clamp(need, 15, MAX_CLIPS))
        why.append(f"Toi da {st['editing']['max_scenes']} clip / video (du cho nhip cat nay, <= {MAX_CLIPS} de khong tran RAM)")
    if s.get("hook"):
        h = clamp(s["hook"], 0.6, 4.0)
        st["editing"]["hook_max_seconds"] = round(h, 2)
        why.append(f"Hook toi da {h:.2f}s = trung vi do dai shot dau tien")
    share = s.get("transition_share") or {}
    if share:
        mix = {"cut": share.get("cut", 0), "fadewhite": share.get("flash", 0),
               "fadeblack": share.get("black", 0), "fade": share.get("dissolve", 0)}
        mix = {k: v for k, v in mix.items() if v >= 0.05}
        if not mix:
            mix = {"cut": 1.0}
        st["editing"]["auto_transition"] = list(mix) != ["cut"]
        st["editing"]["transition_mix"] = mix
        if share.get("dissolve", 0) >= 0.05:
            st["editing"]["transition_duration"] = 0.3
        st["editing"]["flash_duration"] = 0.15
        why.append("Ti le chuyen canh: " + ", ".join(f"{k} {v:.0%}" for k, v in mix.items())
                   + f" (dem tren {s['cuts_total']} diem cat)")
    if s.get("on_beat_ratio") is not None:
        chance = s.get("on_beat_chance") or 0.3
        on = s["on_beat_ratio"] >= max(0.5, chance + 0.2)
        st["editing"]["beat_sync"] = bool(on)
        if on and s.get("beats_per_cut"):
            bpc = min((1, 2, 4), key=lambda x: abs(x - s["beats_per_cut"]))
            st["editing"]["beats_per_cut"] = bpc
            why.append(f"Cat theo beat: {s['on_beat_ratio']:.0%} diem cat dung beat (ngau nhien chi ~{chance:.0%}), "
                       f"moi lan cat ~{s['beats_per_cut']} beat -> beats_per_cut={bpc}")
        else:
            why.append(f"Khong ep cat theo beat: chi {s['on_beat_ratio']:.0%} diem cat dung beat "
                       f"(ngau nhien ~{chance:.0%})")
    if s.get("lufs") is not None:
        lufs = clamp(round(s["lufs"]), -16, -9)
        st["audio"]["target_lufs"] = lufs
        why.append(f"Do to {lufs} LUFS (trung vi video mau {s['lufs']} LUFS, kep -16..-9)")
    return {k: v for k, v in st.items() if v}, why


# ------------------------------------------------------------------ bao cao
def render_markdown(rows: list[dict], s: dict, st: dict, why: list[str], ref_dir: str) -> str:
    L = ["# EDITSTYLE: hoc tu video mau", "",
         f"Nguon: `{ref_dir}` ({s['videos']} video). Chi do so lieu; khong dung hinh/nhac cua video mau.", "",
         "## Do duoc tren tung video", "",
         "| video | dai (s) | shot | cat/phut | shot trung vi (s) | hook (s) | cut/flash/black/dissolve | BPM | dung beat | LUFS |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        t = r["transitions"]
        ob = f"{r['on_beat_ratio']:.0%} (ngau nhien {r['on_beat_chance']:.0%})" if r["on_beat_ratio"] is not None else "-"
        L.append(f"| {r['file'][:40]} | {r['duration']} | {r['shots']} | {r['cuts_per_min']} | {r['shot_median']} | "
                 f"{r['hook']} | {t['cut']}/{t['flash']}/{t['black']}/{t['dissolve']} | {r['bpm'] or '-'} | {ob} | "
                 f"{r['lufs'] if r['lufs'] is not None else '-'} |")
    L += ["", "## Tong hop (trung vi)", ""]
    for k, lab in [("duration", "Thoi luong (s)"), ("cuts_per_min", "Cat / phut"), ("shot_median", "Shot trung vi (s)"),
                   ("shot_p10", "Shot p10 (s)"), ("shot_p90", "Shot p90 (s)"), ("hook", "Hook (s)"), ("bpm", "BPM nhac"),
                   ("on_beat_ratio", "Ti le cat dung beat"), ("beats_per_cut", "So beat moi lan cat"),
                   ("lufs", "Do to (LUFS)")]:
        L.append(f"- {lab}: {s.get(k) if s.get(k) is not None else 'khong do duoc'}")
    if s.get("transition_share"):
        L.append("- Chuyen canh: " + ", ".join(f"{k} {v:.0%}" for k, v in s["transition_share"].items()))
    L += ["", "## Ap vao pipeline (style.json)", ""] + [f"- {w}" for w in why]
    L += ["", "```json", json.dumps(st, indent=2, ensure_ascii=False), "```", "",
          "## Chua do (can nhin bang mat / chinh tay)", "",
          "- Zoom, whip pan, lac hinh, speed ramp (tua nhanh/cham)",
          "- Hieu ung chu, sticker, sound effect (whoosh, bass drop)",
          "- Mau / LUT",
          "- Kieu flash phat hien bang do sang; chuyen canh dang slide/zoom co the bi tinh la 'cut' hoac 'dissolve'",
          ""]
    return "\n".join(L)


def learn(ref_dir: str | Path, out_dir: str | Path, threshold: float = 0.3) -> dict:
    ref_dir, out_dir = Path(ref_dir), Path(out_dir)
    vids = sorted(p for p in ref_dir.iterdir() if p.is_file() and p.suffix.lower() in VEXT) if ref_dir.is_dir() else []
    if not vids:
        raise FileNotFoundError(f"khong co video mau trong {ref_dir}")
    rows, errors = [], []
    for p in vids:
        try:
            LOG.info("Do phong cach: %s", p.name)
            rows.append(analyze_reference(p, threshold))
        except Exception as e:  # noqa: BLE001
            LOG.warning("Bo qua %s: %s", p.name, e)
            errors.append({"file": p.name, "error": str(e)})
    if not rows:
        raise ValueError(f"khong do duoc video mau nao: {errors}")
    s = summarize(rows)
    st, why = derive_settings(s)
    out_dir.mkdir(parents=True, exist_ok=True)
    style = {"_meta": {"source": str(ref_dir), "videos": [r["file"] for r in rows], "summary": s, "reasons": why,
                       "errors": errors}, **st}
    atomic_write_text(out_dir / "style.json", json.dumps(style, indent=2, ensure_ascii=False))
    atomic_write_text(out_dir / "EDITSTYLE.md", render_markdown(rows, s, st, why, str(ref_dir)))
    atomic_write_text(out_dir / "references.json", json.dumps(rows, indent=2, ensure_ascii=False))
    return {"rows": rows, "summary": s, "style": st, "reasons": why, "errors": errors,
            "style_path": str(out_dir / "style.json"), "md_path": str(out_dir / "EDITSTYLE.md")}
