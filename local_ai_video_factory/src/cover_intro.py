"""Dua doan POSE chua anh thumbnail len DAU video -> frame dau tien = anh dep nhat.

Instagram Reels lay frame dau lam anh bia mac dinh; TikTok tu chon anh bia nen khong anh huong.
Chen 1 clip ngan (~1.5s, lam tron theo so beat nhac de cac diem cat sau van dung nhip) bat dau DUNG
frame da chon lam anh, khong zoom/punch (frame dau khop anh), cat thang sang clip tiep theo.
"""
from __future__ import annotations

import copy

from .edit_planner import timeline_duration

COVER_SECONDS = 1.5


def cover_length(plan: dict, want: float = COVER_SECONDS) -> float:
    """Do dai doan mo dau: boi so chu ky beat (nhac da cat theo beat) gan `want` nhat, trong [1, 2.5]s."""
    bs = plan.get("beat_sync") or {}
    bpm = float(bs.get("bpm") or 0)
    if not bs.get("applied") or bpm <= 0:
        return want
    period = 60.0 / bpm * max(1, int(bs.get("beats_per_cut") or 1))
    k = max(1, round(want / period))
    while k * period > 2.5 and k > 1:
        k -= 1
    while k * period < 1.0:
        k += 1
    return round(k * period, 3)


def add_cover(plan: dict, clip: str, t: float, clip_dur: float, has_audio: bool,
              subject_x: float | None = None, template: dict | None = None) -> tuple[dict, str]:
    """Plan moi co clip mo dau [t, t+D] cua `clip`. Tra (plan, ghi_chu).
    template: clip cung nguon trong plan (lay crop / framing / mau); None -> clip dau cua plan."""
    p = copy.deepcopy(plan)
    for k in ("render", "validation", "qc"):
        p.pop(k, None)
    if not p.get("clips"):
        return p, "plan rong"
    D = cover_length(p)
    note = f"{D:.2f}s tu giay {t:.2f}"
    start = t
    if start + D > clip_dur - 0.05:                     # khong du sau frame anh -> lui diem bat dau
        start = max(0.0, clip_dur - 0.05 - D)
        D = min(D, clip_dur - 0.05 - start)
        note = f"{D:.2f}s tu giay {start:.2f} (anh o giay {t:.2f}, clip het som)"
    tpl = template or p["clips"][0]
    first = {
        "index": 0, "source": clip, "video_id": tpl.get("video_id"), "scene_id": "cover",
        "start": round(start, 3), "end": round(start + D, 3), "duration": round(D, 3),
        "role": "cover", "cover": True, "transition": "cut", "transition_duration": 0.0, "speed": 1.0,
        "framing": tpl.get("framing", "crop"), "crop": tpl.get("crop"),
        "subject_x": float(subject_x if subject_x is not None else tpl.get("subject_x", 0.5)),
        "zoom": False, "punch": [], "color": dict(tpl.get("color") or {}), "has_audio": bool(has_audio),
        "description": "anh bia (thumbnail)", "analysis_source": "cover",
    }
    old = p["clips"]
    old[0] = {**old[0], "transition": "cut", "transition_duration": 0.0}   # giu nhip: khong chong canh
    p["clips"] = [first] + old
    for i, c in enumerate(p["clips"]):
        c["index"] = i
    p["estimated_duration"] = timeline_duration(p)
    p["cover"] = {"source": clip, "photo_t": round(t, 3), "start": first["start"], "duration": first["duration"]}
    return p, note
