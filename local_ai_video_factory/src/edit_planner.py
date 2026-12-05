"""Phase 7: edit plan JSON + validate + tu sua.

Khong cho phep: timestamp am, end > duration video nguon, clip dai 0, source khong ton tai, timeline vuot
max_duration, audio path khong hop le, chuyen canh dai hon nua clip, speed ngoai [0.5, 2]."""
from __future__ import annotations

import copy
from pathlib import Path

from .fx import punch_times, sfx_events
from .story_generator import Story, choose_transition
from .utils import LOG, clamp, ffprobe, text_hash

PLAN_VERSION = 1


def choose_music(music_files: list[Path], seed: str) -> tuple[str | None, float]:
    """Chon 1 bai nhac hop le (doc duoc, co audio) theo seed co dinh -> render lai van ra cung bai."""
    if not music_files:
        return None, 0.0
    start = int(text_hash(seed)[:8], 16) % len(music_files)
    for i in range(len(music_files)):
        p = music_files[(start + i) % len(music_files)]
        try:
            r = __import__("subprocess").run(
                ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "format=duration",
                 "-of", "default=nw=1:nk=1", str(p)], capture_output=True, text=True, timeout=60)
            dur = float((r.stdout or "0").strip() or 0)
            if r.returncode == 0 and dur > 1:
                return str(p), dur
        except (ValueError, OSError):
            pass
        LOG.warning("Bo qua file nhac khong doc duoc: %s", p.name)
    return None, 0.0


def _framing(cfg_mode: str, shape: str) -> str:
    if cfg_mode in ("crop", "blur_fill"):
        return cfg_mode
    return "blur_fill" if shape == "landscape" else "crop"


def _color(m: dict, enabled: bool) -> dict:
    if not enabled:
        return {"brightness": 0.0, "contrast": 1.0, "saturation": 1.0}
    b = float(m.get("brightness", 125))
    adj = 0.0
    if b < 90:
        adj = clamp((90 - b) / 600, 0, 0.08)
    elif b > 175:
        adj = -clamp((b - 175) / 800, 0, 0.06)
    return {"brightness": round(adj, 3), "contrast": 1.04, "saturation": 1.08}


def build_plan(story: Story, render_id: str, cfg, music: tuple[str | None, float],
               logo: str | None = None, music_offset: float = 0.0, beat_info: dict | None = None,
               beats: list[float] | None = None) -> dict:
    """beats: moc beat tren timeline video (sau khi cat theo beat) -> punch zoom roi dung nhip."""
    e, v, a = cfg["editing"], cfg["video"], cfg["audio"]
    clips = []
    for i, sc in enumerate(story.clips):
        tname, tdur = choose_transition(render_id, i, e)
        c = sc.cand
        m = c.scene.metrics
        static = c.ai.get("camera_motion") in ("static", "unknown") and m.get("motion", 0) < 0.03
        clips.append({
            "index": i,
            "source": c.source,
            "video_id": c.video_id,
            "scene_id": c.scene.scene_id,
            "start": round(sc.start, 3),
            "end": round(sc.end, 3),
            "duration": round(sc.duration, 3),
            "role": sc.role,
            "transition": tname,
            "transition_duration": tdur,
            "speed": sc.speed,
            "framing": _framing(v.get("framing", "auto"), c.shape),
            "crop": c.crop,
            "subject_x": float(c.ai.get("subject_center_x", m.get("subject_x", 0.5))),
            "zoom": bool(e.get("zoom")) and (static or sc.role == "hook"),
            "color": _color(m, bool(e.get("color_normalize"))),
            "has_audio": bool(c.has_audio),
            "description": c.ai.get("description", ""),
            "analysis_source": c.ai.get("_source", "ai"),
        })
    music_path, music_dur = music if e.get("auto_music") else (None, 0.0)
    any_audio = any(c["has_audio"] for c in clips) and a.get("keep_original_audio", True)
    plan = {
        "plan_version": PLAN_VERSION,
        "render_id": render_id,
        "title": story.title,
        "overlay_text": story.overlay_text if e.get("text_overlay") else "",
        "style": story.style,
        "story_source": story.source,
        "target_duration": float(v["target_duration"]),
        "min_duration": float(v["min_duration"]),
        "max_duration": float(v["max_duration"]),
        "aspect_ratio": v.get("aspect_ratio", "9:16"),
        "resolution": v["resolution"],
        "fps": int(v["fps"]),
        "clips": clips,
        "audio": {
            "source": music_path,
            "source_duration": round(music_dur, 2),
            "offset": round(float(music_offset), 3) if music_path else 0.0,
            "volume": float(a["music_volume"]),
            "fade_in": float(a["fade_in"]),
            "fade_out": float(a["fade_out"]),
            "use_original": bool(any_audio),
            "original_volume": float(a["original_volume_with_music"] if music_path else a["original_volume"]),
            "loudnorm": bool(a.get("loudnorm", True)),
            "target_lufs": float(a.get("target_lufs", -14)),
        },
        "subtitles": {"enabled": bool(e.get("auto_subtitle")) and any_audio},
        "logo": logo if logo and Path(logo).exists() else None,
    }
    if beat_info:
        plan["beat_sync"] = beat_info
    apply_fx(plan, cfg, beats)
    plan["estimated_duration"] = timeline_duration(plan)
    plan["plan_hash"] = text_hash(plan["clips"], plan["audio"])
    return plan


def apply_fx(plan: dict, cfg, beats: list[float] | None = None) -> dict:
    """Punch zoom theo beat + sound effect (mac dinh tat). Goi lai sau fix_plan (clip co the bi bo/cat)."""
    e, s = cfg["editing"], cfg.get("sfx") or {}
    clips = plan["clips"]
    for c, hits in zip(clips, punch_times(clips, beats, e)):
        c["punch"] = hits
    plan.pop("punch_zoom", None)
    plan.pop("sfx", None)
    if e.get("punch_zoom"):
        plan["punch_zoom"] = {"amount": float(e.get("punch_zoom_amount", 0.12)),
                              "duration": float(e.get("punch_zoom_duration", 0.3))}
    ev = sfx_events(clips, s, plan.get("render_id", ""))
    if ev:
        plan["sfx"] = {"events": ev, "folder": cfg.get("sfx_folder"), "volume": float(s.get("volume", 0.5))}
    return plan


def timeline_duration(plan: dict) -> float:
    cl = plan.get("clips", [])
    return round(sum(c["duration"] for c in cl) - sum(c.get("transition_duration", 0) for c in cl[1:]), 3)


# ------------------------------------------------------------------ validate / fix
def validate_plan(plan: dict, source_durations: dict[str, float]) -> list[str]:
    errs: list[str] = []
    cl = plan.get("clips") or []
    if not cl:
        return ["khong co clip nao"]
    if plan.get("aspect_ratio") != "9:16":
        errs.append(f"aspect_ratio {plan.get('aspect_ratio')} != 9:16")
    for c in cl:
        tag = f"clip {c.get('index')}"
        src = c.get("source")
        if not src or not Path(src).exists():
            errs.append(f"{tag}: source khong ton tai ({src})")
            continue
        dur = source_durations.get(src)
        s, e_ = float(c.get("start", -1)), float(c.get("end", -1))
        if s < 0 or e_ < 0:
            errs.append(f"{tag}: timestamp am ({s}, {e_})")
        if dur is not None and e_ > dur + 0.05:
            errs.append(f"{tag}: end {e_:.2f} > duration nguon {dur:.2f}")
        if e_ - s <= 0.05 or c.get("duration", 0) <= 0.05:
            errs.append(f"{tag}: thoi luong = 0")
        sp = float(c.get("speed", 1))
        if not (0.5 <= sp <= 2.0):
            errs.append(f"{tag}: speed {sp} ngoai [0.5, 2]")
        if abs((e_ - s) / max(sp, 1e-6) - float(c.get("duration", 0))) > 0.05:
            errs.append(f"{tag}: duration khong khop (end-start)/speed")
    for prev, c in zip(cl, cl[1:]):
        td = float(c.get("transition_duration", 0))
        if td < 0 or td >= min(prev["duration"], c["duration"]) / 2:
            errs.append(f"clip {c.get('index')}: chuyen canh {td}s qua dai so voi clip")
    total = timeline_duration(plan)
    if total > plan["max_duration"] + 0.05:
        errs.append(f"timeline {total:.1f}s vuot max {plan['max_duration']}s")
    if total <= 0:
        errs.append("timeline <= 0")
    au = plan.get("audio") or {}
    if au.get("source"):
        if not Path(au["source"]).exists():
            errs.append(f"audio khong ton tai: {au['source']}")
        else:
            try:
                ffprobe_audio_ok = __import__("subprocess").run(
                    ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name",
                     "-of", "csv=p=0", au["source"]], capture_output=True, text=True, timeout=60)
                if ffprobe_audio_ok.returncode != 0 or not ffprobe_audio_ok.stdout.strip():
                    errs.append(f"audio khong doc duoc: {au['source']}")
            except OSError as ex:
                errs.append(f"audio loi: {ex}")
    if plan.get("logo") and not Path(plan["logo"]).exists():
        errs.append(f"logo khong ton tai: {plan['logo']}")
    return errs


def fix_plan(plan: dict, source_durations: dict[str, float]) -> tuple[dict, list[str]]:
    p = copy.deepcopy(plan)
    fixes: list[str] = []
    keep = []
    for c in p["clips"]:
        src = c.get("source")
        if not src or not Path(src).exists():
            fixes.append(f"bo clip {c.get('index')}: source khong ton tai")
            continue
        dur = source_durations.get(src, float("inf"))
        s = clamp(float(c.get("start", 0)), 0, max(0.0, dur - 0.1))
        e_ = clamp(float(c.get("end", s + 1)), 0, dur)
        if e_ - s < 0.3:
            fixes.append(f"bo clip {c.get('index')}: doan con lai qua ngan")
            continue
        sp = clamp(float(c.get("speed", 1) or 1), 0.5, 2.0)
        c.update(start=round(s, 3), end=round(e_, 3), speed=sp, duration=round((e_ - s) / sp, 3))
        keep.append(c)
    p["clips"] = keep
    for i, c in enumerate(keep):
        c["index"] = i
        if i == 0:
            c["transition"], c["transition_duration"] = "cut", 0.0
        else:
            lim = min(keep[i - 1]["duration"], c["duration"]) / 2 - 0.05
            if float(c.get("transition_duration", 0)) >= lim:
                c["transition_duration"] = round(max(0.0, lim * 0.8), 3)
                fixes.append(f"rut ngan chuyen canh clip {i}")
                if c["transition_duration"] < 0.1:
                    c["transition"], c["transition_duration"] = "cut", 0.0
    # vuot max_duration -> bo bot clip cuoi (truoc closing), roi cat ngan clip
    while keep and timeline_duration(p) > p["max_duration"] + 0.05:
        if len(keep) > 3:
            drop = keep.pop(-2)
            fixes.append(f"bo clip {drop['index']} de khong vuot max_duration")
        else:
            over = timeline_duration(p) - p["max_duration"]
            c = max(keep, key=lambda x: x["duration"])
            c["end"] = round(c["end"] - over * c["speed"] - 0.05, 3)
            c["duration"] = round((c["end"] - c["start"]) / c["speed"], 3)
            fixes.append("cat ngan clip dai nhat de khong vuot max_duration")
    for i, c in enumerate(keep):
        c["index"] = i
    au = p.get("audio") or {}
    if au.get("source") and not Path(au["source"]).exists():
        au["source"] = None
        fixes.append("bo nhac nen: file khong ton tai")
    if p.get("logo") and not Path(p["logo"]).exists():
        p["logo"] = None
        fixes.append("bo logo: file khong ton tai")
    p["estimated_duration"] = timeline_duration(p)
    return p, fixes


def finalize_plan(plan: dict, source_durations: dict[str, float], max_rounds: int = 3) -> tuple[dict, list[str]]:
    """validate -> fix -> validate. Raise ValueError neu van loi."""
    all_fixes: list[str] = []
    for _ in range(max_rounds):
        errs = validate_plan(plan, source_durations)
        if not errs:
            plan["validation"] = {"ok": True, "fixes": all_fixes}
            return plan, all_fixes
        # file nhac khong doc duoc -> bo nhac
        if any(e.startswith("audio khong doc duoc") or e.startswith("audio loi") for e in errs):
            plan["audio"]["source"] = None
            all_fixes.append("bo nhac nen: khong doc duoc")
        plan, fixes = fix_plan(plan, source_durations)
        all_fixes += fixes
        if not plan["clips"]:
            break
    errs = validate_plan(plan, source_durations)
    if errs:
        raise ValueError("edit plan van loi sau khi sua: " + "; ".join(errs))
    plan["validation"] = {"ok": True, "fixes": all_fixes}
    return plan, all_fixes


def source_durations_from(paths: list[str]) -> dict[str, float]:
    out = {}
    for p in set(paths):
        try:
            out[p] = ffprobe(p).duration
        except (ValueError, OSError):
            pass
    return out
