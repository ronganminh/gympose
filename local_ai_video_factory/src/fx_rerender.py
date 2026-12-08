"""Render lai video DA XONG voi hieu ung moi (punch zoom + sound effect) de so sanh A/B.

Doc `<output>/*.plan.json` (plan cuoi cung cua video thanh pham), GIU NGUYEN clip / diem cat / nhac / tieu de,
chi tinh lai hieu ung theo config hien tai roi render ra thu muc khac (vd output_fx/). Khong can Ollama / GPU.
"""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

from . import quality_checker, video_renderer
from .beat_detector import beat_grid, detect_beats
from .edit_planner import apply_fx, timeline_duration
from .subtitle_generator import write_ass
from .utils import LOG, atomic_copy, atomic_write_text, ensure_dirs


def plan_beats(plan: dict, cache_dir: Path | None) -> list[float] | None:
    """Moc beat tren timeline cua plan (cung offset nhac nhu lan render goc)."""
    au = plan.get("audio") or {}
    src = au.get("source")
    if not src or not Path(src).exists():
        return None
    if plan.get("beat_sync") and not plan["beat_sync"].get("applied"):
        return None                          # lan goc da danh gia nhac khong ro nhip
    info = detect_beats(src, cache_dir)
    if not info["beats"]:
        return None
    return beat_grid(info, timeline_duration(plan) + 5, float(au.get("offset") or 0.0), 1)


def rerender(plan_file: Path, cfg, out_dir: Path, work_root: Path, suffix: str = "_FX",
             subtitles=None, log_file: Path | None = None) -> dict:
    """Tra {ok, out, skipped?, error?, qc?}. Da co file dau ra -> bo qua (chay lai notebook khong lam lai)."""
    plan_file = Path(plan_file)
    stem = plan_file.name[:-len(".plan.json")]
    out = Path(out_dir) / f"{stem}{suffix}.mp4"
    if out.exists() and out.stat().st_size > 1000:
        return {"ok": True, "out": str(out), "skipped": True}
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    missing = [c["source"] for c in plan["clips"] if not Path(c["source"]).exists()]
    if missing:
        return {"ok": False, "out": str(out), "error": f"thieu clip nguon: {missing[0]}"}
    plan = copy.deepcopy(plan)
    for k in ("render", "validation"):
        plan.pop(k, None)
    au = plan.get("audio") or {}
    if au.get("source") and not Path(au["source"]).exists():
        au["source"] = None                      # nhac da bi xoa/doi ten -> render khong nhac
    beats = plan_beats(plan, Path(cfg["state_folder"]) / "beats")
    apply_fx(plan, cfg, beats)
    work = Path(work_root) / stem
    ensure_dirs(work, out.parent)
    W, H = (int(x) for x in str(plan["resolution"]).lower().split("x"))
    cues = []
    if subtitles is not None and (plan.get("subtitles") or {}).get("enabled"):
        try:
            cues, _ = subtitles.transcribe_plan(plan, work)
            subtitles.release()
        except Exception as e:  # noqa: BLE001
            LOG.warning("  phu de loi (bo qua): %s", e)
    s, e = cfg["subtitle"], cfg["editing"]
    if not e.get("text_overlay"):
        plan["overlay_text"] = ""                # tat chu tieu de theo config hien tai
    ass = write_ass(work / "subs.ass", W, H, cues, plan.get("overlay_text", ""),
                    float(e.get("overlay_seconds", 2.5)), s["font"], int(s["font_size"]))
    local = work / out.name
    rr = video_renderer.render(plan, local, work, ass, cfg, log_file)
    if not rr["ok"]:
        shutil.rmtree(work, ignore_errors=True)
        return {"ok": False, "out": str(out), "error": " || ".join(rr["errors"])}
    plan["render"] = rr
    qc = quality_checker.check(local, {**plan, "estimated_duration": rr["duration"]}, cfg, require_audio=True)
    atomic_copy(local, out)
    atomic_write_text(out.with_name(out.stem + ".plan.json"), json.dumps({**plan, "qc": qc}, ensure_ascii=False,
                                                                         indent=2))
    shutil.rmtree(work, ignore_errors=True)
    n_punch = sum(len(c.get("punch") or []) for c in plan["clips"])
    n_sfx = len((plan.get("sfx") or {}).get("events") or [])
    LOG.info("  FX xong: %s | %d punch, %d sfx, render %s, QC %s", out.name, n_punch, n_sfx, rr["options"],
             "dat" if qc.get("ok") else qc.get("problems"))
    return {"ok": True, "out": str(out), "qc": qc, "punch": n_punch, "sfx": n_sfx, "render": rr["options"],
            "source_video": str(plan_file.with_name(stem + ".mp4"))}


def side_by_side(a: Path, b: Path, out: Path, height: int = 640) -> Path:
    """Ghep A | B canh nhau (tieng lay tu B) de xem nhanh. Ngan hon thi dung khung cuoi."""
    from .utils import run
    w = int(height * 9 / 16) // 2 * 2
    fc = (f"[0:v]scale={w}:{height},setsar=1,drawtext=text='A goc':x=10:y=10:fontsize=28:fontcolor=white:"
          f"box=1:boxcolor=black@0.5[a];"
          f"[1:v]scale={w}:{height},setsar=1,drawtext=text='B zoom+sfx':x=10:y=10:fontsize=28:fontcolor=white:"
          f"box=1:boxcolor=black@0.5[b];[a][b]hstack=inputs=2:shortest=1[v]")
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(a), "-i", str(b), "-filter_complex", fc, "-map", "[v]",
           "-map", "1:a?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-c:a", "aac", "-b:a", "128k",
           "-movflags", "+faststart", str(out)]
    r = run(cmd, timeout=1800)
    if not r.ok:                                 # drawtext thieu font -> bo nhan
        fc2 = fc.replace(",drawtext=text='A goc':x=10:y=10:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.5", "")
        fc2 = fc2.replace(",drawtext=text='B zoom+sfx':x=10:y=10:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.5", "")
        cmd[cmd.index(fc)] = fc2
        r = run(cmd, timeout=1800)
    if not r.ok:
        raise RuntimeError(r.tail(4))
    return out
