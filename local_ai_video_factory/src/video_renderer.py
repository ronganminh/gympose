"""Phase 8 + 11: dung video bang 1 filter graph FFmpeg (encode 1 lan duy nhat).

Moi clip: trim (-ss/-t) -> bo vien den -> speed -> dong khung 9:16 (crop theo chu the | nen mo) -> fps ->
zoom nhe -> chinh mau -> dung dung thoi luong. Noi clip: xfade + acrossfade (hoac cat thang).
Sau do: burn phu de/overlay (ASS) -> logo -> am thanh (audio_processor) -> H.264/AAC, yuv420p, faststart.

Render loi -> doc log, doan nguyen nhan, thu lai voi cau hinh an toan hon:
  lan 1: day du  |  lan 2: bo zoom + chuyen canh, preset nhanh  |  lan 3: toi gian (bo phu de, logo, loudnorm)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path

from .audio_processor import audio_filter, music_input_args
from .fx import build_sfx_track, clip_starts, zoom_expr
from .utils import LOG, run

PRESETS = {"fast": ("veryfast", 23), "balanced": ("fast", 20), "high": ("slow", 18)}
NVENC_PRESETS = {"fast": ("p3", 25), "balanced": ("p5", 22), "high": ("p7", 19)}


@dataclass(frozen=True)
class RenderOptions:
    transitions: bool = True
    zoom: bool = True
    subtitles: bool = True
    logo: bool = True
    loudnorm: bool = True
    blur_fill: bool = True
    sfx: bool = True
    preset: str = "balanced"
    nvenc: bool = False
    threads: int = 0
    label: str = "full"


def _num(x: float) -> str:
    return f"{x:.3f}".rstrip("0").rstrip(".") if "." in f"{x:.3f}" else str(x)


def _clip_video_chain(i: int, c: dict, W: int, H: int, fps: int, opt: RenderOptions, zoom_amount: float,
                      punch: dict | None = None) -> str:
    D = float(c["duration"])
    f = []
    cr = c.get("crop")
    if cr:
        f.append(f"crop={cr['w']}:{cr['h']}:{cr['x']}:{cr['y']}")
    sp = float(c.get("speed", 1.0))
    f.append(f"setpts=(PTS-STARTPTS)/{_num(sp)}" if abs(sp - 1) > 1e-3 else "setpts=PTS-STARTPTS")
    framing = c.get("framing", "crop")
    if framing == "blur_fill" and not opt.blur_fill:
        framing = "crop"
    pre = ",".join(f)
    if framing == "blur_fill":
        sw, sh = W // 4 - (W // 4) % 2, H // 4 - (H // 4) % 2
        frame = (f"[{i}:v]{pre},split=2[bgs{i}][fgs{i}];"
                 f"[bgs{i}]scale={sw}:{sh}:force_original_aspect_ratio=increase,crop={sw}:{sh},"
                 f"boxblur=10:2,scale={W}:{H},eq=brightness=-0.08:saturation=0.9[bg{i}];"
                 f"[fgs{i}]scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos[fg{i}];"
                 f"[bg{i}][fg{i}]overlay=(main_w-overlay_w)/2:(main_h-overlay_h)/2")
    else:
        sx = min(1.0, max(0.0, float(c.get("subject_x", 0.5))))
        ar = W / H
        frame = (f"[{i}:v]{pre},crop=w='min(iw,ih*{ar:.6f})':h='min(ih,iw/{ar:.6f})'"
                 f":x='max(0,min(iw-ow,{sx:.3f}*iw-ow/2))':y='(ih-oh)/2',"
                 f"scale={W}:{H}:flags=lanczos")
    post = [f"fps={fps}"]
    if opt.zoom:
        n = max(1, int(round(D * fps)))
        hits = [h for h in (c.get("punch") or []) if 0 <= h < D] if punch else []
        z = zoom_expr(hits, float(punch["amount"]) if punch else 0.0, float(punch["duration"]) if punch else 0.3,
                      fps, zoom_amount if c.get("zoom") else 0.0, n)
        if z:
            post.append(f"zoompan=z='{z}'"
                        f":x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={W}x{H}:fps={fps}")
    col = c.get("color") or {}
    if col and (col.get("brightness", 0) or col.get("contrast", 1) != 1 or col.get("saturation", 1) != 1):
        post.append(f"eq=brightness={col.get('brightness', 0):.3f}:contrast={col.get('contrast', 1):.3f}"
                    f":saturation={col.get('saturation', 1):.3f}")
    post.append(f"tpad=stop_mode=clone:stop_duration=2,trim=duration={D:.3f},setpts=PTS-STARTPTS")
    # video dien thoai thuong full range (yuvj420p / pc): doi ve dai chuan tv -> dau ra yuv420p, mau dung
    post.append("scale=out_range=tv,format=yuv420p,setsar=1,settb=AVTB")
    return f"{frame},{','.join(post)}[v{i}]"


def _clip_audio_chain(i: int, c: dict, use_original: bool) -> str:
    D = float(c["duration"])
    if use_original and c.get("has_audio"):
        sp = float(c.get("speed", 1.0))
        tempo = f",atempo={_num(sp)}" if abs(sp - 1) > 1e-3 else ""
        return (f"[{i}:a]aformat=sample_rates=48000:channel_layouts=stereo,asetpts=PTS-STARTPTS{tempo},"
                f"apad,atrim=0:{D:.3f},asetpts=N/SR/TB[a{i}]")
    return f"aevalsrc=0|0:s=48000:d={D:.3f},aformat=channel_layouts=stereo,asetpts=N/SR/TB[a{i}]"


def build_command(plan: dict, out: Path, ass_name: str | None, opt: RenderOptions,
                  zoom_amount: float = 0.06, sfx_path: Path | None = None) -> tuple[list[str], float]:
    W, H = (int(x) for x in str(plan["resolution"]).lower().split("x"))
    fps = int(plan["fps"])
    clips = plan["clips"]
    au = plan.get("audio") or {}
    use_orig = bool(au.get("use_original"))
    cmd = ["ffmpeg", "-y", "-hide_banner", "-v", "error"]
    if opt.threads:
        cmd += ["-threads", str(opt.threads)]
    for c in clips:
        seg = float(c["end"]) - float(c["start"])
        cmd += ["-ss", f"{float(c['start']):.3f}", "-t", f"{seg + 0.25:.3f}", "-i", c["source"]]
    nxt = len(clips)
    logo_idx = music_idx = None
    if opt.logo and plan.get("logo"):
        cmd += ["-i", plan["logo"]]
        logo_idx, nxt = nxt, nxt + 1
    margs = music_input_args(plan)
    if margs:
        cmd += margs
        music_idx, nxt = nxt, nxt + 1
    sfx_idx = None
    if opt.sfx and sfx_path and Path(sfx_path).exists():
        cmd += ["-i", str(sfx_path)]
        sfx_idx, nxt = nxt, nxt + 1

    fc: list[str] = []
    for i, c in enumerate(clips):
        fc.append(_clip_video_chain(i, c, W, H, fps, opt, zoom_amount, plan.get("punch_zoom")))
        fc.append(_clip_audio_chain(i, c, use_orig))
    # ---- noi clip
    L = float(clips[0]["duration"])
    vl, al = "[v0]", "[a0]"
    for i in range(1, len(clips)):
        c = clips[i]
        T = float(c.get("transition_duration", 0)) if opt.transitions else 0.0
        name = c.get("transition", "fade")
        if T > 0.05 and name != "cut":
            off = L - T
            fc.append(f"{vl}[v{i}]xfade=transition={name}:duration={T:.3f}:offset={off:.3f}[vx{i}]")
            fc.append(f"{al}[a{i}]acrossfade=d={T:.3f}[ax{i}]")
            L = off + float(c["duration"])
        else:
            fc.append(f"{vl}[v{i}]concat=n=2:v=1:a=0[vx{i}]")
            fc.append(f"{al}[a{i}]concat=n=2:v=0:a=1[ax{i}]")
            L += float(c["duration"])
        vl, al = f"[vx{i}]", f"[ax{i}]"
    total = round(L, 3)
    # ---- phu de / overlay / logo
    post = []
    if opt.subtitles and ass_name:
        post.append(f"subtitles=filename={ass_name}")
    if post:
        fc.append(f"{vl}{','.join(post)}[vs]")
        vl = "[vs]"
    if logo_idx is not None:
        lw = W // 6
        fc.append(f"[{logo_idx}:v]scale={lw}:-1,format=rgba,colorchannelmixer=aa=0.85[lg]")
        fc.append(f"{vl}[lg]overlay=main_w-overlay_w-{W // 27}:{H // 32}[vl]")
        vl = "[vl]"
    fc.append(f"{vl}scale=out_range=tv,format=yuv420p[vout]")
    # ---- am thanh
    plan_audio = dict(plan)
    if not opt.loudnorm:
        plan_audio = {**plan, "audio": {**au, "loudnorm": False}}
    afc, alabel = audio_filter(plan_audio, total, al, f"[{music_idx}:a]" if music_idx is not None else None,
                               f"[{sfx_idx}:a]" if sfx_idx is not None else None)
    fc.append(afc)

    cmd += ["-filter_complex", ";".join(fc), "-map", "[vout]", "-map", alabel]
    if opt.nvenc:
        p, cq = NVENC_PRESETS.get(opt.preset, NVENC_PRESETS["balanced"])
        cmd += ["-c:v", "h264_nvenc", "-preset", p, "-rc", "vbr", "-cq", str(cq), "-b:v", "0"]
    else:
        p, crf = PRESETS.get(opt.preset, PRESETS["balanced"])
        cmd += ["-c:v", "libx264", "-preset", p, "-crf", str(crf)]
    cmd += ["-profile:v", "high", "-r", str(fps), "-pix_fmt", "yuv420p", "-color_range", "tv",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart", "-t", f"{total:.3f}", str(out)]
    return cmd, total


def diagnose(stderr: str) -> str:
    s = stderr.lower()
    rules = [
        (r"no such filter: '?(\w+)", "FFmpeg thieu filter {0}"),
        (r"(cannot allocate memory|out of memory)", "het bo nho"),
        (r"(fontconfig|libass|subtitles)", "loi phu de / font"),
        (r"(nvenc|cuda|no capable devices)", "NVENC/GPU khong dung duoc"),
        (r"(invalid data found|error while decoding|moov atom not found)", "file nguon hong / khong giai ma duoc"),
        (r"(xfade|acrossfade)", "loi chuyen canh"),
        (r"(zoompan)", "loi zoom"),
        (r"(no space left)", "het dung luong o dia"),
        (r"timeout", "qua thoi gian"),
    ]
    for pat, msg in rules:
        m = re.search(pat, s)
        if m:
            return msg.format(*(m.groups() or ("",)))
    return "khong ro (xem log)"


def attempt_plan(base: RenderOptions) -> list[RenderOptions]:
    safe = replace(base, zoom=False, transitions=False, preset="fast", nvenc=False, label="safe")
    minimal = replace(safe, subtitles=False, logo=False, loudnorm=False, blur_fill=False, sfx=False, preset="fast",
                      threads=2, label="minimal")
    return [replace(base, label="full"), safe, minimal]


def _sfx_track(plan: dict, opt: RenderOptions, workdir: Path) -> Path | None:
    """File WAV chua moi sound effect, dat dung timeline cua lan render nay (co/khong chuyen canh)."""
    sx = plan.get("sfx") or {}
    if not opt.sfx or not sx.get("events"):
        return None
    try:
        starts, total = clip_starts(plan["clips"], opt.transitions)
        return build_sfx_track(sx["events"], starts, total, workdir / f"sfx_{opt.label}.wav",
                               sx.get("folder"), float(sx.get("volume", 0.5)))
    except Exception as e:  # noqa: BLE001 - SFX hong khong lam hong ca video
        LOG.warning("  bo sound effect: %s", e)
        return None


def render(plan: dict, out: Path, workdir: Path, ass_path: Path | None, cfg,
           log_file: Path | None = None) -> dict:
    """Render voi retry. Tra {ok, attempt, duration, error, options}. Ghi log ffmpeg vao log_file."""
    workdir.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    ass_name = None
    if ass_path and ass_path.exists():
        local_ass = workdir / "subs.ass"
        if ass_path.resolve() != local_ass.resolve():
            local_ass.write_text(ass_path.read_text(encoding="utf-8"), encoding="utf-8")
        ass_name = "subs.ass"          # duong dan tuong doi (cwd=workdir): tranh loi escape ':' cua filter
    base = RenderOptions(preset=cfg["video"].get("preset", "balanced"),
                         nvenc=bool(cfg["video"].get("use_nvenc", False)))
    zoom_amount = float(cfg["editing"].get("zoom_amount", 0.06))
    errors = []
    for k, opt in enumerate(attempt_plan(base), 1):
        tmp = out.with_name(out.stem + ".rendering.mp4")
        sfx_path = _sfx_track(plan, opt, workdir)
        cmd, total = build_command(plan, tmp.resolve(), ass_name, opt, zoom_amount, sfx_path)
        LOG.info("  render lan %d (%s): %d clip, %.1fs", k, opt.label, len(plan["clips"]), total)
        r = run(cmd, timeout=max(600, total * 60), cwd=workdir)
        if log_file:
            with open(log_file, "a", encoding="utf-8") as fh:
                fh.write(f"\n===== render {out.name} lan {k} ({opt.label}) rc={r.returncode} "
                         f"{r.seconds:.0f}s\n{' '.join(cmd)}\n{r.stderr[-6000:]}\n")
        if r.ok and tmp.exists() and tmp.stat().st_size > 1000:
            tmp.replace(out)
            return {"ok": True, "attempt": k, "options": opt.label, "duration": total,
                    "seconds": round(r.seconds, 1), "errors": errors}
        why = ("FFmpeg bi kill (thuong do het RAM)" if r.returncode in (-9, 137)
               else diagnose(r.stderr))
        errors.append(f"lan {k} ({opt.label}): {why} | {r.tail(4)}")
        LOG.warning("  render lan %d loi: %s", k, why)
        tmp.unlink(missing_ok=True)
    return {"ok": False, "attempt": len(errors), "errors": errors, "error": errors[-1] if errors else "?"}
