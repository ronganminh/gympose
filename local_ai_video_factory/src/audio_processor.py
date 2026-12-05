"""Phase 10: am thanh cho lan render.

- Nhac nen: lap vo han (-stream_loop -1) roi cat dung thoi luong video, fade in/out, chinh volume.
- Co ca tieng goc + nhac: nhac tu "nhuong" (sidechaincompress) khi tieng goc to (nguoi noi), roi amix.
- Chuan hoa do to (loudnorm -14 LUFS, muc TikTok/Shorts), gioi han dinh -1.5 dBTP chong vo tieng.
- Khong tai nhac tu internet: chi dung file trong music_folder cua nguoi dung.
"""
from __future__ import annotations

from pathlib import Path


def music_input_args(plan: dict) -> list[str]:
    src = (plan.get("audio") or {}).get("source")
    return ["-stream_loop", "-1", "-i", str(src)] if src and Path(src).exists() else []


def audio_filter(plan: dict, total: float, orig_label: str, music_label: str | None,
                 sfx_label: str | None = None) -> tuple[str, str]:
    """orig_label: track audio da ghep cua cac clip (im lang o clip khong co tieng).
    sfx_label: track sound effect da dat san thoi diem (WAV do fx.build_sfx_track tao). Tra (filter, nhan ra)."""
    au = plan.get("audio") or {}
    fade_in = min(float(au.get("fade_in", 1.0)), total / 4)
    fade_out = min(float(au.get("fade_out", 2.0)), total / 3)
    use_orig = bool(au.get("use_original"))
    orig_vol = float(au.get("original_volume", 1.0)) if use_orig else 0.0
    if music_label and not use_orig:
        # moi clip deu khong co tieng (vd clip cat tu gympose) -> chi dung nhac; track goc phai duoc "tieu thu"
        # (anullsink) neu khong FFmpeg bao loi "output unconnected"
        parts = [f"{orig_label}anullsink"]
    else:
        parts = [f"{orig_label}aformat=sample_rates=48000:channel_layouts=stereo,volume={orig_vol:.3f}[orig]"]
    if music_label:
        mv = float(au.get("volume", 0.25))
        off = max(0.0, float(au.get("offset") or 0.0))
        parts.append(
            f"{music_label}aformat=sample_rates=48000:channel_layouts=stereo,atrim={off:.3f}:{off + total:.3f},"
            f"asetpts=N/SR/TB,volume={mv:.3f},afade=t=in:st=0:d={fade_in:.2f},"
            f"afade=t=out:st={max(0.0, total - fade_out):.2f}:d={fade_out:.2f}[mus]")
        if use_orig:
            parts.append("[orig]asplit=2[o1][o2]")
            parts.append("[mus][o1]sidechaincompress=threshold=0.03:ratio=6:attack=20:release=400[duck]")
            # amix chia doi bien do moi input -> volume=2 bu lai (khong dung normalize=0: FFmpeg 4.x khong co)
            parts.append("[o2][duck]amix=inputs=2:duration=first:dropout_transition=0,volume=2[mix]")
        else:
            parts.append("[mus]anull[mix]")
    else:
        parts.append("[orig]anull[mix]")
    last = "mix"
    if sfx_label:
        parts.append(f"{sfx_label}aformat=sample_rates=48000:channel_layouts=stereo,apad,atrim=0:{total:.3f},"
                     f"asetpts=N/SR/TB[sfx]")
        # amix chia doi bien do -> volume=2 bu lai (giu nguyen muc nhac + SFX)
        parts.append("[mix][sfx]amix=inputs=2:duration=first:dropout_transition=0,volume=2[mixs]")
        last = "mixs"
    if au.get("loudnorm", True) and (use_orig or music_label or sfx_label):
        lufs = float(au.get("target_lufs", -14))
        parts.append(f"[{last}]loudnorm=I={lufs}:TP=-1.5:LRA=11,aresample=48000[ln]")
        last = "ln"
    parts.append(f"[{last}]apad,atrim=0:{total:.3f},asetpts=N/SR/TB[aout]")
    return ";".join(parts), "[aout]"
