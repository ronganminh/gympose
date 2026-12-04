"""Phase 9: phu de (faster-whisper local) + text overlay, xuat 1 file ASS 1080x1920 de burn bang libass.

- Chi chep loi cho clip CO audio va thuc su co loi noi; loc doan ma whisper co the "bia"
  (no_speech_prob cao, avg_logprob thap) -> khong tao phu de gia.
- Tu nhan dien ngon ngu (hoac dung subtitle.language).
- Thoi gian theo tung tu (word_timestamps) -> map sang timeline video dau ra (tru chong lap chuyen canh,
  chia cho speed). Tu chia dong theo so ky tu toi da va so dong toi da.
"""
from __future__ import annotations

import gc
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .utils import LOG, run


@dataclass
class Cue:
    start: float
    end: float
    text: str


def clip_offsets(plan: dict) -> list[float]:
    """Thoi diem bat dau cua tung clip tren timeline dau ra."""
    offs, t = [], 0.0
    for i, c in enumerate(plan["clips"]):
        if i > 0:
            t -= float(c.get("transition_duration", 0))
        offs.append(t)
        t += float(c["duration"])
    return offs


def wrap_text(words: list[str], max_chars: int, max_lines: int) -> list[list[str]]:
    """Chia danh sach tu thanh cac 'khung' phu de, moi khung <= max_lines dong, moi dong <= max_chars."""
    frames, lines, cur = [], [], ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if len(cand) <= max_chars or not cur:
            cur = cand
            continue
        lines.append(cur)
        cur = w
        if len(lines) == max_lines:
            frames.append(lines)
            lines = []
    if cur:
        lines.append(cur)
    if lines:
        frames.append(lines)
    return frames


def _words_to_cues(words: list[tuple[float, float, str]], max_chars: int, max_lines: int,
                   max_gap: float = 0.8) -> list[Cue]:
    """Gom tu thanh cue: tach khi het cho (ky tu/dong), khi ngat quang > max_gap, hoac sau dau cau."""
    cues: list[Cue] = []
    group: list[tuple[float, float, str]] = []

    def flush():
        if not group:
            return
        frames = wrap_text([w for _, _, w in group], max_chars, max_lines)
        # neu 1 group bi chia nhieu khung -> chia thoi gian theo so tu
        idx = 0
        for fr in frames:
            n = sum(len(line.split()) for line in fr)
            part = group[idx: idx + n]
            idx += n
            if part:
                cues.append(Cue(part[0][0], max(part[-1][1], part[0][0] + 0.4), "\\N".join(fr)))
        group.clear()

    for s, e, w in words:
        if group and (s - group[-1][1] > max_gap):
            flush()
        group.append((s, e, w))
        text = " ".join(x[2] for x in group)
        if len(text) > max_chars * max_lines or w.endswith((".", "?", "!", "…")):
            flush()
    flush()
    # khong chong cue
    for a, b in zip(cues, cues[1:]):
        if a.end > b.start:
            a.end = max(a.start + 0.2, b.start - 0.02)
    return cues


class SubtitleGenerator:
    def __init__(self, model_name: str = "small", device: str = "cpu", language: str | None = None,
                 max_chars: int = 32, max_lines: int = 2, min_speech_ratio: float = 0.25):
        self.model_name, self.device, self.language = model_name, device, language
        self.max_chars, self.max_lines, self.min_speech_ratio = max_chars, max_lines, min_speech_ratio
        self._model = None
        self.detected_language: str | None = None

    def _load(self):
        if self._model is not None:
            return self._model
        from faster_whisper import WhisperModel

        tries = [("cuda", "float16"), ("cpu", "int8")] if self.device == "cuda" else [("cpu", "int8")]
        last = None
        for dev, ct in tries:
            try:
                m = WhisperModel(self.model_name, device=dev, compute_type=ct)
                if dev == "cuda":            # nap duoc chua chac chay duoc (thieu libcublas/cudnn) -> thu 1s im lang
                    segs, _ = m.transcribe(np.zeros(16000, dtype=np.float32), language="en")
                    list(segs)
                self._model = m
                LOG.info("faster-whisper %s tren %s (%s)", self.model_name, dev, ct)
                return self._model
            except Exception as e:  # noqa: BLE001 - thieu cuDNN/CUDA -> CPU
                last = e
                LOG.warning("faster-whisper %s/%s loi: %s", dev, ct, str(e)[:200])
        raise RuntimeError(f"khong nap duoc faster-whisper: {last}")

    def release(self) -> None:
        self._model = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def transcribe_plan(self, plan: dict, workdir: Path) -> tuple[list[Cue], dict]:
        info = {"enabled": False, "language": None, "speech_ratio": 0.0, "reason": ""}
        clips = [c for c in plan["clips"] if c.get("has_audio")]
        if not clips:
            info["reason"] = "khong clip nao co audio"
            return [], info
        offs = clip_offsets(plan)
        words_all: list[tuple[float, float, str]] = []
        speech, audio_total = 0.0, 0.0
        model = self._load()
        with tempfile.TemporaryDirectory(dir=workdir) as td:
            for c, off in zip(plan["clips"], offs):
                if not c.get("has_audio"):
                    continue
                pcm = Path(td) / f"c{c['index']}.f32"
                # tu giai ma bang FFmpeg -> numpy (khong phu thuoc PyAV: ban PyAV tren Colab co the lech faster-whisper)
                r = run(["ffmpeg", "-y", "-v", "error", "-ss", f"{c['start']:.3f}", "-to", f"{c['end']:.3f}",
                         "-i", c["source"], "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", str(pcm)], timeout=300)
                if not r.ok or not pcm.exists() or pcm.stat().st_size < 16000 * 4 * 0.3:
                    continue
                audio = np.fromfile(pcm, dtype=np.float32)
                audio_total += c["end"] - c["start"]
                segs, tinfo = model.transcribe(audio, language=self.language or self.detected_language,
                                               word_timestamps=True, vad_filter=True, beam_size=5,
                                               condition_on_previous_text=False)
                if not self.detected_language and tinfo.language_probability >= 0.6:
                    self.detected_language = tinfo.language
                for s in segs:
                    if s.no_speech_prob > 0.6 or s.avg_logprob < -1.0 or not s.text.strip():
                        continue          # nghi ngo whisper bia -> bo
                    speech += s.end - s.start
                    trans = float(c.get("transition_duration", 0)) if c["index"] > 0 else 0.0
                    for w in (s.words or []):
                        t0 = off + w.start / c["speed"]
                        t1 = off + w.end / c["speed"]
                        if w.start < trans / 2:          # tu nam trong vung chuyen canh -> de bi lan
                            continue
                        if t1 <= t0 or t0 > off + c["duration"]:
                            continue
                        words_all.append((t0, min(t1, off + c["duration"]), w.word.strip()))
        info["language"] = self.language or self.detected_language
        info["speech_ratio"] = round(speech / audio_total, 3) if audio_total else 0.0
        if info["speech_ratio"] < self.min_speech_ratio or len(words_all) < 3:
            info["reason"] = f"it loi noi (ti le {info['speech_ratio']:.2f})"
            return [], info
        words_all.sort()
        cues = _words_to_cues(words_all, self.max_chars, self.max_lines)
        info.update(enabled=True, cues=len(cues))
        return cues, info


# ------------------------------------------------------------------ ASS
def _ass_time(t: float) -> str:
    t = max(0.0, t)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def _ass_escape(s: str) -> str:
    return s.replace("{", "(").replace("}", ")").replace("\n", "\\N")


def write_ass(path: Path, width: int, height: int, cues: list[Cue], overlay_text: str = "",
              overlay_seconds: float = 2.5, font: str = "DejaVu Sans", font_size: int = 64) -> Path | None:
    if not cues and not overlay_text:
        return None
    title_size = int(font_size * 1.25)
    # MarginV phu de ~20% chieu cao: tranh vung nut bam / caption cua TikTok, Shorts
    sub_margin = int(height * 0.2)
    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {width}", f"PlayResY: {height}",
        "WrapStyle: 2", "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
        "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Sub,{font},{font_size},&H00FFFFFF,&H000000FF,&H00000000,&H64000000,1,0,0,0,100,100,0,0,1,4,1,2,"
        f"80,80,{sub_margin},1",
        f"Style: Title,{font},{title_size},&H00FFFFFF,&H000000FF,&H00000000,&H96000000,1,0,0,0,100,100,0,0,3,3,0,8,"
        f"70,70,{int(height * 0.12)},1",
        "", "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    if overlay_text:
        lines.append(f"Dialogue: 1,{_ass_time(0.15)},{_ass_time(overlay_seconds)},Title,,0,0,0,,"
                     f"{{\\fad(200,300)}}{_ass_escape(overlay_text)}")
    for c in cues:
        lines.append(f"Dialogue: 0,{_ass_time(c.start)},{_ass_time(c.end)},Sub,,0,0,0,,{_ass_escape(c.text)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
