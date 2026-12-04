"""faster-whisper that (model tiny). Can mang lan dau de tai model (~75 MB).
Giong noi test: espeak-ng (Linux/Colab neu co) hoac Windows SAPI. Khong co -> skip test co loi noi."""
from __future__ import annotations

import platform
import shutil
import subprocess
from pathlib import Path

import pytest

from src.subtitle_generator import SubtitleGenerator

pytest.importorskip("faster_whisper")
SENTENCE = "Hello everyone. Today we train the chest. Keep your back straight and breathe slowly."


def _tts(wav: Path) -> bool:
    if shutil.which("espeak-ng") or shutil.which("espeak"):
        exe = shutil.which("espeak-ng") or shutil.which("espeak")
        return subprocess.run([exe, "-v", "en", "-s", "140", "-w", str(wav), SENTENCE]).returncode == 0
    if platform.system() == "Windows":
        ps = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
              f"$s.Rate = -1; $s.SetOutputToWaveFile('{wav}'); $s.Speak('{SENTENCE}'); $s.Dispose()")
        return subprocess.run(["powershell", "-NoProfile", "-Command", ps]).returncode == 0 and wav.exists()
    return False


def _video_with_audio(out: Path, audio_args: list[str], seconds: float) -> Path:
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-t", str(seconds), "-i",
                    "testsrc2=s=320x240:r=25", *audio_args, "-c:v", "libx264", "-preset", "ultrafast",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out)], check=True)
    return out


def _plan(src: Path, dur: float) -> dict:
    return {"clips": [{"index": 0, "source": str(src), "start": 0.0, "end": dur, "duration": dur, "speed": 1.0,
                       "has_audio": True, "transition_duration": 0.0}]}


@pytest.fixture(scope="module")
def gen():
    g = SubtitleGenerator("tiny", "cpu", None, max_chars=24, max_lines=2, min_speech_ratio=0.25)
    yield g
    g.release()


def test_speech_creates_wrapped_subtitles(tmp_path, gen):
    wav = tmp_path / "speech.wav"
    if not _tts(wav):
        pytest.skip("khong co bo tong hop giong noi (espeak-ng / Windows SAPI)")
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                str(wav)], capture_output=True, text=True).stdout.strip())
    vid = _video_with_audio(tmp_path / "talk.mp4", ["-i", str(wav)], dur)
    cues, info = gen.transcribe_plan(_plan(vid, dur), tmp_path)
    assert info["enabled"] and info["language"] == "en", info
    text = " ".join(c.text.replace("\\N", " ") for c in cues).lower()
    assert "chest" in text or "train" in text, text
    for c in cues:
        assert all(len(line) <= 24 + 12 for line in c.text.split("\\N"))   # 1 tu dai co the vuot nhe
        assert len(c.text.split("\\N")) <= 2 and 0 <= c.start < c.end <= dur + 0.5


def test_no_speech_no_fake_subtitles(tmp_path, gen):
    vid = _video_with_audio(tmp_path / "tone.mp4", ["-f", "lavfi", "-t", "6", "-i",
                                                    "sine=frequency=440:sample_rate=48000"], 6)
    cues, info = gen.transcribe_plan(_plan(vid, 6.0), tmp_path)
    assert cues == [] and not info["enabled"]
