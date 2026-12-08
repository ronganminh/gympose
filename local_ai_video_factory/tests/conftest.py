"""Fixture dung chung: video test tao bang FFmpeg (lavfi), server Ollama GIA, config tro vao thu muc tam."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402

SOURCES = [
    "testsrc2=s={s}:r={r}",
    "mandelbrot=s={s}:r={r}",
    "smptehdbars=s={s}:r={r}",
    "life=s={s}:r={r}:mold=10:ratio=0.5:death_color=#203040:life_color=#e0a040",
    "cellauto=s={s}:r={r}:rule=110",
]


def make_video(out: Path, size: str = "640x360", seconds_per_scene: float = 3.0, scenes: int = 3,
               audio: bool = True, fps: int = 25, pad_to: str | None = None, black_head: float = 0.0,
               variant: int = 0) -> Path:
    """Video nhieu canh (moi canh 1 nguon lavfi khac nhau -> PySceneDetect cat duoc), co/khong tieng."""
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs, fc = [], []
    n = 0
    if black_head > 0:
        inputs += ["-f", "lavfi", "-t", str(black_head), "-i", f"color=c=black:s={size}:r={fps}"]
        fc.append(f"[{n}:v]format=yuv420p,setsar=1[s{n}]")
        n += 1
    for k in range(scenes):
        src = SOURCES[(k + variant) % len(SOURCES)].format(s=size, r=fps)
        inputs += ["-f", "lavfi", "-t", str(seconds_per_scene), "-i", src]
        flip = ["", "hflip,", "vflip,", "hflip,vflip,"][variant % 4]
        fc.append(f"[{n}:v]{flip}format=yuv420p,setsar=1[s{n}]")
        n += 1
    fc.append("".join(f"[s{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[v]")
    vout = "[v]"
    if pad_to:
        pw, ph = pad_to.split("x")
        fc.append(f"[v]pad={pw}:{ph}:(ow-iw)/2:(oh-ih)/2:black[vp]")
        vout = "[vp]"
    total = black_head + scenes * seconds_per_scene
    cmd = ["ffmpeg", "-y", "-v", "error", *inputs]
    if audio:
        cmd += ["-f", "lavfi", "-t", str(total), "-i", "sine=frequency=330:sample_rate=48000"]
    cmd += ["-filter_complex", ";".join(fc), "-map", vout]
    if audio:
        cmd += ["-map", f"{n}:a", "-c:a", "aac", "-b:a", "96k"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-t", str(total), str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    return out


def make_music(out: Path, seconds: float = 8.0) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-t", str(seconds), "-i",
                    "sine=frequency=220:sample_rate=44100", "-af", "volume=0.5", "-c:a", "libmp3lame",
                    "-b:a", "128k", str(out)], check=True, capture_output=True)
    return out


@pytest.fixture(scope="session")
def media(tmp_path_factory) -> dict:
    d = tmp_path_factory.mktemp("media")
    m = {
        "landscape": make_video(d / "landscape.mp4", "640x360", 3.0, 4, audio=True),
        "portrait": make_video(d / "portrait.mp4", "360x640", 3.0, 3, audio=False, variant=1),
        "letterbox": make_video(d / "letterbox.mp4", "640x272", 3.0, 3, audio=True, pad_to="640x360", variant=2),
        "blackhead": make_video(d / "blackhead.mp4", "640x360", 3.0, 2, audio=True, black_head=3.0),
        "music": make_music(d / "music.mp3", 8.0),
    }
    bad = d / "corrupt.mp4"
    bad.write_bytes(b"\x00\x00\x00\x18ftypmp42" + bytes(range(256)) * 200)
    m["corrupt"] = bad
    return m


# ------------------------------------------------------------------ fake Ollama
class FakeOllama:
    """Gia lap /api/tags, /api/chat, /api/ps, /api/version, /api/generate.
    mode: 'ok' | 'bad_json_once' (lan dau tra JSON hong) | 'no_model' | 'out_of_range' (timestamp bia ngoai scene)"""

    def __init__(self, mode: str = "ok", model: str = "qwen3-vl:4b-instruct"):
        self.mode, self.model = mode, model
        self.calls = 0
        self.chat_calls = 0
        self._bad_sent: set[str] = set()
        handler = self._handler()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.port = self.httpd.server_address[1]
        self.host = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()

    def _scene_answer(self, prompt: str) -> dict:
        sid = re.search(r'Use scene_id "([^"]+)"', prompt)
        rng = re.search(r"Scene time range: ([\d.]+)s to ([\d.]+)s", prompt)
        s, e = (float(rng.group(1)), float(rng.group(2))) if rng else (0.0, 2.0)
        n = int(sid.group(1).split("_")[-1]) if sid else 1
        if self.mode == "out_of_range":
            rs, re_ = s - 5, e + 50
        else:
            rs, re_ = s + 0.2, e - 0.2
        return {"scene_id": sid.group(1) if sid else "scene_001",
                "description": f"Test pattern number {n} with moving shapes",
                "subject": f"pattern {n % 3}", "action": "moving",
                "visual_quality": 7, "interest_score": 5 + n % 4, "hook_score": 4 + (n * 3) % 6,
                "subject_clarity": 7, "story_role": ["main", "supporting", "detail", "closing"][n % 4],
                "recommended_start": rs, "recommended_end": re_, "camera_motion": "static",
                "subject_center_x": 0.5, "has_on_screen_text": False, "reason": "fake"}

    def _handler(self):
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code: int, obj):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                fake.calls += 1
                if self.path == "/api/version":
                    return self._send(200, {"version": "0.0-fake"})
                if self.path == "/api/tags":
                    models = [] if fake.mode == "no_model" else [{"name": fake.model, "digest": "abcdef1234567890"}]
                    return self._send(200, {"models": models})
                if self.path == "/api/ps":
                    return self._send(200, {"models": [{"name": fake.model, "size": 5 << 30, "size_vram": 5 << 30}]})
                self._send(404, {"error": "not found"})

            def do_POST(self):
                fake.calls += 1
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/api/generate":
                    return self._send(200, {"done": True})
                if self.path != "/api/chat":
                    return self._send(404, {"error": "not found"})
                if fake.mode == "no_model":
                    return self._send(404, {"error": f"model '{body.get('model')}' not found"})
                fake.chat_calls += 1
                prompt = "\n".join(m.get("content", "") for m in body.get("messages", []))
                if "Scene time range" in prompt:
                    key = re.search(r'Use scene_id "([^"]+)"', prompt)
                    k = (key.group(1) if key else "") + prompt[:40]
                    if fake.mode == "bad_json_once" and k not in fake._bad_sent:
                        fake._bad_sent.add(k)
                        return self._send(200, {"message": {"role": "assistant", "content": "Sure! {broken json"}})
                    content = json.dumps(fake._scene_answer(prompt))
                else:
                    content = json.dumps({"title": "Hoa van chuyen dong", "overlay_text": "Xem den cuoi",
                                          "style": "montage"})
                self._send(200, {"message": {"role": "assistant", "content": "```json\n" + content + "\n```"}})

        return H


@pytest.fixture
def fake_ollama():
    servers = []

    def _make(mode: str = "ok"):
        s = FakeOllama(mode)
        servers.append(s)
        return s

    yield _make
    for s in servers:
        s.close()


@pytest.fixture
def cfg_factory(tmp_path):
    def _make(**over):
        base = {
            "input_folder": str(tmp_path / "input"),
            "output_folder": str(tmp_path / "output"),
            "music_folder": str(tmp_path / "music"),
            "state_folder": str(tmp_path / "state"),
            "temp_folder": str(tmp_path / "temp"),
            "video": {"resolution": "360x640", "target_duration": 12, "min_duration": 6, "max_duration": 30,
                      "preset": "fast"},
            "editing": {"min_clip_duration": 1.5, "max_clip_duration": 3.0, "max_scenes": 8,
                        "auto_subtitle": False, "videos_per_group": 1},
            "scanner": {"stable_seconds": 0},
            "model": {"timeout": 20, "max_retries": 2},
            "subtitle": {"font_size": 28},
        }
        for k, v in over.items():
            if isinstance(v, dict) and isinstance(base.get(k), dict):
                base[k] = {**base[k], **v}
            else:
                base[k] = v
        return load_config(None, base)

    return _make
