"""Caption TikTok / YouTube Shorts / Instagram Reels cho video DA EDIT (chay cuoi job video-factory).

Do kha thi 24/12/2026 (CPU GitHub 4 nhan, caption-probe + caption-probe-text):
  - Xem anh: qwen3-vl:4b-instruct, 6 frame canh dai 768 (giong notebook) ~5.5 ph/video. 4 frame x 512 nhanh hon
    nhung ta SAI tu the 2/3 video -> khong dung.
  - Viet: qwen3:8b + caption mau + loc cau sao + kiem tra chi tiet bia (src/caption_writer.py) ~2.5-3.5 ph/video.
    qwen3-vl:4b chep nguyen caption mau; qwen3:14b cham gap doi ma van hon -> khong dung.
Thu tu: XEM ANH het cac video truoc roi moi VIET -> khong doi qua lai 2 model.

Ket qua canh video: <ten video>_caption.txt (copy dan khi dang) + <ten video>_caption.json.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import time
from pathlib import Path

import requests

from . import caption_writer as cw
from .caption_prompts import VISION_PROMPT

VISION_MODEL = os.environ.get("CAPTION_VISION_MODEL", "qwen3-vl:4b-instruct")
TEXT_MODEL = os.environ.get("CAPTION_TEXT_MODEL", "qwen3:8b")
FRAMES, SIDE = 6, 768
VISION_PREFIX = ("Các ảnh sau là các khung hình theo thứ tự thời gian từ cùng một video. "
                 "Hãy quan sát chúng theo thứ tự.\n\n")
NAMES = {"tiktok": "TIKTOK", "youtube_shorts": "YOUTUBE SHORTS", "instagram_reels": "INSTAGRAM REELS"}


def duration(src: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(src)],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def frames_jpg(src: Path, n: int = FRAMES, side: int = SIDE) -> list[bytes]:
    """n frame rai deu (diem giua moi doan, giong notebook), canh dai <= side, JPEG."""
    d = duration(src)
    out = []
    for i in range(n):
        t = (i + 0.5) * d / n
        r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(src), "-frames:v", "1",
                            "-vf", f"scale='if(gt(iw,ih),min({side},iw),-2)':'if(gt(iw,ih),-2,min({side},ih))'",
                            "-q:v", "3", "-f", "image2", "-c:v", "mjpeg", "pipe:1"], capture_output=True)
        if r.stdout:
            out.append(r.stdout)
    return out


def chat(host: str, model: str, prompt: str, images: list[bytes] | None = None, max_tokens: int = 700,
         num_ctx: int = 12288, temperature: float = 0.3, timeout: float = 1800) -> str:
    msg = {"role": "user", "content": prompt}
    if images:
        msg["images"] = [base64.b64encode(b).decode() for b in images]
    body = {"model": model, "messages": [msg], "stream": False, "format": "json", "think": False,
            "keep_alive": "30m",
            "options": {"temperature": temperature, "num_ctx": num_ctx, "num_predict": max_tokens}}
    r = requests.post(f"{host.rstrip('/')}/api/chat", json=body, timeout=timeout)
    r.raise_for_status()
    return r.json().get("message", {}).get("content", "")


def analyze(host: str, video: Path, model: str = VISION_MODEL, tries: int = 2) -> dict | None:
    """Giai doan 1 cua notebook: phan tich anh -> dict (None neu JSON hong ca `tries` lan)."""
    imgs = frames_jpg(video)
    if not imgs:
        return None
    for i in range(tries):
        a = cw.parse_json(chat(host, model, VISION_PREFIX + VISION_PROMPT, imgs, max_tokens=900, num_ctx=8192,
                               temperature=0 if i == 0 else 0.3))
        if a:
            return a
    return None


def to_text(video: Path, res: dict) -> str:
    cap = res.get("captions") or {}
    L = [f"CAPTION - {video.name}", ""]
    if res.get("issues"):
        L += ["!! CAN SUA TRUOC KHI DANG:"] + [f"   - {x}" for x in res["issues"]] + [""]
    for p, title in NAMES.items():
        x = cap.get(p) if isinstance(cap.get(p), dict) else {}
        tags = " ".join(str(t) for t in (x.get("hashtags") or []))
        L += [f"=== {title} ===", f"{x.get('caption', '')}".strip(), f"{x.get('description', '')}".strip(), tags, ""]
    return "\n".join(L).rstrip() + "\n"


def caption_videos(vids: list[Path], host: str, log=print) -> dict[Path, dict]:
    """Xem anh tat ca video (model 4B) roi viet caption (model 8B). Loi 1 video khong anh huong video khac."""
    ex = cw.load_examples()
    analyses: dict[Path, dict | None] = {}
    for v in vids:
        t0 = time.time()
        try:
            analyses[v] = analyze(host, v)
        except Exception as e:  # noqa: BLE001
            analyses[v] = None
            log(f"  !! {v.name}: loi xem anh {e!r}"[:300])
        log(f"  xem anh {v.name}: {time.time() - t0:.0f}s {'OK' if analyses[v] else 'HONG'}")
    out: dict[Path, dict] = {}
    for v in vids:
        a = analyses[v]
        if not a:
            continue
        t0 = time.time()
        try:
            res = cw.write_captions(lambda p: chat(host, TEXT_MODEL, p), a, ex, retries=1)
        except Exception as e:  # noqa: BLE001
            log(f"  !! {v.name}: loi viet caption {e!r}"[:300])
            continue
        if not res.get("captions"):
            log(f"  !! {v.name}: model khong tra JSON caption")
            continue
        stem = v.with_suffix("")
        Path(f"{stem}_caption.txt").write_text(to_text(v, res), encoding="utf-8")
        Path(f"{stem}_caption.json").write_text(json.dumps(
            {"video": v.name, "vision_model": VISION_MODEL, "text_model": TEXT_MODEL, "analysis": a,
             "captions": res["captions"], "issues": res["issues"], "tries": res["tries"]},
            ensure_ascii=False, indent=2), encoding="utf-8")
        out[v] = res
        log(f"  viet {v.name}: {time.time() - t0:.0f}s, {res['tries']} lan, "
            f"{'OK' if not res['issues'] else 'CAN SUA: ' + '; '.join(res['issues'])}")
    return out
