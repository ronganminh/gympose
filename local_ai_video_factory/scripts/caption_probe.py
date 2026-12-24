"""DO KHA THI caption (KHONG phai pipeline): chay 2 giai doan cua notebook
Local_Vision_Caption_Benchmark_Auto_EN bang Ollama tren CPU, do thoi gian + kiem tra JSON.

  python scripts/caption_probe.py --videos <thu muc mp4> --out <thu muc> [--n 3]
      [--variants 6x768,4x512] [--host http://127.0.0.1:11434] [--model qwen3-vl:4b-instruct]

Ket qua: <out>/probe.json (moi video x bien the: thoi gian tung giai doan, so token, JSON hop le,
caption) + <out>/probe.md (bang tom tat, doc nhanh).
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.caption_prompts import CAPTION_PROMPT, VISION_PROMPT  # noqa: E402

VISION_PREFIX = ("Các ảnh sau là các khung hình theo thứ tự thời gian từ cùng một video. "
                 "Hãy quan sát chúng theo thứ tự.\n\n")       # giong qwen_answer() trong notebook
PLATFORMS = ("tiktok", "youtube_shorts", "instagram_reels")


def duration(src: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(src)],
                       capture_output=True, text=True)
    return float(r.stdout.strip() or 0)


def frames_jpg(src: Path, n: int, side: int) -> list[bytes]:
    """n frame rai deu (diem giua moi doan, giong notebook), canh dai <= side, JPEG q90."""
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


def chat(host: str, model: str, content: str, images: list[bytes] | None, max_tokens: int) -> dict:
    msg = {"role": "user", "content": content}
    if images:
        msg["images"] = [base64.b64encode(b).decode() for b in images]
    body = {"model": model, "messages": [msg], "stream": False, "format": "json", "think": False,
            "keep_alive": "60m", "options": {"temperature": 0, "num_ctx": 8192, "num_predict": max_tokens}}
    t0 = time.time()
    r = requests.post(f"{host}/api/chat", json=body, timeout=1800)
    r.raise_for_status()
    js = r.json()
    ns = lambda k: round((js.get(k) or 0) / 1e9, 1)  # noqa: E731
    return {"text": js.get("message", {}).get("content", ""), "wall": round(time.time() - t0, 1),
            "load_s": ns("load_duration"), "prompt_tok": js.get("prompt_eval_count"),
            "prompt_s": ns("prompt_eval_duration"), "out_tok": js.get("eval_count"), "out_s": ns("eval_duration"),
            "done": js.get("done_reason")}


def parse(text: str) -> dict | None:
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(text or "").strip(), flags=re.I)
    a, b = s.find("{"), s.rfind("}")
    if a >= 0 and b > a:
        try:
            v = json.loads(s[a:b + 1])
            return v if isinstance(v, dict) else None
        except ValueError:
            return None
    return None


def caption_ok(c: dict | None) -> list[str]:
    """Liet ke loi schema caption (rong = dat)."""
    if not c:
        return ["khong phai JSON"]
    bad = []
    for p in PLATFORMS:
        x = c.get(p)
        if not isinstance(x, dict):
            bad.append(f"thieu {p}")
            continue
        for k in ("caption", "description"):
            if not str(x.get(k) or "").strip():
                bad.append(f"{p}.{k} rong")
        tags = x.get("hashtags")
        if not isinstance(tags, list) or not tags:
            bad.append(f"{p}.hashtags rong")
    return bad


def run_one(host, model, video: Path, n: int, side: int) -> dict:
    row = {"video": video.name, "variant": f"{n}x{side}"}
    t0 = time.time()
    imgs = frames_jpg(video, n, side)
    row["frames"] = len(imgs)
    row["frame_s"] = round(time.time() - t0, 1)
    v = chat(host, model, VISION_PREFIX + VISION_PROMPT, imgs, 900)
    analysis = parse(v["text"])
    row["vision"] = {k: v[k] for k in v if k != "text"}
    row["analysis"] = analysis if analysis else {"raw_output": v["text"][:2000]}
    if not analysis:
        row["errors"] = ["vision: khong phai JSON"]
        row["total_s"] = round(time.time() - t0, 1)
        return row
    prompt = ("DỮ LIỆU PHÂN TÍCH VIDEO (chỉ sử dụng thông tin trong phần này):\n"
              + json.dumps(analysis, ensure_ascii=False, indent=2) + "\n\n" + CAPTION_PROMPT)
    c = chat(host, model, prompt, None, 500)
    cap = parse(c["text"])
    row["caption_stage"] = {k: c[k] for k in c if k != "text"}
    row["captions"] = cap if cap else {"raw_output": c["text"][:3000]}
    row["errors"] = caption_ok(cap)
    row["total_s"] = round(time.time() - t0, 1)
    return row


def report(rows: list[dict]) -> str:
    L = ["| video | bien the | vision (s) | tok vao/ra | caption (s) | tok vao/ra | tong (s) | loi |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        v, c = r.get("vision", {}), r.get("caption_stage", {})
        L.append(f"| {r['video'][:40]} | {r['variant']} | {v.get('wall', '-')} | {v.get('prompt_tok')}/{v.get('out_tok')}"
                 f" | {c.get('wall', '-')} | {c.get('prompt_tok')}/{c.get('out_tok')} | {r.get('total_s')}"
                 f" | {'; '.join(r.get('errors') or []) or 'OK'} |")
    L.append("")
    for r in rows:
        cap = r.get("captions") or {}
        L.append(f"### {r['video']} ({r['variant']})")
        a = r.get("analysis") or {}
        L.append(f"- phan tich: {a.get('visual_summary') or a.get('raw_output', '')[:300]}")
        for p in PLATFORMS:
            x = cap.get(p) if isinstance(cap.get(p), dict) else {}
            L.append(f"- **{p}**: {x.get('caption', '')} | {x.get('description', '')} | {' '.join(map(str, x.get('hashtags') or []))}")
        if "raw_output" in cap:
            L.append(f"- raw: {cap['raw_output'][:500]}")
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--variants", default="6x768,4x512")
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    ap.add_argument("--model", default="qwen3-vl:4b-instruct")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vids = sorted(Path(a.videos).rglob("*.mp4"))[:a.n]
    print(f"{len(vids)} video: {[v.name for v in vids]}", flush=True)
    t = time.time()
    chat(a.host, a.model, "Reply with {}", None, 5)              # nap model truoc, khong tinh vao do
    print(f"nap model: {time.time() - t:.0f}s", flush=True)
    rows = []
    for var in a.variants.split(","):
        n, side = map(int, var.split("x"))
        for v in vids:
            try:
                r = run_one(a.host, a.model, v, n, side)
            except Exception as e:  # noqa: BLE001
                r = {"video": v.name, "variant": var, "errors": [repr(e)[:300]]}
            rows.append(r)
            print(f"[{var}] {v.name}: tong {r.get('total_s')}s | vision {r.get('vision', {}).get('wall')}s"
                  f" | caption {r.get('caption_stage', {}).get('wall')}s | {r.get('errors') or 'OK'}", flush=True)
            (out / "probe.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    md = report(rows)
    (out / "probe.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
