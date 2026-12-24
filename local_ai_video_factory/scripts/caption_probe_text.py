"""DO buoc VIET caption voi 1 model chu (Ollama) + caption mau + loc cau sao + kiem tra bang chung.
Dung lai phan tich anh tu probe.json cua caption_probe.py (bien the 6x768) -> so sanh cong bang giua model.

  python scripts/caption_probe_text.py --analyses probe/probe.json --model qwen3:14b --out out_dir
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import caption_writer as cw  # noqa: E402


def make_chat(host: str, model: str, stats: list):
    def chat(prompt: str) -> str:
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False,
                "format": "json", "think": False, "keep_alive": "60m",
                "options": {"temperature": 0.3, "num_ctx": 12288, "num_predict": 700}}
        t0 = time.time()
        r = requests.post(f"{host}/api/chat", json=body, timeout=1800)
        r.raise_for_status()
        js = r.json()
        stats.append({"wall": round(time.time() - t0, 1), "prompt_tok": js.get("prompt_eval_count"),
                      "out_tok": js.get("eval_count"), "thinking": bool(js.get("message", {}).get("thinking"))})
        return js.get("message", {}).get("content", "")
    return chat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyses", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="6x768")
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    a = ap.parse_args()
    src = Path(a.analyses)
    if src.is_dir():                     # thu muc artifact video-factory: <ten video>_caption.json
        rows = [{"video": j.get("video"), "analysis": j.get("analysis"), "captions": j.get("captions")}
                for j in (json.loads(f.read_text(encoding="utf-8")) for f in sorted(src.rglob("*_caption.json")))]
    else:
        rows = [r for r in json.loads(src.read_text(encoding="utf-8")) if r.get("variant") == a.variant]
    rows = [r for r in rows if isinstance(r.get("analysis"), dict) and "raw_output" not in r["analysis"]]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = a.model.replace(":", "_").replace("/", "_")
    ex = cw.load_examples()
    t = time.time()
    make_chat(a.host, a.model, [])('Reply with {"ok": true}')
    print(f"{a.model}: nap model {time.time() - t:.0f}s | {len(rows)} video | {len(ex)} caption mau", flush=True)
    res = []
    for r in rows:
        stats: list = []
        t0 = time.time()
        try:
            w = cw.write_captions(make_chat(a.host, a.model, stats), r["analysis"], ex, retries=a.retries)
        except Exception as e:  # noqa: BLE001
            w = {"captions": None, "issues": [repr(e)[:300]], "tries": len(stats), "history": []}
        w.update(video=r["video"], model=a.model, total_s=round(time.time() - t0, 1), calls=stats,
                 old_captions=r.get("captions"))
        res.append(w)
        print(f"{r['video'][:50]}: {w['total_s']}s, {w['tries']} lan, loi: {w['issues'] or 'khong'}", flush=True)
        (out / f"text_{tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    L = [f"## {a.model}", "", "| video | giay | so lan | tok vao/ra (lan 1) | loi con lai |", "|---|---|---|---|---|"]
    for w in res:
        c = (w["calls"] or [{}])[0]
        L.append(f"| {w['video'][:45]} | {w['total_s']} | {w['tries']} | {c.get('prompt_tok')}/{c.get('out_tok')}"
                 f" | {'; '.join(w['issues']) or 'OK'} |")
    for w in res:
        L += ["", f"### {w['video']}"]
        if w["history"] and len(w["history"]) > 1:
            L.append(f"- lan 1 bi loi: {'; '.join(w['history'][0]['issues'])}")
        cap = w["captions"] or {}
        for p in cw.PLATFORMS:
            x = cap.get(p) if isinstance(cap.get(p), dict) else {}
            L.append(f"- **{p}**: {x.get('caption', '')} | {x.get('description', '')} | {' '.join(map(str, x.get('hashtags') or []))}")
    md = "\n".join(L)
    (out / f"text_{tag}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
