"""Phase 4: hieu noi dung scene bang Qwen3-VL qua Ollama local API.

- Gui 1-3 frame / scene + khoang thoi gian THAT cua scene.
- Ep model tra JSON theo schema co dinh (Ollama structured outputs `format`), validate lai phia Python.
- Timestamp model tra ve bi kep trong [start, end] cua scene (khong cho bia ngoai khoang).
- JSON sai / timeout -> hoi lai toi da max_retries; van hong -> fallback heuristic (neu bat).
- Cache theo (video hash, model version, scene id) trong SQLite.
"""
from __future__ import annotations

import base64
import json
import re
import time
from pathlib import Path

import requests

from .frame_extractor import heuristic_quality
from .scene_detector import Scene
from .utils import LOG, clamp

STORY_ROLES = ["hook", "main", "supporting", "detail", "closing", "skip"]
CAMERA = ["static", "pan", "tilt", "zoom", "handheld", "tracking", "unknown"]

SCENE_SCHEMA = {
    "type": "object",
    "properties": {
        "scene_id": {"type": "string"},
        "description": {"type": "string"},
        "subject": {"type": "string"},
        "action": {"type": "string"},
        "visual_quality": {"type": "integer", "minimum": 0, "maximum": 10},
        "interest_score": {"type": "integer", "minimum": 0, "maximum": 10},
        "hook_score": {"type": "integer", "minimum": 0, "maximum": 10},
        "subject_clarity": {"type": "integer", "minimum": 0, "maximum": 10},
        "story_role": {"type": "string", "enum": STORY_ROLES},
        "recommended_start": {"type": "number"},
        "recommended_end": {"type": "number"},
        "camera_motion": {"type": "string", "enum": CAMERA},
        "subject_center_x": {"type": "number", "minimum": 0, "maximum": 1},
        "has_on_screen_text": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["scene_id", "description", "subject", "action", "visual_quality", "interest_score",
                 "hook_score", "subject_clarity", "story_role", "recommended_start", "recommended_end",
                 "camera_motion", "subject_center_x", "reason"],
}

SYSTEM_PROMPT = (
    "You are a professional short-form video editor (TikTok / YouTube Shorts). "
    "You look at frames sampled from ONE scene of a source video and rate how useful the scene is for a "
    "vertical 9:16 montage. Describe ONLY what is visible. Never invent events, products, brands, "
    "places or speech. Answer with a single JSON object that follows the schema exactly."
)


def _scene_prompt(sc: Scene, video_name: str, frame_times: list[float]) -> str:
    times = ", ".join(f"{t:.2f}s" for t in frame_times)
    return (
        f"Video: {video_name}\nScene id: {sc.scene_id}\n"
        f"Scene time range: {sc.start:.2f}s to {sc.end:.2f}s (duration {sc.duration:.2f}s).\n"
        f"The attached images are frames at: {times}.\n\n"
        "Return JSON with:\n"
        "- description: one short factual sentence of what is shown\n"
        "- subject: main subject (1-3 words); action: main action (1-3 words)\n"
        "- visual_quality, interest_score, hook_score, subject_clarity: integers 0-10\n"
        "  (hook_score = how well this works as the FIRST 2 seconds to stop scrolling)\n"
        f"- story_role: one of {STORY_ROLES} (skip = useless, blurry, irrelevant)\n"
        f"- recommended_start / recommended_end: the best sub-clip in ABSOLUTE seconds, "
        f"must satisfy {sc.start:.2f} <= start < end <= {sc.end:.2f}\n"
        f"- camera_motion: one of {CAMERA}\n"
        "- subject_center_x: horizontal position of the main subject, 0 = left edge, 1 = right edge\n"
        "- has_on_screen_text: true if there is visible overlaid text\n"
        "- reason: short justification\n"
        f'Use scene_id "{sc.scene_id}".'
    )


class AnalyzerUnavailable(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, host: str, model: str, temperature: float = 0.2, timeout: float = 300,
                 num_ctx: int = 8192, keep_alive: str = "30m", max_tokens: int = 768):
        self.host, self.model = host.rstrip("/"), model
        self.temperature, self.timeout, self.num_ctx, self.keep_alive = temperature, timeout, num_ctx, keep_alive
        self.max_tokens = max_tokens      # chan model "noi dai" trong 1 truong JSON -> moi request co tran thoi gian
        self._think_supported = True

    def available(self) -> bool:
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=5)
            names = {m.get("name") for m in r.json().get("models", [])}
        except (requests.RequestException, ValueError):
            return False
        want = self.model if ":" in self.model else f"{self.model}:latest"
        return want in names or self.model in names

    def model_version(self) -> str:
        try:
            for m in requests.get(f"{self.host}/api/tags", timeout=5).json().get("models", []):
                if m.get("name") in (self.model, f"{self.model}:latest"):
                    return f"{self.model}@{(m.get('digest') or '')[:12]}"
        except (requests.RequestException, ValueError):
            pass
        return self.model

    def chat_json(self, messages: list[dict], schema: dict) -> dict:
        body = {"model": self.model, "messages": messages, "stream": False, "format": schema,
                "keep_alive": self.keep_alive,
                "options": {"temperature": self.temperature, "num_ctx": self.num_ctx, "num_predict": self.max_tokens}}
        if self._think_supported:
            body["think"] = False          # qwen3: tat che do "suy nghi" -> nhanh, JSON sach
        try:
            r = requests.post(f"{self.host}/api/chat", json=body, timeout=self.timeout)
        except requests.ConnectionError as e:
            raise AnalyzerUnavailable(f"khong ket noi duoc Ollama: {e}") from e
        if r.status_code == 400 and "think" in r.text.lower() and self._think_supported:
            self._think_supported = False
            return self.chat_json(messages, schema)
        if r.status_code == 404:
            raise AnalyzerUnavailable(f"model {self.model} chua co: {r.text[:200]}")
        r.raise_for_status()
        js = r.json()
        sec = (js.get("total_duration") or 0) / 1e9
        LOG.debug("ollama %.1fs, %s token, done=%s", sec, js.get("eval_count"), js.get("done_reason"))
        if sec > 60:
            LOG.warning("Ollama cham: %.0fs/request (%s token, load %.0fs) - kiem tra GPU o cell 8", sec,
                        js.get("eval_count"), (js.get("load_duration") or 0) / 1e9)
        if js.get("message", {}).get("thinking") and not getattr(self, "_warned_think", False):
            self._warned_think = True
            LOG.warning("Model %s van 'suy nghi' du da tat (think=false) -> cham + ton token. "
                        "Nen dung ban instruct, vd qwen3-vl:4b-instruct", self.model)
        return parse_json_loose(js.get("message", {}).get("content", ""))


def parse_json_loose(text: str) -> dict:
    """Doc JSON ke ca khi model boc trong ```json ...``` hoac them chu truoc/sau."""
    text = (text or "").strip()
    text = re.sub(r"^<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        a, b = text.find("{"), text.rfind("}")
        if a >= 0 and b > a:
            return json.loads(text[a:b + 1])
        raise


def validate_scene_result(d: dict, sc: Scene, min_clip: float) -> tuple[dict, list[str]]:
    """Ep kieu + kep gia tri. Tra (ket qua sach, danh sach van de da tu sua). Raise ValueError neu hong nang."""
    if not isinstance(d, dict):
        raise ValueError("khong phai object JSON")
    fixes: list[str] = []
    out: dict = {"scene_id": sc.scene_id}
    for k in ("description", "subject", "action", "reason"):
        v = d.get(k)
        out[k] = str(v).strip()[:300] if v not in (None, "") else ""
    if not out["description"]:
        raise ValueError("thieu description")
    for k in ("visual_quality", "interest_score", "hook_score", "subject_clarity"):
        try:
            out[k] = int(round(clamp(float(d.get(k, 5)), 0, 10)))
        except (TypeError, ValueError):
            out[k] = 5
            fixes.append(f"{k} khong hop le -> 5")
    role = str(d.get("story_role", "supporting")).lower().strip()
    out["story_role"] = role if role in STORY_ROLES else "supporting"
    cam = str(d.get("camera_motion", "unknown")).lower().strip()
    out["camera_motion"] = cam if cam in CAMERA else "unknown"
    try:
        cx = float(d.get("subject_center_x", 0.5))
        if cx > 1:                       # Qwen-VL hay dung toa do 0-1000 du schema ghi 0-1 (do that: 500)
            cx = cx / 1000
        out["subject_center_x"] = round(clamp(cx, 0, 1), 3)
    except (TypeError, ValueError):
        out["subject_center_x"] = 0.5
    out["has_on_screen_text"] = bool(d.get("has_on_screen_text", False))
    # ---- timestamp: khong cho ra ngoai scene
    try:
        rs, re_ = float(d.get("recommended_start")), float(d.get("recommended_end"))
    except (TypeError, ValueError):
        rs, re_ = sc.start, sc.end
        fixes.append("timestamp khong phai so -> ca scene")
    if rs < sc.start - 0.5 and re_ <= sc.duration + 0.5 and sc.start > 0.5:
        rs, re_ = rs + sc.start, re_ + sc.start          # model tra thoi gian TUONG DOI trong scene
        fixes.append("timestamp tuong doi -> doi sang tuyet doi")
    if rs < sc.start or re_ > sc.end or re_ <= rs:
        fixes.append(f"timestamp ({rs:.2f}-{re_:.2f}) ngoai scene -> kep")
    rs, re_ = clamp(rs, sc.start, sc.end), clamp(re_, sc.start, sc.end)
    if re_ - rs < min(min_clip, sc.duration):
        mid = (rs + re_) / 2 if re_ > rs else sc.start + sc.duration / 2
        half = min(min_clip, sc.duration) / 2
        rs, re_ = clamp(mid - half, sc.start, sc.end - 2 * half), 0.0
        re_ = rs + 2 * half
        fixes.append("doan de xuat qua ngan -> noi rong")
    out["recommended_start"], out["recommended_end"] = round(rs, 3), round(re_, 3)
    return out, fixes


def heuristic_result(sc: Scene) -> dict:
    """Fallback khi khong co AI: chi dua tren chi so hinh anh, KHONG bia mo ta noi dung."""
    m = sc.metrics
    q = heuristic_quality(m)
    motion = m.get("motion", 0)
    interest = clamp(4 + 40 * motion + (q - 5) * 0.3, 0, 10)
    return {
        "scene_id": sc.scene_id,
        "description": "",                 # khong co AI -> khong mo ta (khong bia)
        "subject": "", "action": "",
        "visual_quality": int(round(q)),
        "interest_score": int(round(interest)),
        "hook_score": int(round(clamp(interest * 0.6 + q * 0.4, 0, 10))),
        "subject_clarity": int(round(q)),
        "story_role": "supporting" if q >= 3 else "skip",
        "recommended_start": sc.start, "recommended_end": sc.end,
        "camera_motion": "unknown",
        "subject_center_x": m.get("subject_x", 0.5),
        "has_on_screen_text": False,
        "reason": f"heuristic: chat luong {q:.1f}, chuyen dong {motion:.3f}",
    }


class SceneAnalyzer:
    def __init__(self, client: OllamaClient | None, jobs, max_retries: int = 3, min_clip: float = 1.5,
                 allow_fallback: bool = True):
        self.client, self.jobs = client, jobs
        self.max_retries, self.min_clip, self.allow_fallback = max_retries, min_clip, allow_fallback
        self.ai_ok = client is not None and client.available()
        self.model_key = client.model_version() if self.ai_ok else "heuristic-v1"
        self.stats = {"ai": 0, "cache": 0, "heuristic": 0, "retries": 0, "fixes": 0}

    def analyze(self, vid: str, video_name: str, sc: Scene) -> dict:
        cached = self.jobs.get_analysis(vid, self.model_key, sc.scene_id)
        if cached:
            self.stats["cache"] += 1
            return cached
        if self.ai_ok:
            try:
                res = self._ask(video_name, sc)
                self.jobs.put_analysis(vid, self.model_key, sc.scene_id, res, "ai")
                self.stats["ai"] += 1
                res["_source"] = "ai"
                return res
            except AnalyzerUnavailable as e:
                LOG.warning("AI khong dung duoc (%s)%s", e, " -> heuristic" if self.allow_fallback else "")
                self.ai_ok = False
                if not self.allow_fallback:
                    raise
            except Exception as e:  # noqa: BLE001
                LOG.warning("  %s: AI loi sau %d lan (%s) -> heuristic cho scene nay", sc.scene_id,
                            self.max_retries, e)
                if not self.allow_fallback:
                    raise
        if not self.allow_fallback:
            raise AnalyzerUnavailable("AI khong san sang va fallback_heuristic=false")
        res = heuristic_result(sc)
        self.jobs.put_analysis(vid, "heuristic-v1", sc.scene_id, res, "heuristic")
        self.stats["heuristic"] += 1
        res["_source"] = "heuristic"
        return res

    def _ask(self, video_name: str, sc: Scene) -> dict:
        frames = [p for p in sc.metrics.get("frames", []) if Path(p).exists()]
        if not frames:
            raise ValueError("scene khong co frame")
        k = len(frames)
        times = [sc.start + sc.duration * (i + 1) / (k + 1) for i in range(k)]
        imgs = [base64.b64encode(Path(p).read_bytes()).decode() for p in frames]
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _scene_prompt(sc, video_name, times), "images": imgs}]
        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                raw = self.client.chat_json(msgs, SCENE_SCHEMA)
                res, fixes = validate_scene_result(raw, sc, self.min_clip)
                if fixes:
                    self.stats["fixes"] += len(fixes)
                    LOG.debug("  %s tu sua: %s", sc.scene_id, "; ".join(fixes))
                return res
            except AnalyzerUnavailable:
                raise
            except (ValueError, json.JSONDecodeError, requests.RequestException) as e:
                last_err = e
                self.stats["retries"] += 1
                if attempt < self.max_retries:
                    msgs = msgs[:2] + [{"role": "user", "content":
                                        f"Your previous answer was invalid ({str(e)[:150]}). "
                                        "Reply again with ONLY the JSON object matching the schema."}]
                    time.sleep(min(10, 2 ** attempt))
        raise RuntimeError(f"JSON khong hop le sau {self.max_retries} lan: {last_err}")
