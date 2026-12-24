"""Viet caption TikTok / YouTube Shorts / Instagram Reels tu phan tich anh (giai doan 2 cua notebook
Local_Vision_Caption_Benchmark), them 3 lop kiem soat chat luong:

  1. Model chu rieng (vd qwen3:14b) - nhan phan tich, KHONG xem anh.
  2. Caption mau (config/caption_examples.json): chon cac mau gan voi video lam few-shot.
  3. Loc cau sao (danh sach cam cua prompt + cau hay gap) va
  4. Kiem tra bang chung: caption nhac chi tiet (guong, home, may tap, quay lung...) ma phan tich
     KHONG co -> coi la bia.
  Loi o 3/4 (hoac chep nguyen mau) -> bao model viet lai (toi da `retries` lan); van loi -> tra kem
  danh sach loi de danh dau "can sua".

`chat(prompt) -> str` do ben goi cung cap (Ollama, ...), module nay khong goi mang.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Callable

from .caption_prompts import CAPTION_PROMPT

PLATFORMS = ("tiktok", "youtube_shorts", "instagram_reels")
EXAMPLES_FILE = Path(__file__).resolve().parents[1] / "config" / "caption_examples.json"

# Cau sao: muc 4 + 9 cua CAPTION_PROMPT, cong cau model 4B hay viet khi do thu (24/12/2026).
BANNED = [
    "no excuses", "no days off", "same grind", "built different", "beast mode", "trust the process",
    "hard work pays off", "stay consistent", "grind never stops", "no pain, no gain", "no pain no gain",
    "pure dedication", "unstoppable", "results speak for themselves", "this is what discipline looks like",
    "nothing but hard work", "just another day", "another day at the gym", "no fancy equipment",
    "no distractions", "energy is unmatched", "vibe is different", "no fancy setup", "no fancy gear",
    "clean form", "solid form", "pure focus", "the gym life", "solid effort", "real strength",
    "just the grind", "the grind", "gym vibes", "vibes", "no filters", "no hype", "raw, real",
    "all you need", "showing off", "on point", "goals", "level up", "next level", "speaks for itself", "speak for themselves", "speaks for themselves",
]
BAD_OPENINGS = ("just ", "another ", "when ", "from ", "nothing but ", "this is ")

# Chi tiet hay bi bia: mau tieng Anh trong caption -> tu (khong dau) phai co trong phan tich.
CLAIMS: list[tuple[str, str, tuple[str, ...]]] = [
    ("guong", r"\bmirror", ("guong", "mirror")),
    ("o nha", r"\bhome\b|\bbedroom|\bliving room|\bhouse\b", ("nha", "phong ngu", "phong khach", "home", "gia dinh")),
    ("phong gym", r"\bgym floor|\bin the gym|\bat the gym|\bgym session|\bbetween the machines", ("phong tap", "gym", "may tap", "phong the hinh")),
    ("khan", r"\btowel", ("khan",)),
    ("may tap", r"\bmachine|\bcable", ("may",)),
    ("ta don", r"\bdumbbell", ("ta don", "ta tay", "dumbbell")),
    ("ta don/xa", r"\bbarbell|\bpull-?ups?\b|\bchin-?ups?\b", ("ta don", "ta dong", "thanh ta", "xa", "barbell", "pull")),
    ("hit dat", r"\bpush-?ups?\b", ("hit dat", "chong day", "push")),
    ("ghe", r"\bbench\b", ("ghe", "bench")),
    ("ngoai troi", r"\boutdoors?\b|\boutside\b|\bbeach\b|\bpark\b", ("ngoai troi", "bai bien", "cong vien")),
    ("home gym", r"\bhome gym", ("phong tap", "gym", "may tap", "phong the hinh")),
    ("chan", r"\bquads?\b|\blegs?\b|\bcalves\b|\bglutes?\b|\bthighs?\b", ("chan", "dui", "bap chan", "mong")),
    ("khoi dong", r"\bwarm-?up", ("khoi dong", "warm")),
    ("sau buoi tap", r"\bafter (?:training|the workout|a workout|the session)|\bpost-?workout|\bpump\b", ("sau khi tap", "sau buoi tap", "sau tap", "pump")),
    ("thi dau", r"\bcompetition|\bcontest|(?<!center )(?<!centre )\bstage\b|\bshow day|\bprep\b", ("thi dau", "san khau", "competition")),
]


# Quay lung: bang chung phai nam trong HANH DONG / tu the / goc quay - KHONG tinh "co lung" trong muscle_groups
# (24/12: model viet "back pose" chi vi muscle_groups co "Co lung").
BACK_PAT = (r"\bback pose|\bback stance|\bback to (?:the )?camera|\bback-facing|\bback double|\blat spread"
            r"|\blats?\b|\bfrom behind|\brear\b|\bturns? around|\bturned back|\bback turned|\bturning (?:his |her )?back")
BACK_EVIDENCE = ("quay lung", "phia sau", "sau lung", "back")
BACK_FIELDS = ("actions", "pose_details", "camera_view", "visual_summary")
# Phan tich ghi "khong co pose ro rang" -> khong duoc goi ten pose cu the
POSE_NAMES = (r"\b(?:back|front|side) pose|\blat spread|\bdouble biceps|\bside chest|\bmost muscular"
              r"|\babs and thigh|\bvacuum pose")
NO_POSE = ("khong co pose", "khong ro pose", "khong co tu the")

MAIN_ANGLE = """# MAIN ANGLE (read before writing)
- Pick the main angle from what happens in MOST of the "actions". Something seen in only one action must not become
  the headline; mention it at most once, as a passing detail.
- "muscle_groups" only lists muscles that may be visible. It does NOT mean a pose for that muscle happened.
- If "pose_details" says there is no clear pose, do not name bodybuilding poses. Describe the actual actions
  (sitting, fixing hair, standing, raising the arms...) and the visible outfit or setting instead.
- "brief_moments" (if present) happened only for a moment. Never put them in a caption; at most one short mention in
  one description."""


def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFD", str(s)).replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in s if unicodedata.category(c) != "Mn").lower()


def load_examples(path: Path | str | None = None) -> list[dict]:
    p = Path(path) if path else EXAMPLES_FILE
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8")).get("examples", [])


def pick_examples(analysis: dict, examples: list[dict], k: int = 4) -> list[dict]:
    """k mau co nhieu tag trung voi phan tich nhat (hoa, giu thu tu file)."""
    text = strip_accents(json.dumps(analysis, ensure_ascii=False))
    scored = [(sum(t in text for t in e.get("tags", [])), -i, e) for i, e in enumerate(examples)]
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [e for _, _, e in scored[:k]]


MINOR_SHARE = 1 / 3       # hanh dong quay lung chiem < 1/3 so hanh dong = chi tiet thoang qua


def writer_view(analysis: dict) -> dict:
    """Ban phan tich dua cho model VIET: tach hanh dong quay lung hiem gap sang 'brief_moments' va bo 'co lung'
    khoi muscle_groups -> model 8B khong con chu 'quay lung' de bam vao lam y chinh (24/12: 1/6 hanh dong quay lung
    ma ca 3 caption deu viet 'back to camera'). check() van so voi ban phan tich GOC."""
    acts = [a for a in (analysis.get("actions") or []) if isinstance(a, str)]
    back = [a for a in acts if any(n in strip_accents(a) for n in BACK_EVIDENCE[:3])]
    if not acts or not back or len(back) / len(acts) >= MINOR_SHARE:
        return analysis
    v = dict(analysis)
    v["actions"] = [a for a in acts if a not in back]
    v["muscle_groups"] = [m for m in (analysis.get("muscle_groups") or [])
                          if "lung" not in strip_accents(m) and "back" not in strip_accents(m)]
    v["brief_moments"] = ["Briefly turns away from the camera (a passing moment, not the focus of the video)"]
    return v


def build_prompt(analysis: dict, examples: list[dict], feedback: str = "") -> str:
    parts = ["DỮ LIỆU PHÂN TÍCH VIDEO (chỉ sử dụng thông tin trong phần này):\n"
             + json.dumps(analysis, ensure_ascii=False, indent=2)]
    if examples:
        ex = "\n\n".join(f"Scene: {e['scene']}\nOutput: {json.dumps(e['output'], ensure_ascii=False)}" for e in examples)
        parts.append(
            "# STYLE REFERENCE (for tone and specificity only)\n"
            "These are captions this channel likes, written for OTHER videos. Match their tone: short, concrete, "
            "varied openings, no hype. Do NOT copy their wording, and do NOT take any detail from them "
            "(poses, equipment, colours, setting) unless the analysis above shows it.\n\n" + ex)
    parts.append(MAIN_ANGLE)
    parts.append(CAPTION_PROMPT)
    if feedback:
        parts.append("# FIX THESE PROBLEMS FROM YOUR PREVIOUS ANSWER\n" + feedback
                     + "\nRewrite the whole JSON. Keep what was accurate, fix only what is listed.")
    return "\n\n".join(parts)


def _texts(captions: dict) -> list[tuple[str, str]]:
    out = []
    for p in PLATFORMS:
        x = captions.get(p) if isinstance(captions.get(p), dict) else {}
        for k in ("caption", "description"):
            out.append((f"{p}.{k}", str(x.get(k) or "")))
    return out


def _ngrams(s: str, n: int = 5) -> set[str]:
    w = re.findall(r"[a-z0-9']+", s.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def check(captions: dict | None, analysis: dict, examples: list[dict] | None = None) -> list[str]:
    """Danh sach loi (rong = dat)."""
    if not isinstance(captions, dict):
        return ["khong phai JSON"]
    bad: list[str] = []
    for p in PLATFORMS:
        x = captions.get(p)
        if not isinstance(x, dict):
            bad.append(f"missing {p}")
            continue
        for k in ("caption", "description"):
            if not str(x.get(k) or "").strip():
                bad.append(f"{p}.{k} is empty")
        tags = x.get("hashtags")
        if not isinstance(tags, list) or not tags:
            bad.append(f"{p}.hashtags is empty")
    evidence = strip_accents(json.dumps(analysis, ensure_ascii=False))
    back_ev = strip_accents(json.dumps([analysis.get(k) for k in BACK_FIELDS], ensure_ascii=False))
    no_pose = any(x in strip_accents(analysis.get("pose_details") or "") for x in NO_POSE)
    acts = [strip_accents(a) for a in (analysis.get("actions") or []) if isinstance(a, str)]
    back_share = (sum(any(n in a for n in BACK_EVIDENCE[:3]) for a in acts) / len(acts)) if acts else 0.0
    ex_grams = set()
    for e in examples or []:
        for _, t in _texts(e.get("output", {})):
            ex_grams |= _ngrams(t)
    for field, t in _texts(captions):
        low = t.lower()
        for b in BANNED:
            if re.search(r"(?<![a-z])" + re.escape(b) + r"(?![a-z])", low):
                bad.append(f'{field}: cliche "{b}"')
        if field.endswith(".caption") and low.startswith(BAD_OPENINGS):
            bad.append(f'{field}: banned opening "{t.split()[0]}"')
        for name, pat, need in CLAIMS:
            m = re.search(pat, low)
            if m and not any(re.search(r"\b" + re.escape(n) + r"\b", evidence) for n in need):
                bad.append(f'{field}: "{m.group(0)}" is not in the analysis ({name})')
        m = re.search(BACK_PAT, low)
        if m and not any(re.search(r"\b" + re.escape(n) + r"\b", back_ev) for n in BACK_EVIDENCE):
            bad.append(f'{field}: "{m.group(0)}" but no action shows the back to the camera')
        elif m and field.endswith(".caption") and acts and back_share < 0.34:
            bad.append(f'{field}: headline is about the back ("{m.group(0)}") but only {back_share:.0%} of the actions '
                       "face away; lead with what happens in most actions")
        m = re.search(POSE_NAMES, low) if no_pose else None
        if m:
            bad.append(f'{field}: names a pose ("{m.group(0)}") but the analysis says there is no clear pose')
        if _ngrams(t) & ex_grams:
            bad.append(f"{field}: copied wording from the style reference")
    return bad


def parse_json(text: str) -> dict | None:
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(text or "").strip(), flags=re.I)
    a, b = s.find("{"), s.rfind("}")
    if a >= 0 and b > a:
        try:
            v = json.loads(s[a:b + 1])
            return v if isinstance(v, dict) else None
        except ValueError:
            return None
    return None


def write_captions(chat: Callable[[str], str], analysis: dict, examples: list[dict] | None = None,
                   retries: int = 1, k: int = 4) -> dict:
    """-> {captions, issues, tries, history}. issues rong = dang duoc; khong rong = can nguoi sua."""
    ex = pick_examples(analysis, examples or [], k) if examples else []
    feedback, history, best = "", [], None
    for i in range(retries + 1):
        cap = parse_json(chat(build_prompt(writer_view(analysis), ex, feedback)))
        issues = check(cap, analysis, ex)
        history.append({"captions": cap, "issues": issues})
        if cap is not None and (best is None or len(issues) < len(best["issues"])):
            best = history[-1]
        if not issues:
            break
        feedback = "\n".join(f"- {x}" for x in issues)
    best = best or history[-1]
    return {"captions": best["captions"], "issues": best["issues"], "tries": len(history),
            "examples": [e["scene"] for e in ex], "history": history}
