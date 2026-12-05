"""Phase 6: cau truc video ngan tu cac scene da chon.

- story  (cac clip cung 1 video / cung chu de): Hook -> main -> supporting/detail -> closing.
  Trong CUNG 1 video nguon giu dung thu tu thoi gian that (khong dao su kien -> khong sai lech noi dung).
- montage (clip roi rac nhieu video): Hook -> xen ke video, nhip chuyen dong cao/thap -> closing.
AI (neu co) chi dat tieu de + text overlay ngan dua tren MO TA THAT cua scene; thu tu do code quyet dinh
nen khong the bi model lam hong."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .clip_ranker import Candidate
from .utils import LOG, clamp, text_hash

STORY_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "overlay_text": {"type": "string"},
        "style": {"type": "string", "enum": ["story", "montage"]},
    },
    "required": ["title", "overlay_text", "style"],
}


@dataclass
class StoryClip:
    cand: Candidate
    role: str
    start: float
    end: float
    speed: float = 1.0

    @property
    def duration(self) -> float:
        return (self.end - self.start) / self.speed


@dataclass
class Story:
    style: str
    title: str
    overlay_text: str
    clips: list[StoryClip]
    source: str               # ai | rules


def _pick_hook(cands: list[Candidate]) -> Candidate:
    return max(cands, key=lambda c: (c.ai.get("story_role") == "hook", c.ai.get("hook_score", 0)
                                     + 0.3 * c.ai.get("visual_quality", 0) + 0.2 * c.score))


def _pick_closing(cands: list[Candidate]) -> Candidate | None:
    if not cands:
        return None
    return max(cands, key=lambda c: (c.ai.get("story_role") == "closing",
                                     c.ai.get("visual_quality", 0) - 10 * c.scene.metrics.get("motion", 0)))


def order_clips(chosen: list[Candidate]) -> tuple[str, list[tuple[Candidate, str]]]:
    if not chosen:
        return "montage", []
    videos = {c.video_id for c in chosen}
    subjects = {c.ai.get("subject", "").lower() for c in chosen if c.ai.get("subject")}
    style = "story" if len(videos) == 1 or (subjects and len(subjects) <= max(1, len(chosen) // 3)) else "montage"
    hook = _pick_hook(chosen)
    rest = [c for c in chosen if c is not hook]
    closing = _pick_closing(rest) if len(rest) >= 2 else None
    middle = [c for c in rest if c is not closing]
    if style == "story":
        # nhom theo video (video diem cao truoc), trong video giu thu tu thoi gian that
        by_video: dict[str, list[Candidate]] = {}
        for c in middle:
            by_video.setdefault(c.video_id, []).append(c)
        vorder = sorted(by_video, key=lambda v: -max(x.score for x in by_video[v]))
        middle = [c for v in vorder for c in sorted(by_video[v], key=lambda x: x.scene.start)]
    else:
        # xen ke video + nhip: chuyen dong cao/thap xen ke
        by_video = {}
        for c in sorted(middle, key=lambda x: -x.score):
            by_video.setdefault(c.video_id, []).append(c)
        inter: list[Candidate] = []
        while any(by_video.values()):
            for v in list(by_video):
                if by_video[v]:
                    inter.append(by_video[v].pop(0))
        hi = sorted(inter, key=lambda c: -c.scene.metrics.get("motion", 0))
        half = (len(hi) + 1) // 2
        fast, slow = hi[:half], hi[half:]
        middle = []
        for i in range(max(len(fast), len(slow))):
            if i < len(fast):
                middle.append(fast[i])
            if i < len(slow):
                middle.append(slow[i])
        # tranh 2 clip lien tiep cung video neu doi cho duoc
        for i in range(1, len(middle)):
            if middle[i].video_id == middle[i - 1].video_id:
                for j in range(i + 1, len(middle)):
                    if middle[j].video_id != middle[i - 1].video_id:
                        middle[i], middle[j] = middle[j], middle[i]
                        break
    seq = [(hook, "hook")]
    for c in middle:
        r = c.ai.get("story_role", "supporting")
        seq.append((c, r if r in ("main", "supporting", "detail") else "supporting"))
    if closing:
        seq.append((closing, "closing"))
    return style, seq


def allocate(seq: list[tuple[Candidate, str]], target: float, min_clip: float, max_clip: float,
             transition: float, hook_max: float = 3.0) -> list[StoryClip]:
    """Chia thoi luong cho tung clip trong [min, max], tong (tru chong lap chuyen canh) ~ target."""
    if not seq:
        return []
    avail = [max(0.1, c.clip_end - c.clip_start) for c, _ in seq]
    weight = []
    for (c, role), _ in zip(seq, avail):
        w = 0.6 + c.ai.get("interest_score", 5) / 10
        w *= {"hook": 0.8, "closing": 1.1, "detail": 0.8}.get(role, 1.0)
        weight.append(w)
    n = len(seq)
    total_needed = target + transition * (n - 1)
    lo = [min(min_clip, a) for a in avail]
    hi = [min(max_clip, a) for a in avail]
    # hook ngan, gon (mac dinh <= 3s) de giu nguoi xem
    hi[0] = min(hi[0], max(min_clip, hook_max))
    dur = [clamp(total_needed * w / sum(weight), l, h) for w, l, h in zip(weight, lo, hi)]
    for _ in range(6):                      # phan bo lai phan thieu/du cho clip con cho
        diff = total_needed - sum(dur)
        flex = [i for i in range(n) if (diff > 0 and dur[i] < hi[i] - 1e-3) or (diff < 0 and dur[i] > lo[i] + 1e-3)]
        if abs(diff) < 0.05 or not flex:
            break
        for i in flex:
            dur[i] = clamp(dur[i] + diff / len(flex), lo[i], hi[i])
    out = []
    for (c, role), d in zip(seq, dur):
        rs, re_ = c.clip_start, c.clip_end
        if role == "hook":
            s = rs                                   # hook: lay ngay dau doan de xuat
        else:
            s = rs + max(0.0, (re_ - rs - d) / 2)    # con lai: lay giua doan de xuat
        s = clamp(s, c.scene.start, max(c.scene.start, c.scene.end - d))
        out.append(StoryClip(c, role, round(s, 3), round(min(s + d, c.scene.end), 3)))
    return out


FLASH_TRANSITIONS = ("fadewhite", "fadeblack")


def choose_transition(seed: str, i: int, e: dict) -> tuple[str, float]:
    """Chuyen canh cho clip thu i (i=0 -> khong co). editing.transition_mix = {ten: trong so} -> chon
    theo hash (co dinh: render lai ra y het). 'cut' = cat thang. fadewhite/fadeblack = chop flash ngan."""
    if i == 0 or not e.get("auto_transition"):
        return "cut", 0.0
    dur = float(e.get("transition_duration", 0.35))
    mix = {k: float(v) for k, v in (e.get("transition_mix") or {}).items() if float(v) > 0}
    if mix:
        r = int(text_hash(f"{seed}:{i}")[:8], 16) / 0xFFFFFFFF * sum(mix.values())
        acc, name = 0.0, next(iter(mix))
        for k, w in mix.items():
            acc += w
            if r <= acc:
                name = k
                break
    else:
        name = str(e.get("transition", "fade"))
    if name == "cut":
        return "cut", 0.0
    if name in FLASH_TRANSITIONS:
        dur = min(dur, float(e.get("flash_duration", 0.2)))
    return name, round(dur, 3)


def snap_to_beats(clips: list[StoryClip], grid: list[float], transitions: list[float],
                  min_clip: float, max_clip: float, hook_max: float = 3.0) -> tuple[list[StoryClip], int]:
    """Doi do dai tung clip de diem cat (giua chuyen canh) roi dung beat nhac.
    grid: moc beat tren timeline video. transitions[i]: do dai chuyen canh VAO clip i (0 = cat thang).
    Giu clip trong [min, max] va trong scene; khong co beat phu hop thi giu nguyen. Tra (clips, so diem khop)."""
    if not grid or not clips:
        return clips, 0
    g = np.asarray(grid, dtype=float)
    out, pos, hit = [], 0.0, 0
    n = len(clips)
    for i, sc in enumerate(clips):
        sp = sc.speed or 1.0
        sc_len = (sc.cand.scene.end - sc.cand.scene.start) / sp
        hi = min(max_clip, sc_len, hook_max if i == 0 else 1e9)
        lo = min(min_clip, sc_len, hi)
        t_next = transitions[i + 1] if i + 1 < n else 0.0
        half = t_next / 2
        want = pos + sc.duration - half
        cand = g[(g >= pos + lo - half - 1e-6) & (g <= pos + hi - half + 1e-6) & (g > pos + t_next + 0.05)]
        d = sc.duration
        if len(cand):
            cut = float(cand[np.argmin(np.abs(cand - want))])
            d = cut - pos + half
            hit += 1
        start = sc.start
        end = start + d * sp
        if end > sc.cand.scene.end:                     # khong du cho -> lui diem bat dau
            start = max(sc.cand.scene.start, sc.cand.scene.end - d * sp)
            end = min(sc.cand.scene.end, start + d * sp)
        new = StoryClip(sc.cand, sc.role, round(start, 3), round(end, 3), sc.speed)
        out.append(new)
        pos += new.duration - t_next
    return out, hit


def ai_titles(client, seq: list[tuple[Candidate, str]], style: str, language: str) -> tuple[str, str] | None:
    descs = [f"{i + 1}. [{role}] {c.ai.get('description', '')}" for i, (c, role) in enumerate(seq)
             if c.ai.get("description")]
    if not client or len(descs) < max(1, len(seq) // 2):
        return None
    lang = {"vi": "Vietnamese", "en": "English"}.get(language, language)
    prompt = (
        f"These are the scenes of a short vertical video ({style}), in order:\n" + "\n".join(descs) + "\n\n"
        f"Write in {lang}:\n- title: a catchy title, max 6 words\n"
        "- overlay_text: a short on-screen hook text for the first 2 seconds, max 6 words\n"
        "- style: 'story' or 'montage'\n"
        "Use ONLY facts visible in the scene descriptions. Do not invent names, brands, places, prices, "
        "claims or events. Return JSON only."
    )
    try:
        d = client.chat_json([{"role": "user", "content": prompt}], STORY_SCHEMA)
    except Exception as e:  # noqa: BLE001
        LOG.warning("AI dat tieu de loi: %s -> dung quy tac", e)
        return None
    title = " ".join(str(d.get("title", "")).split()[:8]).strip(" \"'")
    overlay = " ".join(str(d.get("overlay_text", "")).split()[:8]).strip(" \"'")
    return (title, overlay) if title else None


def build_story(chosen: list[Candidate], cfg, client=None) -> Story:
    e = cfg["editing"]
    trans = float(e["transition_duration"]) if e.get("auto_transition") else 0.0
    style, seq = order_clips(chosen)
    clips = allocate(seq, float(cfg["video"]["target_duration"]), float(e["min_clip_duration"]),
                     float(e["max_clip_duration"]), trans, float(e.get("hook_max_seconds") or 3.0))
    title, overlay, source = "", "", "rules"
    got = ai_titles(client, seq, style, e.get("overlay_language", "vi")) if client else None
    if got:
        title, overlay = got
        source = "ai"
    else:
        hook = seq[0][0] if seq else None
        if hook and hook.ai.get("subject") and hook.ai.get("action"):
            title = f"{hook.ai['subject']} - {hook.ai['action']}"
        elif hook:
            title = hook.video_name.rsplit(".", 1)[0][:40]
        overlay = ""                       # khong co mo ta that -> khong tu che chu
    return Story(style, title, overlay, clips, source)
