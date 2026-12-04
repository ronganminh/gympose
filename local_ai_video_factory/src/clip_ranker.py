"""Phase 5: xep hang scene + chon tap scene DA DANG (khong chi lay diem cao nhat).

diem co ban = to hop co trong so (visual quality, interest, hook, motion, do ro chu the, story relevance,
chat luong do bang chi so). Chon tham lam kieu MMR: moi buoc lay scene co (diem - phat trung lap) cao nhat;
phat khi: anh gan giong scene da chon (dHash), cung chu the+hanh dong, cung video & lien ke (cung goc quay),
qua nhieu clip tu 1 video."""
from __future__ import annotations

from dataclasses import dataclass, field

from .frame_extractor import heuristic_quality
from .scene_detector import Scene, hamming
from .utils import clamp

WEIGHTS = {"visual_quality": 0.20, "interest_score": 0.25, "hook_score": 0.10, "motion": 0.10,
           "subject_clarity": 0.15, "story": 0.10, "measured_quality": 0.10}
ROLE_RELEVANCE = {"hook": 1.0, "main": 1.0, "supporting": 0.7, "detail": 0.7, "closing": 0.8, "skip": 0.0}


@dataclass
class Candidate:
    video_id: str
    video_name: str
    source: str
    scene: Scene
    ai: dict
    has_audio: bool
    shape: str                       # landscape | portrait | square (sau khi bo vien den)
    crop: dict | None = None         # vung noi dung (bo letterbox)
    score: float = 0.0
    final_score: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.video_id}:{self.scene.scene_id}"

    @property
    def clip_start(self) -> float:
        return float(self.ai.get("recommended_start", self.scene.start))

    @property
    def clip_end(self) -> float:
        return float(self.ai.get("recommended_end", self.scene.end))

    @property
    def scene_index(self) -> int:
        try:
            return int(self.scene.scene_id.split("_")[-1])
        except ValueError:
            return 0


def base_score(c: Candidate) -> float:
    a, m = c.ai, c.scene.metrics
    motion10 = clamp(m.get("motion", 0) / 0.08, 0, 1) * 10
    parts = {
        "visual_quality": a.get("visual_quality", 5),
        "interest_score": a.get("interest_score", 5),
        "hook_score": a.get("hook_score", 5),
        "motion": motion10,
        "subject_clarity": a.get("subject_clarity", 5),
        "story": 10 * ROLE_RELEVANCE.get(a.get("story_role", "supporting"), 0.5),
        "measured_quality": heuristic_quality(m),
    }
    return round(sum(WEIGHTS[k] * float(v) for k, v in parts.items()), 3)


def eligible(c: Candidate, min_clip: float) -> str | None:
    a = c.ai
    if a.get("story_role") == "skip":
        return "AI danh gia skip"
    if a.get("visual_quality", 5) < 3:
        return "chat luong hinh thap"
    if c.clip_end - c.clip_start < min_clip * 0.8:
        return "doan dung duoc qua ngan"
    return None


def _similarity_penalty(c: Candidate, chosen: list[Candidate], max_per_video: int) -> tuple[float, list[str]]:
    pen, why = 0.0, []
    h = c.scene.metrics.get("dhash")
    for p in chosen:
        d = hamming(h, p.scene.metrics.get("dhash"))
        if d <= 10:
            pen += 3.0 * (1 - d / 11)
            why.append(f"giong {p.key} (dHash {d})")
        same_text = (c.ai.get("subject") and c.ai.get("subject", "").lower() == p.ai.get("subject", "").lower()
                     and c.ai.get("action", "").lower() == p.ai.get("action", "").lower())
        if same_text:
            pen += 0.8
            why.append("cung chu the + hanh dong")
        if p.video_id == c.video_id and abs(p.scene_index - c.scene_index) == 1:
            pen += 0.6
            why.append("canh lien ke cung video (cung goc quay)")
    n_same = sum(1 for p in chosen if p.video_id == c.video_id)
    if n_same >= max_per_video:
        pen += 2.5 + n_same
        why.append(f"da co {n_same} clip tu video nay")
    return pen, why


def select(cands: list[Candidate], target: float, min_clip: float, max_clip: float, max_scenes: int,
           transition: float = 0.0) -> tuple[list[Candidate], list[Candidate]]:
    """Tra (chon, bi loai). Tong thoi luong clip ~ target + phan chong lap chuyen canh."""
    pool = []
    rejected = []
    for c in cands:
        why = eligible(c, min_clip)
        if why:
            c.notes.append(why)
            rejected.append(c)
            continue
        c.score = base_score(c)
        pool.append(c)
    n_videos = len({c.video_id for c in pool}) or 1
    avg_clip = clamp((min_clip + max_clip) / 2, min_clip, max_clip)
    want_n = int(clamp(round(target / max(0.5, avg_clip - transition)), 3, max_scenes))
    max_per_video = max(2, -(-want_n // n_videos) + 1)
    chosen: list[Candidate] = []
    total = 0.0
    while pool and len(chosen) < max_scenes:
        best, best_v, best_why = None, -1e9, []
        for c in pool:
            pen, why = _similarity_penalty(c, chosen, max_per_video)
            v = c.score - pen
            if v > best_v:
                best, best_v, best_why = c, v, why
        if best is None or (best_v < 2.0 and total >= target * 0.6):
            break
        best.final_score = round(best_v, 3)
        best.notes += best_why
        chosen.append(best)
        pool.remove(best)
        total += min(max_clip, best.clip_end - best.clip_start) - (transition if len(chosen) > 1 else 0)
        if total >= target:
            break
    for c in pool:
        c.notes.append("khong duoc chon (du thoi luong / diem thap hon)")
    return chosen, rejected + pool
