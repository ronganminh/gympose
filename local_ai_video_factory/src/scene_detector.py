"""Phase 3: chia video thanh scene (PySceneDetect Adaptive/Content), bo scene qua ngan, chia scene qua dai,
roi loc scene den / hong / trung lap dua tren chi so frame (frame_extractor)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

from .utils import LOG


@dataclass
class Scene:
    scene_id: str
    start: float
    end: float
    metrics: dict = field(default_factory=dict)     # brightness, sharpness, motion, dhash, frames...
    skip_reason: str | None = None

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict:
        d = asdict(self)
        d["duration"] = round(self.duration, 3)
        return d

    @staticmethod
    def from_dict(d: dict) -> "Scene":
        return Scene(d["scene_id"], float(d["start"]), float(d["end"]), d.get("metrics") or {}, d.get("skip_reason"))


def _raw_boundaries(path: Path, detector: str, threshold: float, adaptive_threshold: float,
                    min_len: float, fps: float) -> list[tuple[float, float]]:
    try:
        from scenedetect import AdaptiveDetector, ContentDetector, detect
    except ImportError:
        LOG.warning("PySceneDetect chua cai -> chia deu theo thoi gian")
        return []
    min_frames = max(1, int(round(min_len * (fps or 30))))
    det = (AdaptiveDetector(adaptive_threshold=adaptive_threshold, min_scene_len=min_frames)
           if detector == "adaptive" else ContentDetector(threshold=threshold, min_scene_len=min_frames))
    try:
        scenes = detect(str(path), det, show_progress=False)
    except Exception as e:  # noqa: BLE001 - video hong o giua, codec la...
        LOG.warning("PySceneDetect loi (%s) -> chia deu theo thoi gian", e)
        return []
    sec = lambda tc: float(tc.seconds) if hasattr(type(tc), "seconds") else float(tc.get_seconds())
    return [(sec(s), sec(e)) for s, e in scenes]


def detect_scenes(path: Path, duration: float, fps: float, cfg) -> list[Scene]:
    sc = cfg["scene"]
    min_len, max_len = float(sc["min_scene_len"]), float(sc["max_scene_len"])
    bounds = _raw_boundaries(path, sc.get("detector", "adaptive"), float(sc.get("threshold", 27)),
                             float(sc.get("adaptive_threshold", 3.0)), min_len, fps)
    if not bounds:                       # 1 canh lien tuc hoac detector loi -> ca video la 1 scene
        bounds = [(0.0, duration)]
    # chia scene dai thanh cac doan <= max_len (deu nhau)
    out: list[tuple[float, float]] = []
    for s, e in bounds:
        e = min(e, duration)
        if e - s <= max_len:
            out.append((s, e))
            continue
        n = int((e - s) // max_len) + (1 if (e - s) % max_len > 1e-6 else 0)
        step = (e - s) / n
        out += [(s + i * step, s + (i + 1) * step) for i in range(n)]
    scenes = []
    for i, (s, e) in enumerate(out, 1):
        sc_obj = Scene(f"scene_{i:03d}", round(s, 3), round(e, 3))
        if sc_obj.duration < min_len:
            sc_obj.skip_reason = f"qua ngan ({sc_obj.duration:.2f}s)"
        scenes.append(sc_obj)
    return scenes


def hamming(a: str | None, b: str | None) -> int:
    if not a or not b:
        return 64
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def filter_scenes(scenes: list[Scene], cfg, seen_hashes: list[str] | None = None) -> list[Scene]:
    """Danh dau skip_reason cho scene den / hong / trung gan nhu hoan toan. seen_hashes: dHash cua scene
    da giu o video khac (chong trung giua cac video)."""
    sc = cfg["scene"]
    black, dup_d = float(sc["black_luma"]), int(sc["duplicate_hash_distance"])
    kept_hashes: list[str] = list(seen_hashes or [])
    for s in scenes:
        if s.skip_reason:
            continue
        m = s.metrics
        if not m or m.get("frames_ok", 0) == 0:
            s.skip_reason = "khong doc duoc frame (canh loi)"
        elif m.get("brightness", 255) < black:
            s.skip_reason = f"frame den (do sang {m.get('brightness', 0):.0f})"
        elif m.get("sharpness", 999) < 8 and m.get("std", 99) < 6:
            s.skip_reason = "canh phang / loi hinh"
        elif cfg["automation"].get("duplicate_detection", True) and any(
                hamming(m.get("dhash"), h) <= dup_d for h in kept_hashes):
            s.skip_reason = "trung lap gan nhu hoan toan"
        if not s.skip_reason and m.get("dhash"):
            kept_hashes.append(m["dhash"])
    # gioi han so scene gui AI: giu scene sac net + co chuyen dong hon
    usable = [s for s in scenes if not s.skip_reason]
    cap = int(sc.get("max_scenes_per_video", 40))
    if len(usable) > cap:
        rank = sorted(usable, key=lambda s: -(s.metrics.get("sharpness", 0) ** 0.5 + 3 * s.metrics.get("motion", 0)))
        for s in rank[cap:]:
            s.skip_reason = "vuot gioi han so scene moi video"
    return scenes
