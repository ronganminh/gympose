"""Doc config/settings.yaml + ghi de (dict tu notebook, bien moi truong VF__a__b=...)."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SETTINGS = PROJECT_ROOT / "config" / "settings.yaml"

REQUIRED = [
    "input_folder", "output_folder", "state_folder", "temp_folder",
    "model.name", "model.host", "video.target_duration", "video.resolution", "video.fps",
    "editing.min_clip_duration", "editing.max_clip_duration", "automation.max_retries",
]


class Cfg(dict):
    """dict cho phep truy cap cfg.video.fps va cfg.get_path('video.fps')."""

    def __getattr__(self, k: str) -> Any:
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Cfg(v) if isinstance(v, dict) and not isinstance(v, Cfg) else v

    def __setattr__(self, k: str, v: Any) -> None:
        self[k] = v

    def get_path(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def set_path(self, dotted: str, value: Any) -> None:
        cur = self
        parts = dotted.split(".")
        for part in parts[:-1]:
            cur = cur.setdefault(part, {})
        cur[parts[-1]] = value

    @property
    def width(self) -> int:
        return int(str(self["video"]["resolution"]).lower().split("x")[0])

    @property
    def height(self) -> int:
        return int(str(self["video"]["resolution"]).lower().split("x")[1])


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _coerce(s: str) -> Any:
    try:
        return yaml.safe_load(s)
    except yaml.YAMLError:
        return s


def load_config(path: str | Path | None = None, overrides: dict | None = None,
                env_prefix: str = "VF__") -> Cfg:
    base = yaml.safe_load(Path(DEFAULT_SETTINGS).read_text(encoding="utf-8")) or {}
    if path and Path(path).resolve() != DEFAULT_SETTINGS.resolve():
        user = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        base = _deep_merge(base, user)
    merged = _deep_merge(base, overrides) if overrides else base
    # phong cach hoc tu video mau (style.json do scripts/learn_style.py tao): uu tien
    # settings.yaml < style profile < overrides (notebook) < bien moi truong
    sp = merged.get("style_profile")
    if sp and Path(str(sp)).is_file():
        try:
            style = json.loads(Path(str(sp)).read_text(encoding="utf-8"))
            style = {k: v for k, v in style.items() if not str(k).startswith("_")}
            merged = _deep_merge(_deep_merge(base, style), overrides or {})
        except (OSError, ValueError) as e:
            raise ValueError(f"style_profile hong ({sp}): {e}") from e
    base = merged
    cfg = Cfg(base)
    for k, v in os.environ.items():
        if k.startswith(env_prefix):
            cfg.set_path(k[len(env_prefix):].replace("__", ".").lower(), _coerce(v))
    validate(cfg)
    return cfg


def validate(cfg: Cfg) -> None:
    missing = [k for k in REQUIRED if cfg.get_path(k) in (None, "")]
    if missing:
        raise ValueError(f"settings.yaml thieu: {', '.join(missing)}")
    try:
        w, h = cfg.width, cfg.height
    except Exception as e:
        raise ValueError(f"video.resolution sai dinh dang (vd 1080x1920): {e}") from e
    if w <= 0 or h <= 0 or w % 2 or h % 2:
        raise ValueError("video.resolution phai la so chan > 0")
    v = cfg["video"]
    if not (0 < v["min_duration"] <= v["target_duration"] <= v["max_duration"]):
        raise ValueError("can min_duration <= target_duration <= max_duration")
    e = cfg["editing"]
    if not (0 < e["min_clip_duration"] <= e["max_clip_duration"]):
        raise ValueError("can 0 < min_clip_duration <= max_clip_duration")
    if cfg["video"].get("preset") not in ("fast", "balanced", "high"):
        raise ValueError("video.preset phai la fast | balanced | high")
    if cfg["video"].get("framing") not in ("auto", "crop", "blur_fill"):
        raise ValueError("video.framing phai la auto | crop | blur_fill")
