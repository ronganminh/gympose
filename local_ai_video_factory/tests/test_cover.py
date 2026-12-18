"""Doan anh bia o dau video + lam net anh."""
from __future__ import annotations

import numpy as np

from src import photo_enhance as pe
from src.cover_intro import add_cover, cover_length
from src.edit_planner import timeline_duration
from src.fx import punch_times


def _plan(beat=None):
    clips = [
        {"index": 0, "source": "a__001.mp4", "start": 0.0, "end": 3.0, "duration": 3.0, "transition": "fade",
         "transition_duration": 0.35, "speed": 1.0, "crop": {"w": 600, "h": 1000, "x": 20, "y": 0},
         "framing": "crop", "subject_x": 0.4, "color": {"brightness": 0.0}, "has_audio": True, "zoom": True},
        {"index": 1, "source": "a__002.mp4", "start": 1.0, "end": 4.0, "duration": 3.0, "transition": "fade",
         "transition_duration": 0.35, "speed": 1.0, "has_audio": True},
    ]
    p = {"clips": clips, "max_duration": 60, "min_duration": 5}
    if beat:
        p["beat_sync"] = {"applied": True, "bpm": beat, "beats_per_cut": 1}
    return p


def test_cover_length_follows_beats():
    assert cover_length(_plan()) == 1.5
    assert abs(cover_length(_plan(120)) - 1.5) < 1e-6          # 3 beat x 0.5s
    d = cover_length(_plan(100))                                # 0.6s/beat -> 2 beat (1.2) hoac 3 (1.8)
    assert abs(d / 0.6 - round(d / 0.6)) < 1e-6 and 1.0 <= d <= 2.5
    assert 1.0 <= cover_length(_plan(40)) <= 2.5               # beat cham 1.5s -> 1 beat


def test_add_cover_puts_photo_frame_first():
    p = _plan(120)
    new, _ = add_cover(p, "a__005.mp4", 2.0, 10.0, True, 0.55, p["clips"][0])
    c0 = new["clips"][0]
    assert c0["source"] == "a__005.mp4" and c0["start"] == 2.0 and c0["cover"] and not c0["zoom"]
    assert c0["crop"] == p["clips"][0]["crop"] and c0["subject_x"] == 0.55
    assert [c["index"] for c in new["clips"]] == [0, 1, 2]
    assert new["clips"][1]["transition"] == "cut"              # cat thang -> diem cat sau van dung beat
    assert abs(timeline_duration(new) - (timeline_duration(p) + c0["duration"])) < 1e-6
    assert p["clips"][0]["transition"] == "fade"               # plan goc khong bi sua


def test_add_cover_near_clip_end_shifts_start():
    p = _plan()
    new, note = add_cover(p, "a__005.mp4", 3.5, 4.0, False)
    c0 = new["clips"][0]
    assert c0["end"] <= 4.0 and c0["start"] < 3.5 and "het som" in note


def test_cover_clip_gets_no_punch():
    p = _plan()
    new, _ = add_cover(p, "a__005.mp4", 1.0, 10.0, True)
    hits = punch_times(new["clips"], [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5], {"punch_zoom": True,
                                                                                 "punch_every_beats": 1})
    assert hits[0] == [] and any(hits[1:])


def test_merge_burst_reduces_noise_and_keeps_moving_parts():
    rng = np.random.default_rng(0)
    base = np.full((120, 80, 3), 128, np.uint8)
    base[40:80, 20:60] = 200
    noisy = [np.clip(base + rng.normal(0, 8, base.shape), 0, 255).astype(np.uint8) for _ in range(5)]
    moved = noisy[4].copy()
    moved[0:20, 0:20] = 0                                      # vung thay doi manh -> khong duoc ghep
    out, used = pe.merge_burst(noisy[0], noisy[1:4] + [moved])
    err_before = np.abs(noisy[0].astype(float) - base).mean()
    err_after = np.abs(out.astype(float) - base)[30:, 30:].mean()
    assert err_after < err_before * 0.8 and used > 0.3
    assert out[5:15, 5:15].mean() > 100                       # khong keo mau den cua frame lech vao


def test_finish_fits_target_keeping_ratio():
    img = np.full((1280, 640, 3), 120, np.uint8)
    out = pe.finish(img, 1080, 1920)
    assert out.shape[:2] == (1920, 960)


def test_same_frame():
    a = np.zeros((200, 100, 3), np.uint8)
    b = a.copy()
    b[:100] = 255
    assert pe.same_frame(a, a.copy()) and not pe.same_frame(a, b)
