"""Unit test: config, scanner, scene/frame, analyzer (validate + fake Ollama), ranker, planner, subtitle utils,
job manager, environment profile."""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import pytest

from src import edit_planner
from src.ai_analyzer import (OllamaClient, SceneAnalyzer, heuristic_result, parse_json_loose,
                             validate_scene_result)
from src.clip_ranker import Candidate, select
from src.config import load_config
from src.environment import EnvReport, OllamaServer, performance_profile
from src.frame_extractor import extract_for_scenes
from src.job_manager import JobManager
from src.scene_detector import Scene, detect_scenes, filter_scenes, hamming
from src.story_generator import allocate, order_clips
from src.subtitle_generator import Cue, _words_to_cues, clip_offsets, wrap_text, write_ass
from src.utils import ffprobe, file_hash
from src.video_scanner import check_stable, detect_letterbox, list_candidates, probe_video


# ------------------------------------------------------------------ config
def test_config_defaults_and_overrides(cfg_factory, monkeypatch):
    cfg = cfg_factory()
    assert cfg.width == 360 and cfg.height == 640
    assert cfg["model"]["name"] == "qwen3-vl:4b-instruct"
    monkeypatch.setenv("VF__video__target_duration", "15")
    cfg2 = cfg_factory()
    assert cfg2["video"]["target_duration"] == 15


def test_config_invalid(cfg_factory):
    with pytest.raises(ValueError):
        cfg_factory(video={"resolution": "abc"})
    with pytest.raises(ValueError):
        cfg_factory(video={"target_duration": 100, "max_duration": 60})
    with pytest.raises(ValueError):
        cfg_factory(video={"preset": "ultra"})


# ------------------------------------------------------------------ scanner
def test_probe_valid_landscape_with_audio(media):
    info, err = probe_video(media["landscape"], 1.0)
    assert info and not err
    assert info.orientation == "landscape" and info.has_audio and info.vcodec == "h264"
    assert abs(info.duration - 12.0) < 0.3


def test_probe_portrait_without_audio(media):
    info, _ = probe_video(media["portrait"], 1.0)
    assert info.orientation == "portrait" and not info.has_audio


def test_probe_corrupt_file(media):
    info, err = probe_video(media["corrupt"], 1.0)
    assert info is None and err


def test_letterbox_detected(media):
    info, _ = probe_video(media["letterbox"], 1.0)
    crop = detect_letterbox(media["letterbox"], info)
    assert crop and crop["kind"] == "letterbox"
    assert 260 <= crop["h"] <= 280 and crop["w"] >= 620
    info2, _ = probe_video(media["landscape"], 1.0)
    assert detect_letterbox(media["landscape"], info2) is None


def test_uploading_file_skipped(tmp_path, media):
    d = tmp_path / "in"
    d.mkdir()
    old = d / "old.mp4"
    shutil.copy(media["landscape"], old)
    os.utime(old, (time.time() - 120, time.time() - 120))
    new = d / "new.mp4"
    shutil.copy(media["portrait"], new)                 # vua copy -> mtime moi
    (d / "x.mp4.part").write_bytes(b"123")
    paths = list_candidates(d, [".mp4"])
    assert {p.name for p in paths} == {"old.mp4", "new.mp4"}
    items = {i.path.name: i.status for i in check_stable(paths, stable_seconds=30, recheck_wait=0)}
    assert items == {"old.mp4": "ready", "new.mp4": "uploading"}


def test_hash_duplicate(tmp_path, media):
    a = tmp_path / "a.mp4"
    b = tmp_path / "b.mp4"
    shutil.copy(media["landscape"], a)
    shutil.copy(media["landscape"], b)
    assert file_hash(a) == file_hash(b) != file_hash(media["portrait"])


# ------------------------------------------------------------------ scenes / frames
def test_scene_detection_and_black_filter(media, cfg_factory, tmp_path):
    cfg = cfg_factory()
    info = ffprobe(media["blackhead"])
    scenes = detect_scenes(media["blackhead"], info.duration, info.fps, cfg)
    assert len(scenes) >= 3, [s.to_dict() for s in scenes]
    for s in scenes:
        assert 0 <= s.start < s.end <= info.duration + 0.01
    extract_for_scenes(media["blackhead"], scenes, tmp_path / "f", 2, 256)
    filter_scenes(scenes, cfg)
    first = scenes[0]
    assert first.end <= 3.2 and "den" in (first.skip_reason or "")
    assert any(not s.skip_reason for s in scenes)
    kept = [s for s in scenes if not s.skip_reason]
    assert all(s.metrics["frames_ok"] >= 1 and s.metrics["dhash"] for s in kept)


def test_duplicate_scene_filter(cfg_factory):
    cfg = cfg_factory()
    m = {"frames_ok": 2, "brightness": 120, "sharpness": 200, "std": 40, "motion": 0.02, "dhash": "f0f0f0f0f0f0f0f0"}
    scenes = [Scene("scene_001", 0, 3, dict(m)), Scene("scene_002", 3, 6, dict(m, dhash="f0f0f0f0f0f0f0f1")),
              Scene("scene_003", 6, 9, dict(m, dhash="0f0f0f0f0f0f0f0f"))]
    filter_scenes(scenes, cfg)
    assert scenes[0].skip_reason is None
    assert "trung" in scenes[1].skip_reason
    assert scenes[2].skip_reason is None
    assert hamming("ff", "fe") == 1


def test_long_scene_is_split(media, cfg_factory):
    cfg = cfg_factory(scene={"max_scene_len": 2.0})
    info = ffprobe(media["landscape"])
    scenes = detect_scenes(media["landscape"], info.duration, info.fps, cfg)
    assert all(s.duration <= 2.0 + 1e-6 for s in scenes)


# ------------------------------------------------------------------ analyzer
def test_parse_json_loose():
    assert parse_json_loose('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_loose('Here: {"a": 2} done') == {"a": 2}
    with pytest.raises(json.JSONDecodeError):
        parse_json_loose("no json at all")


def test_validate_clamps_timestamps_and_scores():
    sc = Scene("scene_004", 10.0, 16.0)
    raw = {"description": "a dog runs", "visual_quality": 14, "interest_score": "7", "hook_score": -3,
           "subject_clarity": 5, "story_role": "weird", "recommended_start": 2, "recommended_end": 99,
           "camera_motion": "drone", "subject_center_x": 1500}
    out, fixes = validate_scene_result(raw, sc, 1.5)
    assert out["visual_quality"] == 10 and out["hook_score"] == 0 and out["interest_score"] == 7
    assert out["story_role"] == "supporting" and out["camera_motion"] == "unknown"
    assert 10.0 <= out["recommended_start"] < out["recommended_end"] <= 16.0
    assert out["subject_center_x"] == 1.0 and fixes
    raw2 = {**raw, "subject_center_x": 250}         # Qwen-VL tra toa do 0-1000
    assert validate_scene_result(raw2, sc, 1.5)[0]["subject_center_x"] == 0.25
    # timestamp tuong doi trong scene -> doi sang tuyet doi
    out2, _ = validate_scene_result({**raw, "recommended_start": 1.0, "recommended_end": 4.0}, sc, 1.5)
    assert (out2["recommended_start"], out2["recommended_end"]) == (11.0, 14.0)
    with pytest.raises(ValueError):
        validate_scene_result({"visual_quality": 5}, sc, 1.5)


def _scene_with_frame(tmp_path, sid="scene_001", start=0.0, end=3.0):
    from PIL import Image
    p = tmp_path / f"{sid}.jpg"
    Image.new("RGB", (64, 64), (200, 100, 50)).save(p)
    return Scene(sid, start, end, {"frames": [str(p)], "frames_ok": 1, "brightness": 120, "sharpness": 150,
                                   "std": 40, "motion": 0.03, "dhash": "1234567812345678", "subject_x": 0.4})


def test_analyzer_retry_on_bad_json_and_cache(tmp_path, fake_ollama):
    srv = fake_ollama("bad_json_once")
    jobs = JobManager(tmp_path / "db.sqlite")
    an = SceneAnalyzer(OllamaClient(srv.host, "qwen3-vl:4b-instruct", timeout=10), jobs, max_retries=3)
    assert an.ai_ok and an.model_key.startswith("qwen3-vl:4b-instruct@")
    sc = _scene_with_frame(tmp_path, start=2.0, end=6.0)
    r1 = an.analyze("vid1", "v.mp4", sc)
    assert r1["_source"] == "ai" and an.stats["retries"] == 1
    assert 2.0 <= r1["recommended_start"] < r1["recommended_end"] <= 6.0
    calls = srv.chat_calls
    r2 = an.analyze("vid1", "v.mp4", sc)
    assert srv.chat_calls == calls and an.stats["cache"] == 1 and r2["description"] == r1["description"]


def test_analyzer_out_of_range_timestamps_are_clamped(tmp_path, fake_ollama):
    srv = fake_ollama("out_of_range")
    an = SceneAnalyzer(OllamaClient(srv.host, "qwen3-vl:4b-instruct", timeout=10), JobManager(tmp_path / "d.sqlite"))
    sc = _scene_with_frame(tmp_path, start=5.0, end=9.0)
    r = an.analyze("v", "v.mp4", sc)
    assert 5.0 <= r["recommended_start"] < r["recommended_end"] <= 9.0


def test_ollama_unavailable_falls_back_to_heuristic(tmp_path):
    an = SceneAnalyzer(OllamaClient("http://127.0.0.1:9", "qwen3-vl:4b", timeout=2), JobManager(tmp_path / "d.sqlite"))
    assert not an.ai_ok and an.model_key == "heuristic-v1"
    r = an.analyze("v", "v.mp4", _scene_with_frame(tmp_path))
    assert r["_source"] == "heuristic" and r["description"] == ""      # khong bia mo ta


def test_model_unavailable_falls_back(tmp_path, fake_ollama):
    srv = fake_ollama("no_model")
    an = SceneAnalyzer(OllamaClient(srv.host, "qwen3-vl:4b-instruct", timeout=5), JobManager(tmp_path / "d.sqlite"))
    assert not an.ai_ok
    assert an.analyze("v", "v.mp4", _scene_with_frame(tmp_path))["_source"] == "heuristic"


def test_no_fallback_raises(tmp_path):
    from src.ai_analyzer import AnalyzerUnavailable
    an = SceneAnalyzer(None, JobManager(tmp_path / "d.sqlite"), allow_fallback=False)
    with pytest.raises(AnalyzerUnavailable):
        an.analyze("v", "v.mp4", _scene_with_frame(tmp_path))


def test_ollama_server_not_running():
    assert OllamaServer("http://127.0.0.1:9").alive(timeout=1) is False
    assert OllamaServer("http://127.0.0.1:9").has_model("x") is False


# ------------------------------------------------------------------ ranker / story
def _cand(vid, idx, start, end, score_bias=0, dh=None, subject="s", role="main", motion=0.03):
    sc = Scene(f"scene_{idx:03d}", start, end, {"frames_ok": 1, "brightness": 120, "sharpness": 250, "std": 45,
                                                "motion": motion, "dhash": dh or f"{(idx * 2654435761) & (2**64 - 1):016x}"})
    ai = {"description": f"d{idx}", "subject": subject, "action": f"a{idx}", "visual_quality": 6 + score_bias,
          "interest_score": 6 + score_bias, "hook_score": 5 + score_bias, "subject_clarity": 7, "story_role": role,
          "recommended_start": start, "recommended_end": end, "camera_motion": "static", "subject_center_x": 0.5}
    return Candidate(vid, f"{vid}.mp4", f"/x/{vid}.mp4", sc, ai, True, "landscape")


def test_ranker_prefers_diversity():
    same = "abcdabcdabcdabcd"
    cands = [_cand("A", i, i * 4, i * 4 + 4, 3, dh=same, subject="cat") for i in range(1, 6)]
    cands += [_cand("B", i, i * 4, i * 4 + 4, 0) for i in range(1, 4)]
    chosen, rejected = select(cands, target=12, min_clip=1.5, max_clip=4, max_scenes=6)
    vids = [c.video_id for c in chosen]
    assert "B" in vids, "phai lay ca video B du diem thap hon (da dang)"
    assert sum(1 for c in chosen if c.scene.metrics["dhash"] == same) <= 2


def test_ranker_rejects_skip_and_low_quality():
    bad = _cand("A", 1, 0, 4, role="skip")
    low = _cand("A", 2, 4, 8)
    low.ai["visual_quality"] = 1
    ok = _cand("A", 3, 8, 12)
    chosen, rejected = select([bad, low, ok], 10, 1.5, 4, 5)
    assert chosen == [ok] and {c.key for c in rejected} >= {bad.key, low.key}


def test_story_hook_first_and_chronology_in_story_mode():
    cands = [_cand("A", i, i * 4, i * 4 + 4, subject="dog") for i in range(1, 5)]
    cands[2].ai["hook_score"] = 10
    style, seq = order_clips(cands)
    assert style == "story" and seq[0][0] is cands[2] and seq[0][1] == "hook"
    middle = [c for c, r in seq[1:] if r != "closing"]
    assert [c.scene.start for c in middle] == sorted(c.scene.start for c in middle)
    clips = allocate(seq, target=10, min_clip=1.5, max_clip=4, transition=0.3)
    total = sum(c.duration for c in clips) - 0.3 * (len(clips) - 1)
    assert abs(total - 10) < 1.0
    for c in clips:
        assert c.cand.scene.start <= c.start < c.end <= c.cand.scene.end


# ------------------------------------------------------------------ planner
def _plan(src: str, **over):
    base = {"aspect_ratio": "9:16", "max_duration": 30, "min_duration": 5, "logo": None,
            "audio": {"source": None}, "clips": [
                {"index": 0, "source": src, "start": 1.0, "end": 3.0, "duration": 2.0, "speed": 1.0,
                 "transition_duration": 0.0},
                {"index": 1, "source": src, "start": 4.0, "end": 7.0, "duration": 3.0, "speed": 1.0,
                 "transition_duration": 0.3}]}
    base.update(over)
    return base


def test_plan_validation_catches_errors(media, tmp_path):
    src = str(media["landscape"])
    durs = {src: 12.0}
    assert edit_planner.validate_plan(_plan(src), durs) == []
    p = _plan(src)
    p["clips"][0]["start"] = -1
    p["clips"][1]["end"] = 50
    p["clips"][1]["duration"] = 46
    errs = edit_planner.validate_plan(p, durs)
    assert any("am" in e for e in errs) and any("duration nguon" in e for e in errs)
    p = _plan(src)
    p["clips"][1].update(start=4.0, end=4.0, duration=0.0)
    assert any("= 0" in e for e in edit_planner.validate_plan(p, durs))
    p = _plan(str(tmp_path / "missing.mp4"))
    assert any("khong ton tai" in e for e in edit_planner.validate_plan(p, {}))
    p = _plan(src, max_duration=3)
    assert any("vuot max" in e for e in edit_planner.validate_plan(p, durs))
    bad_audio = tmp_path / "bad.mp3"
    bad_audio.write_bytes(b"not audio")
    p = _plan(src, audio={"source": str(bad_audio)})
    assert any("audio" in e for e in edit_planner.validate_plan(p, durs))
    p = _plan(src, audio={"source": str(tmp_path / "nope.mp3")})
    assert any("audio khong ton tai" in e for e in edit_planner.validate_plan(p, durs))


def test_plan_fix_repairs(media, tmp_path):
    src = str(media["landscape"])
    durs = {src: 12.0}
    p = _plan(src, audio={"source": str(tmp_path / "nope.mp3")})
    p["clips"][0]["start"] = -2
    p["clips"][1].update(end=40, duration=36, speed=5)
    p["clips"].append({"index": 2, "source": str(tmp_path / "gone.mp4"), "start": 0, "end": 2, "duration": 2,
                       "speed": 1, "transition_duration": 0})
    fixed, fixes = edit_planner.finalize_plan(p, durs)
    assert fixed["validation"]["ok"] and fixes
    assert len(fixed["clips"]) == 2 and fixed["audio"]["source"] is None
    assert fixed["clips"][0]["start"] == 0 and fixed["clips"][1]["end"] <= 12.0
    assert fixed["clips"][1]["speed"] == 2.0


def test_plan_unfixable_raises(tmp_path):
    p = _plan(str(tmp_path / "missing.mp4"))
    with pytest.raises(ValueError):
        edit_planner.finalize_plan(p, {})


# ------------------------------------------------------------------ subtitles utils
def test_wrap_and_cues():
    frames = wrap_text("mot hai ba bon nam sau bay tam chin muoi".split(), 10, 2)
    assert all(len(line) <= 10 for f in frames for line in f) and all(len(f) <= 2 for f in frames)
    words = [(i * 0.4, i * 0.4 + 0.35, w) for i, w in enumerate("xin chao cac ban. hom nay tap nguc".split())]
    cues = _words_to_cues(words, 16, 2)
    assert cues and all(c.end > c.start for c in cues)
    assert all(a.end <= b.start for a, b in zip(cues, cues[1:]))
    assert "\\N" not in cues[0].text or len(cues[0].text.split("\\N")) <= 2


def test_clip_offsets_and_ass(tmp_path):
    plan = {"clips": [{"duration": 3.0}, {"duration": 2.0, "transition_duration": 0.5}, {"duration": 2.0}]}
    assert clip_offsets(plan) == [0.0, 2.5, 4.5]
    p = write_ass(tmp_path / "s.ass", 1080, 1920, [Cue(0.5, 1.5, "Xin chào {test}")], "Tiêu đề")
    txt = p.read_text(encoding="utf-8")
    assert "PlayResY: 1920" in txt and "Tiêu đề" in txt and "{test}" not in txt
    assert write_ass(tmp_path / "n.ass", 1080, 1920, [], "") is None


# ------------------------------------------------------------------ job manager
def test_job_manager_resume_states(tmp_path):
    j = JobManager(tmp_path / "db.sqlite")
    assert j.add_video("h1", "/a.mp4", "a.mp4", 10)
    assert not j.add_video("h1", "/b.mp4", "b.mp4", 10)             # trung hash
    j.update_video("h1", status="analyzing")
    j.create_render("r1", ["h1"], "m")
    j.update_render("r1", status="rendering", plan={"x": 1})
    rec = j.recover_interrupted()
    assert rec == {"videos": 1, "renders": 1}
    assert j.get_video("h1")["status"] == "pending"
    r = j.get_render("r1")
    assert r["status"] == "rendering" and r["plan"] == {"x": 1}          # giu plan, render lai
    j.fail_render("r1", "boom")
    assert j.retry_failed(3)["renders"] == 1
    for _ in range(3):
        j.fail_render("r1", "boom")
    assert j.retry_failed(3)["renders"] == 0                          # qua so lan retry
    rows = j.report_rows()
    assert rows[0]["input_hash"] == "h1" and rows[0]["render_id"] == "r1"


# ------------------------------------------------------------------ environment
def test_performance_profile(cfg_factory):
    cfg = cfg_factory()
    cpu = performance_profile(EnvReport("x", "3", False), cfg)
    assert cpu["mode"] == "cpu" and cpu["frames_per_scene"] == 1 and cpu["whisper_device"] == "cpu"
    low = performance_profile(EnvReport("x", "3", False, gpu_name="T4", vram_total_gb=4, vram_free_gb=3), cfg)
    assert low["mode"] == "low_vram" and low["image_max_side"] <= 512
    big = performance_profile(EnvReport("x", "3", False, gpu_name="T4", vram_total_gb=15, vram_free_gb=14), cfg)
    assert big["mode"] == "gpu" and big["whisper_device"] == "cuda"


# ---------------------------------------------------------------- gom theo nguon (TK)
def test_source_key_tk_names():
    from src.pipeline import source_key
    a = source_key("TK hung dang fitness 2026 06 17 12 38 20_part02__TAP__001_12-40s_conf0.93.mp4")
    b = source_key("TK hung dang fitness 2026 06 18 09 00 00__POSE__003_5-20s_conf0.88.mp4")
    c = source_key("TK_hung_dang_fitness_2026.06.19_20-32-04__TAP__000_0-9s_conf0.90.mp4")
    assert a == b == c == "tk:hung dang fitness"
    assert source_key("TK jordan cao 2026 06 17 14 43 20_part16__TAP__x.mp4") == "tk:jordan cao"
    assert source_key("TK_trng.sn893_2026.06.24_20-32-04__TAP__x.mp4") == "tk:trng sn893"
    # cung TK + cung ngay
    assert source_key("TK hung dang fitness 2026 06 17 12 38 20__TAP__x.mp4", "account_date") == \
        "tk:hung dang fitness 2026-06-17"
    assert source_key("TK hung dang fitness 2026 06 18 12 38 20__TAP__x.mp4", "account_date") == \
        "tk:hung dang fitness 2026-06-18"


def test_source_key_other_names():
    from src.pipeline import source_key
    assert source_key("clip_tu_bo_vao.mp4") is None                 # khong biet nguon
    assert source_key("buoi1_part02__TAP__001.mp4") == source_key("buoi1__POSE__002.mp4") == "file:buoi1"
    assert source_key("TK a 2026 06 17__TAP__x.mp4", "none") is None
    # mode file: tach rieng tung buoi du cung TK
    assert source_key("TK a 2026 06 17 10 00 00_part01__TAP__x.mp4", "file") != \
        source_key("TK a 2026 06 18 10 00 00__TAP__x.mp4", "file")


def test_group_by_account(monkeypatch):
    from src.pipeline import Pipeline

    names = ["TK a 2026 06 17 10 00 00__TAP__1.mp4", "TK b 2026 06 17 11 00 00__TAP__1.mp4",
             "TK a 2026 06 18 10 00 00_part02__POSE__2.mp4", "tu_bo_1.mp4", "tu_bo_2.mp4",
             "TK b 2026 06 20 11 00 00__TAP__7.mp4"]
    vids = [{"id": f"v{i}", "name": n, "usable": 15.0} for i, n in enumerate(names)]
    made = []

    class J:
        def unassigned_analyzed(self): return list(vids)
        def update_video(self, *a, **k): pass
        def create_render(self, rid, ids, mk): made.append(sorted(ids))

    p = Pipeline.__new__(Pipeline)
    p.cfg = {"editing": {"grouping": "auto", "max_videos_per_output": 12, "group_by_source": "account"},
             "video": {"target_duration": 35, "min_duration": 20, "min_source_seconds": None}}
    p.jobs = J()
    p._usable_seconds = lambda v: v["usable"]
    p._analyzer = lambda: type("A", (), {"model_key": "m"})()
    p.group()
    assert sorted(made) == sorted([["v0", "v2"], ["v1", "v5"], ["v3", "v4"]])
