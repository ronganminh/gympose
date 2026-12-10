"""Integration (FFmpeg that) + end-to-end (pipeline day du voi Ollama gia), render loi + retry, resume."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from src import quality_checker, video_renderer
from src.pipeline import Pipeline
from src.subtitle_generator import Cue, write_ass
from src.utils import ffprobe

from conftest import make_video


def _plan(media, W=360, H=640, music=None, transition="fade"):
    land, port, lb = str(media["landscape"]), str(media["portrait"]), str(media["letterbox"])
    clips = [
        {"source": land, "start": 0.5, "end": 3.0, "framing": "blur_fill", "zoom": True, "has_audio": True},
        {"source": port, "start": 3.5, "end": 6.0, "framing": "crop", "subject_x": 0.3, "zoom": False,
         "has_audio": False},
        {"source": lb, "start": 6.5, "end": 8.5, "framing": "blur_fill", "zoom": False, "has_audio": True,
         "crop": {"w": 640, "h": 272, "x": 0, "y": 44}},
        {"source": land, "start": 9.2, "end": 11.5, "framing": "crop", "zoom": False, "has_audio": True,
         "speed": 1.25},
    ]
    for i, c in enumerate(clips):
        c.setdefault("speed", 1.0)
        c.update(index=i, duration=round((c["end"] - c["start"]) / c["speed"], 3),
                 transition=transition if i else "cut", transition_duration=0.3 if i else 0.0,
                 color={"brightness": 0.02, "contrast": 1.04, "saturation": 1.08})
    plan = {"resolution": f"{W}x{H}", "fps": 30, "clips": clips, "logo": None, "min_duration": 5,
            "max_duration": 30, "audio": {"source": str(music) if music else None, "volume": 0.3, "fade_in": 0.5,
                                          "fade_out": 1.0, "use_original": True, "original_volume": 0.5,
                                          "loudnorm": True, "target_lufs": -14}}
    from src.edit_planner import timeline_duration
    plan["estimated_duration"] = timeline_duration(plan)
    return plan


def test_render_full_and_qc(media, cfg_factory, tmp_path):
    cfg = cfg_factory()
    plan = _plan(media, music=media["music"])
    from PIL import Image
    logo = tmp_path / "logo.png"
    Image.new("RGBA", (200, 80), (255, 255, 255, 200)).save(logo)
    plan["logo"] = str(logo)
    ass = write_ass(tmp_path / "w" / "subs.ass", 360, 640, [Cue(0.5, 2.0, "Phụ đề thử")], "Tiêu đề", 2.0,
                    font_size=28)
    out = tmp_path / "out.mp4"
    rr = video_renderer.render(plan, out, tmp_path / "w", ass, cfg, tmp_path / "ff.log")
    assert rr["ok"] and rr["attempt"] == 1, rr
    info = ffprobe(out)
    assert (info.width, info.height) == (360, 640) and info.vcodec == "h264" and info.acodec == "aac"
    assert abs(info.duration - plan["estimated_duration"]) < 0.3
    qc = quality_checker.check(out, plan, cfg)
    assert qc["ok"], qc["problems"]


def test_render_failure_retries_with_safe_settings(media, cfg_factory, tmp_path):
    cfg = cfg_factory()
    plan = _plan(media, transition="no_such_transition_xyz")      # xfade loi -> lan 2 bo chuyen canh
    out = tmp_path / "o.mp4"
    rr = video_renderer.render(plan, out, tmp_path / "w", None, cfg, tmp_path / "ff.log")
    assert rr["ok"] and rr["attempt"] == 2 and rr["options"] == "safe", rr
    assert "lan 1" in rr["errors"][0]
    assert ffprobe(out).duration > 5


def test_render_total_failure_reports(media, cfg_factory, tmp_path):
    cfg = cfg_factory()
    plan = _plan(media)
    for c in plan["clips"]:
        c["source"] = str(media["corrupt"])
    rr = video_renderer.render(plan, tmp_path / "o.mp4", tmp_path / "w", None, cfg, tmp_path / "ff.log")
    assert not rr["ok"] and len(rr["errors"]) == 3
    assert not (tmp_path / "o.mp4").exists()


def test_qc_detects_black_and_wrong_resolution(cfg_factory, tmp_path):
    import subprocess
    cfg = cfg_factory()
    black = tmp_path / "black.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-t", "6", "-i", "color=c=black:s=320x640:r=30",
                    "-f", "lavfi", "-t", "6", "-i", "anullsrc=r=48000:cl=stereo", "-c:v", "libx264", "-pix_fmt",
                    "yuv420p", "-c:a", "aac", "-shortest", str(black)], check=True)
    qc = quality_checker.check(black, {"resolution": "360x640", "fps": 30, "estimated_duration": 6,
                                       "min_duration": 5, "max_duration": 30}, cfg)
    assert not qc["ok"]
    assert not qc["checks"]["not_black"]["ok"] and not qc["checks"]["resolution"]["ok"]
    assert not qc["checks"]["faststart"]["ok"]


# ------------------------------------------------------------------ end-to-end
def _setup_inputs(cfg, media):
    inp = Path(cfg["input_folder"])
    inp.mkdir(parents=True, exist_ok=True)
    shutil.copy(media["landscape"], inp / "clip_land.mp4")
    shutil.copy(media["portrait"], inp / "clip_port.mp4")
    shutil.copy(media["letterbox"], inp / "clip_lbox.mp4")
    shutil.copy(media["landscape"], inp / "clip_land_COPY.mp4")       # trung
    shutil.copy(media["corrupt"], inp / "broken.mp4")                  # hong
    Path(cfg["music_folder"]).mkdir(parents=True, exist_ok=True)
    shutil.copy(media["music"], Path(cfg["music_folder"]) / "bg.mp3")


def test_end_to_end_with_fake_ollama(media, cfg_factory, fake_ollama):
    srv = fake_ollama("bad_json_once")
    cfg = cfg_factory(model={"host": srv.host})
    _setup_inputs(cfg, media)
    p = Pipeline(cfg, {}, stable_recheck=0)
    res = p.run()
    s = res["scan"]
    assert s["new"] == 3 and s["duplicate"] == 1 and s["invalid"] == 1, s
    renders = p.jobs.renders()
    assert len(renders) == 1 and renders[0]["status"] == "completed", renders[0].get("error")
    out = Path(renders[0]["output_path"])
    assert out.exists() and out.parent == Path(cfg["output_folder"])
    assert out.with_name(out.stem + ".plan.json").exists()
    plan = renders[0]["plan"]
    assert plan["aspect_ratio"] == "9:16" and plan["story_source"] == "ai" and plan["audio"]["source"]
    assert renders[0]["qc"]["ok"]
    info = ffprobe(out)
    assert (info.width, info.height) == (360, 640)
    # state da len "Drive"
    assert (Path(cfg["state_folder"]) / "jobs.sqlite").exists()
    # chay lai: khong phan tich / render lai
    p.close()
    p2 = Pipeline(cfg, {}, stable_recheck=0)
    calls = srv.chat_calls
    res2 = p2.run()
    assert res2["scan"]["new"] == 0 and res2["rendered"] == 0 and srv.chat_calls == calls
    p2.close()


def test_resume_after_interruption(media, cfg_factory, fake_ollama, monkeypatch):
    srv = fake_ollama("ok")
    cfg = cfg_factory(model={"host": srv.host})
    inp = Path(cfg["input_folder"])
    inp.mkdir(parents=True, exist_ok=True)
    shutil.copy(media["landscape"], inp / "a.mp4")
    shutil.copy(media["portrait"], inp / "b.mp4")

    class Boom(BaseException):        # gia lap runtime Colab bi ngat (khong phai Exception thuong)
        pass

    def crash(*a, **k):
        raise Boom()

    p = Pipeline(cfg, {}, stable_recheck=0)
    monkeypatch.setattr(video_renderer, "render", crash)
    with pytest.raises(Boom):
        p.run()
    r = p.jobs.renders()[0]
    assert r["status"] == "rendering" and r["plan"]                   # plan da luu truoc khi crash
    p.drive.sync_state(force=True)
    p.jobs.close()
    shutil.rmtree(Path(cfg["temp_folder"]))                           # runtime moi: /content bi xoa sach
    monkeypatch.undo()

    calls = srv.chat_calls
    p2 = Pipeline(cfg, {}, stable_recheck=0)                          # keo state tu "Drive" ve
    res = p2.run()
    r2 = p2.jobs.get_render(r["id"])
    assert r2["status"] == "completed", r2.get("error")
    assert r2["plan"]["plan_hash"] == r["plan"]["plan_hash"]           # dung lai dung edit plan cu
    assert srv.chat_calls == calls                                     # khong phan tich lai
    assert res["analyzed"] == 0
    p2.close()


def test_end_to_end_without_ollama(media, cfg_factory):
    cfg = cfg_factory(model={"host": "http://127.0.0.1:9", "timeout": 2})
    inp = Path(cfg["input_folder"])
    inp.mkdir(parents=True, exist_ok=True)
    shutil.copy(media["landscape"], inp / "a.mp4")
    shutil.copy(media["letterbox"], inp / "b.mp4")
    p = Pipeline(cfg, {}, stable_recheck=0)
    p.run()
    r = p.jobs.renders()[0]
    assert r["status"] == "completed", r.get("error")
    assert r["plan"]["story_source"] == "rules" and r["plan"]["overlay_text"] == ""   # khong bia chu
    assert all(c["analysis_source"] == "heuristic" for c in r["plan"]["clips"])
    p.close()


def test_new_video_detected_on_next_run(media, cfg_factory, tmp_path):
    cfg = cfg_factory(model={"host": "http://127.0.0.1:9", "timeout": 2},
                      editing={"grouping": "per_video"}, video={"target_duration": 8, "min_duration": 5})
    inp = Path(cfg["input_folder"])
    inp.mkdir(parents=True, exist_ok=True)
    shutil.copy(media["landscape"], inp / "a.mp4")
    p = Pipeline(cfg, {}, stable_recheck=0)
    p.run_once()
    assert len(p.jobs.renders("completed")) == 1
    make_video(inp / "late.mp4", "640x360", 3.0, 3, audio=True, variant=3)   # video moi den sau
    res = p.run_once()
    assert res["scan"]["new"] == 1 and len(p.jobs.renders("completed")) == 2
    p.close()


def test_three_videos_per_source_file(cfg_factory, tmp_path):
    """Moi file goc (clip '<goc>__...') -> 3 video; ban 2, 3 dung clip chua dung o ban truoc khi du."""
    cfg = cfg_factory(model={"host": "http://127.0.0.1:9", "timeout": 2},
                      editing={"videos_per_group": 3, "group_by_source": "file", "min_clip_duration": 1.5,
                               "max_clip_duration": 2.5, "max_scenes": 3},
                      video={"target_duration": 6, "min_duration": 4})
    inp = Path(cfg["input_folder"])
    stem = "TK_tester_2026.01.01_10-00-00"
    for i in range(3):                                 # 3 clip x 3 canh = 9 canh khac nhau cua 1 file goc
        make_video(inp / f"{stem}__00{i}_TAP.mp4", "640x360", 2.5, 3, audio=False, variant=i)
    p = Pipeline(cfg, {}, stable_recheck=0)
    p.run()
    rs = p.jobs.renders()
    assert len(rs) == 3 and all(r["status"] == "completed" for r in rs), [r.get("error") for r in rs]
    outs = {Path(r["output_path"]).name for r in rs}
    assert len(outs) == 3                                # 3 file khac ten, khong ghi de nhau
    keys = [{c["key"] for c in r["plan"]["selection"]["chosen"]} for r in sorted(rs, key=lambda r: r["id"])]
    assert keys[0].isdisjoint(keys[1]) and keys[0].isdisjoint(keys[2]) and keys[1].isdisjoint(keys[2])
    assert all(not r["plan"]["subtitles"]["enabled"] and r["plan"]["overlay_text"] == "" for r in rs)
    p.close()


def test_full_range_source_outputs_yuv420p(media, cfg_factory, tmp_path):
    """Video dien thoai full range (yuvj420p / color_range=pc) -> dau ra van yuv420p (QC dat)."""
    import subprocess
    src = tmp_path / "phone.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=720x1280:r=30:d=6",
                    "-f", "lavfi", "-i", "sine=f=440:d=6", "-pix_fmt", "yuvj420p", "-color_range", "pc",
                    "-c:v", "libx264", "-c:a", "aac", "-shortest", str(src)], check=True)
    assert ffprobe(src).pix_fmt in ("yuvj420p", "yuv420p")
    plan = _plan(media)
    for c in plan["clips"]:
        c.update(source=str(src), start=min(c["start"], 3.0), end=min(c["start"], 3.0) + 2.0, crop=None,
                 framing="crop", speed=1.0, duration=2.0, has_audio=True)
    from src.edit_planner import timeline_duration
    plan["estimated_duration"] = timeline_duration(plan)
    out = tmp_path / "out.mp4"
    rr = video_renderer.render(plan, out, tmp_path / "w", None, cfg_factory(), tmp_path / "ff.log")
    assert rr["ok"], rr
    assert ffprobe(out).pix_fmt == "yuv420p"
    assert quality_checker.check(out, plan, cfg_factory())["ok"]
