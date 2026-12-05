"""Hoc phong cach + beat sync: video mau tong hop (cat dung beat 120 BPM, co chop flash trang)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.beat_detector import beat_grid, detect_beats
from src.story_generator import StoryClip, choose_transition, snap_to_beats

BPM = 120.0          # 1 beat = 0.5s


def make_click_music(out: Path, seconds: float = 12.0, bpm: float = BPM) -> Path:
    """Tieng 'tach' ngan moi beat (+ tieng nen nho) -> beat ro rang."""
    period = 60.0 / bpm
    expr = f"if(lt(mod(t\\,{period})\\,0.03)\\,0.8*sin(2*PI*1000*t)\\,0)+0.02*sin(2*PI*220*t)"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-t", str(seconds), "-i",
                    f"aevalsrc={expr}:s=44100", "-c:a", "aac", str(out)], check=True)
    return out


def make_reference(out: Path, music: Path, shot: float = 1.0, n: int = 10, flash_every: int = 3) -> Path:
    """Video doc 9:16: n shot mau khac nhau, moi shot `shot` giay (= 2 beat). Moi `flash_every` diem cat
    co 2 khung trang (chop flash). Nhac = click track -> cat dung beat."""
    colors = ["red", "blue", "green", "yellow", "purple", "orange", "cyan", "magenta", "brown", "gray"]
    inputs, parts = [], []
    k = 0
    for i in range(n):
        flash = i < n - 1 and (i + 1) % flash_every == 0
        d = shot - (0.1 if flash else 0.0)          # flash thay 0.1s cuoi shot -> diem cat van dung beat
        inputs += ["-f", "lavfi", "-t", f"{d:.3f}", "-i",
                   f"testsrc2=s=360x640:r=30,hue=h={i * 36}" if i % 2 else f"color=c={colors[i % 10]}:s=360x640:r=30"]
        parts.append(f"[{k}:v]format=yuv420p,setsar=1[s{k}]")
        k += 1
        if flash:
            inputs += ["-f", "lavfi", "-t", "0.1", "-i", "color=c=white:s=360x640:r=30"]
            parts.append(f"[{k}:v]format=yuv420p,setsar=1[s{k}]")
            k += 1
    concat = "".join(f"[s{j}]" for j in range(k)) + f"concat=n={k}:v=1:a=0[v]"
    total = shot * n
    cmd = ["ffmpeg", "-y", "-v", "error", *inputs, "-i", str(music),
           "-filter_complex", ";".join(parts + [concat]), "-map", "[v]", "-map", f"{k}:a",
           "-t", f"{total:.3f}", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(out)]
    subprocess.run(cmd, check=True)
    return out


@pytest.fixture(scope="module")
def style_media(tmp_path_factory):
    d = tmp_path_factory.mktemp("style")
    music = make_click_music(d / "click.m4a", 14)
    ref = d / "ref"
    ref.mkdir()
    make_reference(ref / "viral1.mp4", music)
    make_reference(ref / "viral2.mp4", music, n=8)
    return {"dir": d, "music": music, "ref": ref}


def test_beat_detector_click_track(style_media, tmp_path):
    info = detect_beats(style_media["music"], tmp_path)
    assert abs(info["bpm"] - BPM) < 3, info["bpm"]
    b = np.asarray(info["beats"])
    assert len(b) >= 20
    assert np.median(np.abs(np.diff(b) - 0.5)) < 0.03
    # cache: lan 2 doc tu file
    assert list(tmp_path.glob("beats_*.json"))
    assert detect_beats(style_media["music"], tmp_path)["bpm"] == info["bpm"]


def test_beat_detector_no_rhythm(tmp_path):
    p = tmp_path / "tone.m4a"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-t", "8", "-i", "sine=frequency=440",
                    "-c:a", "aac", str(p)], check=True)
    info = detect_beats(p)
    assert info["confidence"] < 0.1 or not info["beats"]


def test_beat_grid_loops_music():
    info = {"beats": [0.0, 0.5, 1.0, 1.5], "duration": 2.0}
    g = beat_grid(info, 5.0)
    assert g[:6] == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    assert beat_grid(info, 5.0, every=2)[:3] == [0.0, 1.0, 2.0]
    assert beat_grid(info, 3.0, offset=0.5)[:3] == [0.0, 0.5, 1.0]


class _Scene:
    def __init__(self, s, e):
        self.start, self.end = s, e


class _Cand:
    def __init__(self, s, e):
        self.scene = _Scene(s, e)


def test_snap_to_beats_lands_on_grid():
    clips = [StoryClip(_Cand(0, 10), "hook", 0.0, 2.3), StoryClip(_Cand(0, 10), "main", 1.0, 3.7),
             StoryClip(_Cand(0, 10), "main", 2.0, 4.1), StoryClip(_Cand(0, 10), "closing", 0.0, 3.2)]
    grid = [i * 0.5 for i in range(40)]
    trans = [0.0, 0.0, 0.2, 0.0]
    out, hit = snap_to_beats(clips, grid, trans, 1.0, 4.0, hook_max=3.0)
    assert hit == 4
    pos, cuts = 0.0, []
    for i, c in enumerate(out):
        t_next = trans[i + 1] if i + 1 < len(out) else 0.0
        cuts.append(pos + c.duration - t_next / 2)
        pos += c.duration - t_next
        assert 1.0 - 1e-6 <= c.duration <= 4.0 + 1e-6
        assert 0 <= c.start and c.end <= 10
    for t in cuts:
        assert abs(t / 0.5 - round(t / 0.5)) < 1e-6, cuts


def test_snap_respects_scene_end():
    clips = [StoryClip(_Cand(5.0, 7.0), "hook", 5.2, 6.9)]
    out, _ = snap_to_beats(clips, [0.5 * i for i in range(10)], [0.0], 0.5, 4.0)
    assert out[0].end <= 7.0 and out[0].start >= 5.0


def test_transition_mix_deterministic():
    e = {"auto_transition": True, "transition_duration": 0.35, "flash_duration": 0.15,
         "transition_mix": {"cut": 0.5, "fadewhite": 0.5}}
    got = [choose_transition("r_abc", i, e) for i in range(40)]
    assert got[0] == ("cut", 0.0)
    names = {n for n, _ in got[1:]}
    assert names == {"cut", "fadewhite"}
    assert all(d == 0.15 for n, d in got if n == "fadewhite")
    assert got == [choose_transition("r_abc", i, e) for i in range(40)]


def test_learn_style_from_references(style_media, tmp_path):
    from src.style_learner import learn
    res = learn(style_media["ref"], tmp_path / "style")
    rows = {r["file"]: r for r in res["rows"]}
    r1 = rows["viral1.mp4"]
    assert 8 <= r1["shots"] <= 12, r1
    assert abs(r1["shot_median"] - 1.0) < 0.25
    assert r1["transitions"]["flash"] >= 2, r1["transitions"]
    assert abs(r1["bpm"] - BPM) < 3
    assert r1["on_beat_ratio"] >= 0.6, r1
    st = res["style"]
    assert st["editing"]["beat_sync"] is True
    assert st["editing"]["beats_per_cut"] == 2
    assert "fadewhite" in st["editing"]["transition_mix"] and "cut" in st["editing"]["transition_mix"]
    assert 0.4 <= st["editing"]["min_clip_duration"] <= st["editing"]["max_clip_duration"]
    md = (tmp_path / "style" / "EDITSTYLE.md").read_text(encoding="utf-8")
    assert "viral1.mp4" in md and "Chua do" in md
    j = json.loads((tmp_path / "style" / "style.json").read_text(encoding="utf-8"))
    assert j["_meta"]["videos"] == ["viral1.mp4", "viral2.mp4"]


def test_style_profile_merges_into_config(tmp_path):
    from src.config import load_config
    sp = tmp_path / "style.json"
    sp.write_text(json.dumps({"_meta": {"x": 1}, "editing": {"min_clip_duration": 0.8, "beats_per_cut": 2},
                              "video": {"target_duration": 25, "min_duration": 15, "max_duration": 40}}),
                  encoding="utf-8")
    base = {k: str(tmp_path / k) for k in ("input_folder", "output_folder", "state_folder", "temp_folder")}
    cfg = load_config(overrides={**base, "style_profile": str(sp)})
    assert cfg["editing"]["min_clip_duration"] == 0.8
    assert cfg["editing"]["beats_per_cut"] == 2
    assert cfg["video"]["target_duration"] == 25
    assert cfg["editing"]["max_scenes"] == 15            # gia tri khac van tu settings.yaml
    assert "_meta" not in cfg
    # overrides cua notebook thang style profile
    cfg2 = load_config(overrides={**base, "style_profile": str(sp), "editing": {"beats_per_cut": 4}})
    assert cfg2["editing"]["beats_per_cut"] == 4 and cfg2["editing"]["min_clip_duration"] == 0.8


def test_pipeline_beat_sync_and_flash_render(media, cfg_factory, fake_ollama, style_media):
    """Pipeline that: nhac click 120 BPM + tron cut/flash -> plan cat dung beat, render + QC dat."""
    import shutil

    from src.pipeline import Pipeline
    from src.utils import ffprobe
    srv = fake_ollama("ok")
    cfg = cfg_factory(model={"host": srv.host},
                      editing={"auto_transition": True, "transition_mix": {"cut": 0.5, "fadewhite": 0.5},
                               "flash_duration": 0.15, "beat_sync": True, "beats_per_cut": 2,
                               "min_clip_duration": 0.8, "max_clip_duration": 2.5, "hook_max_seconds": 1.5})
    inp, mus = Path(cfg["input_folder"]), Path(cfg["music_folder"])
    inp.mkdir(parents=True), mus.mkdir(parents=True)
    shutil.copy(media["landscape"], inp / "a.mp4")
    shutil.copy(media["portrait"], inp / "b.mp4")
    shutil.copy(style_media["music"], mus / "click.m4a")
    p = Pipeline(cfg, {}, stable_recheck=0)
    p.run()
    r = p.jobs.renders()[0]
    assert r["status"] == "completed", r.get("error")
    plan = r["plan"]
    bs = plan["beat_sync"]
    assert bs["applied"] and abs(bs["bpm"] - BPM) < 3 and bs["snapped"] >= len(plan["clips"]) - 1, bs
    names = {c["transition"] for c in plan["clips"][1:]}
    assert names <= {"cut", "fadewhite"}
    # diem cat (giua chuyen canh) tren timeline roi dung luoi 1s (2 beat), tinh tu offset nhac
    pos, cl = 0.0, plan["clips"]
    for i, c in enumerate(cl[:-1]):
        t_next = cl[i + 1]["transition_duration"]
        cut = pos + c["duration"] - t_next / 2
        pos += c["duration"] - t_next
        assert abs(cut - round(cut)) < 0.06, (i, cut)
    assert r["qc"]["ok"], r["qc"]
    info = ffprobe(r["output_path"])
    assert (info.width, info.height) == (360, 640) and info.has_audio
    p.close()


def test_derive_caps_clip_count_for_ram():
    from src.style_learner import MAX_CLIPS, derive_settings
    s = {"duration": 50, "shot_median": 0.6, "shot_p10": 0.4, "shot_p90": 0.8, "hook": 0.5,
         "transition_share": {"cut": 1.0}, "cuts_total": 80, "videos": 3}
    st, why = derive_settings(s)
    assert st["editing"]["max_scenes"] <= MAX_CLIPS
    avg = (st["editing"]["min_clip_duration"] + st["editing"]["max_clip_duration"]) / 2
    assert st["video"]["target_duration"] <= (MAX_CLIPS - 2) * avg + 0.1
    assert st["video"]["min_duration"] <= st["video"]["target_duration"] <= st["video"]["max_duration"]
    assert any("RAM" in w for w in why)


def test_render_silent_clips_with_music(media, style_media, tmp_path):
    """Clip khong tieng (nhu clip gympose cat -an) + nhac: truoc day FFmpeg loi 'output unconnected'."""
    from src.utils import ffprobe
    from src.video_renderer import RenderOptions, build_command
    clips = [{"index": i, "source": str(media["portrait"]), "start": i * 1.0, "end": i * 1.0 + 1.0, "duration": 1.0,
              "role": "main", "transition": "fadewhite" if i == 2 else "cut", "transition_duration": 0.15 if i == 2 else 0.0,
              "speed": 1.0, "framing": "crop", "crop": None, "subject_x": 0.5, "zoom": False,
              "color": {"brightness": 0, "contrast": 1.0, "saturation": 1.0}, "has_audio": False} for i in range(4)]
    plan = {"resolution": "360x640", "fps": 30, "clips": clips, "overlay_text": "", "logo": None,
            "audio": {"source": str(style_media["music"]), "volume": 0.8, "fade_in": 0.3, "fade_out": 0.5,
                      "use_original": False, "loudnorm": True, "target_lufs": -14, "offset": 0.25}}
    out = tmp_path / "o.mp4"
    cmd, total = build_command(plan, out, None, RenderOptions(subtitles=False))
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-400:]
    info = ffprobe(out)
    assert info.has_audio and abs(info.duration - total) < 0.2
