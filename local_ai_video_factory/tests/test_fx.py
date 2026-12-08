"""Hieu ung: punch zoom theo beat + sound effect tu tong hop."""
from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path

import numpy as np

from src.config import load_config
from src.edit_planner import timeline_duration
from src.fx import (build_sfx_track, clip_starts, punch_times, sfx_events, synth, user_sfx,
                    zoom_expr)
from src.video_renderer import RenderOptions, build_command


def _clip(i, d=1.0, tr="cut", td=0.0, src="x.mp4", start=0.0):
    return {"index": i, "source": src, "start": start, "end": start + d, "duration": d, "role": "main",
            "transition": tr, "transition_duration": td, "speed": 1.0, "framing": "crop", "crop": None,
            "subject_x": 0.5, "zoom": False, "color": {"brightness": 0, "contrast": 1.0, "saturation": 1.0},
            "has_audio": False}


def _wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        assert w.getframerate() == 48000 and w.getnchannels() == 2
        a = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").reshape(-1, 2)
    return a[:, 0].astype(np.float32) / 32767


def test_clip_starts_matches_timeline():
    cl = [_clip(0, 2.0), _clip(1, 1.5, "fadewhite", 0.2), _clip(2, 1.0), _clip(3, 2.0, "fade", 0.3)]
    starts, total = clip_starts(cl)
    assert starts == [0.0, 1.8, 3.3, 4.0] and abs(total - timeline_duration({"clips": cl})) < 1e-9
    starts2, total2 = clip_starts(cl, transitions=False)
    assert starts2 == [0.0, 2.0, 3.5, 4.5] and total2 == 6.5


def test_punch_times_on_cut_and_beats():
    cl = [_clip(0, 2.0), _clip(1, 2.0, "fadewhite", 0.2)]
    beats = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    e = {"punch_zoom": True, "punch_zoom_duration": 0.3, "punch_every_beats": 2, "punch_on_cut": True}
    p = punch_times(cl, beats, e)
    assert p[0] == [0.0, 1.0]                 # diem cat + beat 1.0 (beat 2.0 qua sat cuoi clip)
    assert p[1][0] == 0.1                     # dinh flash = giua chuyen canh
    assert all(abs(h - (b - 1.8)) < 1e-6 for h, b in zip(p[1][1:], [3.0]))
    assert punch_times(cl, beats, {"punch_zoom": False}) == [[], []]
    assert punch_times(cl, None, e) == [[0.0], [0.1]]   # khong co beat -> chi giat o diem cat


def test_zoom_expr():
    assert zoom_expr([], 0.12, 0.3, 30) is None
    z = zoom_expr([0.0, 1.0], 0.12, 0.3, 30, kenburns=0.06, frames=60)
    assert z.startswith("1+min(0.0600*on/60") and z.count("between") == 2


def test_sfx_events_deterministic():
    cl = [_clip(0), _clip(1, tr="fadewhite", td=0.2), _clip(2), _clip(3), _clip(4), _clip(5), _clip(6, tr="fade", td=0.3)]
    s = {"enabled": True, "hit_every_cuts": 2}
    ev = sfx_events(cl, s, "r_1")
    assert ev == sfx_events(cl, s, "r_1")
    kinds = [(e["clip"], e["kind"]) for e in ev]
    assert kinds[0] == (0, "hit") and (1, "whoosh") in kinds and (1, "hit") in kinds and (6, "whoosh") in kinds
    assert [c for c, k in kinds if k == "hit" and c not in (0, 1)] == [3, 5]   # moi 2 lan cat thang
    assert sfx_events(cl, {"enabled": False}, "r_1") == []


def test_synth_and_track(tmp_path):
    for k in ("whoosh", "hit"):
        y = synth(k)
        assert y.dtype == np.float32 and 0.99 <= np.abs(y).max() <= 1.0
    cl = [_clip(0, 2.0), _clip(1, 2.0, "fadewhite", 0.2)]
    starts, total = clip_starts(cl)
    ev = sfx_events(cl, {"enabled": True}, "r")
    out = build_sfx_track(ev, starts, total, tmp_path / "s.wav", None, 0.5)
    y = _wav(out)
    assert abs(len(y) / 48000 - total) < 1e-3 and np.abs(y).max() <= 0.51
    env = np.convolve(np.abs(y), np.ones(480) / 480, mode="same")
    flash = starts[1] + 0.1                  # dinh flash tren timeline = 1.9s
    assert env[int(0.02 * 48000)] > 0.1 and env[int(flash * 48000) + 480] > 0.1
    assert env[int(3.2 * 48000)] < 0.01       # khong co su kien -> im lang
    assert build_sfx_track([], starts, total, tmp_path / "e.wav") is None


def test_user_sfx_folder(tmp_path):
    d = tmp_path / "sfx"
    d.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=1000:d=0.2", str(d / "Hit_boom.wav")],
                   check=True)
    (d / "note.txt").write_text("x")
    lib = user_sfx(d)
    assert [p.name for p in lib["hit"]] == ["Hit_boom.wav"] and lib["whoosh"] == []
    ev = [{"clip": 0, "at": 0.5, "kind": "hit", "gain": 1.0, "variant": 0}]
    y = _wav(build_sfx_track(ev, [0.0], 1.0, tmp_path / "u.wav", d, 0.5))
    seg = y[int(0.52 * 48000):int(0.68 * 48000)]
    f = np.fft.rfftfreq(len(seg), 1 / 48000)[np.argmax(np.abs(np.fft.rfft(seg)))]
    assert abs(f - 1000) < 20                 # dung file 1 kHz cua nguoi dung, khong phai SFX tong hop


def test_settings_default_off():
    cfg = load_config()
    assert cfg["editing"]["punch_zoom"] is False and cfg["sfx"]["enabled"] is False
    assert cfg["editing"]["text_overlay"] is False           # mac dinh khong chen chu tieu de vao video
    assert cfg["editing"]["auto_subtitle"] is False          # khong chen phu de
    assert cfg["editing"]["videos_per_group"] == 3 and cfg["editing"]["group_by_source"] == "file"


def test_render_punch_zoom_and_sfx(tmp_path):
    """Hinh tinh (smptebars): khung ngay sau punch phai khac khung luc punch da tat; SFX co trong audio."""
    src = tmp_path / "bars.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "smptebars=size=360x640:rate=30:d=4",
                    "-pix_fmt", "yuv420p", str(src)], check=True)
    cl = [_clip(0, 2.0, src=str(src)), _clip(1, 2.0, "cut", 0.0, src=str(src), start=1.0)]
    for c, p in zip(cl, ([0.0, 1.0], [0.0])):
        c["punch"] = p
    ev = sfx_events(cl, {"enabled": True, "hit_every_cuts": 1}, "r")
    starts, total = clip_starts(cl)
    sfx = build_sfx_track(ev, starts, total, tmp_path / "s.wav", None, 0.6)
    plan = {"resolution": "360x640", "fps": 30, "clips": cl, "overlay_text": "", "logo": None,
            "punch_zoom": {"amount": 0.2, "duration": 0.3},
            "audio": {"source": None, "volume": 0.3, "fade_in": 0.1, "fade_out": 0.1, "use_original": False,
                      "loudnorm": False, "target_lufs": -14}}
    out = tmp_path / "o.mp4"
    cmd, total = build_command(plan, out, None, RenderOptions(subtitles=False), sfx_path=sfx)
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-600:]

    def frame(t):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t}", "-i", str(out), "-frames:v", "1",
                              "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.uint8).reshape(640, 360).astype(np.float32)

    calm_a, calm_b, punch = frame(0.6), frame(0.8), frame(1.03)
    assert np.abs(calm_a - calm_b).mean() < 2.0          # ngoai punch: hinh dung yen
    assert np.abs(punch - calm_a).mean() > 4.0           # dang punch: hinh phong to
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-ac", "1", "-ar", "8000", "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    a = np.abs(np.frombuffer(pcm, np.float32))
    win = lambda t0, t1: a[int(t0 * 8000):int(t1 * 8000)].max()  # noqa: E731
    assert win(1.98, 2.3) > 0.05 and win(0.6, 0.9) < 0.01     # hit o diem cat 2.0s, im lang o giua clip


def test_pipeline_with_fx(media, cfg_factory, fake_ollama, tmp_path):
    """Bat punch zoom + SFX trong config -> plan co punch/sfx, render + QC dat; tat -> plan nhu cu."""
    import shutil

    from src.pipeline import Pipeline
    from test_style import make_click_music
    music = make_click_music(tmp_path / "click.m4a")
    srv = fake_ollama("ok")
    cfg = cfg_factory(model={"host": srv.host},
                      editing={"auto_transition": True, "transition_mix": {"cut": 0.5, "fadewhite": 0.5},
                               "flash_duration": 0.15, "beat_sync": True, "beats_per_cut": 2,
                               "min_clip_duration": 0.8, "max_clip_duration": 2.5, "hook_max_seconds": 1.5,
                               "punch_zoom": True, "punch_every_beats": 2},
                      sfx={"enabled": True, "hit_every_cuts": 2})
    inp, mus = Path(cfg["input_folder"]), Path(cfg["music_folder"])
    inp.mkdir(parents=True), mus.mkdir(parents=True)
    shutil.copy(media["landscape"], inp / "a.mp4")
    shutil.copy(media["portrait"], inp / "b.mp4")
    shutil.copy(music, mus / "click.m4a")
    p = Pipeline(cfg, {}, stable_recheck=0)
    p.run()
    r = p.jobs.renders()[0]
    assert r["status"] == "completed", r.get("error")
    plan = r["plan"]
    assert plan["punch_zoom"]["amount"] == 0.12
    assert sum(len(c["punch"]) for c in plan["clips"]) > len(plan["clips"])   # diem cat + beat ben trong
    kinds = {e["kind"] for e in plan["sfx"]["events"]}
    assert "hit" in kinds and plan["render"]["options"] == "full"
    assert plan["title"] and plan["overlay_text"] == ""      # AI co dat tieu de nhung khong chen len hinh
    assert r["qc"]["ok"], r["qc"]
    p.close()


def test_rerender_old_output_with_fx(media, cfg_factory, fake_ollama, tmp_path):
    """Video da xong (khong hieu ung) -> render lai ban FX: giu nguyen clip/nhac/thoi luong, them punch + SFX."""
    import shutil

    from src.config import Cfg
    from src.fx_rerender import rerender, side_by_side
    from src.pipeline import Pipeline
    from src.utils import ffprobe
    from test_style import make_click_music
    music = make_click_music(tmp_path / "click.m4a")
    srv = fake_ollama("ok")
    ed = {"auto_transition": True, "transition_mix": {"cut": 0.5, "fadewhite": 0.5}, "flash_duration": 0.15,
          "beat_sync": True, "beats_per_cut": 2, "min_clip_duration": 0.8, "max_clip_duration": 2.5}
    cfg = cfg_factory(model={"host": srv.host}, editing=ed)
    inp, mus = Path(cfg["input_folder"]), Path(cfg["music_folder"])
    inp.mkdir(parents=True), mus.mkdir(parents=True)
    shutil.copy(media["landscape"], inp / "a.mp4")
    shutil.copy(media["portrait"], inp / "b.mp4")
    shutil.copy(music, mus / "click.m4a")
    p = Pipeline(cfg, {}, stable_recheck=0)
    p.run()
    p.close()
    plans = sorted(Path(cfg["output_folder"]).glob("*.plan.json"))
    assert len(plans) == 1
    a_plan = json.loads(plans[0].read_text(encoding="utf-8"))
    assert "sfx" not in a_plan and all(not c.get("punch") for c in a_plan["clips"])   # ban cu: khong hieu ung

    fx_cfg = Cfg({**cfg, "editing": {**cfg["editing"], "punch_zoom": True},
                  "sfx": {**cfg["sfx"], "enabled": True}})
    out_dir = tmp_path / "output_fx"
    r = rerender(plans[0], fx_cfg, out_dir, tmp_path / "work")
    assert r["ok"], r.get("error")
    assert r["punch"] >= len(a_plan["clips"]) and r["sfx"] >= 1 and r["qc"]["ok"], r
    b_plan = json.loads(Path(r["out"]).with_name(Path(r["out"]).stem + ".plan.json").read_text(encoding="utf-8"))
    assert [(c["start"], c["end"]) for c in b_plan["clips"]] == [(c["start"], c["end"]) for c in a_plan["clips"]]
    assert b_plan["audio"]["source"] == a_plan["audio"]["source"]
    a_mp4 = plans[0].with_name(plans[0].name[:-len(".plan.json")] + ".mp4")
    assert abs(ffprobe(r["out"]).duration - ffprobe(a_mp4).duration) < 0.15
    assert rerender(plans[0], fx_cfg, out_dir, tmp_path / "work")["skipped"]          # chay lai -> bo qua
    sbs = side_by_side(a_mp4, Path(r["out"]), tmp_path / "ab.mp4", height=320)
    info = ffprobe(sbs)
    assert (info.width, info.height) == (360, 320) and info.has_audio
