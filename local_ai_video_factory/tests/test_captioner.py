import json
from pathlib import Path

from src import caption_writer as cw
from src import captioner as cp

AN = {"visual_summary": "Người đàn ông không mặc áo flex ngực trong phòng", "actions": ["flex ngực"]}
GOOD = {p: {"caption": "Chest flex, arms locked", "description": "Front-facing hold.", "hashtags": ["#Physique"]}
        for p in cw.PLATFORMS}


def test_caption_videos_writes_files(tmp_path, monkeypatch):
    v1, v2 = tmp_path / "a.mp4", tmp_path / "b.mp4"
    v1.write_bytes(b"x"); v2.write_bytes(b"x")
    monkeypatch.setattr(cp, "frames_jpg", lambda v, *a, **k: [] if v.name == "b.mp4" else [b"jpg"])
    calls = []

    def fake_chat(host, model, prompt, images=None, **k):
        calls.append((model, bool(images)))
        return json.dumps(AN if images else GOOD)

    monkeypatch.setattr(cp, "chat", fake_chat)
    res = cp.caption_videos([v1, v2], "http://x", log=lambda *a: None)
    assert list(res) == [v1]                                   # b.mp4 khong doc duoc frame -> bo qua, khong loi
    txt = (tmp_path / "a_caption.txt").read_text(encoding="utf-8")
    assert "=== TIKTOK ===" in txt and "Chest flex, arms locked" in txt and "CAN SUA" not in txt
    js = json.loads((tmp_path / "a_caption.json").read_text(encoding="utf-8"))
    assert js["analysis"] == AN and js["issues"] == []
    assert calls[0] == (cp.VISION_MODEL, True) and calls[-1] == (cp.TEXT_MODEL, False)


def test_text_marks_needs_fix():
    t = cp.to_text(Path("v.mp4"), {"captions": GOOD, "issues": ['tiktok.caption: cliche "vibes"']})
    assert t.startswith("CAPTION - v.mp4") and "CAN SUA" in t and "INSTAGRAM REELS" in t
