import csv
import json
import zipfile
from pathlib import Path

import scripts.tai_video as tv

CAP = {"video": "v1.mp4", "issues": [], "captions": {
    "tiktok": {"caption": "Chest flex", "description": "Front hold.", "hashtags": ["#A", "#B"]},
    "youtube_shorts": {"caption": "Front Pose", "description": "Clear view.", "hashtags": ["#C"]},
    "instagram_reels": {"caption": "Cơ ngực rõ", "description": "x", "hashtags": ["#D"]}}}


def _zip(path: Path, files: dict):
    with zipfile.ZipFile(path, "w") as z:
        for n, b in files.items():
            z.writestr(n, b)


def test_download_collects_captions_into_csv(tmp_path, monkeypatch):
    arts = {"artifacts": [{"id": 1, "name": "video-01", "size_in_bytes": 50000, "expired": False}]}
    monkeypatch.setattr(tv, "gh_json", lambda *a: arts)

    def fake_dl(repo, aid, size, part, token):
        _zip(part, {"v1.mp4": b"mp4", "v1_caption.txt": "TIKTOK ...", "v1_caption.json": json.dumps(CAP),
                    "anh/v1_01.jpg": b"jpg"})
        return True

    monkeypatch.setattr(tv, "download_resume", fake_dl)
    day, caps, state = tmp_path / "2026-12-24", [], {"artifacts": {}}
    assert tv.download_run("r", "99", tmp_path, day, state, False, True, "t", caps) == 1
    assert (day / "v1_caption.txt").exists() and not (day / "v1_caption.json").exists()
    assert caps[0]["tiktok_hashtags"] == "#A #B" and caps[0]["file_video"] == str(day / "v1.mp4")
    assert tv.merge_captions(tmp_path, day, caps) == 1
    # lan tai sau: video moi + video cu (trung ten -> 1 dong)
    caps2 = [tv.caption_row(dict(CAP, video="v2.mp4", issues=["x"]), "100", day, None),
             tv.caption_row(CAP, "100", day, None)]
    assert tv.merge_captions(tmp_path, day, caps2) == 2
    rows = list(csv.DictReader(open(tmp_path / "caption_tat_ca.csv", encoding="utf-8-sig")))
    assert [r["video"] for r in rows] == ["v1.mp4", "v2.mp4"]
    assert rows[1]["can_sua"] == "CO" and rows[0]["instagram_caption"] == "Cơ ngực rõ"
    assert (day / "caption.csv").exists()


def test_merge_txt(tmp_path):
    def mk(d, n, t="dep"):
        (tmp_path / d).mkdir(exist_ok=True)
        (tmp_path / d / f"{n}_caption.txt").write_text(f"CAPTION - {n}.mp4\n{t}", encoding="utf-8")
    mk("2026-12-24", "a"); mk("2026-12-25", "b"); mk("2026-12-25", "c", "đẹp")
    assert tv.merge_txt(tmp_path) == 3
    assert not list(tmp_path.rglob("*_caption.txt"))              # file le da xoa
    allt = (tmp_path / "caption_tat_ca.txt").read_text(encoding="utf-8-sig")
    assert allt.startswith("TONG 3 VIDEO") and "a.mp4" in allt and "đẹp" in allt
    day = (tmp_path / "2026-12-25" / "caption_tat_ca.txt").read_text(encoding="utf-8-sig")
    assert "TONG 2 VIDEO" in day and "a.mp4" not in day
    # lan tai sau: cong don, khong mat cu, trung ten -> ban moi
    mk("2026-12-26", "d"); mk("2026-12-26", "a", "moi")
    assert tv.merge_txt(tmp_path) == 4
    allt = (tmp_path / "caption_tat_ca.txt").read_text(encoding="utf-8-sig")
    assert "TONG 4 VIDEO" in allt and "b.mp4" in allt and "moi" in allt and "\ndep\n" not in allt.split("a.mp4")[1].split("#")[0]
    assert tv.merge_txt(tmp_path) == 4                             # chay lai khong doi
