"""1 job GitHub Actions = 1 link Drive: tai ve -> (tuy chon) cat clip TAP/POSE bang gympose -> edit -> thu muc ket qua.

  python local_ai_video_factory/scripts/gha_job.py --link "https://drive.google.com/drive/folders/..." --out out
  python local_ai_video_factory/scripts/gha_job.py --link D:/video_tap --no-extract --out out   # thu tren may

Link phai de quyen "Bat ky ai co duong lien ket" (khong dang nhap Drive). Chay tu goc repo gympose.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # local_ai_video_factory/
REPO = ROOT.parent                                      # goc repo gympose (co gympose/ + models/)
sys.path.insert(0, str(ROOT))

VEXT = (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi")
AEXT = (".mp3", ".m4a", ".wav", ".aac", ".ogg", ".flac")


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)       # stdout de danh cho JSON cua --expand


def drive_id(link: str) -> str | None:
    m = re.search(r"/(?:folders|d)/([A-Za-z0-9_-]{10,})", link) or re.search(r"[?&]id=([A-Za-z0-9_-]{10,})", link)
    if m:
        return m.group(1)
    return link if re.fullmatch(r"[A-Za-z0-9_-]{20,}", link) else None


def _call(fn, **kw):
    """Goi ham gdown chi voi tham so ban dang cai ho tro (gdown 4/5/6 khac nhau: remaining_ok, ...)."""
    import inspect
    ok = inspect.signature(fn).parameters
    return fn(**{k: v for k, v in kw.items() if k in ok})


def download(link: str, dest: Path) -> list[Path]:
    """Link Drive (file / thu muc / file ID) hoac duong dan tren may -> danh sach file da co trong dest."""
    dest.mkdir(parents=True, exist_ok=True)
    link = link.strip()
    if Path(link).exists():                             # thu tren may: dung thang file / thu muc
        p = Path(link)
        files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file())
        for f in files:
            dst = dest / f.name
            if not dst.exists():
                shutil.copy2(f, dst)
    else:
        import gdown
        fid = drive_id(link)
        if not fid:
            raise SystemExit(f"Khong nhan ra link Drive: {link}")
        is_folder = "/folders/" in link
        for i in range(1, 4):
            try:
                if is_folder:
                    got = _call(gdown.download_folder, id=fid, output=str(dest), quiet=False, use_cookies=False,
                                remaining_ok=True, resume=True)
                else:
                    got = _call(gdown.download, id=fid, output=str(dest) + os.sep, quiet=False, use_cookies=False,
                                resume=True)
                if not got:
                    raise RuntimeError("gdown khong tai duoc file nao")
                break
            except Exception as e:  # noqa: BLE001
                log(f"gdown loi lan {i}: {type(e).__name__}: {e}")
                if i == 3:
                    raise SystemExit("Tai that bai - link phai de quyen 'Bat ky ai co duong lien ket'") from e
                time.sleep(10 * i)
    return sorted(x for x in dest.rglob("*") if x.is_file())


def expand_links(text: str) -> list[dict]:
    """Chuoi link (cach/phay/xuong dong) -> 1 muc cho MOI video: link thu muc duoc mo ra tung file video
    (moi video 1 job GitHub Actions). Link file giu nguyen. Trung lap bi bo."""
    import gdown
    out, seen = [], set()
    for link in [x for x in re.split(r"[\s,;]+", text or "") if x]:
        fid = drive_id(link)
        if "/folders/" in link and fid:
            files = None
            for i in range(1, 4):
                try:
                    files = _call(gdown.download_folder, id=fid, output="_list" + os.sep, quiet=True,
                                  use_cookies=False, skip_download=True, remaining_ok=True)
                    break
                except Exception as e:  # noqa: BLE001
                    log(f"Liet ke thu muc loi lan {i}: {type(e).__name__}: {e}")
                    time.sleep(5 * i)
            if not files:
                raise SystemExit(f"Khong liet ke duoc thu muc (da de 'Bat ky ai co duong lien ket'?): {link}")
            vids = [f for f in files if Path(f.path).suffix.lower() in VEXT]
            log(f"Thu muc {fid}: {len(files)} file, {len(vids)} video")
            for f in vids:
                if f.id not in seen:
                    seen.add(f.id)
                    out.append({"link": f"https://drive.google.com/file/d/{f.id}/view", "name": Path(f.path).name})
        else:
            key = fid or link
            if key not in seen:
                seen.add(key)
                out.append({"link": link, "name": ""})
    for i, it in enumerate(out, 1):
        it["i"] = f"{i:03d}" if len(out) > 99 else f"{i:02d}"
    return out


def extract(raws: list[Path], work: Path, labels: list[str], min_seg: float, batch: int, inp: Path) -> int:
    """gympose: video tap dai -> nhan NGHI/POSE/TAP/KHONG_RO -> cat clip nhan can dung -> chep vao inp."""
    stage, seg_out = work / "raw_stage", work / "segments"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    for p in raws:
        os.link(p, stage / p.name) if p.stat().st_dev == stage.stat().st_dev else shutil.copy2(p, stage / p.name)
    cmd = [sys.executable, "-u", "-m", "gympose.segment_video", "--dir", str(stage), "--out", str(seg_out),
           "--mode", "cut", "--min-seg", str(min_seg), "--batch", str(batch), "--workers", "1",
           "--labels", ",".join(labels), "--cut-preset", "superfast"]
    log("$ " + " ".join(cmd[2:]))
    t0 = time.time()
    P = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in P.stdout:
        if "Warning" not in line:
            log(f"[{(time.time() - t0) / 60:5.1f} ph] {line.rstrip()}")
    if P.wait():
        raise SystemExit(f"segment_video loi (ma {P.returncode})")
    n = 0
    for p in raws:
        seg = seg_out / f"segments_{p.stem}"
        for lab in labels:
            for c in sorted((seg / lab).glob("*.mp4")):
                shutil.move(str(c), inp / c.name)       # ten clip da co ten video + so doan
                n += 1
    shutil.rmtree(stage, ignore_errors=True)
    return n


def snapshots(video: Path, dest: Path, n: int) -> list[Path]:
    """Chup n anh JPG tu video thanh pham, rai deu (moi anh lay khung dai dien trong ~1.5s
    bang filter thumbnail -> tranh khung mo / dang chuyen canh)."""
    if n <= 0:
        return []
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "csv=p=0", str(video)], capture_output=True, text=True)
    try:
        dur = float(r.stdout.strip())
    except ValueError:
        return []
    dest.mkdir(parents=True, exist_ok=True)
    got = []
    for i in range(n):
        t = max(0.0, dur * (i + 0.5) / n - 0.75)
        jpg = dest / f"{video.stem}_{i + 1:02d}.jpg"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.2f}", "-t", "1.5", "-i", str(video),
                        "-vf", "thumbnail=30", "-frames:v", "1", "-q:v", "2", str(jpg)],
                       capture_output=True)
        if jpg.exists() and jpg.stat().st_size > 0:
            got.append(jpg)
    return got


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--link", help="link Drive (file / thu muc) hoac duong dan tren may")
    ap.add_argument("--expand", metavar="LINKS", help="chi in matrix JSON: moi video trong cac link = 1 job")
    ap.add_argument("--music-link", default="", help="link Drive nhac nen (file / thu muc), de trong = khong nhac")
    ap.add_argument("--out", help="thu muc ket qua (upload thanh artifact)")
    ap.add_argument("--work", default="work", help="thu muc tam")
    ap.add_argument("--no-extract", action="store_true", help="link da la clip ngan -> edit thang, khong cat gympose")
    ap.add_argument("--labels", default="TAP,POSE")
    ap.add_argument("--min-seg", type=float, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ai", choices=["none", "ollama"], default="none",
                    help="none = cham diem bang chi so hinh anh (nhanh); ollama = AI xem hinh tren CPU (rat cham)")
    ap.add_argument("--fx", action="store_true", help="bat punch zoom + sound effect")
    ap.add_argument("--target-duration", type=float, default=0, help="giay; 0 = theo settings.yaml")
    ap.add_argument("--videos", type=int, default=3, help="so video ra tu MOI file goc (clip khac nhau)")
    ap.add_argument("--images", type=int, default=5, help="so anh chup tu MOI video thanh pham (0 = khong)")
    ap.add_argument("--keep-clips", action="store_true", help="chep ca clip da cat vao ket qua")
    args = ap.parse_args(argv)
    if args.expand is not None:
        items = expand_links(args.expand)
        if len(items) > 256:
            raise SystemExit(f"{len(items)} video > 256 job/lan chay (gioi han GitHub) -> chia thanh nhieu lan chay")
        print(json.dumps({"job": items}, ensure_ascii=False))
        return 0
    if not args.link or not args.out:
        ap.error("can --link va --out")

    work, out = Path(args.work).resolve(), Path(args.out).resolve()
    raw_dir, inp, mus = work / "raw", work / "input", work / "music"
    for d in (inp, mus, out):
        d.mkdir(parents=True, exist_ok=True)

    log("== Tai video ==")
    raws = [p for p in download(args.link, raw_dir) if p.suffix.lower() in VEXT]
    log(f"{len(raws)} video: {[p.name for p in raws][:30]}")
    if not raws:
        raise SystemExit("Link khong co video nao")
    if args.music_link.strip():
        log("== Tai nhac ==")
        songs = [p for p in download(args.music_link, work / "music_dl") if p.suffix.lower() in AEXT]
        for p in songs:
            shutil.move(str(p), mus / p.name)
        log(f"{len(songs)} bai nhac")

    if args.no_extract:
        for p in raws:
            shutil.move(str(p), inp / p.name)
    else:
        log("== Cat clip bang gympose (CPU) ==")
        labels = [x.strip().upper() for x in args.labels.split(",") if x.strip()]
        n = extract(raws, work, labels, args.min_seg, args.batch, inp)
        log(f"{n} clip {'/'.join(labels)}")
        if not n:
            log("!! Khong cat duoc clip nao -> edit thang tu video goc")
            for p in raws:
                shutil.move(str(p), inp / p.name)
        if args.keep_clips:
            shutil.copytree(inp, out / "clips", dirs_exist_ok=True)
    shutil.rmtree(raw_dir, ignore_errors=True)

    from src.config import load_config
    from src.environment import OllamaServer, check_environment, install_ollama, performance_profile
    from src.pipeline import Pipeline
    from src.utils import LOG, setup_logging

    over: dict = {
        "input_folder": str(inp), "output_folder": str(out), "music_folder": str(mus),
        "state_folder": str(work / "state"), "temp_folder": str(work / "temp"),
        "scanner": {"stable_seconds": 0},
        "automation": {"watch": False},
        "editing": {"text_overlay": False, "auto_subtitle": False, "group_by_source": "file",
                    "videos_per_group": max(1, args.videos)},
    }
    if args.fx:
        over["editing"].update({"punch_zoom": True})
        over["sfx"] = {"enabled": True}
    if args.target_duration > 0:
        t = float(args.target_duration)
        # chua khoang du: render lai che do an toan (bo chuyen canh) dai hon vai giay
        over["video"] = {"target_duration": t, "min_duration": round(min(20.0, t * 0.6), 1),
                         "max_duration": round(max(t + 15.0, t * 1.25), 1)}
    cfg = load_config(None, over)
    setup_logging()
    rep = check_environment(cfg["temp_folder"])
    log(rep.summary())
    prof = performance_profile(rep, cfg)
    if args.ai == "none":
        cfg["model"]["provider"] = "none"
    elif install_ollama():
        srv = OllamaServer(cfg["model"]["host"], None, work / "ollama_serve.log")
        if srv.start() and srv.pull(cfg["model"]["name"]):
            LOG.info("Ollama: %s", srv.warmup_and_check_gpu(cfg["model"]["name"]))
    log("== Edit video ==")
    pipe = Pipeline(cfg, prof)
    if args.ai == "none":
        pipe.client = None
    try:
        res = pipe.run()
    finally:
        pipe.close()
    vids = sorted(out.glob("*.mp4"))
    summary = res.get("summary", {})
    log(json.dumps(summary, ensure_ascii=False, default=str))
    log(f"== Xong: {len(vids)} video -> {out}")
    nimg = 0
    for v in vids:
        imgs = snapshots(v, out / "anh" / v.stem, args.images)
        nimg += len(imgs)
        log(f"  {v.name}  {v.stat().st_size / 1e6:.1f} MB, {len(imgs)} anh")
    gs = os.environ.get("GITHUB_STEP_SUMMARY")
    if gs:
        with open(gs, "a", encoding="utf-8") as fh:
            fh.write(f"### Job {os.environ.get('JOB_INDEX', '')}: {len(vids)} video, {nimg} anh\n\n")
            for v in vids:
                fh.write(f"- `{v.name}` ({v.stat().st_size / 1e6:.1f} MB)\n")
            fh.write("\n")
    return 0 if vids else 1


if __name__ == "__main__":
    sys.exit(main())
