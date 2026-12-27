"""Tai video thanh pham tu GitHub Actions (artifact) -> giai nen lay .mp4 + anh -> xoa zip.

Moi lan tai dua vao thu muc theo NGAY TAI:  <out>/2026-12-10/video.mp4
                                             <out>/2026-12-10/anh/<ten video>_01.jpg
                                             <out>/2026-12-10/anh_lung/<ten video>_lung_01.jpg  (run back-photos)
                                             <out>/caption_tat_ca.txt  (gom moi file _caption.txt roi xoa file le)
Caption GOM CHUNG (cong don moi lan tai, khong trung video):
    <out>/caption_tat_ca.csv  (mo bang Excel)  +  <out>/caption_tat_ca.json
    <out>/<ngay>/caption.csv  (chi video tai hom do)

  python tai_video.py                         # tai TAT CA lan chay moi chua tai (nho trong .da_tai.json)
  python tai_video.py 48540350954             # 1 hoac nhieu run id
  python tai_video.py https://github.com/ronganminh/gympose/actions/runs/48540350954
  python tai_video.py --out D:/Video --plan   # thu muc khac, giu ca file .plan.json
  python tai_video.py --no-anh                # chi lay video, bo anh

Can GitHub CLI (gh) da dang nhap:  winget install GitHub.cli  roi  gh auth login
"""
from __future__ import annotations

import argparse
import csv
import datetime
import os
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

REPO = "ronganminh/gympose"
WORKFLOW = "video-factory.yml"
WORKFLOWS = ("video-factory.yml", "back-photos.yml")   # Enter de trong -> tai ca 2 loai
DEFAULT_OUT = Path.home() / "Videos" / "VideoFactory"


def gh_json(*args: str):
    r = subprocess.run(["gh", *args], capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        raise RuntimeError(r.stderr.strip() or r.stdout.strip())
    return json.loads(r.stdout or "null")


def run_ids(items: list[str]) -> list[str]:
    out = []
    for x in items:
        m = re.search(r"runs/(\d+)", x) or re.fullmatch(r"\s*(\d{6,})\s*", x)
        if not m:
            print(f"  ?? bo qua '{x}' (khong phai run id / link run)")
            continue
        out.append(m.group(1))
    return out


def recent_runs(repo: str, limit: int) -> list[dict]:
    runs = []
    for wf in WORKFLOWS:
        runs += gh_json("run", "list", "-R", repo, "-w", wf, "-L", str(limit),
                        "--json", "databaseId,status,conclusion,createdAt")
    return sorted(runs, key=lambda r: r["createdAt"])


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def _blob_url(repo: str, aid: str, token: str) -> str:
    """Link tai that (blob storage, het han sau ~1 phut) cua artifact -> lay moi lan thu lai."""
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/actions/artifacts/{aid}/zip",
                                 headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                                          "User-Agent": "tai-video"})
    try:
        urllib.request.build_opener(_NoRedirect).open(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 303, 307, 308) and e.headers.get("Location"):
            return e.headers["Location"]
        raise RuntimeError(f"GitHub tra loi {e.code}: {e.reason}") from e
    raise RuntimeError("GitHub khong tra link tai")


def download_resume(repo: str, aid: str, size: int, part: Path, token: str, tries: int = 10) -> bool:
    """Tai ve `part`, rot mang thi thu lai va TAI TIEP tu byte dang do (khong tai lai tu dau).
    Het so lan thu: giu file .part -> lan chay sau tai tiep."""
    for attempt in range(1, tries + 1):
        have = part.stat().st_size if part.exists() else 0
        if size and have >= size:
            return True
        try:
            url = _blob_url(repo, aid, token)
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-", "User-Agent": "tai-video"})
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:              # server khong ho tro tai tiep -> tai lai tu dau
                    have = 0
                with open(part, "ab" if have else "wb") as fh:
                    t0, last = time.time(), 0.0
                    while True:
                        buf = r.read(1 << 20)
                        if not buf:
                            break
                        fh.write(buf)
                        have += len(buf)
                        if time.time() - last > 1:
                            last = time.time()
                            pct = f"{100 * have / size:5.1f}%" if size else ""
                            print(f"\r     {pct} {have / 1e6:7.1f}/{size / 1e6:.1f} MB", end="", flush=True)
            print(f"\r     100.0% {have / 1e6:7.1f}/{size / 1e6:.1f} MB")
            if not size or have >= size:
                return True
            raise OSError(f"ket noi dong som ({have}/{size} byte)")
        except (urllib.error.URLError, OSError, TimeoutError, ConnectionError) as e:
            wait = min(60, 5 * attempt)
            print(f"\n     !! loi mang ({e}); da co {have / 1e6:.1f} MB -> thu lai {attempt}/{tries} sau {wait}s")
            time.sleep(wait)
    return False


def unique(path: Path) -> Path:
    if not path.exists():
        return path
    i = 2
    while path.with_name(f"{path.stem}_{i}{path.suffix}").exists():
        i += 1
    return path.with_name(f"{path.stem}_{i}{path.suffix}")


PLAT = (("tiktok", "tiktok"), ("youtube_shorts", "youtube"), ("instagram_reels", "instagram"))
CSV_COLS = (["ngay_tai", "run", "video", "can_sua", "loi"]
            + [f"{k}_{f}" for _, k in PLAT for f in ("caption", "description", "hashtags")] + ["file_video"])


def caption_row(js: dict, rid: str, day: Path, video_path: Path | None) -> dict:
    """1 dong CSV tu <ten video>_caption.json cua job."""
    cap = js.get("captions") or {}
    row = {"ngay_tai": day.name, "run": rid, "video": js.get("video", ""),
           "can_sua": "CO" if js.get("issues") else "", "loi": " | ".join(js.get("issues") or []),
           "file_video": str(video_path or "")}
    for p, k in PLAT:
        x = cap.get(p) if isinstance(cap.get(p), dict) else {}
        row[f"{k}_caption"] = str(x.get("caption") or "")
        row[f"{k}_description"] = str(x.get("description") or "")
        row[f"{k}_hashtags"] = " ".join(str(t) for t in (x.get("hashtags") or []))
    return row


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:       # utf-8-sig: Excel doc dung dau
        w = csv.DictWriter(fh, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def merge_captions(out: Path, day: Path, new_rows: list[dict]) -> int:
    """Cong don vao <out>/caption_tat_ca.(csv|json) (trung ten video -> giu ban moi) + <day>/caption.csv."""
    jf = out / "caption_tat_ca.json"
    rows = json.loads(jf.read_text(encoding="utf-8")) if jf.exists() else []
    by = {r.get("video"): r for r in rows}
    for r in new_rows:
        by[r["video"]] = r
    rows = list(by.values())
    jf.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        _write_csv(out / "caption_tat_ca.csv", rows)
    except PermissionError:                                          # dang mo trong Excel
        print("  !! caption_tat_ca.csv dang mo (Excel?) -> chua ghi duoc, dong file roi chay lai; .json da cap nhat")
    today = [r for r in rows if r.get("ngay_tai") == day.name]
    if today:
        day.mkdir(parents=True, exist_ok=True)
        try:
            _write_csv(day / "caption.csv", today)
        except PermissionError:
            print(f"  !! {day / 'caption.csv'} dang mo -> chua ghi duoc")
    return len(rows)


TXT_SEP = "\n\n" + "#" * 70 + "\n\n"


def _read_blocks(f: Path) -> dict:
    """caption_tat_ca.txt -> {ten video: khoi text} (giu thu tu)."""
    if not f.exists():
        return {}
    body = f.read_text(encoding="utf-8-sig", errors="replace")
    blocks = body.split(TXT_SEP)
    if blocks and blocks[0].startswith("TONG "):
        blocks[0] = blocks[0].split("\n\n", 1)[1] if "\n\n" in blocks[0] else ""
    out = {}
    for b in blocks:
        b = b.strip()
        m = re.search(r"^CAPTION - (.+)$", b, re.M)
        if m:
            out[m.group(1).strip()] = b
    return out


def _write_blocks(dst: Path, blocks: dict) -> bool:
    try:
        dst.write_text(f"TONG {len(blocks)} VIDEO\n\n" + TXT_SEP.join(blocks.values()) + "\n",
                       encoding="utf-8-sig")
        return True
    except PermissionError:
        print(f"  !! {dst} dang mo -> chua ghi duoc (giu file _caption.txt le, lan sau gom tiep)")
        return False


def merge_txt(out: Path, day: Path | None = None) -> int:
    """Cong don moi <video>_caption.txt le vao <out>/caption_tat_ca.txt + <ngay>/caption_tat_ca.txt
    cua dung ngay do, roi XOA file le (noi dung da nam trong file gom). Tra ve tong so video."""
    files = sorted(out.rglob("*_caption.txt"), key=lambda f: (f.parent.name, f.name))
    master_f = out / "caption_tat_ca.txt"
    master = _read_blocks(master_f)
    if not files:
        return len(master)
    by_day: dict[Path, list] = {}
    for f in files:
        by_day.setdefault(f.parent, []).append(f)
    new = {}
    for d, fs in by_day.items():
        blocks = {}
        for f in fs:
            b = f"[{d.name}]\n" + f.read_text(encoding="utf-8", errors="replace").strip()
            m = re.search(r"^CAPTION - (.+)$", b, re.M)
            blocks[m.group(1).strip() if m else f.name] = b
        day_f = d / "caption_tat_ca.txt"
        day_blocks = _read_blocks(day_f)
        day_blocks.update(blocks)
        if _write_blocks(day_f, day_blocks):
            new.update({k: (v, f) for (k, v), f in zip(blocks.items(), fs)})
    master.update({k: v for k, (v, _) in new.items()})
    if _write_blocks(master_f, master):
        for _, f in new.values():
            f.unlink(missing_ok=True)
    return len(master)


def download_run(repo: str, rid: str, out: Path, day: Path, state: dict, keep_plan: bool,
                 keep_img: bool, token: str, caps: list | None = None) -> int:
    arts = gh_json("api", f"repos/{repo}/actions/runs/{rid}/artifacts?per_page=100")["artifacts"]
    if not arts:
        print(f"Run {rid}: khong co artifact (chua xong / loi / chua co video)")
        return 0
    n = 0
    for a in arts:
        aid = str(a["id"])
        if aid in state["artifacts"]:
            print(f"  {a['name']}: da tai roi -> bo qua")
            continue
        if a.get("expired"):
            print(f"  {a['name']}: da het han (GitHub xoa sau retention_days) -> bo qua")
            continue
        size = a["size_in_bytes"] / 1e6
        if size < 0.01:
            print(f"  {a['name']}: rong -> bo qua")
            continue
        zp = out / f"_{rid}_{a['name']}.zip"
        part = zp.with_name(zp.name + ".part")
        if part.exists():
            print(f"  {a['name']}: tai tiep tu {part.stat().st_size / 1e6:.0f}/{size:.0f} MB ...", flush=True)
        else:
            print(f"  {a['name']}: dang tai {size:.0f} MB ...", flush=True)
        if not download_resume(repo, aid, int(a["size_in_bytes"]), part, token):
            print("  !! chua tai xong -> giu file .part, chay lai script se tai tiep")
            continue
        part.replace(zp)
        got, cap_js, vid_dst = [], [], {}
        try:
            with zipfile.ZipFile(zp) as z:
                for info in z.infolist():
                    rel = Path(info.filename.replace("\\", "/"))
                    name, low = rel.name, rel.name.lower()
                    if low.endswith("_caption.json") and not info.is_dir():   # chi doc de gom CSV, khong luu
                        try:
                            cap_js.append(json.loads(z.read(info).decode("utf-8")))
                        except ValueError:
                            pass
                        continue
                    is_img = low.endswith((".jpg", ".jpeg", ".png"))
                    if info.is_dir() or not (low.endswith((".mp4", "_caption.txt")) or (keep_img and is_img) or
                                             (keep_plan and name.endswith(".plan.json"))):
                        continue
                    if "clips" in rel.parts[:-1]:
                        dst = unique(day / "clips" / name)
                    elif is_img:                           # anh/<ten video>_01.jpg (khong thu muc con)
                        lung = a["name"].startswith("anh-lung") or "anh_lung" in rel.parts[:-1]
                        dst = unique(day / ("anh_lung" if lung else "anh") / name)
                    else:
                        dst = unique(day / name)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(info) as src, open(dst, "wb") as fh:
                        shutil.copyfileobj(src, fh, 1 << 20)
                    got.append(str(dst.relative_to(out)))
                    if low.endswith(".mp4"):
                        vid_dst[name] = dst
        except zipfile.BadZipFile:
            print("  !! file zip hong -> xoa, lan sau tai lai tu dau")
            zp.unlink(missing_ok=True)
            continue
        zp.unlink(missing_ok=True)                         # xoa zip sau khi giai nen
        if caps is not None:
            caps += [caption_row(js, rid, day, vid_dst.get(js.get("video", ""))) for js in cap_js]
        vids = [Path(g).name for g in got if g.lower().endswith(".mp4")]
        nimg = sum(g.lower().endswith((".jpg", ".jpeg", ".png")) for g in got)
        ncap = sum(g.lower().endswith("_caption.txt") for g in got)
        print(f"     -> {len(vids)} video, {nimg} anh" + (f", {ncap} caption" if ncap else "") + ": " + ", ".join(vids))
        state["artifacts"][aid] = {"run": rid, "name": a["name"], "files": got}
        n += len(vids)
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="run id hoac link run; de trong = tai moi lan chay moi")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help=f"thu muc luu video (mac dinh {DEFAULT_OUT})")
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--last", type=int, default=30, help="khi de trong run: xet N lan chay gan nhat")
    ap.add_argument("--plan", action="store_true", help="giu ca file .plan.json")
    ap.add_argument("--no-anh", action="store_true", help="khong lay anh, chi lay video")
    ap.add_argument("--open", action="store_true", help="xong thi mo thu muc ngay hom nay")
    args = ap.parse_args(argv)

    if not shutil.which("gh"):
        print("Chua cai GitHub CLI. Cai:  winget install GitHub.cli   roi chay:  gh auth login")
        return 2
    # Uu tien tai khoan chu repo (vd ronganminh): tai khoan dang "active" cua gh co the la acc khac / bi khoa.
    owner = args.repo.split("/")[0]
    tok = subprocess.run(["gh", "auth", "token", "-u", owner], capture_output=True, text=True)
    if tok.returncode or not tok.stdout.strip():
        tok = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True)
    token = tok.stdout.strip()
    if tok.returncode or not token:
        print("GitHub CLI chua dang nhap. Chay:  gh auth login")
        return 2
    os.environ["GH_TOKEN"] = token  # moi lenh gh ben duoi dung token nay
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    state_file = out / ".da_tai.json"
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {}
    state.setdefault("artifacts", {})

    ids = run_ids(" ".join(args.runs).replace(",", " ").split()) if args.runs else []
    if not args.runs:
        runs = recent_runs(args.repo, args.last)
        running = [r for r in runs if r["status"] != "completed"]
        if running:
            print(f"({len(running)} lan chay dang chay -> lan sau tai: "
                  + ", ".join(str(r["databaseId"]) for r in running) + ")")
        ids = [str(r["databaseId"]) for r in runs if r["status"] == "completed"]
    if not ids:
        print("Khong co lan chay nao de tai.")
        return 0

    day = out / datetime.date.today().isoformat()      # thu muc theo ngay tai
    print(f"Luu vao: {day}")
    total, caps = 0, []
    for rid in ids:
        print(f"Run {rid}:")
        try:
            total += download_run(args.repo, rid, out, day, state, args.plan, not args.no_anh, token, caps)
        except RuntimeError as e:
            print(f"  !! loi: {e}")
        state_file.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nXong: {total} video moi trong {day}")
    if caps:
        n = merge_captions(out, day, caps)
        nfix = sum(bool(r["can_sua"]) for r in caps)
        print(f"Caption: +{len(caps)} video ({nfix} can sua) -> {out / 'caption_tat_ca.csv'} (tong {n} video)")
    ntxt = merge_txt(out)
    if ntxt:
        print(f"Caption .txt da gom vao {out / 'caption_tat_ca.txt'} (tong {ntxt} video, da xoa file le)")
    if args.open:
        target = day if day.exists() else out
        if hasattr(os, "startfile"):
            os.startfile(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
