"""Tai video thanh pham tu GitHub Actions (artifact) -> giai nen lay .mp4 + anh -> xoa zip.

Moi lan tai dua vao thu muc theo NGAY TAI:  <out>/2026-12-10/video.mp4
                                             <out>/2026-12-10/anh/<ten video>/<ten video>_01.jpg

  python tai_video.py                         # tai TAT CA lan chay moi chua tai (nho trong .da_tai.json)
  python tai_video.py 48540350954             # 1 hoac nhieu run id
  python tai_video.py https://github.com/ronganminh/gympose/actions/runs/48540350954
  python tai_video.py --out D:/Video --plan   # thu muc khac, giu ca file .plan.json
  python tai_video.py --no-anh                # chi lay video, bo anh

Can GitHub CLI (gh) da dang nhap:  winget install GitHub.cli  roi  gh auth login
"""
from __future__ import annotations

import argparse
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
    return gh_json("run", "list", "-R", repo, "-w", WORKFLOW, "-L", str(limit),
                   "--json", "databaseId,status,conclusion,createdAt")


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


def download_run(repo: str, rid: str, out: Path, day: Path, state: dict, keep_plan: bool,
                 keep_img: bool, token: str) -> int:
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
        got = []
        try:
            with zipfile.ZipFile(zp) as z:
                for info in z.infolist():
                    rel = Path(info.filename.replace("\\", "/"))
                    name, low = rel.name, rel.name.lower()
                    is_img = low.endswith((".jpg", ".jpeg", ".png"))
                    if info.is_dir() or not (low.endswith(".mp4") or (keep_img and is_img) or
                                             (keep_plan and name.endswith(".plan.json"))):
                        continue
                    if "clips" in rel.parts[:-1]:
                        dst = unique(day / "clips" / name)
                    elif is_img:                           # anh/<ten video>/<ten video>_01.jpg
                        sub = rel.parent.name if rel.parent.name not in ("", "anh") else "khac"
                        dst = unique(day / "anh" / sub / name)
                    else:
                        dst = unique(day / name)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(info) as src, open(dst, "wb") as fh:
                        shutil.copyfileobj(src, fh, 1 << 20)
                    got.append(str(dst.relative_to(out)))
        except zipfile.BadZipFile:
            print("  !! file zip hong -> xoa, lan sau tai lai tu dau")
            zp.unlink(missing_ok=True)
            continue
        zp.unlink(missing_ok=True)                         # xoa zip sau khi giai nen
        vids = [Path(g).name for g in got if g.lower().endswith(".mp4")]
        nimg = sum(g.lower().endswith((".jpg", ".jpeg", ".png")) for g in got)
        print(f"     -> {len(vids)} video, {nimg} anh: " + ", ".join(vids))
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
    tok = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True)
    token = tok.stdout.strip()
    if tok.returncode or not token:
        print("GitHub CLI chua dang nhap. Chay:  gh auth login")
        return 2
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
    total = 0
    for rid in ids:
        print(f"Run {rid}:")
        try:
            total += download_run(args.repo, rid, out, day, state, args.plan, not args.no_anh, token)
        except RuntimeError as e:
            print(f"  !! loi: {e}")
        state_file.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nXong: {total} video moi trong {day}")
    if args.open:
        target = day if day.exists() else out
        if hasattr(os, "startfile"):
            os.startfile(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
