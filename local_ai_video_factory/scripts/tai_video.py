"""Tai video thanh pham tu GitHub Actions (artifact) -> giai nen lay .mp4 -> xoa zip.

  python tai_video.py                         # tai TAT CA lan chay moi chua tai (nho trong .da_tai.json)
  python tai_video.py 48540350954             # 1 hoac nhieu run id
  python tai_video.py https://github.com/ronganminh/gympose/actions/runs/48540350954
  python tai_video.py --out D:/Video --plan   # thu muc khac, giu ca file .plan.json

Can GitHub CLI (gh) da dang nhap:  winget install GitHub.cli  roi  gh auth login
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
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


def unique(path: Path) -> Path:
    if not path.exists():
        return path
    i = 2
    while path.with_name(f"{path.stem}_{i}{path.suffix}").exists():
        i += 1
    return path.with_name(f"{path.stem}_{i}{path.suffix}")


def download_run(repo: str, rid: str, out: Path, state: dict, keep_plan: bool) -> int:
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
        print(f"  {a['name']}: dang tai {size:.0f} MB ...", flush=True)
        with open(zp, "wb") as fh:
            r = subprocess.run(["gh", "api", f"repos/{repo}/actions/artifacts/{aid}/zip"], stdout=fh,
                               stderr=subprocess.PIPE)
        if r.returncode:
            zp.unlink(missing_ok=True)
            print(f"  !! tai loi: {r.stderr.decode(errors='replace').strip()[:200]}")
            continue
        got = []
        try:
            with zipfile.ZipFile(zp) as z:
                for info in z.infolist():
                    name = Path(info.filename).name
                    if info.is_dir() or not (name.lower().endswith(".mp4") or
                                             (keep_plan and name.endswith(".plan.json"))):
                        continue
                    if "/clips/" in "/" + info.filename.replace("\\", "/"):
                        dst = unique(out / "clips" / name)
                    else:
                        dst = unique(out / name)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(info) as src, open(dst, "wb") as fh:
                        shutil.copyfileobj(src, fh, 1 << 20)
                    got.append(dst.name)
        except zipfile.BadZipFile:
            print("  !! file zip hong -> tai lai lan sau")
            zp.unlink(missing_ok=True)
            continue
        zp.unlink(missing_ok=True)                         # xoa zip sau khi giai nen
        vids = [g for g in got if g.lower().endswith(".mp4")]
        print(f"     -> {len(vids)} video: " + ", ".join(vids))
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
    args = ap.parse_args(argv)

    if not shutil.which("gh"):
        print("Chua cai GitHub CLI. Cai:  winget install GitHub.cli   roi chay:  gh auth login")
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

    print(f"Luu vao: {out}")
    total = 0
    for rid in ids:
        print(f"Run {rid}:")
        try:
            total += download_run(args.repo, rid, out, state, args.plan)
        except RuntimeError as e:
            print(f"  !! loi: {e}")
        state_file.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nXong: {total} video moi trong {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
