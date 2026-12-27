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


def _cookie_file() -> str | None:
    """Cookie Drive (dinh dang Netscape) tu bien moi truong GDRIVE_COOKIES -> file tam (khong in ra log)."""
    txt = os.environ.get("GDRIVE_COOKIES", "").strip()
    if not txt:
        return None
    p = Path.home() / ".cache" / "gdown" / "cookies_ci.txt"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt + "\n", encoding="utf-8")
        os.chmod(p, 0o600)
    return str(p)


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
        ck = _cookie_file()
        use_ck = False                                  # tai an danh truoc; Drive chan -> dung cookie dang nhap
        for i in range(1, 6):
            kw = dict(use_cookies=use_ck, cookies_file=ck if use_ck else None)
            try:
                if is_folder:
                    got = _call(gdown.download_folder, id=fid, output=str(dest), quiet=False,
                                remaining_ok=True, resume=True, **kw)
                else:
                    got = _call(gdown.download, id=fid, output=str(dest) + os.sep, quiet=False, resume=True, **kw)
                if not got:
                    raise RuntimeError("gdown khong tai duoc file nao")
                break
            except Exception as e:  # noqa: BLE001
                quota = "Too many users" in str(e)
                log(f"gdown loi lan {i}{' (cookie)' if use_ck else ''}: {type(e).__name__}: {str(e)[:160]}")
                if quota and ck and not use_ck:
                    log("  Drive chan tai an danh -> tai bang cookie dang nhap (secret GDRIVE_COOKIES)")
                    use_ck = True
                    continue
                if i == 5:
                    raise SystemExit("Tai that bai - link phai de quyen 'Bat ky ai co duong lien ket'"
                                     + ("" if ck else " (Drive chan: them secret GDRIVE_COOKIES)")) from e
                time.sleep(60 * i if quota else 10 * i)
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
        try:
            tl = json.loads((seg / "timeline.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            tl = []
        for lab in labels:
            for c in sorted((seg / lab).glob("*.mp4")):
                shutil.move(str(c), inp / c.name)       # ten clip da co ten video + so doan
                CLIP_LABEL[c.name] = lab
                m = re.search(r"__(\d{3})_\d+-\d+s_conf", c.name)
                if m and int(m.group(1)) < len(tl):     # clip cat tu giay start_sec cua video goc
                    CLIP_SRC[c.name] = (str(p), float(tl[int(m.group(1))]["start_sec"]))
                n += 1
    shutil.rmtree(stage, ignore_errors=True)
    return n


def drop_shirt_clips(inp: Path, work: Path) -> int:
    """Clip POSE ma nguoi MAC AO (trung vi ti le da than < SKIN_MIN) -> bo khoi inp (chuyen vao
    work/clip_mac_ao). Clip TAP giu nguyen. Tra so clip da bo."""
    try:
        if str(REPO) not in sys.path:
            sys.path.insert(0, str(REPO))
        from gympose import pose_features as pf
        from src.skin import SKIN_MIN, clip_skin
        model = pf.get_model()
    except Exception as e:                              # noqa: BLE001
        log(f"  (loc ao: khong dung duoc ({e}) -> giu het clip)")
        return 0
    bad = work / "clip_mac_ao"
    n = 0
    for name, lab in sorted(CLIP_LABEL.items()):
        c = inp / name
        if lab != "POSE" or not c.exists():
            continue
        v = clip_skin(str(c), model)
        if v is not None and v < SKIN_MIN:
            bad.mkdir(parents=True, exist_ok=True)
            shutil.move(str(c), bad / name)
            del CLIP_LABEL[name]
            n += 1
            log(f"  bo clip mac ao: {name} (da than {v:.2f})")
    return n


CLIP_LABEL: dict[str, str] = {}      # ten clip -> nhan gympose (POSE/TAP), de chon anh tu clip POSE
CLIP_SRC: dict[str, tuple[str, float]] = {}   # ten clip -> (video goc, giay bat dau) -> doc frame goc lam anh
COVER: dict[str, dict] = {}          # ten video thanh pham -> anh so 1 (clip, giay) -> dua len dau video


def _read_range(src: str, start: float, end: float, max_frames: int = 60):
    """Doc frame goc (do phan giai day du) trong [start, end] cua clip, lay thua deu."""
    import cv2
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = max(1, int((end - start) * fps))
    step = max(1, total // max_frames)
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    frames, i = [], 0
    while i < total:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            frames.append(f)
        i += 1
    cap.release()
    return frames, fps / step


def _score_pool(segs: list[tuple[str, float, float, bool]]) -> list[tuple[dict, object]]:
    """Cham diem frame cua cac doan (src, start, end, la_POSE) bang gympose.pick_photos.
    Giu toi da 3 frame tot nhat/doan, roi cham lai TOAN CUC (net + dung yen so sanh giua
    cac doan). Tra [(row, frame)] da sap xep tot -> xau; row["clip"] = chi so doan."""
    import numpy as np
    from gympose import pick_photos as pp
    from src.skin import is_shirt
    pool, n_shirt = [], 0
    for ci, (src, a, b, is_pose) in enumerate(segs):
        frames, fps = _read_range(src, a, b)
        ranked, _m = pp.rank(pp.measure_frames(frames, fps), len(frames), muc="bat_ky")
        for r in ranked:                                # uu tien tay sau dau ngay trong doan
            r["arms_up"] = _arms_up(r.get("kp"))
            r["total"] *= ARMS_BOOST[r["arms_up"]]
        ranked.sort(key=lambda r: -r["total"])
        for r in pp.select(ranked, 3, 0.5):
            r["clip"], r["pose"] = ci, is_pose
            r["src"], r["t"] = src, a + r["idx"] / fps  # giay cua frame trong clip
            kp = r.get("kp")
            if kp is not None and kp[5, 2] >= 0.5 and kp[6, 2] >= 0.5 and frames[r["idx"]].shape[1]:
                r["subject_x"] = float((kp[5, 0] + kp[6, 0]) / 2 / frames[r["idx"]].shape[1])
            kp = r.pop("kp", None)
            if is_shirt(frames[r["idx"]], kp):         # mac ao -> pose khong thay co -> bo
                n_shirt += 1
                continue
            r["kpn"], r["hand_face"] = _pose_shape(kp)
            pool.append((r, frames[r["idx"]]))
        del frames
    if n_shirt:
        log(f"    (bo {n_shirt} frame mac ao)")
    if not pool:
        return []

    def n01(x):
        x = np.asarray(x, dtype=float)
        lo, hi = np.nanpercentile(x, 5), np.nanpercentile(x, 95)
        return np.clip((x - lo) / max(hi - lo, 1e-9), 0, 1)
    rows = [r for r, _ in pool]
    sharp = n01(np.log1p([r["sharp_raw"] for r in rows]))
    mot = np.asarray([r.get("motion_raw", np.nan) for r in rows], dtype=float)
    mot = np.where(np.isnan(mot), np.nanmedian(mot) if np.isfinite(mot).any() else 0, mot)
    still = 1 - n01(mot)
    for r, a, b in zip(rows, sharp, still):
        g = (0.30 * a + 0.25 * r["face"] + 0.15 * r["kp_ok"] + 0.15 * b
             + 0.10 * r["frame"] + 0.05 * r["expo"])
        if r["face"] < 0.5:
            g *= 0.5                                    # quay lung / khong thay mat
        up = r.get("arms_up", 0)
        g *= ARMS_BOOST[up]                             # tay sau dau / gong tay -> uu tien
        if not (r.get("vai_khuyu") and (r.get("dung") or up) and r.get("du_to")):
            g *= 0.7                                    # nguoi nam / ngoi / qua nho / mat vai
        if b < 0.3:
            g *= 0.6                                    # dang chuyen dong manh -> de nhoe
        if not r["pose"]:
            g *= 0.85
        if r["hand_face"]:
            g *= 0.35                                   # tay che mat / che mieng
        r["g"] = g
    pool.sort(key=lambda x: -x[0]["g"])
    return pool


POSE_DUP = 0.12          # do lech tu the (chuan hoa theo vai) < nguong -> coi la TRUNG tu the


ARMS_BOOST = {0: 1.0, 1: 1.3, 2: 1.6}   # so tay gio cao (khuyu tren vai) -> he so uu tien


def _arms_up(kp) -> int:
    """So tay dang GIO CAO kieu tay sau dau / gong bap tay: khuyu cao hon vai va co tay
    cao hon vai (co tay khuat sau dau thi chi can khuyu). Do tren anh mau: tay sau dau
    khuyu -0.17..-0.63 be rong vai, pose thuong +0.10 tro len."""
    import numpy as np
    if kp is None or kp[5, 2] < 0.5 or kp[6, 2] < 0.5:
        return 0
    sw = max(float(np.linalg.norm(kp[5, :2] - kp[6, :2])), 1.0)
    n = 0
    for w, e, sh in ((9, 7, 5), (10, 8, 6)):
        if kp[e, 2] < 0.5:
            continue
        ey = (kp[e, 1] - kp[sh, 1]) / sw
        if kp[w, 2] >= 0.5:
            n += ey < -0.05 and (kp[w, 1] - kp[sh, 1]) / sw < -0.3
        else:
            n += ey < -0.2
    return int(n)


def _pose_shape(kp):
    """-> (keypoint chuan hoa theo tam + be rong vai, co_tay_che_mat)."""
    import numpy as np
    if kp is None:
        return None, False
    ok = kp[:, 2] >= 0.5
    if not (ok[5] and ok[6]):
        return None, False
    c = (kp[5, :2] + kp[6, :2]) / 2
    sw = max(float(np.linalg.norm(kp[5, :2] - kp[6, :2])), 1.0)
    z = (kp[:, :2] - c) / sw
    z[~ok] = np.nan
    hand = False
    if ok[0]:
        # Tay che mieng/mat: co tay NGAY TRUOC mat (lech ngang < 0.35 vai, duoi mui < 1 vai) va khuyu
        # tay THAP (tay dua tu duoi len). Tay om SAU DAU: co tay o ben tai + khuyu gio cao -> khong tinh.
        for w, e, sh in ((9, 7, 5), (10, 8, 6)):
            if ok[w] and ok[e]:
                dx, dy = (kp[w, 0] - kp[0, 0]) / sw, (kp[w, 1] - kp[0, 1]) / sw
                if abs(dx) < 0.35 and -0.2 < dy < 1.0 and (kp[e, 1] - kp[sh, 1]) / sw > 0.3:
                    hand = True
    return z, hand


def _same_pose(a: dict, b: dict) -> bool:
    import numpy as np
    if a.get("kpn") is None or b.get("kpn") is None:
        return False
    d = np.abs(a["kpn"] - b["kpn"])
    if np.isfinite(d).sum() < 12:
        return False
    return float(np.nanmean(d)) < POSE_DUP


def _distinct(pool, need: int):
    """Frame tot nhat moi clip, xep theo diem, BO frame trung tu the voi frame da chon.
    Thieu thi bu bang frame bi bo (van khac clip)."""
    best, dup, used = [], [], set()
    for x in pool:
        if x[0]["clip"] in used:
            continue
        used.add(x[0]["clip"])
        (dup if any(_same_pose(x[0], y[0]) for y in best) else best).append(x)
    return best + dup[: max(0, need - len(best))]


AI_PROMPT = (
    "This is a frame from a fitness / physique video. Judge it as a THUMBNAIL photo for TikTok/YouTube.\n"
    "Good thumbnail: the person is sharp (no motion blur), face clearly visible and looks good "
    "(eyes open, not mid-word or grimacing), hands NOT covering the face or mouth, a strong flattering "
    "pose that shows the physique (BEST: hands behind the head or flexing biceps with elbows raised), person well framed (not cut off awkwardly).\n"
    "Return JSON: score 0-10 (10 = perfect thumbnail), and true/false flags."
)
AI_SCHEMA = {"type": "object", "properties": {
    "score": {"type": "integer", "minimum": 0, "maximum": 10},
    "face_covered": {"type": "boolean"}, "eyes_closed": {"type": "boolean"},
    "blurry": {"type": "boolean"}, "awkward_pose": {"type": "boolean"},
    "reason": {"type": "string"}},
    "required": ["score", "face_covered", "eyes_closed", "blurry", "awkward_pose", "reason"]}
AI_CLIENT = None         # OllamaClient khi --ai anh / ollama


def _ai_rerank(cands):
    """Lop 2: AI local (qwen3-vl qua Ollama) cham tung anh nhu thumbnail -> sap xep lai.
    Anh bi AI danh dau loi (che mat, nham mat, mo) hoac < 4 diem xuong cuoi danh sach."""
    import base64
    import cv2
    if AI_CLIENT is None or not cands:
        return cands
    t0 = time.time()
    for r, img in cands:
        h, w = img.shape[:2]
        k = 768 / max(h, w)
        small = cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else img
        b64 = base64.b64encode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]).decode()
        try:
            d = AI_CLIENT.chat_json([{"role": "user", "content": AI_PROMPT, "images": [b64]}], AI_SCHEMA)
            sc = max(0, min(10, int(d.get("score", 5))))
            bad = bool(d.get("face_covered") or d.get("eyes_closed") or d.get("blurry"))
        except Exception as e:                          # noqa: BLE001
            log(f"    AI loi ({e}) -> giu diem cu")
            d, sc, bad = {}, 5, False
        r["ai"], r["ai_bad"] = sc, bad or sc < 4
        log(f"    AI {sc}/10{' LOAI' if r['ai_bad'] else ''}: {str(d.get('reason', ''))[:90]}")
    gmax = max(r["g"] for r, _ in cands) or 1.0
    for r, _ in cands:
        r["g2"] = 0.5 * r["g"] / gmax + 0.5 * r["ai"] / 10
    log(f"    AI cham {len(cands)} anh trong {time.time() - t0:.0f}s")
    return sorted(cands, key=lambda x: (x[0]["ai_bad"], -x[0]["g2"]))


def _burst(r: dict, img):
    """Frame da chon + 4 frame lien ke, doc tu VIDEO GOC (chua bi nen lai khi cat clip) neu con.
    Frame goc khong khop anh da chon (tua lech) -> doc tu clip."""
    from src import photo_enhance as pe
    src, t = r.get("src"), r.get("t")
    if not src or t is None:
        return img, [], "anh da chon"
    raw = CLIP_SRC.get(Path(src).name)
    if raw and Path(raw[0]).exists():
        c, others = pe.read_burst(raw[0], raw[1] + t, 2)
        if c is not None and c.shape == img.shape and pe.same_frame(c, img):
            return c, others, "video goc"
    c, others = pe.read_burst(src, t, 2)
    if c is not None and c.shape == img.shape and pe.same_frame(c, img):
        return c, others, "clip"
    return img, [], "anh da chon"


def _save_photos(picked, dest: Path, stem: str) -> list[Path]:
    """Luu anh: ghep 5 frame + khu nhieu + Real-ESRGAN (anh nho) + tuong phan/mau/net nhe.
    Loi bat ky buoc nao -> cach cu (phong to + lam net)."""
    import cv2
    from gympose import pick_photos as pp
    dest.mkdir(parents=True, exist_ok=True)
    got = []
    for i, (r, img) in enumerate(picked, 1):
        h, w = img.shape[:2]
        tw, th = (1920, 1080) if w > h else (1080, 1920)
        jpg = dest / f"{stem}_{i:02d}.jpg"
        try:
            from src import photo_enhance as pe
            c, others, where = _burst(r, img)
            out, info = pe.enhance(c, others, tw, th)
            info["nguon"] = where
            pe.write_jpg(jpg, out)
            log(f"    {jpg.name}: {info}")
        except Exception as e:                          # noqa: BLE001
            log(f"    {jpg.name}: lam net loi ({e}) -> cach cu")
            if max(w, h) >= max(tw, th):
                tw = th = 0                             # du lon -> giu nguyen co, chi lam net
            cv2.imwrite(str(jpg), pp.enhance(img, tw, th, sharpen=0.5), [cv2.IMWRITE_JPEG_QUALITY, 95])
        got.append(jpg)
        if i == 1 and r.get("src") and r.get("t") is not None:
            COVER[stem] = {"clip": r["src"], "t": float(r["t"]), "subject_x": r.get("subject_x")}
    return got


def add_covers(vids: list[Path], cfg, work: Path) -> int:
    """Render lai moi video voi doan chua anh so 1 o DAU (frame dau = anh bia Instagram).
    Loi / QC khong dat -> giu video cu. Tra so video da doi."""
    from src import fx_rerender
    from src.cover_intro import add_cover
    from src.utils import ffprobe
    done = 0
    for v in vids:
        cv = COVER.get(v.stem)
        pj = v.with_suffix(".plan.json")
        if not cv or not pj.exists():
            continue
        t0 = time.time()
        try:
            plan = json.loads(pj.read_text(encoding="utf-8"))
            mi = ffprobe(cv["clip"])
            raw = Path(cv["clip"]).name.split("__")[0]
            tpl = next((c for c in plan["clips"] if Path(c["source"]).name.split("__")[0] == raw), None)
            new, note = add_cover(plan, cv["clip"], cv["t"], mi.duration, mi.has_audio, cv.get("subject_x"), tpl)
            from src import edit_planner
            durs = edit_planner.source_durations_from([c["source"] for c in new["clips"]])
            if edit_planner.validate_plan(new, durs):
                new, _ = edit_planner.finalize_plan(new, durs)
            tmp_plan = work / "cover" / pj.name
            tmp_plan.parent.mkdir(parents=True, exist_ok=True)
            tmp_plan.write_text(json.dumps(new, ensure_ascii=False, indent=2), encoding="utf-8")
            rr = fx_rerender.rerender(tmp_plan, cfg, work / "cover_out", work / "cover_tmp", suffix="")
            qc = rr.get("qc") or {}
            if not rr.get("ok") or not qc.get("ok"):
                log(f"  anh bia {v.name}: KHONG doi ({rr.get('error') or qc.get('problems')})")
                continue
            out = Path(rr["out"])
            shutil.copyfile(out, v)                     # ghi de (work va out co the khac o dia)
            shutil.copyfile(out.with_name(out.stem + ".plan.json"), pj)
            out.unlink()
            done += 1
            log(f"  anh bia {v.name}: doan mo dau {note}, render {time.time() - t0:.0f}s")
        except Exception as e:                          # noqa: BLE001
            log(f"  anh bia {v.name}: loi ({type(e).__name__}: {e}) -> giu video cu")
    return done


def _clip_dur(p: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def make_photos(vids: list[Path], inp: Path, n: int) -> dict[Path, list[Path]]:
    """Anh POSE dep + net cho cac video thanh pham.

    Co nhan gympose (da cat): lay tu TOAN BO clip POSE cua video goc (khong chi clip video da
    dung), BO HAN clip TAP; cac ban v1/v2/v3 cung nguon nhan anh tu CAC CLIP KHAC NHAU (chia
    vong tron theo diem). Thieu clip POSE thi ra it anh hon, khong chen anh dang tap.
    Khong co nhan (link la clip ngan san): lay tu cac doan video da dung.
    Khong co gympose/ultralytics: chup rai deu tu video."""
    res: dict[Path, list[Path]] = {}
    if n <= 0 or not vids:
        return res
    try:
        if str(REPO) not in sys.path:
            sys.path.insert(0, str(REPO))
        import cv2  # noqa: F401
        from gympose import pick_photos  # noqa: F401
    except Exception as e:                              # noqa: BLE001
        log(f"  (anh: khong dung duoc gympose ({e}) -> chup rai deu tu video)")
        return {v: snapshots(v, v.parent / "anh" / v.stem, n) for v in vids}

    pose_clips = sorted(inp / k for k, lab in CLIP_LABEL.items() if lab == "POSE" and (inp / k).exists())
    if CLIP_LABEL:
        groups: dict[str, list[Path]] = {}              # nguon goc -> cac clip POSE
        for c in pose_clips:
            groups.setdefault(c.name.split("__")[0], []).append(c)
        by_src: dict[str, list[Path]] = {}              # nguon goc -> cac video thanh pham
        for v in vids:
            try:
                srcs = [Path(c["source"]).name for c in
                        json.loads(v.with_suffix(".plan.json").read_text(encoding="utf-8"))["clips"]]
            except Exception:                           # noqa: BLE001
                srcs = []
            key = next((s.split("__")[0] for s in srcs if s.split("__")[0] in groups), "")
            by_src.setdefault(key, []).append(v)
        for key, vs in by_src.items():
            clips = groups.get(key, [])
            log(f"  anh: {len(clips)} clip POSE cua '{key or '?'}' -> {len(vs)} video x {n} anh")
            pool = _score_pool([(str(c), 0.0, _clip_dur(c), True) for c in clips])
            need = n * len(vs)
            best = _distinct(pool, need)                # 1 frame/clip, bo trung tu the
            best = _ai_rerank(best[: need + 6]) + best[need + 6:]
            vs = sorted(vs, key=lambda p: p.name)
            for k, v in enumerate(vs):                  # chia vong tron: moi ban clip khac nhau
                mine = best[k::len(vs)][:n]
                if len(mine) < n:                       # it clip -> them frame thu 2 cua clip minh
                    own = {x[0]["clip"] for x in mine}
                    mine += [x for x in pool if x[0]["clip"] in own and all(x is not y for y in mine)][: n - len(mine)]
                res[v] = _save_photos(mine, v.parent / "anh" / v.stem, v.stem)
        return res

    for v in vids:                                      # khong co nhan: tu cac doan video da dung
        try:
            clips = json.loads(v.with_suffix(".plan.json").read_text(encoding="utf-8"))["clips"]
        except Exception:                               # noqa: BLE001
            res[v] = snapshots(v, v.parent / "anh" / v.stem, n)
            continue
        seen, segs = set(), []
        for c in clips:
            key = (c["source"], round(float(c["start"]), 1))
            if key not in seen and Path(c["source"]).exists():
                seen.add(key)
                segs.append((c["source"], float(c["start"]), float(c["end"]), False))
        pool = _score_pool(segs)
        picked = _distinct(pool, n)
        picked = (_ai_rerank(picked[: n + 4]) + picked[n + 4:])[:n]
        if len(picked) < n:
            picked += [x for x in pool if all(x is not y for y in picked)][: n - len(picked)]
        res[v] = _save_photos(picked, v.parent / "anh" / v.stem, v.stem) if picked else \
            snapshots(v, v.parent / "anh" / v.stem, n)
    return res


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
    ap.add_argument("--ai", choices=["none", "anh", "caption", "anh+caption", "ollama"], default="caption",
                    help="none = khong AI (nhanh nhat); anh = AI local chi loc ANH thumbnail (+~10-15 ph);"
                         " caption = viet caption TikTok/Shorts/Reels cho moi video (+~8-9 ph/video);"
                         " anh+caption = ca hai; ollama = AI cham ca canh video + loc anh (rat cham tren CPU)")
    ap.add_argument("--fx", action="store_true", help="bat punch zoom + sound effect")
    ap.add_argument("--target-duration", type=float, default=0, help="giay; 0 = theo settings.yaml")
    ap.add_argument("--videos", type=int, default=1, help="so video ra tu MOI file goc (clip khac nhau)")
    ap.add_argument("--images", type=int, default=3, help="so anh chup tu MOI video thanh pham (0 = khong)")
    ap.add_argument("--keep-shirt", action="store_true", help="khong loc clip POSE mac ao")
    ap.add_argument("--keep-clips", action="store_true", help="chep ca clip da cat vao ket qua")
    ap.add_argument("--no-cover", action="store_true",
                    help="khong dua doan chua anh so 1 len dau video (mac dinh co: anh bia Instagram)")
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

    photo_ai = args.ai in ("anh", "anh+caption", "ollama")
    want_cap = "caption" in args.ai
    ai_box: dict = {}
    ai_thread = None
    if photo_ai and args.images > 0 or args.ai == "ollama" or want_cap:
        import threading

        def _prep_ai():                                 # cai Ollama + tai model SONG SONG voi buoc cat
            sys.path.insert(0, str(ROOT))
            from src.config import load_config as _lc
            from src.environment import OllamaServer as _OS, install_ollama as _io
            mc = _lc(None, {})["model"]
            ok = False
            if _io():
                srv = _OS(mc["host"], None, work / "ollama_serve.log")
                ok = srv.start() and srv.pull(mc["name"])
                if ok:
                    ai_box["gpu"] = srv.warmup_and_check_gpu(mc["name"])
                if ok and want_cap:                     # model CHU viet caption (vd qwen3:8b ~5 GB, ~20s)
                    from src.captioner import TEXT_MODEL as _tm
                    ai_box["text_ok"] = srv.pull(_tm)
            ai_box.update(ok=ok, host=mc["host"], name=mc["name"])
        ai_thread = threading.Thread(target=_prep_ai, daemon=True)
        ai_thread.start()
        log("(dang cai Ollama + tai model AI chay nen)")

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
        if n and not args.keep_shirt:
            k = drop_shirt_clips(inp, work)
            log(f"Loc ao: bo {k} clip POSE mac ao")
            if k and not any(inp.glob("*.mp4")):
                print("::warning::Tat ca clip deu la POSE mac ao -> khong con clip de dung video", flush=True)
        if not n:
            log("!! Khong cat duoc clip nao -> edit thang tu video goc")
            for p in raws:
                shutil.move(str(p), inp / p.name)
        if args.keep_clips:
            shutil.copytree(inp, out / "clips", dirs_exist_ok=True)
    # video goc giu lai toi khi xong anh: anh doc frame goc (chua bi nen lai khi cat clip)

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
    if args.ai != "ollama":
        cfg["model"]["provider"] = "none"
    elif ai_thread is not None:
        log("Doi Ollama san sang (AI cham canh) ...")
        ai_thread.join()
        LOG.info("Ollama: %s", ai_box)
    log("== Edit video ==")
    pipe = Pipeline(cfg, prof)
    if args.ai != "ollama":
        pipe.client = None
    try:
        res = pipe.run()
    finally:
        pipe.close()
    vids = sorted(out.glob("*.mp4"))
    summary = res.get("summary", {})
    log(json.dumps(summary, ensure_ascii=False, default=str))
    log(f"== Xong: {len(vids)} video -> {out}")
    global AI_CLIENT
    if ai_thread is not None and vids and args.images > 0 and photo_ai:
        t0 = time.time()
        ai_thread.join()
        if ai_box.get("ok"):
            from src.ai_analyzer import OllamaClient
            AI_CLIENT = OllamaClient(ai_box["host"], ai_box["name"], timeout=300, max_tokens=200)
            log(f"== AI loc anh: {ai_box['name']} (doi {time.time() - t0:.0f}s) ==")
        else:
            log("!! Ollama khong san sang -> chi loc anh bang luat")
    photos = make_photos(vids, inp, args.images)
    if vids and COVER and not args.no_cover:
        log("== Dua doan anh bia len dau video ==")
        log(f"  {add_covers(vids, cfg, work)}/{len(vids)} video da doi")
    shutil.rmtree(raw_dir, ignore_errors=True)
    caps: dict = {}
    if want_cap and vids:
        t0 = time.time()
        ai_thread.join()
        if ai_box.get("ok") and ai_box.get("text_ok"):
            from src.captioner import TEXT_MODEL, VISION_MODEL, caption_videos
            log(f"== Viet caption: xem anh {VISION_MODEL} -> viet {TEXT_MODEL} (doi model {time.time() - t0:.0f}s) ==")
            try:
                caps = caption_videos(vids, ai_box["host"], log=log)
            except Exception as e:  # noqa: BLE001 - caption hong KHONG lam hong job
                log(f"!! caption loi: {e!r}")
            nfix = sum(bool(r.get("issues")) for r in caps.values())
            log(f"  {len(caps)}/{len(vids)} video co caption ({nfix} can sua) trong {time.time() - t0:.0f}s")
            if len(caps) < len(vids):
                print(f"::warning::Chi {len(caps)}/{len(vids)} video co caption", flush=True)
        else:
            print("::warning::Ollama / model caption khong san sang -> bo qua caption", flush=True)
    nimg = sum(len(x) for x in photos.values())
    for v in vids:
        log(f"  {v.name}  {v.stat().st_size / 1e6:.1f} MB, {len(photos.get(v, []))} anh")
    gs = os.environ.get("GITHUB_STEP_SUMMARY")
    if gs:
        with open(gs, "a", encoding="utf-8") as fh:
            fh.write(f"### Job {os.environ.get('JOB_INDEX', '')}: {len(vids)} video, {nimg} anh"
                     + (f", {len(caps)} caption" if want_cap else "") + "\n\n")
            for v in vids:
                fh.write(f"- `{v.name}` ({v.stat().st_size / 1e6:.1f} MB)\n")
                c = (caps.get(v) or {}).get("captions") or {}
                if c.get("tiktok"):
                    fh.write(f"  - TikTok: {c['tiktok'].get('caption', '')}"
                             + (" **(can sua)**" if caps[v].get("issues") else "") + "\n")
            fh.write("\n")
    return 0 if vids else 1


if __name__ == "__main__":
    sys.exit(main())
