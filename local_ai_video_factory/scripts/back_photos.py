"""Chi xuat ANH POSE LUNG (quay lung khoe co lung) tu video live tap gym - dung cho workflow back-photos.

Khong cat clip, khong edit video: quet THANG toan bo video goc (2 frame/giay) bang YOLO pose:
  1. Frame QUAY LUNG + DUNG: khong thay mui/mat, vai trai-phai dao cho tren anh (quay lung thi vai trai
     cua nguoi nam ben trai anh), hong o duoi vai (dung thang, loai hit dat / nam sap), nguoi du to.
  2. Cham diem: du khop (vai, khuyu, hong ro), tay gio cao / dang rong (khoe lung), dung yen, to.
  3. Gom thanh cac khoanh khac cach nhau >= 3s, lay khoanh khac tot nhat; tai moi khoanh khac doc lai
     frame goc do phan giai day du quanh do, chon frame NET nhat, kiem tra lai van quay lung.
  4. Lam net 4 buoc (src/photo_enhance.py): ghep 5 frame, khu nhieu, Real-ESRGAN, tuong phan nhe.

Dau ra: <out>/anh_lung/<ten video>_lung_01.jpg ...

  python back_photos.py --link <link Drive / duong dan> --out out --images 10
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent          # local_ai_video_factory/
REPO = ROOT.parent                                      # goc repo gympose
for p in (str(ROOT), str(REPO), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

VEXT = (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi", ".flv")
SCAN_W = 360                    # quet o do rong nay (giu ti le) - YOLO imgsz 384
GAP = 3.0                       # 2 khoanh khac cach nhau < GAP giay -> cung 1 khoanh khac


def log(msg: str) -> None:
    print(msg, flush=True)


# ------------------------------------------------------------------ nhan dien quay lung
def back_score(kp: np.ndarray, frame_w: float) -> tuple[float, dict] | None:
    """kp (17,3) [x,y,conf] -> (diem, chi tiet) neu la frame QUAY LUNG + DUNG, nguoc lai None."""
    if kp is None or kp[5, 2] < 0.5 or kp[6, 2] < 0.5:
        return None
    sw = float(np.linalg.norm(kp[5, :2] - kp[6, :2]))
    if sw < 1:
        return None
    face = float(kp[[0, 1, 2], 2].max())                # mui, 2 mat
    swap = float(kp[6, 0] - kp[5, 0]) / sw              # > 0: vai phai cua nguoi o ben phai anh -> quay lung
    if face >= 0.3 or swap <= 0.3:
        return None
    if kp[11, 2] < 0.4 or kp[12, 2] < 0.4:              # khong thay hong -> khong biet dung hay nam
        return None
    sho_y, hip_y = (kp[5, 1] + kp[6, 1]) / 2, (kp[11, 1] + kp[12, 1]) / 2
    drop = (hip_y - sho_y) / sw                         # dung thang: hong thap hon vai >= 1 be rong vai
    lean = abs((kp[11, 0] + kp[12, 0]) / 2 - (kp[5, 0] + kp[6, 0]) / 2) / max(hip_y - sho_y, 1)
    size = sw / frame_w
    if drop < 1.0 or lean > 0.5 or size < 0.2:
        return None
    arms = 0                                            # tay gio cao (double biceps) / dang rong (lat spread)
    for e, s, side in ((7, 5, -1), (8, 6, 1)):
        if kp[e, 2] < 0.5:
            continue
        up = (kp[s, 1] - kp[e, 1]) / sw                 # > 0: khuyu cao hon vai
        out = side * (kp[e, 0] - kp[s, 0]) / sw         # > 0: khuyu ra ngoai vai
        arms += up > -0.15 or out > 0.35
    conf = float(np.mean(kp[[5, 6, 7, 8, 11, 12], 2]))
    score = (0.35 * conf + 0.25 * min(size / 0.35, 1.0) + 0.25 * arms / 2 + 0.15 * min(swap, 1.0))
    return score, {"arms": int(arms), "size": round(size, 3), "swap": round(swap, 2), "conf": round(conf, 2)}


def _probe(src: str) -> tuple[int, int, float, float]:
    import cv2
    cap = cv2.VideoCapture(src)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return w, h, fps, n / fps if fps else 0.0


def scan(src: str, model, fps: float = 2.0, batch: int = 32) -> list[dict]:
    """Quet ca video (doc luong, khong giu frame) -> cac frame quay lung + dung: [{t, score, kp, ...}]."""
    from gympose import pose_features as pf
    w, h, _, dur = _probe(src)
    if w <= 0 or h <= 0:
        return []
    W = SCAN_W
    H = int(round(h * W / w / 2)) * 2
    P = subprocess.Popen(["ffmpeg", "-v", "error", "-i", src, "-vf", f"fps={fps},scale={W}:{H}", "-an",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    out, buf, i, t0, prev = [], [], 0, time.time(), {}
    size = W * H * 3

    def run(frames, start):
        for k, r in enumerate(model.predict(frames, imgsz=384, verbose=False)):
            kp = pf._primary_person(r)
            j = start + k
            res = back_score(kp, W) if kp is not None else None
            if kp is not None:
                prev[j] = kp
            if res is None:
                continue
            sc, info = res
            # dung yen: keypoint lech it so voi mau truoc (0.5s)
            p = prev.get(j - 1)
            if p is not None:
                sw = max(float(np.linalg.norm(kp[5, :2] - kp[6, :2])), 1.0)
                ok = (kp[:, 2] > 0.5) & (p[:, 2] > 0.5)
                mv = float(np.mean(np.linalg.norm(kp[ok, :2] - p[ok, :2], axis=1)) / sw) if ok.sum() >= 6 else 1.0
                if mv >= 0.2 and not info["arms"]:
                    continue                            # dang di lai / tap (khong khoe tay) -> bo
                sc *= 1.0 if mv < 0.08 else 0.8 if mv < 0.2 else 0.6
                info["move"] = round(mv, 3)
            out.append({"t": j / fps, "score": round(sc, 4), "kp": kp * [w / W, h / H, 1], **info})
        for old in [x for x in prev if x < start - 2]:
            prev.pop(old)

    while True:
        b = P.stdout.read(size)
        if len(b) < size:
            break
        buf.append(np.frombuffer(b, np.uint8).reshape(H, W, 3))
        i += 1
        if len(buf) == batch:
            run(buf, i - batch)
            buf = []
        if i % 2000 == 0:
            log(f"    quet {i / fps / 60:.0f}/{dur / 60:.0f} phut video, {len(out)} frame quay lung, "
                f"{time.time() - t0:.0f}s")
    if buf:
        run(buf, i - len(buf))
    P.wait()
    log(f"    quet xong {i} frame ({i / fps / 60:.1f} phut) trong {time.time() - t0:.0f}s: {len(out)} frame quay lung")
    return out


def moments(cands: list[dict], gap: float = GAP) -> list[dict]:
    """Gom frame lien tiep (cach nhau < gap) thanh 1 khoanh khac, giu frame diem cao nhat. Xep tot -> xau."""
    best, cur, last = [], None, -1e9
    for c in sorted(cands, key=lambda x: x["t"]):
        if c["t"] - last >= gap:
            if cur:
                best.append(cur)
            cur = c
        elif c["score"] > cur["score"]:
            cur = c
        last = c["t"]
    if cur:
        best.append(cur)
    return sorted(best, key=lambda x: -x["score"])


def _pose_vec(kp) -> np.ndarray | None:
    sw = max(float(np.linalg.norm(kp[5, :2] - kp[6, :2])), 1.0)
    c = (kp[5, :2] + kp[6, :2]) / 2
    z = (kp[:, :2] - c) / sw
    z[kp[:, 2] < 0.5] = np.nan
    return z


def same_pose(a, b, thr: float = 0.15) -> bool:
    d = np.abs(_pose_vec(a) - _pose_vec(b))
    return np.isfinite(d).sum() >= 10 and float(np.nanmean(d)) < thr


# ------------------------------------------------------------------ chon frame net + luu anh
def _sharp(img, kp) -> float:
    import cv2
    xs, ys = kp[[5, 6, 11, 12], 0], kp[[5, 6, 11, 12], 1]
    h, w = img.shape[:2]
    pad = 0.15 * (xs.max() - xs.min() + 1)
    x0, x1 = int(max(0, xs.min() - pad)), int(min(w, xs.max() + pad))
    y0, y1 = int(max(0, ys.min() - pad)), int(min(h, ys.max() + pad))
    roi = img[y0:y1, x0:x1] if x1 - x0 > 20 and y1 - y0 > 20 else img
    return float(cv2.Laplacian(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


_FACE = None


def front_face(img, kp) -> bool:
    """Co mat NHIN THANG trong vung dau (tren vai) khong - bat loi YOLO nham huong."""
    import cv2
    global _FACE
    if _FACE is None:
        try:                              # ban OpenCV trong Docker image thieu objdetect -> bo qua buoc nay
            _FACE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            if _FACE.empty():
                raise RuntimeError("khong doc duoc haarcascade")
        except (AttributeError, RuntimeError, cv2.error) as e:
            _FACE = False
            print(f"  !! khong co bo do mat Haar ({e}) -> bo qua kiem tra mat nhin thang", flush=True)
    if _FACE is False:
        return False
    sw = max(float(np.linalg.norm(kp[5, :2] - kp[6, :2])), 1.0)
    cx, top = (kp[5, 0] + kp[6, 0]) / 2, min(kp[5, 1], kp[6, 1])
    h, w = img.shape[:2]
    x0, x1 = int(max(0, cx - sw)), int(min(w, cx + sw))
    y0, y1 = int(max(0, top - 1.4 * sw)), int(max(0, top))
    if x1 - x0 < 24 or y1 - y0 < 24:
        return False
    g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    k = 200 / max(g.shape)
    g = cv2.resize(g, None, fx=k, fy=k) if k < 1 else g
    return len(_FACE.detectMultiScale(g, 1.1, 5, minSize=(int(0.15 * g.shape[1]),) * 2)) > 0


def refine(src: str, m: dict, model, span: float = 0.4) -> dict | None:
    """Doc frame goc quanh khoanh khac, chon frame net nhat van quay lung. -> {t, img, kp, sharp} / None."""
    from gympose import pose_features as pf
    from src import photo_enhance as pe
    from src.skin import is_shirt
    w, h, fps = pe.video_info(src)
    t0 = max(0.0, m["t"] - span)
    frames = pe.read_frames(src, t0, int(round(2 * span * fps)) + 1, (w, h))
    best = None
    for s0 in range(0, len(frames), 8):
        for k, (f, r) in enumerate(zip(frames[s0:s0 + 8], model.predict(frames[s0:s0 + 8], imgsz=640,
                                                                          verbose=False)), s0):
            kp = pf._primary_person(r)
            if kp is None or back_score(kp, f.shape[1]) is None or front_face(f, kp) or is_shirt(f, kp):
                continue                                    # khong quay lung / thay mat / mac ao
            s = _sharp(f, kp)
            if best is None or s > best["sharp"]:
                best = {"t": t0 + k / fps, "img": f, "kp": kp, "sharp": s}
    return best


def save(src: str, picks: list[dict], dest: Path, stem: str) -> list[Path]:
    from src import photo_enhance as pe
    dest.mkdir(parents=True, exist_ok=True)
    got = []
    for i, p in enumerate(picks, 1):
        img = p["img"]
        h, w = img.shape[:2]
        tw, th = (1920, 1080) if w > h else (1080, 1920)
        c, others = pe.read_burst(src, p["t"], 2)
        if c is None or c.shape != img.shape or not pe.same_frame(c, img):
            c, others = img, []
        out, info = pe.enhance(c, others, tw, th)
        jpg = dest / f"{stem}_lung_{i:02d}.jpg"
        pe.write_jpg(jpg, out)
        log(f"    {jpg.name}: giay {p['t']:.1f}, diem {p['score']:.2f}, tay {p['arms']}/2, {info}")
        got.append(jpg)
    return got


def process(src: Path, out: Path, n: int, scan_fps: float, min_score: float = 0.6) -> list[Path]:
    from gympose import pose_features as pf
    model = pf.get_model()
    log(f"== {src.name} ({src.stat().st_size / 1e6:.0f} MB)")
    cands = scan(str(src), model, scan_fps)
    ms = [m for m in moments(cands) if m["score"] >= min_score]   # diem thap: dang tap / di lai / mac ao
    log(f"  {len(ms)} khoanh khac quay lung (dung) -> kiem tra {min(len(ms), n * 3)} khoanh khac tot nhat")
    picks = []
    for m in ms[: n * 3]:
        r = refine(str(src), m, model)
        if r is None:
            continue
        r.update(score=m["score"], arms=m["arms"])
        if any(same_pose(r["kp"], p["kp"]) and abs(r["t"] - p["t"]) < 60 for p in picks):
            continue                                    # cung tu the, gan nhau -> bo
        picks.append(r)
    if picks:                                           # diem cuoi = tu the (score) x do net (chuan hoa)
        s = np.log1p([p["sharp"] for p in picks])
        lo, hi = float(np.min(s)), float(np.max(s))
        for p, v in zip(picks, s):
            p["final"] = p["score"] * (0.6 + 0.4 * ((v - lo) / (hi - lo) if hi > lo else 1.0))
        picks = sorted(picks, key=lambda p: -p["final"])[:n]
    if not picks:
        log("  !! khong tim thay pose lung (dung, quay lung, thay ro vai + hong) trong video nay")
        return []
    return save(str(src), picks, out / "anh_lung", src.stem)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--link", required=True, help="link Drive (file / thu muc) hoac duong dan tren may")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="work")
    ap.add_argument("--images", type=int, default=10, help="toi da so anh pose lung cho MOI video goc")
    ap.add_argument("--scan-fps", type=float, default=2.0, help="so frame/giay khi quet tim pose lung")
    ap.add_argument("--min-score", type=float, default=0.6, help="diem toi thieu cua khoanh khac (0-1)")
    args = ap.parse_args(argv)
    from gha_job import download
    work, out = Path(args.work).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    log("== Tai video ==")
    raws = [p for p in download(args.link, work / "raw") if p.suffix.lower() in VEXT]
    log(f"{len(raws)} video: {[p.name for p in raws][:30]}")
    if not raws:
        raise SystemExit("Link khong co video nao")
    res = {}
    for p in raws:
        res[p.name] = [x.name for x in process(p, out, args.images, args.scan_fps, args.min_score)]
    n = sum(len(v) for v in res.values())
    (out / "anh_lung.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    gs = os.environ.get("GITHUB_STEP_SUMMARY")
    if gs:
        with open(gs, "a", encoding="utf-8") as fh:
            fh.write(f"### Job {os.environ.get('JOB_INDEX', '')}: {n} anh pose lung\n\n")
            for k, v in res.items():
                fh.write(f"- `{k}`: {len(v)} anh\n")
    if n == 0:
        print("::warning::Khong tim thay pose lung nao trong video nay")
    log(f"== Xong: {n} anh pose lung -> {out / 'anh_lung'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
