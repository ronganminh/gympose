"""
Cat 1 video dai thanh cac doan theo nhan (NGHI/POSE/TAP) bang ffmpeg,
luu vao 3 folder con de kiem tra thu cong.

Khac infer.py: dung streaming keypoint (khong ngon RAM), va cat video goc
thay vi ve overlay -> hop voi video dai 640x1280 ~38 phut.

Chay:
  python -m gympose.segment_video --video "TK_tuanteps_2026.06.24_20-32-04.mp4"
  python -m gympose.segment_video --dir "videos_input"                  (xu ly CA folder)
  python -m gympose.segment_video --dir "videos_input" --workers 3      (song song 3 video)
  python -m gympose.segment_video --dir "videos_input" --batch 64 --quiet
  python -m gympose.segment_video --dir "videos_input" --out "/content/drive/MyDrive/ket_qua"
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd

from . import config as C
from . import pose_features as pf
from .infer import (COLORS, label_per_frame, load_model, predict_windows,
                    smooth_and_segment)

warnings.filterwarnings("ignore")           # bo warning sklearn/ultralytics cho gon log
os.environ.setdefault("YOLO_VERBOSE", "False")


def cut_segment(src: Path, start: float, end: float, dst: Path, audio: bool = True,
                preset: str = "veryfast"):
    """Cat [start,end] (giay) tu src -> dst, re-encode de cat chinh xac bien.

    audio=True: giu tieng (de dang video). Re-encode AAC chu KHONG '-c:a copy',
    vi -ss cat giua khung audio nen copy hay lech tieng o dau doan.
    Video khong co san audio thi ffmpeg tu bo qua, khong loi."""
    dur = max(0.1, end - start)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{dur:.3f}",
        "-c:v", "libx264", "-preset", preset, "-crf", "23",
    ]
    cmd += ["-c:a", "aac", "-b:a", "128k"] if audio else ["-an"]
    cmd.append(str(dst))
    subprocess.run(cmd, check=True)


def process_one(src, pipeline, feat_cols, args):
    """Xu ly 1 video -> timeline + cat segment. Tra dict thong ke."""
    quiet = getattr(args, "quiet", False)
    batch = getattr(args, "batch", 32)

    # copy ra local neu doc truc tiep that bai (vd file tren Google Drive mount)
    local, is_temp = pf.stage_local(src)
    try:
        kp_all, fps = pf.extract_keypoints_streaming(
            local, max_frames=args.max_frames, batch=batch,
            log_every=(0 if quiet else 4000))

        preds = predict_windows(kp_all, fps, pipeline, feat_cols)
        min_seg = getattr(args, "min_seg", None)
        segments = smooth_and_segment(preds, fps, min_seg_sec=min_seg)
        if min_seg:   # loc chac chan: bo moi doan ngan hon nguong (ke ca doan dau)
            segments = [s for s in segments if s["end_sec"] - s["start_sec"] >= min_seg]

        # detect_rate cho TUNG doan = ti le frame ma normalized_keypoints doc duoc.
        # Doan co detect_rate thap nghia la may KHONG NHIN THAY nguoi (thuong do khung
        # hinh cat mat hong), model du doan tren vector toan 0 va tra NGHI voi conf
        # ~0.855. Nhung doan do KHONG duoc dung lam data train.
        _, ok_mask = pf._normalized_series(kp_all)
        for s in segments:
            a = int(max(0, s["start_sec"] * fps))
            b = int(min(len(ok_mask), s["end_sec"] * fps))
            s["detect_rate"] = round(float(np.mean(ok_mask[a:b])), 3) if b > a else 0.0

        # --- thu muc dau ra (dat ten theo file GOC) ---
        out_base = Path(args.out) if getattr(args, "out", None) else C.OUTPUTS_DIR
        out_root = out_base / f"segments_{src.stem}"
        # xoa ket qua cu cua video nay (tranh tich luy clip trung khi chay lai)
        if out_root.exists():
            shutil.rmtree(out_root, ignore_errors=True)
        for lab in C.OUTPUT_LABELS:
            (out_root / lab).mkdir(parents=True, exist_ok=True)

        marker = out_root / ".cutting"           # con file nay = cat dang do -> resume se lam lai video
        marker.write_text("1")
        pd.DataFrame(segments).to_csv(out_root / "timeline.csv", index=False)
        (out_root / "timeline.json").write_text(
            json.dumps(segments, indent=2, ensure_ascii=False), encoding="utf-8")

        by_label = {l: 0 for l in C.OUTPUT_LABELS}
        for s in segments:
            by_label[s["label"]] += 1

        # --- cat video (tu ban local) ---
        # Ten clip PHAI chua ten video GOC: build_dataset.source_group() lay 'TK_...' tu
        # ten file de nhom clip cung nguon. Thieu no thi moi clip thanh 1 group rieng ->
        # clip cung video roi vao cac fold khac nhau -> ro ri du lieu, diem CV bi thoi len.
        stem = src.stem[:60]                     # chan ten qua dai (gioi han duong dan)
        want = set(args.labels.split(",")) if getattr(args, "labels", None) else None
        if not args.no_cut:
            n_cut = sum(1 for s in segments if want is None or s["label"] in want)
            if not quiet or want:
                print(f"   cat {n_cut}/{len(segments)} doan"
                      + (f" (chi {','.join(sorted(want))})" if want else ""), flush=True)
            for i, s in enumerate(segments):
                if want is not None and s["label"] not in want:
                    continue                     # timeline van du nhan; chi bo cat clip khong dung
                # det<x> = detect_rate: clip co det thap la clip MU (may khong thay
                # nguoi) -> loc bo truoc khi dua vao data train.
                name = (f"{stem}__{i:03d}_{s['start_sec']:.0f}-{s['end_sec']:.0f}s"
                        f"_conf{s['confidence']:.2f}_det{s['detect_rate']:.2f}.mp4")
                dst = out_root / s["label"] / name
                try:
                    cut_segment(local, s["start_sec"], s["end_sec"], dst,
                                audio=not getattr(args, "no_audio", False),
                                preset=getattr(args, "cut_preset", "veryfast"))
                except subprocess.CalledProcessError as e:
                    print(f"   loi cat doan {i} ({s['label']}): {e}", flush=True)
        marker.unlink(missing_ok=True)
    finally:
        if is_temp:
            try:
                os.remove(local)
            except OSError:
                pass

    warn = "  [!] 0 frame doc duoc - kiem tra video/duong dan" if len(kp_all) == 0 else ""
    det = float(np.mean([s["detect_rate"] for s in segments])) if segments else 0.0
    blind = sum(1 for s in segments if s["detect_rate"] < 0.3)
    stat = {"video": src.name, "n_frames": len(kp_all), "n_seg": len(segments),
            "detect_rate": round(det, 3), "n_blind": blind,
            **{l: by_label[l] for l in C.OUTPUT_LABELS}}
    print(f"[XONG] {src.name}: {len(kp_all)} frame, {len(segments)} doan | " +
          " ".join(f"{l} {by_label[l]}" for l in C.OUTPUT_LABELS) +
          f" | detect_rate {det:.2f}" +
          (f"  [!] {blind} doan MU (det<0.3) - dung dua vao data train" if blind else "")
          + warn, flush=True)
    return stat


def _draw_frame(frame, kp, label_conf, thick, radius, fscale):
    """Ve khung xuong + nhan + % len 1 frame (kich thuoc net theo do phan giai)."""
    if kp is not None and kp[:, 2].max() > C.KP_CONF_MIN:
        for a, b in C.SKELETON:
            if kp[a, 2] >= C.KP_CONF_MIN and kp[b, 2] >= C.KP_CONF_MIN:
                cv2.line(frame, (int(kp[a, 0]), int(kp[a, 1])),
                         (int(kp[b, 0]), int(kp[b, 1])), (0, 255, 0), thick, cv2.LINE_AA)
        for i in range(17):
            if kp[i, 2] >= C.KP_CONF_MIN:
                cv2.circle(frame, (int(kp[i, 0]), int(kp[i, 1])), radius, (0, 200, 255), -1)
    if label_conf is not None:
        lab, cf = label_conf
        color = COLORS.get(lab, (255, 255, 255))
        txt = f"{lab} {cf * 100:.0f}%"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(txt, font, fscale, thick)
        pad = int(12 * fscale)
        cv2.rectangle(frame, (0, 0), (tw + 2 * pad, th + 2 * pad), color, -1)
        cv2.putText(frame, txt, (pad, th + pad), font, fscale, (0, 0, 0), thick, cv2.LINE_AA)
    return frame


def annotate_one(src, pipeline, feat_cols, args):
    """Xuat 1 video MOI co ve khung xuong + nhan du doan + % (streaming 2 luot)."""
    quiet = getattr(args, "quiet", False)
    batch = getattr(args, "batch", 32)
    out_base = Path(args.out) if getattr(args, "out", None) else C.OUTPUTS_DIR
    out_base.mkdir(parents=True, exist_ok=True)
    out_path = out_base / f"{src.stem}_annotated.mp4"

    local, is_temp = pf.stage_local(src)
    try:
        # --- luot 1: keypoint -> du doan -> nhan moi frame ---
        kp_all, fps = pf.extract_keypoints_streaming(
            local, max_frames=args.max_frames, batch=batch,
            log_every=(0 if quiet else 4000))
        preds = predict_windows(kp_all, fps, pipeline, feat_cols)
        segments = smooth_and_segment(preds, fps, min_seg_sec=getattr(args, "min_seg", None))
        per_frame = label_per_frame(segments, len(kp_all), fps)

        # --- luot 2: doc lai frame, ve overlay, ghi video ---
        cap = cv2.VideoCapture(str(local))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # giam do phan giai output cho nhe (cap chieu cao)
        max_h = getattr(args, "annot_max_h", 1080) or h
        scale = min(1.0, max_h / h) if h > 0 else 1.0
        out_w, out_h = round(w * scale), round(h * scale)
        # ve tren frame GOC (keypoint theo toa do goc) roi resize xuong -> net & nhe
        thick = max(2, round(h / 500))
        radius = max(2, round(h / 350))
        fscale = max(0.6, h / 900.0)
        vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps or 24.0, (out_w, out_h))
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok or (args.max_frames and i >= args.max_frames):
                break
            kp = kp_all[i] if i < len(kp_all) else None
            lc = per_frame[i] if i < len(per_frame) else None
            frame = _draw_frame(frame, kp, lc, thick, radius, fscale)
            if scale < 1.0:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            vw.write(frame)
            i += 1
        cap.release()
        vw.release()
    finally:
        if is_temp:
            try:
                os.remove(local)
            except OSError:
                pass

    stat = {"video": src.name, "n_frames": len(kp_all), "n_seg": len(segments),
            "out": str(out_path), **{l: 0 for l in C.OUTPUT_LABELS}}
    for s in segments:
        stat[s["label"]] += 1
    print(f"[XONG] {src.name}: {len(kp_all)} frame -> {out_path.name} ({len(segments)} doan)",
          flush=True)
    return stat


def run_one(src, pipeline, feat_cols, args):
    """Dieu phoi theo che do: 'cut' (cat segment) hoac 'annotate' (video co overlay)."""
    if getattr(args, "mode", "cut") == "annotate":
        return annotate_one(src, pipeline, feat_cols, args)
    return process_one(src, pipeline, feat_cols, args)


VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v")

# --- ho tro chay song song (moi tien trinh tu load model 1 lan) ---
_PIPE = _COLS = None


def _worker(payload):
    """Chay trong tien trinh con: load model (cache) roi xu ly 1 video."""
    global _PIPE, _COLS
    warnings.filterwarnings("ignore")
    src_str, args_dict = payload
    if _PIPE is None:
        _PIPE, _COLS, _ = load_model()
    try:
        return run_one(Path(src_str), _PIPE, _COLS, SimpleNamespace(**args_dict))
    except Exception as e:
        return {"video": Path(src_str).name, "n_seg": 0, "error": str(e),
                **{l: 0 for l in C.OUTPUT_LABELS}}


def _is_done(src, args):
    """Resume: da co output cho video nay chua?"""
    out_base = Path(args.out) if getattr(args, "out", None) else C.OUTPUTS_DIR
    if getattr(args, "mode", "cut") == "annotate":
        return (out_base / f"{Path(src).stem}_annotated.mp4").exists()
    root = out_base / f"segments_{Path(src).stem}"
    return (root / "timeline.csv").exists() and not (root / ".cutting").exists()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="1 file video")
    ap.add_argument("--dir", help="thu muc chua nhieu video -> xu ly tat ca")
    ap.add_argument("--workers", type=int, default=1,
                    help="so video xu ly SONG SONG (Colab GPU nen 2-4). Mac dinh 1")
    ap.add_argument("--batch", type=int, default=32,
                    help="batch frame cho YOLO (GPU nen 32-64). Mac dinh 32")
    ap.add_argument("--out", default=None,
                    help="thu muc output (mac dinh: outputs/). VD: /content/drive/MyDrive/ket_qua")
    ap.add_argument("--mode", choices=["cut", "annotate"], default="cut",
                    help="'cut': cat segment vao 3 folder | 'annotate': xuat video co khung xuong+nhan+%%")
    ap.add_argument("--annot-max-h", type=int, default=1080,
                    help="[annotate] gioi han chieu cao video output cho nhe (mac dinh 1080; 0 = giu nguyen)")
    ap.add_argument("--min-seg", type=float, default=None,
                    help="do dai doan TOI THIEU (giay), VD 5. Doan ngan hon bi gop/bo")
    ap.add_argument("--time-budget", type=float, default=None,
                    help="gio toi da chay (VD 11.5 cho Kaggle) roi dung, luu ket qua da xong")
    ap.add_argument("--resume", action="store_true",
                    help="bo qua video da co output (chay tiep sau khi save version / timeout)")
    ap.add_argument("--quiet", action="store_true", help="giam log (chi in ket qua moi video)")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="gioi han so frame xu ly (de thu nhanh)")
    ap.add_argument("--no-cut", action="store_true", help="[cut] chi xuat timeline, khong cat video")
    ap.add_argument("--labels", default=None,
                    help="[cut] chi cat clip cac nhan nay, vd TAP,POSE (timeline van ghi du). Mac dinh: tat ca")
    ap.add_argument("--cut-preset", default="veryfast",
                    help="[cut] preset libx264 khi cat (ultrafast/superfast nhanh hon, file to hon)")
    ap.add_argument("--no-audio", action="store_true",
                    help="[cut] cat KHONG tieng (mac dinh CO tieng de dang video duoc)")
    args = ap.parse_args()

    if not args.video and not args.dir:
        ap.error("can --video <file> HOAC --dir <thu_muc>")

    if args.dir:
        d = Path(args.dir)
        videos = sorted(p for p in d.iterdir()
                        if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
        if not videos:
            ap.error(f"khong tim thay video trong {d}")
    else:
        videos = [Path(args.video)]

    # resume: bo qua video da co output
    total = len(videos)
    if args.resume:
        videos = [v for v in videos if not _is_done(v, args)]
        print(f"Resume: bo qua {total - len(videos)} video da xong, con {len(videos)}", flush=True)

    deadline = (time.time() + args.time_budget * 3600) if args.time_budget else None
    print(f"Tim thay {total} video | mode={args.mode} workers={args.workers} batch={args.batch}"
          + (f" | gioi han {args.time_budget}h" if deadline else ""), flush=True)

    stats = []
    stopped = False
    workers = max(1, min(args.workers, len(videos))) if videos else 1

    if workers == 1:
        pipe, cols, _ = load_model()
        for idx, src in enumerate(videos, 1):
            if deadline and time.time() >= deadline:
                stopped = True
                break
            print(f"[{idx}/{len(videos)}] {src.name} ...", flush=True)
            try:
                stats.append(run_one(src, pipe, cols, args))
            except Exception as e:
                print(f"   LOI {src.name}: {e}", flush=True)
    else:
        # song song + ton trong gioi han thoi gian: nap cuon (rolling submit)
        import multiprocessing as mp
        from concurrent.futures import FIRST_COMPLETED, wait
        args_dict = vars(args)
        ctx = mp.get_context("spawn")
        it = iter(videos)
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            inflight = {}
            for _ in range(workers):
                v = next(it, None)
                if v is None:
                    break
                inflight[ex.submit(_worker, (str(v), args_dict))] = v
            while inflight:
                done, _ = wait(inflight, return_when=FIRST_COMPLETED)
                for fut in done:
                    stats.append(fut.result())
                    del inflight[fut]
                    print(f"   ({len(stats)}/{len(videos)} xong)", flush=True)
                    if deadline and time.time() >= deadline:
                        stopped = True
                        continue
                    v = next(it, None)
                    if v is not None:
                        inflight[ex.submit(_worker, (str(v), args_dict))] = v

    print(f"\n{'='*60}\nTONG KET {len(stats)} video xu ly xong"
          + (f" (DUNG do het gio {args.time_budget}h - chay lai voi --resume de tiep)" if stopped else ""))
    for s in sorted(stats, key=lambda x: x["video"]):
        tag = f" [LOI: {s['error']}]" if s.get("error") else ""
        extra = f" -> {Path(s['out']).name}" if s.get("out") else \
                " | " + " ".join(f"{l} {s.get(l, 0)}" for l in C.OUTPUT_LABELS)
        print(f"  {s.get('n_frames', 0):6d} frame{extra}  <- {s['video']}{tag}")


if __name__ == "__main__":
    main()
