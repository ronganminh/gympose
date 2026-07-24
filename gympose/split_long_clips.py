"""
Cat cac clip DAI trong thu muc data thanh nhieu doan ngan (~CHUNK giay) de:
- nhan train sach hon (clip dai de lan nhieu trang thai)
- tang so mau doc lap

Mac dinh CHAY THU (dry-run) chi in thong ke. Them --apply de thuc su cat.
Cat bang ffmpeg stream-copy (nhanh, khong ngon RAM); xoa file goc sau khi cat xong.

Chay:
  python -m gympose.split_long_clips --dirs ver2 ver3            # xem truoc
  python -m gympose.split_long_clips --dirs ver2 ver3 --apply    # thuc hien
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def duration(f):
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(f)],
            capture_output=True, text=True, timeout=30)
        return float(r.stdout.strip() or 0)
    except Exception:
        return 0.0


def split_file(f: Path, chunk: int):
    """Cat f thanh cac doan ~chunk giay -> <stem>__p00.mp4... Tra so doan tao ra."""
    pattern = str(f.with_name(f.stem + "__p%02d.mp4"))
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-i", str(f),
        "-c", "copy", "-map", "0:v:0", "-an",
        "-f", "segment", "-segment_time", str(chunk),
        "-reset_timestamps", "1", pattern,
    ]
    subprocess.run(cmd, check=True)
    return sorted(f.parent.glob(f.stem + "__p*.mp4"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True, help="thu muc can quet (de quy)")
    ap.add_argument("--max-len", type=float, default=20.0,
                    help="clip DAI hon nguong nay (giay) se bi cat. Mac dinh 20")
    ap.add_argument("--chunk", type=int, default=15, help="do dai moi doan sau cat (giay). Mac dinh 15")
    ap.add_argument("--min-len", type=float, default=3.0, help="canh bao clip ngan hon nguong nay")
    ap.add_argument("--apply", action="store_true", help="thuc su cat (mac dinh chi in thong ke)")
    args = ap.parse_args()

    root_dirs = [Path(d) for d in args.dirs]
    clips = []
    for d in root_dirs:
        if d.is_dir():
            clips += [c for c in d.rglob("*.mp4") if "__p" not in c.stem]  # bo file da cat truoc do
    clips = sorted(clips)
    print(f"Quet {len(clips)} clip trong: {', '.join(args.dirs)}")

    durs = [(c, duration(c)) for c in clips]
    longs = [(c, dr) for c, dr in durs if dr > args.max_len]
    shorts = [(c, dr) for c, dr in durs if 0 < dr < args.min_len]
    vals = sorted(dr for _, dr in durs if dr > 0)
    if vals:
        import statistics as st
        print(f"Do dai: min={vals[0]:.1f}s  median={st.median(vals):.1f}s  "
              f"max={vals[-1]:.1f}s  |  >{args.max_len:.0f}s: {len(longs)} clip  "
              f"<{args.min_len:.0f}s: {len(shorts)} clip")

    if shorts:
        print(f"\n[!] {len(shorts)} clip qua ngan (<{args.min_len:.0f}s) - can xem lai/xoa tay:")
        for c, dr in shorts[:15]:
            print(f"   {dr:4.1f}s  {c}")

    if not longs:
        print("\nKhong co clip nao vuot nguong -> khong can cat.")
        return

    est = sum(max(1, int(dr // args.chunk) + (1 if dr % args.chunk else 0)) for _, dr in longs)
    print(f"\n{len(longs)} clip dai se duoc cat thanh ~{est} doan (moi doan ~{args.chunk}s).")
    if not args.apply:
        print("Day la CHAY THU. Them --apply de thuc su cat.")
        for c, dr in sorted(longs, key=lambda x: -x[1])[:15]:
            print(f"   {dr:6.1f}s  {c}")
        return

    made = removed = 0
    for c, dr in longs:
        try:
            parts = split_file(c, args.chunk)
            if parts and sum(duration(p) for p in parts) > 0.5 * dr:
                c.unlink()               # xoa goc sau khi cat thanh cong
                made += len(parts); removed += 1
            else:
                print(f"   [!] cat that bai, giu goc: {c}")
                for p in parts:
                    p.unlink(missing_ok=True)
        except subprocess.CalledProcessError as e:
            print(f"   [!] loi cat {c}: {e}")
    print(f"\nXONG: cat {removed} clip dai -> {made} doan (~{args.chunk}s). Da xoa {removed} file goc.")


if __name__ == "__main__":
    main()
