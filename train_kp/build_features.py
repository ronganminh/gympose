"""
Tinh dac trung tu keypoint da cache (data/kp_cache/*.npz) -> outputs/feat_*.csv

Chay tu thu muc goc repo:  python train_kp/build_features.py

Dung CHINH gympose/pose_features.py (code suy dien) de tinh -> train va serve khong lech.

Xuat 4 bang cung thu tu dong + cot meta (label, srcdir, file, group_nb, group_src):
  outputs/feat_v1.csv          code cu (doi ca 2 hong), 171 cot
  outputs/feat_v2.csv          v2: thang do du phong + scale_* + hip_visible_rate + ub_* + kpconf_*
  outputs/feat_v1_hipmask.csv  v1 tren keypoint DA CHE hong/goi/co chan (gia lap quay nua nguoi)
  outputs/feat_v2_hipmask.csv  v2 tren keypoint da che

group_nb : cach chia nhom cua notebook (regex TK_...; file khong co TK_ -> moi file 1 nhom)
group_src: dung lai video goc: gop cac phan __pNN + chuoi index/thoi gian tang dan
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gympose import config as C          # noqa: E402
from gympose import pose_features as pf  # noqa: E402

CACHE = ROOT / "data" / "kp_cache"
OUT = ROOT / "outputs"
MODELS = ROOT / "models"

CALIB_MIN_SAMPLES = 200
CALIB_MAX_CV = 0.35
MASK_JOINTS = [C.L_HIP, C.R_HIP, C.L_KNE, C.R_KNE, C.L_ANK, C.R_ANK]


# ---------------------------------------------------------------- meta / nhom
def parse_name(stem: str):
    label, srcdir, name = stem.split("__", 2)
    m = re.search(r"(TK_[A-Za-z0-9._]+)", name)
    group_nb = m.group(1) if m else f"{label}__{name}.mp4"
    return label, srcdir, name, group_nb


def reconstruct_source_groups(rows):
    """Dung lai video goc cho clip kieu 'NNN_start-ends_confX[__pNN]'.
    Cac clip cua cung 1 video goc co index tang dan 0,1,2,... va thoi gian tang dan.
    Trong 1 thu muc co nhieu video goc nen index lap lai -> ghep chuoi tham lam.
    Clip khac kieu: drive-clips -> theo file ID; clips-date -> theo TK_; clip_N -> theo label/srcdir."""
    groups = {}
    seg = {}
    for r in rows:
        name = r["name"]
        m = re.match(r"^(\d{3})_(\d+)-(\d+)s_conf([\d.]+)(?:__p(\d+))?$", name)
        if m:
            key = (r["label"], r["srcdir"])
            seg.setdefault(key, {}).setdefault((int(m[1]), int(m[2]), int(m[3])), []).append(r["stem"])
            continue
        m = re.match(r"^drive-clips-\d+__([A-Za-z0-9_-]{20,})__", name)
        if m:
            groups[r["stem"]] = f"drive:{m.group(1)}"
            continue
        m = re.search(r"(TK_[A-Za-z0-9._-]+?)__clip", name)
        if m:
            groups[r["stem"]] = f"tk:{m.group(1)}"
            continue
        groups[r["stem"]] = f"misc:{r['label']}/{r['srcdir']}"

    for (label, srcdir), segs in seg.items():
        items = sorted(segs.keys(), key=lambda k: (k[1], k[0], k[2]))  # theo start
        chains = []
        gid = 0
        for idx, s, e in items:
            best = None
            for ch in chains:
                if ch["last_idx"] == idx - 1 and ch["last_end"] <= s + 2:
                    if best is None or ch["last_end"] > best["last_end"]:
                        best = ch
            if best is None:
                gid += 1
                best = {"last_idx": idx, "last_end": e, "id": f"src:{label}/{srcdir}#{gid}"}
                chains.append(best)
            else:
                best["last_idx"], best["last_end"] = idx, e
            for stem in segs[(idx, s, e)]:
                groups[stem] = best["id"]
    return groups


# ---------------------------------------------------------------- worker
def _init(ratios, order):
    pf.set_scale_ratios(ratios, order)


def features_v1(kp, fps):
    pf.normalized_keypoints = pf.normalized_keypoints_torso
    try:
        return pf.clip_feature_vector(kp, fps, extended=False)
    finally:
        pf.normalized_keypoints = _NORMKP_V2


_NORMKP_V2 = pf.normalized_keypoints


def features_v2(kp, fps):
    pf.normalized_keypoints = _NORMKP_V2
    return pf.clip_feature_vector(kp, fps, extended=True)


def calib_one(path):
    kp = np.load(path)["kp"]
    out = {k: [] for k in ("upper_arm", "sho_to_nose", "sho_width")}
    n_fr = n_hip = 0
    for k in kp[::3]:
        n_fr += 1
        lh, rh = pf._pt(k, C.L_HIP), pf._pt(k, C.R_HIP)
        ls, rs = pf._pt(k, C.L_SHO), pf._pt(k, C.R_SHO)
        mid_h, mid_s = pf._midpoint(lh, rh), pf._midpoint(ls, rs)
        if mid_h is None or mid_s is None:
            continue
        torso = float(np.linalg.norm(mid_s - mid_h))
        if torso < 1e-3:
            continue
        n_hip += 1
        refs, _ = pf.measure_refs(k)
        for name, val in refs.items():
            if val > 1e-6:
                out[name].append(torso / val)
    return out, n_fr, n_hip


def feat_one(path):
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    d = np.load(path)
    kp, fps = d["kp"], float(d["fps"])
    kpm = kp.copy()
    kpm[:, MASK_JOINTS, 2] = 0.0
    return (features_v1(kp, fps), features_v2(kp, fps),
            features_v1(kpm, fps), features_v2(kpm, fps))


def trimmed(vals):
    a = np.asarray(vals, dtype=np.float64)
    if a.size >= 20:
        lo, hi = np.percentile(a, 10), np.percentile(a, 90)
        a = a[(a >= lo) & (a <= hi)]
    if a.size == 0:
        return None, 9.9
    return float(np.median(a)), float(a.std() / a.mean()) if a.mean() > 1e-9 else 9.9


def main():
    OUT.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    files = sorted(CACHE.glob("*.npz"))
    print(f"{len(files)} file keypoint trong {CACHE}")
    nproc = max(1, (os.cpu_count() or 2) - 1)

    # ---- 1. hieu chinh thang do ----
    t0 = time.time()
    samples = {k: [] for k in ("upper_arm", "sho_to_nose", "sho_width")}
    n_fr = n_hip = 0
    with ProcessPoolExecutor(nproc) as ex:
        for out, a, b in ex.map(calib_one, files, chunksize=20):
            n_fr += a
            n_hip += b
            for k, v in out.items():
                samples[k].extend(v)
    print(f"\nHieu chinh: {n_fr} frame, {n_hip} co ca hong+vai ({100*n_hip/max(1,n_fr):.0f}%)  [{time.time()-t0:.0f}s]")
    stats = []
    for name in samples:
        med, cv = trimmed(samples[name])
        ok = med is not None and len(samples[name]) >= CALIB_MIN_SAMPLES and cv <= CALIB_MAX_CV
        print(f"  {name:12s} torso/moc={med if med else 0:.3f}  CV={cv:.3f}  n={len(samples[name])}  {'DUNG' if ok else 'BO'}")
        if ok:
            stats.append((name, med, cv))
    stats.sort(key=lambda s: s[2])
    ratios = {n: m for n, m, _ in stats}
    order = [n for n, _, _ in stats]
    (MODELS / "scale_ratios.json").write_text(
        json.dumps({"ratios": ratios, "order": order, "n_hip_frames": int(n_hip)}, indent=2), encoding="utf-8")
    print(f"  -> models/scale_ratios.json  order={order}")

    # ---- 2. meta + nhom ----
    rows = []
    for f in files:
        label, srcdir, name, group_nb = parse_name(f.stem)
        rows.append(dict(stem=f.stem, label=label, srcdir=srcdir, name=name,
                         file=f"{srcdir}/{name}.mp4", group_nb=group_nb))
    gsrc = reconstruct_source_groups(rows)
    for r in rows:
        r["group_src"] = gsrc[r["stem"]]
    meta = pd.DataFrame(rows)[["label", "srcdir", "file", "group_nb", "group_src"]]
    print(f"\nNhom: group_nb={meta.group_nb.nunique()}  group_src={meta.group_src.nunique()}")
    print(meta.groupby("label").group_src.nunique().rename("so video goc (uoc)").to_string())

    # ---- 3. dac trung ----
    t0 = time.time()
    r1, r2, r1m, r2m = [], [], [], []
    with ProcessPoolExecutor(nproc, initializer=_init, initargs=(ratios, order)) as ex:
        for i, (a, b, c, d) in enumerate(ex.map(feat_one, files, chunksize=8), 1):
            r1.append(a); r2.append(b); r1m.append(c); r2m.append(d)
            if i % 300 == 0 or i == len(files):
                print(f"   {i}/{len(files)}  ({time.time()-t0:.0f}s)", flush=True)

    for name, rows_ in (("v1", r1), ("v2", r2), ("v1_hipmask", r1m), ("v2_hipmask", r2m)):
        df = pd.concat([pd.DataFrame(rows_), meta.reset_index(drop=True)], axis=1)
        p = OUT / f"feat_{name}.csv"
        df.to_csv(p, index=False)
        print(f"  {p.name}: {df.shape}")

    df2 = pd.concat([pd.DataFrame(r2), meta], axis=1)
    df1 = pd.DataFrame(r1)
    print("\ndetect_rate trung binh theo nhan:")
    print(pd.DataFrame({"v1": pd.Series(df1.detect_rate.values).groupby(meta.label.values).mean(),
                        "v2": df2.groupby("label").detect_rate.mean()}).round(3).to_string())
    print("\nhip_visible_rate theo nhan:")
    print(df2.groupby("label").hip_visible_rate.describe()[["mean", "25%", "50%", "75%"]].round(3).to_string())


if __name__ == "__main__":
    main()
