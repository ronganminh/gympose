"""
Danh gia group-aware CV tren outputs/feat_*.csv -> outputs/eval_results.csv

Chay:  python train_kp/evaluate.py [--quick]

Moi cau hinh = (bo dac trung) x (cach train) x (model):
  bo dac trung : v1 | v2 | v2ub (v2 + ub_* nua tren) | hipfree (v2ub bo moi cot lien quan hong/goi/co chan)
  cach train   : normal (chi clip goc) | aug (clip goc + ban sao DA CHE hong/goi/co chan, cung nhom)
  model        : rf | et | hgb
Moi cau hinh do tren 2 tap test cua cung fold:
  normal  : dac trung goc            -> chat luong binh thuong
  hipmask : dac trung tren kp da che -> gia lap video quay nua tren nguoi (loi dang gap)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
CLASSES = ["NGHI", "POSE", "TAP"]
META = ["label", "srcdir", "file", "group_nb", "group_src"]
HIP_WORDS = ("hip", "knee", "kne", "ank", "scale_torso", "scale_fallback")


def build_model(kind):
    if kind == "rf":
        m = RandomForestClassifier(n_estimators=300, class_weight="balanced", min_samples_leaf=2,
                                   n_jobs=-1, random_state=42)
    elif kind == "et":
        m = ExtraTreesClassifier(n_estimators=500, class_weight="balanced", min_samples_leaf=2,
                                 n_jobs=-1, random_state=42)
    elif kind == "hgb":
        m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                           l2_regularization=1.0, class_weight="balanced",
                                           random_state=42)
    else:
        raise ValueError(kind)
    return Pipeline([("scaler", StandardScaler()), ("m", m)])


def load_tables():
    t = {k: pd.read_csv(OUT / f"feat_{k}.csv") for k in ("v1", "v2", "v1_hipmask", "v2_hipmask")}
    return t


def feature_cols(df, fset):
    cols = [c for c in df.columns if c not in META]
    if fset == "v2":
        cols = [c for c in cols if not (c.startswith("ub_") or c.startswith("kpconf_") or c == "person_rate")]
    elif fset == "hipfree":
        cols = [c for c in cols if not any(w in c for w in HIP_WORDS)]
    return cols


def run_config(tables, fset, train_mode, model_kind, group_col, n_splits=5, verbose=False):
    base, mask = ("v1", "v1_hipmask") if fset == "v1" else ("v2", "v2_hipmask")
    dfn, dfm = tables[base], tables[mask]
    cols = feature_cols(dfn, fset)
    Xn = dfn[cols].astype("float32").values
    Xm = dfm[cols].astype("float32").values
    y = dfn["label"].values
    g = dfn[group_col].values
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    yt, yp_n, yp_m = [], [], []
    for tr, te in sgkf.split(Xn, y, g):
        if train_mode == "aug":
            Xtr = np.vstack([Xn[tr], Xm[tr]])
            ytr = np.concatenate([y[tr], y[tr]])
        else:
            Xtr, ytr = Xn[tr], y[tr]
        pipe = build_model(model_kind).fit(Xtr, ytr)
        yt.extend(y[te])
        yp_n.extend(pipe.predict(Xn[te]))
        yp_m.extend(pipe.predict(Xm[te]))
    yt = np.asarray(yt)
    res = dict(fset=fset, train=train_mode, model=model_kind, group=group_col, n_feat=len(cols))
    for tag, yp in (("n", np.asarray(yp_n)), ("m", np.asarray(yp_m))):
        rep = classification_report(yt, yp, labels=CLASSES, output_dict=True, zero_division=0)
        res[f"acc_{tag}"] = float((yt == yp).mean())
        res[f"mf1_{tag}"] = rep["macro avg"]["f1-score"]
        for k in CLASSES:
            res[f"f1_{k}_{tag}"] = rep[k]["f1-score"]
            res[f"rec_{k}_{tag}"] = rep[k]["recall"]
        if verbose:
            print(f"\n--- {fset}/{train_mode}/{model_kind}  test={'GOC' if tag=='n' else 'CHE HONG'} ---")
            print(classification_report(yt, yp, labels=CLASSES, digits=3, zero_division=0))
            print(pd.DataFrame(confusion_matrix(yt, yp, labels=CLASSES), index=CLASSES, columns=CLASSES).to_string())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="chi RF, bo et/hgb")
    args = ap.parse_args()
    tables = load_tables()
    print({k: v.shape for k, v in tables.items()})

    results = []
    t0 = time.time()

    # 0. tai hien notebook (nhom theo notebook) de kiem tra khop
    r = run_config(tables, "v1", "normal", "rf", "group_nb")
    results.append(r)
    print(f"[tai hien notebook] v1/rf/group_nb: acc={r['acc_n']:.3f} macroF1={r['mf1_n']:.3f} "
          f"f1_POSE={r['f1_POSE_n']:.3f}  (notebook: 0.845 / 0.823 / 0.719)")

    models = ["rf"] if args.quick else ["rf", "et", "hgb"]
    for fset in ("v1", "v2", "v2ub", "hipfree"):
        for train_mode in ("normal", "aug"):
            for mk in models:
                r = run_config(tables, fset, train_mode, mk, "group_src")
                results.append(r)
                print(f"  {fset:8s} {train_mode:6s} {mk:3s} | GOC acc={r['acc_n']:.3f} mF1={r['mf1_n']:.3f} "
                      f"recPOSE={r['rec_POSE_n']:.3f} | CHE HONG acc={r['acc_m']:.3f} mF1={r['mf1_m']:.3f} "
                      f"recPOSE={r['rec_POSE_m']:.3f} recTAP={r['rec_TAP_m']:.3f}   [{time.time()-t0:.0f}s]",
                      flush=True)

    df = pd.DataFrame(results)
    df.to_csv(OUT / "eval_results.csv", index=False)
    show = ["fset", "train", "model", "group", "n_feat", "acc_n", "mf1_n", "f1_POSE_n", "rec_POSE_n",
            "acc_m", "mf1_m", "rec_NGHI_m", "rec_POSE_m", "rec_TAP_m"]
    pd.set_option("display.width", 200)
    print("\n" + "=" * 100)
    print("BANG TONG HOP  (_n = test clip goc, _m = test clip che hong)")
    print("=" * 100)
    print(df[show].round(3).to_string(index=False))
    print(f"\n-> outputs/eval_results.csv   [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    sys.exit(main())
