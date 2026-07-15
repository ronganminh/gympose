"""
Tim clip NGHI me: model doan khac nhan dang gan (nghi mislabel) de review tay.
Dung out-of-fold prediction (StratifiedGroupKFold) tren features.csv hien tai.

Chay:  python -m gympose.find_mislabeled
Xuat:  outputs/review_candidates.csv  (sap theo do "chac chan sai" giam dan)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C
from .train import build_pipeline, load_xy, META


def main():
    df, X, y, groups, feat_cols = load_xy()
    print(f"Phan tich {len(df)} clip (data hien co trong features.csv)")

    n_splits = min(5, len(set(groups)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    pred = np.empty(len(y), dtype=object)
    proba = np.zeros((len(y), len(C.CLASSES)))
    for tr, te in sgkf.split(X, y, groups):
        pipe = build_pipeline().fit(X[tr], y[tr])
        pred[te] = pipe.predict(X[te])
        # xac suat theo dung thu tu C.CLASSES
        pr = pipe.predict_proba(X[te])
        idx = [list(pipe.classes_).index(c) for c in C.CLASSES]
        proba[te] = pr[:, idx]

    df = df.copy()
    df["pred"] = pred
    for j, c in enumerate(C.CLASSES):
        df[f"p_{c}"] = proba[:, j].round(3)
    df["pred_conf"] = proba.max(axis=1).round(3)

    wrong = df[df["label"] != df["pred"]].copy()
    # "chac chan sai" = model rat tu tin vao nhan khac -> kha nang mislabel cao
    wrong = wrong.sort_values("pred_conf", ascending=False)

    cols = ["label", "pred", "pred_conf", "p_NGHI", "p_POSE", "p_TAP", "file"]
    out = wrong[cols]
    path = C.OUTPUTS_DIR / "review_candidates.csv"
    out.to_csv(path, index=False)

    # thong ke theo cap nham lan
    print(f"\nTong clip bi doan sai: {len(wrong)}/{len(df)}")
    print("Theo cap (that -> doan):")
    pair = wrong.groupby(["label", "pred"]).size().sort_values(ascending=False)
    print(pair.to_string())

    def show(true_l, pred_l, k=25):
        sub = wrong[(wrong.label == true_l) & (wrong.pred == pred_l)]
        print(f"\n### {true_l} -> {pred_l}  ({len(sub)} clip, top {min(k,len(sub))} chac chan nhat) ###")
        for _, r in sub.head(k).iterrows():
            print(f"  conf={r.pred_conf:.2f}  N={r.p_NGHI} P={r.p_POSE} T={r.p_TAP}  |  {r.label}/{r.file}")

    # tap trung cap NGHI<->POSE
    show("NGHI", "POSE")
    show("POSE", "NGHI")
    show("POSE", "TAP")
    show("NGHI", "TAP")

    print(f"\nDanh sach day du -> {path}")


if __name__ == "__main__":
    main()
