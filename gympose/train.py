"""
Train RandomForest tren features.csv, danh gia bang tach nhom (group-aware)
de tranh ro ri du lieu, xuat confusion matrix + feature importance.

Chay:  python -m gympose.train
Luu:   models/gympose_rf.joblib (gom scaler + ten cot)
"""
from __future__ import annotations

import sys

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C

META = ["label", "group", "file"]


def load_xy():
    df = pd.read_csv(C.FEATURES_CSV)
    feat_cols = [c for c in df.columns if c not in META]
    X = df[feat_cols].astype("float32").values
    y = df["label"].values
    groups = df["group"].values
    return df, X, y, groups, feat_cols


def build_pipeline():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(
            n_estimators=300, class_weight="balanced",
            min_samples_leaf=2, n_jobs=-1, random_state=42)),
    ])


def main():
    df, X, y, groups, feat_cols = load_xy()
    print(f"Dataset: X={X.shape}, classes={sorted(set(y))}, n_groups={len(set(groups))}")

    # --- Danh gia chong ro ri: StratifiedGroupKFold ---
    n_splits = min(5, len(set(groups)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    y_true_all, y_pred_all = [], []
    leak_ok = True
    for fold, (tr, te) in enumerate(sgkf.split(X, y, groups), 1):
        # kiem tra khong trung nhom giua train/test
        if set(groups[tr]) & set(groups[te]):
            leak_ok = False
        pipe = build_pipeline().fit(X[tr], y[tr])
        pred = pipe.predict(X[te])
        y_true_all.extend(y[te]); y_pred_all.extend(pred)
        acc = np.mean(pred == y[te])
        print(f"  fold {fold}: train={len(tr)} test={len(te)} acc={acc:.3f}")

    print(f"\nGroup leakage check: {'OK - khong trung nhom' if leak_ok else 'CANH BAO co trung nhom!'}")
    print("\n=== Bao cao cross-val (group-aware) ===")
    print(classification_report(y_true_all, y_pred_all, labels=C.CLASSES, digits=3))

    # --- Confusion matrix ---
    cm = confusion_matrix(y_true_all, y_pred_all, labels=C.CLASSES)
    print("Confusion matrix (hang=that, cot=du doan):")
    print(pd.DataFrame(cm, index=C.CLASSES, columns=C.CLASSES).to_string())
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=C.CLASSES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Gym Pose - Confusion (group-aware CV)")
    fig.tight_layout(); fig.savefig(C.CONFUSION_PNG, dpi=120)
    print(f"Luu {C.CONFUSION_PNG}")

    # --- Train model cuoi tren toan bo du lieu va luu ---
    final = build_pipeline().fit(X, y)
    joblib.dump({"pipeline": final, "feature_cols": feat_cols, "classes": C.CLASSES},
                C.RF_MODEL)
    print(f"Luu model -> {C.RF_MODEL}")

    # --- Feature importance ---
    rf = final.named_steps["rf"]
    imp = pd.Series(rf.feature_importances_, index=feat_cols).sort_values(ascending=False)
    print("\nTop 15 dac trung quan trong:")
    print(imp.head(15).to_string())


if __name__ == "__main__":
    sys.exit(main())
