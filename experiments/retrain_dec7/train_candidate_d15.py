#!/usr/bin/env python3
"""TASK 21: Train ONE final separate candidate model (Variant D, 15 features) on all 4 sessions.

Saves ONLY inside experiments/retrain_dec7/ (candidate_d15.joblib and candidate_d15_meta.json).
Does NOT touch models/, data/, src/, ios/, docs/, or notebooks/.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
COMBINED_CSV = OUT_DIR / "combined_sessions_dec7.csv"

CLASS_ORDER = ["good", "elbow", "hip_swing", "spine_shoulder"]
C_GRID = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0]
NEXT_LARGER_C = [100.0, 200.0]

DROPPED_D = {
    "max_torso_dev",
    "mean_torso_dev",
    "std_torso_dev",
    "duration_sec",
    "rep_frames_count",
    "max_shoulder_tilt",
    "mean_shoulder_tilt",
}
FEATURE_NAMES_22 = [
    "arm",
    "min_elbow_angle",
    "max_elbow_angle",
    "rom_elbow_angle",
    "mean_elbow_angle",
    "std_elbow_angle",
    "max_upper_arm_dev",
    "mean_upper_arm_dev",
    "std_upper_arm_dev",
    "max_wrist_lateral_dev",
    "mean_wrist_lateral_dev",
    "max_torso_dev",
    "mean_torso_dev",
    "std_torso_dev",
    "max_shoulder_tilt",
    "mean_shoulder_tilt",
    "min_contra_elbow_angle",
    "max_contra_elbow_angle",
    "mean_contra_elbow_angle",
    "max_contra_upper_arm_dev",
    "duration_sec",
    "rep_frames_count",
]
FEATURE_NAMES_15 = [f for f in FEATURE_NAMES_22 if f not in DROPPED_D]

PROTECTED_FILES = [
    REPO_ROOT / "models/curl_form_classifier.joblib",
    REPO_ROOT / "models/curl_form_classifier_meta.json",
    REPO_ROOT / "models/curl_good_reference.json",
    REPO_ROOT / "models/curl_score_model.joblib",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_pipeline(C: float) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    solver="lbfgs",
                    C=C,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def eval_c_loso(X: pd.DataFrame, y: pd.Series, groups: pd.Series, C: float) -> dict:
    logo = LeaveOneGroupOut()
    oof = pd.Series(index=X.index, dtype=object)
    for tr_idx, va_idx in logo.split(X, y, groups):
        pipe = make_pipeline(C)
        pipe.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        oof.iloc[va_idx] = pipe.predict(X.iloc[va_idx])
    return {
        "C": C,
        "loso_4class_macro_f1": float(f1_score(y, oof, labels=CLASS_ORDER, average="macro", zero_division=0)),
        "loso_all4_acc": float(accuracy_score(y, oof)),
        "loso_all4_bal_acc": float(balanced_accuracy_score(y, oof)),
    }


def main() -> None:
    hashes_before = {str(p.relative_to(REPO_ROOT)): sha256_file(p) for p in PROTECTED_FILES}
    df = pd.read_csv(COMBINED_CSV)
    assert len(df) == 492
    assert len(FEATURE_NAMES_15) == 15

    X = df[FEATURE_NAMES_15].copy()
    y = df["label"].copy()
    groups = df["session_id"].copy()

    grid_results = [eval_c_loso(X, y, groups, C) for C in C_GRID]
    best = max(
        grid_results,
        key=lambda d: (
            round(d["loso_4class_macro_f1"], 12),
            round(d["loso_all4_acc"], 12),
            -abs(np.log10(d["C"])),
        ),
    )
    chosen_C = float(best["C"])

    edge_followups = []
    if chosen_C == max(C_GRID):
        for c_extra in NEXT_LARGER_C:
            res = eval_c_loso(X, y, groups, c_extra)
            res["delta_macro_f1_pts_vs_chosen"] = (res["loso_4class_macro_f1"] - best["loso_4class_macro_f1"]) * 100.0
            res["delta_acc_pts_vs_chosen"] = (res["loso_all4_acc"] - best["loso_all4_acc"]) * 100.0
            res["delta_bal_acc_pts_vs_chosen"] = (res["loso_all4_bal_acc"] - best["loso_all4_bal_acc"]) * 100.0
            edge_followups.append(res)

    # Fit ONE final model using chosen_C (no change after seeing edge results)
    final_pipe = make_pipeline(chosen_C)
    final_pipe.fit(X, y)

    git_commit = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()

    model_path = OUT_DIR / "candidate_d15.joblib"
    meta_path = OUT_DIR / "candidate_d15_meta.json"
    joblib.dump(final_pipe, model_path)

    meta = {
        "name": "candidate_d15",
        "note": "Separate Variant D (15-feature) candidate fitted on all 4 sessions. Not wired into any app. Training-set accuracy is intentionally omitted; grouped LOSO CV scores are the only evaluation evidence.",
        "feature_names": FEATURE_NAMES_15,
        "class_names": final_pipe.classes_.tolist(),
        "chosen_C": chosen_C,
        "cv_method": "LeaveOneGroupOut over 4 sessions, maximizing 4-class pooled OOF macro-F1",
        "cv_grid_scores": grid_results,
        "edge_check_next_2_larger_C": edge_followups,
        "training_sessions": ["original", "suffix_1", "IMG_0740", "IMG_0733"],
        "n_training_rows": int(len(df)),
        "rows_per_session": {k: int(v) for k, v in df["session_id"].value_counts().items()},
        "rows_per_class": {k: int(v) for k, v in df["label"].value_counts().items()},
        "git_commit_at_fit": git_commit,
        "sklearn_version": sklearn.__version__,
        "date": date.today().isoformat(),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    hashes_after = {str(p.relative_to(REPO_ROOT)): sha256_file(p) for p in PROTECTED_FILES}
    assert hashes_before == hashes_after

    print("protected_models_unchanged:", hashes_before == hashes_after)
    print("chosen_C:", chosen_C)
    print("CV grid:")
    for r in grid_results:
        print(f"  C={r['C']:<5} macro_f1={r['loso_4class_macro_f1']:.4f} acc={r['loso_all4_acc']:.4f} bal_acc={r['loso_all4_bal_acc']:.4f}")
    if edge_followups:
        print("Next 2 larger C values (edge check, model unchanged):")
        for r in edge_followups:
            print(
                f"  C={r['C']:<5} macro_f1={r['loso_4class_macro_f1']:.4f} ({r['delta_macro_f1_pts_vs_chosen']:+.2f} pts) "
                f"acc={r['loso_all4_acc']:.4f} ({r['delta_acc_pts_vs_chosen']:+.2f} pts) "
                f"bal_acc={r['loso_all4_bal_acc']:.4f} ({r['delta_bal_acc_pts_vs_chosen']:+.2f} pts)"
            )


if __name__ == "__main__":
    main()
