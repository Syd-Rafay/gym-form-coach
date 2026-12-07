#!/usr/bin/env python3
"""TASK 26 (freeze only): Validate new CSV WITHOUT scoring and freeze candidate_d15_elbow025.

Reads:
  - experiments/retrain_dec7/combined_5sessions.csv (531 rows)
  - experiments/retrain_dec7/candidate_d15_meta.json (15 Variant D features)
  - models/curl_form_classifier_meta.json (22 original features)
  - /Users/drsyed/Downloads/curlcoach_results_1796662621.csv (validated only; NEVER scored)

Writes:
  - experiments/retrain_dec7/candidate_d15_elbow025.joblib (git-ignored)
  - experiments/retrain_dec7/candidate_d15_elbow025_meta.json

Does NOT call predict/predict_proba on the new CSV. Does NOT touch models/.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
COMBINED_5_CSV = OUT_DIR / "combined_5sessions.csv"
CANDIDATE_D15_META = OUT_DIR / "candidate_d15_meta.json"
ORIG_META = REPO_ROOT / "models/curl_form_classifier_meta.json"
NEW_CSV = Path("/Users/drsyed/Downloads/curlcoach_results_1796662621.csv")

MODEL_PATH = OUT_DIR / "candidate_d15_elbow025.joblib"
META_PATH = OUT_DIR / "candidate_d15_elbow025_meta.json"

ELBOW_FACTOR = 0.25
C_VALUE = 0.1

PHONE_EXPORT_HEADER = (
    "rep_number,arm,predicted_class,display_class,unsure,top_probability,"
    "prob_good,prob_elbow,prob_hip_swing,prob_spine_shoulder,discard_reason,"
    "start_time_sec,end_time_sec,top_reason_1,top_reason_2,top_reason_3,arm,"
    "min_elbow_angle,max_elbow_angle,rom_elbow_angle,mean_elbow_angle,"
    "std_elbow_angle,max_upper_arm_dev,mean_upper_arm_dev,std_upper_arm_dev,"
    "max_wrist_lateral_dev,mean_wrist_lateral_dev,max_torso_dev,"
    "mean_torso_dev,std_torso_dev,max_shoulder_tilt,mean_shoulder_tilt,"
    "min_contra_elbow_angle,max_contra_elbow_angle,mean_contra_elbow_angle,"
    "max_contra_upper_arm_dev,duration_sec,rep_frames_count"
)

PROTECTED_FILES = [
    REPO_ROOT / "models/curl_form_classifier.joblib",
    REPO_ROOT / "models/curl_form_classifier_meta.json",
    REPO_ROOT / "models/curl_good_reference.json",
    REPO_ROOT / "models/curl_score_model.joblib",
    OUT_DIR / "candidate_d15.joblib",
    OUT_DIR / "combined_sessions_dec7.csv",
    COMBINED_5_CSV,
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_new_csv(comb5: pd.DataFrame, feats15: list[str], feats22: list[str]) -> dict:
    with open(NEW_CSV, "r", encoding="utf-8") as f:
        raw_header = f.readline().rstrip("\r\n")

    header_matches_phone_export = raw_header == PHONE_EXPORT_HEADER
    new_df = pd.read_csv(NEW_CSV)

    arm_dup_col_identical = bool("arm.1" in new_df.columns and (new_df["arm"] == new_df["arm.1"]).all())
    if "arm.1" in new_df.columns:
        new_df = new_df.drop(columns=["arm.1"])

    new_df["arm_str"] = new_df["arm"].astype(str)
    new_df["arm"] = (new_df["arm_str"] == "right").astype(int)

    cols_set = set(new_df.columns)
    missing_15 = [c for c in feats15 if c not in cols_set]
    missing_22 = [c for c in feats22 if c not in cols_set]

    # Exact duplicate check on all 22 feature columns, and on 15 Variant D feature columns
    shared22 = [c for c in feats22 if c in cols_set and c in comb5.columns]
    comb5_22 = comb5[shared22].round(6)
    new_22 = new_df[shared22].round(6)
    merged_exact22 = new_22.merge(comb5_22.drop_duplicates(), on=shared22, how="inner")

    comb5_15 = comb5[feats15].round(6)
    new_15 = new_df[feats15].round(6)
    merged_exact15 = new_15.merge(comb5_15.drop_duplicates(), on=feats15, how="inner")

    # Near-duplicate check across 21 continuous features + identical arm
    num_feats21 = [c for c in feats22 if c != "arm"]
    A = new_df[num_feats21].to_numpy(dtype=float)
    B = comb5[num_feats21].to_numpy(dtype=float)
    near_dups_linf_001 = 0
    near_dups_linf_010 = 0
    min_linf_overall = float("inf")
    min_linf_same_arm = float("inf")

    for i in range(len(new_df)):
        # Handle any NaNs safely via nanmax
        diffs = np.abs(B - A[i])
        row_linf = np.nanmax(diffs, axis=1)
        row_min = float(np.min(row_linf))
        min_linf_overall = min(min_linf_overall, row_min)
        same_arm_mask = comb5["arm"].to_numpy() == new_df["arm"].iloc[i]
        if same_arm_mask.any():
            min_linf_same_arm = min(min_linf_same_arm, float(np.min(row_linf[same_arm_mask])))
        if (same_arm_mask & (row_linf < 1e-2)).any():
            near_dups_linf_001 += 1
        if (same_arm_mask & (row_linf < 1e-1)).any():
            near_dups_linf_010 += 1

    # Timing + rep_number check
    nan_counts_22 = {c: int(new_df[c].isna().sum()) for c in feats22 if new_df[c].isna().sum() > 0}
    rep_nums = sorted(int(x) for x in new_df["rep_number"].unique())

    return {
        "new_csv_path": str(NEW_CSV),
        "n_rows": int(len(new_df)),
        "n_columns_raw": int(len(raw_header.split(","))),
        "matches_phone_export_header": header_matches_phone_export,
        "duplicate_arm_col_identical": arm_dup_col_identical,
        "arm_counts": {k: int(v) for k, v in new_df["arm_str"].value_counts().items()},
        "rep_numbers": rep_nums,
        "missing_from_variant_d_15": missing_15,
        "missing_from_original_22": missing_22,
        "nan_counts_in_22_features": nan_counts_22,
        "exact_overlap_on_22_features": int(len(merged_exact22)),
        "exact_overlap_on_15_features": int(len(merged_exact15)),
        "near_overlap_same_arm_linf_lt_0_01": int(near_dups_linf_001),
        "near_overlap_same_arm_linf_lt_0_10": int(near_dups_linf_010),
        "min_linf_distance_any_arm_across_21_numeric_features": min_linf_overall,
        "min_linf_distance_same_arm_across_21_numeric_features": min_linf_same_arm,
    }


def main() -> None:
    hashes_before = {str(p.relative_to(REPO_ROOT)): sha256_file(p) for p in PROTECTED_FILES}

    comb5 = pd.read_csv(COMBINED_5_CSV)
    assert len(comb5) == 531, f"Expected 531 rows in combined_5sessions.csv, got {len(comb5)}"

    cand_d15_meta = json.loads(CANDIDATE_D15_META.read_text(encoding="utf-8"))
    orig_meta = json.loads(ORIG_META.read_text(encoding="utf-8"))
    feats15 = list(cand_d15_meta["feature_names"])
    feats22 = list(orig_meta["feature_names"])
    assert len(feats15) == 15
    assert len(feats22) == 22

    # Step 2: Validate new CSV WITHOUT running any model prediction
    validation = validate_new_csv(comb5, feats15, feats22)

    # Step 3: Train ONE frozen model on all 531 rows of combined_5sessions.csv
    # Reusing Task 23 lines 171-181 method verbatim:
    X_tr = comb5[feats15].copy()
    y_tr = comb5["label"].copy()

    classes = np.array(sorted(y_tr.unique()))
    bal_w = compute_class_weight("balanced", classes=classes, y=y_tr)
    cw = {c: float(w) for c, w in zip(classes, bal_w)}
    cw["elbow"] *= ELBOW_FACTOR

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(solver="lbfgs", C=C_VALUE, class_weight=cw, max_iter=1000, random_state=42)),
    ])
    pipe.fit(X_tr, y_tr)

    joblib.dump(pipe, MODEL_PATH)

    sha_joblib = sha256_file(MODEL_PATH)
    sha_comb5 = sha256_file(COMBINED_5_CSV)
    sha_new_csv = sha256_file(NEW_CSV)
    timestamp = datetime.now().astimezone().isoformat()
    git_commit = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()

    meta = {
        "name": "candidate_d15_elbow025",
        "note": "TASK 26 frozen model fitted on all 531 rows of combined_5sessions.csv. New CSV validated only and NOT scored in this task.",
        "elbow_factor": ELBOW_FACTOR,
        "C": C_VALUE,
        "class_weight_method": "compute_class_weight('balanced') then cw['elbow'] *= 0.25",
        "computed_class_weights": cw,
        "feature_names": feats15,
        "class_names": pipe.classes_.tolist(),
        "training_sessions": ["original", "suffix_1", "IMG_0740", "IMG_0733", "fresh_1"],
        "n_training_rows": int(len(comb5)),
        "rows_per_session": {k: int(v) for k, v in comb5["session_id"].value_counts().items()},
        "rows_per_class": {k: int(v) for k, v in comb5["label"].value_counts().items()},
        "sha256_joblib": sha_joblib,
        "sha256_combined_5sessions_csv": sha_comb5,
        "new_csv_path": str(NEW_CSV),
        "sha256_new_csv": sha_new_csv,
        "timestamp": timestamp,
        "git_commit_before_task26": git_commit,
        "sklearn_version": sklearn.__version__,
        "new_csv_validation": validation,
    }
    META_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    hashes_after = {str(p.relative_to(REPO_ROOT)): sha256_file(p) for p in PROTECTED_FILES}
    assert hashes_before == hashes_after

    print("protected_files_unchanged:", hashes_before == hashes_after)
    print("validation:", json.dumps(validation, indent=2))
    print("computed_class_weights:", cw)
    print("sha256_joblib:", sha_joblib)
    print("sha256_combined_5sessions_csv:", sha_comb5)
    print("sha256_new_csv:", sha_new_csv)
    print("timestamp:", timestamp)


if __name__ == "__main__":
    main()
