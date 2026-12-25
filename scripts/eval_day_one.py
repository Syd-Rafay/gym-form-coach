#!/usr/bin/env python3
"""scripts/eval_day_one.py

Day-One Model Evaluation Script for Gym Form Coach.
Reproduces model training from notebooks/curl_classifier.ipynb (Cells 12, 16, 18, 20)
and evaluates trained Logistic Regression and Decision Tree models across the
eight real-world test sessions (Test 1 through Test 8).

Saves per-rep predictions to docs/day_one_predictions.csv and compares
evaluated scores against Section 5 and Section 6.2 of docs/instructor_report.md.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# -----------------------------------------------------------------------------
# 0. Global Setup & Paths
# -----------------------------------------------------------------------------
RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 4 Training source CSVs (as defined in notebook Cell 4)
TRAIN_CSV_MAP = {
    "proper_curls": PROJECT_ROOT / "data/proper_curls_output/curls_dataset_reps.csv",
    "elbow_faulty": PROJECT_ROOT / "data/elbow_faulty_output/curls_dataset_reps.csv",
    "faulty_torso_hip": PROJECT_ROOT / "data/faulty_torso_hip_output/curls_dataset_reps.csv",
    "spine_shoulder": PROJECT_ROOT / "data/spine_shoulder_output_recovered/curls_dataset_reps.csv",
}

# Ground-truth label file (maps video filename -> form label)
LABEL_FILE = PROJECT_ROOT / "data/testing/test_labels.csv"

def load_ground_truth_labels() -> Dict[str, str]:
    """Load ground truth from data/testing/test_labels.csv. Raise if file missing."""
    if not LABEL_FILE.is_file():
        raise FileNotFoundError(f"Ground-truth label file not found: {LABEL_FILE}")
    label_df = pd.read_csv(LABEL_FILE)
    return dict(zip(label_df["filename"], label_df["label"]))

# 8 Real-world test sessions (Test 1 through Test 8)
# Note: Test 8 batch output landed in data/testing/test7/testing_curl_output8/
TEST_SESSIONS = [
    {
        "session": "Test 1",
        "video": "testing_curls2.mov",
        "path": PROJECT_ROOT / "data/testing/test1/testing_curl_output/curls_dataset_reps.csv",
        "report_lr_correct": 14,
        "report_dt_correct": 13,
        "report_kin_correct": 14,
        "used_dumbbells": True,
    },
    {
        "session": "Test 2",
        "video": "testing_curls.mov",
        "path": PROJECT_ROOT / "data/testing/test2/testing_curl_output2/curls_dataset_reps.csv",
        "report_lr_correct": 20,
        "report_dt_correct": 4,
        "report_kin_correct": 13,
        "used_dumbbells": True,
    },
    {
        "session": "Test 3",
        "video": "my_curls.mov",
        "path": PROJECT_ROOT / "data/testing/test3/testing_curl_output3/curls_dataset_reps.csv",
        "report_lr_correct": 20,
        "report_dt_correct": 0,
        "report_kin_correct": 20,
        "used_dumbbells": True,
    },
    {
        "session": "Test 4",
        "video": "without_weights.mov",
        "path": PROJECT_ROOT / "data/testing/test4/testing_curl_output4/curls_dataset_reps.csv",
        "report_lr_correct": 5,
        "report_dt_correct": 16,
        "report_kin_correct": 2,
        "used_dumbbells": False,
    },
    {
        "session": "Test 5",
        "video": "without_weights2.mov",
        "path": PROJECT_ROOT / "data/testing/test5/testing_curl_output5/curls_dataset_reps.csv",
        "report_lr_correct": 20,
        "report_dt_correct": 0,
        "report_kin_correct": None,
        "used_dumbbells": False,
    },
    {
        "session": "Test 6",
        "video": "elbow_flared.mov",
        "path": PROJECT_ROOT / "data/testing/test6/testing_curl_output6/curls_dataset_reps.csv",
        "report_lr_correct": 20,
        "report_dt_correct": 16,
        "report_kin_correct": None,
        "used_dumbbells": True,
    },
    {
        "session": "Test 7",
        "video": "swing1.mov",
        "path": PROJECT_ROOT / "data/testing/test7/testing_curl_output7/curls_dataset_reps.csv",
        "report_lr_correct": 3,
        "report_dt_correct": 0,
        "report_kin_correct": None,
        "used_dumbbells": True,
    },
    {
        "session": "Test 8",
        "video": "swing2.mov",
        "path": PROJECT_ROOT / "data/testing/test7/testing_curl_output8/curls_dataset_reps.csv",
        "report_lr_correct": 19,
        "report_dt_correct": 4,
        "report_kin_correct": None,
        "used_dumbbells": True,
    },
]


# -----------------------------------------------------------------------------
# 1. Helper Functions (Interval Overlap Grouping as in Notebook Cell 8)
# -----------------------------------------------------------------------------
def assign_group_ids(df: pd.DataFrame) -> Tuple[pd.DataFrame, int, int]:
    """Pair left and right arms by interval overlap to prevent group leakage."""
    df = df.copy()
    df["group_id"] = None
    total_pairs = 0
    total_singles = 0

    for sv, group in df.groupby("source_video"):
        left = group[group["arm"] == "left"].copy()
        right = group[group["arm"] == "right"].copy()
        used_right = set()
        pair_ctr = 0

        for li in left.index:
            ls, le = df.loc[li, "start_time_sec"], df.loc[li, "end_time_sec"]
            matches = []
            for ri in right.index:
                if ri in used_right:
                    continue
                rs, re = df.loc[ri, "start_time_sec"], df.loc[ri, "end_time_sec"]
                if ls <= re and rs <= le:
                    matches.append((abs(ls - rs), ri))
            if matches:
                matches.sort()
                ri = matches[0][1]
                used_right.add(ri)
                pair_ctr += 1
                total_pairs += 1
                gid = f"{sv}_pair_{pair_ctr}"
                df.loc[li, "group_id"] = gid
                df.loc[ri, "group_id"] = gid
            else:
                total_singles += 1
                df.loc[li, "group_id"] = (
                    f"{sv}_single_{df.loc[li, 'arm'][0].upper()}{df.loc[li, 'rep_number']}"
                )

        for ri in right.index:
            if ri not in used_right:
                total_singles += 1
                df.loc[ri, "group_id"] = (
                    f"{sv}_single_{df.loc[ri, 'arm'][0].upper()}{df.loc[ri, 'rep_number']}"
                )

    return df, total_pairs, total_singles


def build_pipeline_lr(random_state: int = RANDOM_STATE) -> Pipeline:
    """Build Logistic Regression Pipeline matching Cell 18."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            solver="lbfgs",
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        )),
    ])


def build_dt_clf(max_depth: int = 4, random_state: int = RANDOM_STATE) -> DecisionTreeClassifier:
    """Build Decision Tree classifier matching Cell 20."""
    return DecisionTreeClassifier(
        max_depth=max_depth,
        class_weight="balanced",
        random_state=random_state,
    )


def prepare_training_labels(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply the current notebook-compatible label mapping to a training table."""
    prepared = raw.copy()
    prepared.loc[prepared["video_label"] == "unlabeled", "video_label"] = "good"
    return prepared


# -----------------------------------------------------------------------------
# 2. Main Execution Routine
# -----------------------------------------------------------------------------
def main() -> None:
    print("=" * 80)
    print("GYM FORM COACH — DAY-ONE EVALUATION SCORECARD REPRODUCTION")
    print("=" * 80)

    # Load ground-truth labels from external file
    gt_labels = load_ground_truth_labels()
    print(f"\nGround truth source: data/testing/test_labels.csv")
    print(f"  Labels loaded: {gt_labels}")

    # -------------------------------------------------------------------------
    # Step 1: Ingest and Prepare Training Data
    # -------------------------------------------------------------------------
    dfs = []
    print("\n[1/6] Ingesting 4 Training Datasets...")
    for src, path in TRAIN_CSV_MAP.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing training CSV: {path}")
        d = pd.read_csv(path)
        d["source_video"] = src
        print(f"  - {src:<20} : {len(d):>3} rows from {path.relative_to(PROJECT_ROOT)}")
        dfs.append(d)

    raw = pd.concat(dfs, ignore_index=True)
    if "discard_reason" not in raw.columns:
        raw["discard_reason"] = "clean"
    else:
        raw["discard_reason"] = raw["discard_reason"].fillna("clean")

    # Notebook Cell 6 cleaning
    raw = prepare_training_labels(raw)
    df_clean = raw[raw["discard_reason"] != "ABORTED_RETURNED_TO_REST"].copy().reset_index(drop=True)
    dropped_aborted = len(raw) - len(df_clean)
    print(f"\nMerged raw rows: {len(raw)} | Dropped ABORTED: {dropped_aborted} | Clean rows: {len(df_clean)}")

    # Interval overlap pairing (Cell 8)
    df_clean, total_pairs, total_singles = assign_group_ids(df_clean)
    print(f"Group assignment: {total_pairs} pairs, {total_singles} singletons -> {df_clean['group_id'].nunique()} groups")

    # Mean duration_sec per training class (367 clean rows)
    print("\nMean duration_sec per training class (367 clean rows):")
    dur_stats = df_clean.groupby("video_label")["duration_sec"].agg(["count", "mean", "std"]).round(3)
    for cls_name, row in dur_stats.iterrows():
        print(f"  - {cls_name:<15}: count={int(row['count']):>3}, mean={row['mean']:.3f}s (std={row['std']:.3f}s)")

    # Column definition (Cell 12)
    drop_admin = [
        "quality_status", "quality", "quality_faults", "discard_reason",
        "source_video", "session_id", "rep_number",
        "start_frame", "end_frame", "start_time_sec", "end_time_sec",
        "group_id", "video_label",
    ]
    drop_constant = ["exercise", "arm_variation"]

    df_clean["arm"] = (df_clean["arm"] == "right").astype(int)
    feature_cols = [c for c in df_clean.columns if c not in drop_admin + drop_constant]
    print(f"Features used ({len(feature_cols)} cols): {feature_cols}")

    X_all = df_clean[feature_cols].copy()
    y_all = df_clean["video_label"].copy()
    groups_all = df_clean["group_id"].copy()

    # StratifiedGroupKFold split (Cell 16)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X_all, y_all, groups_all))

    X_train = X_all.iloc[train_idx].copy()
    y_train = y_all.iloc[train_idx].copy()

    print("\nTraining Split Sizes:")
    print(f"  * Option A (293-row Train Split) : {len(X_train)} rows across {groups_all.iloc[train_idx].nunique()} groups")
    print(f"  * Option B (All 367 Clean Rows)  : {len(X_all)} rows across {groups_all.nunique()} groups")

    # -------------------------------------------------------------------------
    # Step 2: Fit Models under Both Training Regimes
    # -------------------------------------------------------------------------
    print("\n[2/6] Fitting Model Sets A & B...")

    # Regime A: Fit on 293-row train split (strictly held-out CV split)
    lr_a = build_pipeline_lr().fit(X_train, y_train)
    dt_a = build_dt_clf(max_depth=4).fit(X_train, y_train)

    # Regime B: Fit on All 367 clean rows (full dataset fit as used in docx scripts)
    lr_b = build_pipeline_lr().fit(X_all, y_all)
    dt_b = build_dt_clf(max_depth=4).fit(X_all, y_all)

    # Kinematic-only LR (no duration_sec or rep_frames_count) for Section 6.2 comparison
    kin_cols = [c for c in feature_cols if c not in ["duration_sec", "rep_frames_count"]]
    print(f"Kinematic-only features ({len(kin_cols)} cols): {kin_cols}")
    lr_kin_a = build_pipeline_lr().fit(X_train[kin_cols], y_train)
    lr_kin_b = build_pipeline_lr().fit(X_all[kin_cols], y_all)

    # -------------------------------------------------------------------------
    # Step 3: Inspect Real-World Test Files (Tests 1-8)
    # -------------------------------------------------------------------------
    print("\n[3/6] Inspecting Real-World Test CSV Paths and Row Counts:")
    loaded_tests = []
    for info in TEST_SESSIONS:
        csv_path = info["path"]
        video = info["video"]
        if video not in gt_labels:
            raise KeyError(f"Video '{video}' not found in {LABEL_FILE}")
        gt = gt_labels[video]
        if not csv_path.is_file():
            print(f"  [ERROR] File not found: {csv_path}")
            continue
        test_df = pd.read_csv(csv_path)
        row_count = len(test_df)
        print(f"  - {info['session']:<6} ({video:<20}): {row_count:>2} rows | Path: {csv_path.relative_to(PROJECT_ROOT)}")
        print(f"           Ground truth: '{gt}' | Source: data/testing/test_labels.csv")

        # Check video_label column
        if "video_label" not in test_df.columns:
            label_val_str = "MISSING"
            label_verdict = "CSV unlabeled (expected)"
        else:
            vl_unique = test_df["video_label"].dropna().unique().tolist()
            label_val_str = str(vl_unique)
            if not vl_unique or vl_unique == ["unlabeled"]:
                label_verdict = "CSV unlabeled (expected)"
            elif set(vl_unique) == {gt}:
                label_verdict = "MATCH"
            else:
                label_verdict = "MISMATCH"
        print(f"           video_label : {label_val_str} vs GT '{gt}' -> {label_verdict}")

        # Check video-name column (e.g. source_video, video_name, filename)
        vcol = None
        for cand in ["source_video", "video_name", "filename"]:
            if cand in test_df.columns:
                vcol = cand
                break
        if vcol is not None:
            v_unique = test_df[vcol].dropna().unique().tolist()
            v_val_str = str(v_unique)
        else:
            v_val_str = "NOT FOUND"
        print(f"           video-name  : {v_val_str} vs Expected '{video}'")

        loaded_tests.append((info, test_df, gt))

    # -------------------------------------------------------------------------
    # Step 4: Evaluate Models & Generate Predictions
    # -------------------------------------------------------------------------
    print("\n[4/6] Running Model Inference Across Tests 1-8...")
    prediction_records = []
    summary_rows_a = []
    summary_rows_b = []

    for info, test_df, gt in loaded_tests:
        session_name = info["session"]
        n_rows = len(test_df)

        # Prepare test features
        tdf = test_df.copy()
        tdf["arm"] = (tdf["arm"] == "right").astype(int)
        X_test = tdf[feature_cols].copy()
        X_test_kin = tdf[kin_cols].copy()

        # Predictions under Regime A (293 rows)
        lr_preds_a = lr_a.predict(X_test)
        dt_preds_a = dt_a.predict(X_test)
        kin_preds_a = lr_kin_a.predict(X_test_kin)

        # Predictions under Regime B (367 rows)
        lr_preds_b = lr_b.predict(X_test)
        dt_preds_b = dt_b.predict(X_test)
        kin_preds_b = lr_kin_b.predict(X_test_kin)

        # Accuracy tallies
        lr_corr_a = int((lr_preds_a == gt).sum())
        dt_corr_a = int((dt_preds_a == gt).sum())
        kin_corr_a = int((kin_preds_a == gt).sum())

        lr_corr_b = int((lr_preds_b == gt).sum())
        dt_corr_b = int((dt_preds_b == gt).sum())
        kin_corr_b = int((kin_preds_b == gt).sum())

        # Predicted label counts for display
        lr_counts_a = pd.Series(lr_preds_a).value_counts().to_dict()
        dt_counts_a = pd.Series(dt_preds_a).value_counts().to_dict()
        lr_counts_b = pd.Series(lr_preds_b).value_counts().to_dict()
        dt_counts_b = pd.Series(dt_preds_b).value_counts().to_dict()

        summary_rows_a.append({
            "session": session_name,
            "video": info["video"],
            "gt": gt,
            "rows": n_rows,
            "lr_corr": lr_corr_a,
            "lr_acc": f"{(lr_corr_a / n_rows) * 100:.1f}%",
            "dt_corr": dt_corr_a,
            "dt_acc": f"{(dt_corr_a / n_rows) * 100:.1f}%",
            "kin_corr": kin_corr_a,
            "lr_pred_counts": lr_counts_a,
            "dt_pred_counts": dt_counts_a,
            "rep_lr_rep": info["report_lr_correct"],
            "rep_dt_rep": info["report_dt_correct"],
            "rep_kin_rep": info["report_kin_correct"],
        })

        summary_rows_b.append({
            "session": session_name,
            "video": info["video"],
            "gt": gt,
            "rows": n_rows,
            "lr_corr": lr_corr_b,
            "lr_acc": f"{(lr_corr_b / n_rows) * 100:.1f}%",
            "dt_corr": dt_corr_b,
            "dt_acc": f"{(dt_corr_b / n_rows) * 100:.1f}%",
            "kin_corr": kin_corr_b,
            "lr_pred_counts": lr_counts_b,
            "dt_pred_counts": dt_counts_b,
            "rep_lr_rep": info["report_lr_correct"],
            "rep_dt_rep": info["report_dt_correct"],
            "rep_kin_rep": info["report_kin_correct"],
        })

        # Save per-rep rows
        for idx in range(n_rows):
            rep_num = test_df.loc[idx, "rep_number"] if "rep_number" in test_df.columns else idx + 1
            arm_val = test_df.loc[idx, "arm"]
            dur_val = round(test_df.loc[idx, "duration_sec"], 3) if "duration_sec" in test_df.columns else None

            prediction_records.append({
                "session": session_name,
                "video": info["video"],
                "rep_number": rep_num,
                "arm": arm_val,
                "duration_sec": dur_val,
                "ground_truth": gt,
                "pred_lr_fit293": lr_preds_a[idx],
                "pred_dt_fit293": dt_preds_a[idx],
                "pred_lr_kin_fit293": kin_preds_a[idx],
                "pred_lr_fit367": lr_preds_b[idx],
                "pred_dt_fit367": dt_preds_b[idx],
                "pred_lr_kin_fit367": kin_preds_b[idx],
            })

    # Save per-rep predictions to CSV
    out_csv = PROJECT_ROOT / "docs/day_one_predictions.csv"
    os.makedirs(out_csv.parent, exist_ok=True)
    pd.DataFrame(prediction_records).to_csv(out_csv, index=False)
    print(f"\nSaved per-rep predictions ({len(prediction_records)} rows) to: {out_csv.relative_to(PROJECT_ROOT)}")

    # -------------------------------------------------------------------------
    # Step 5: Scorecard Tables & Report Comparison
    # -------------------------------------------------------------------------
    for regime_name, summary_rows, n_fit in [
        ("REGIME A (Fitted on 293-row Train Split)", summary_rows_a, 293),
        ("REGIME B (Fitted on All 367 Clean Rows)", summary_rows_b, 367),
    ]:
        print("\n" + "=" * 90)
        print(f"SCORECARD RESULTS: {regime_name}")
        print("=" * 90)

        header = f"{'Session':<7} | {'Video':<20} | {'GT':<10} | {'Rows':<4} | {'LR Correct':<10} | {'DT Correct':<10} | {'LR Predictions':<28} | {'DT Predictions':<28}"
        print(header)
        print("-" * len(header))

        tot_rows = 0
        tot_lr = 0
        tot_dt = 0
        mismatches = []

        for r in summary_rows:
            tot_rows += r["rows"]
            tot_lr += r["lr_corr"]
            tot_dt += r["dt_corr"]

            lr_str = f"{r['lr_corr']}/{r['rows']} ({r['lr_acc']})"
            dt_str = f"{r['dt_corr']}/{r['rows']} ({r['dt_acc']})"
            lr_pred_summary = str(r["lr_pred_counts"])
            dt_pred_summary = str(r["dt_pred_counts"])

            print(f"{r['session']:<7} | {r['video']:<20} | {r['gt']:<10} | {r['rows']:>4} | {lr_str:<10} | {dt_str:<10} | {lr_pred_summary:<28} | {dt_pred_summary:<28}")

            # Check for mismatch against docs/instructor_report.md Section 5
            if r["lr_corr"] != r["rep_lr_rep"]:
                mismatches.append(f"[{r['session']} LR] Script={r['lr_corr']}/{r['rows']} vs Report={r['rep_lr_rep']}/{r['rows']}")
            if r["dt_corr"] != r["rep_dt_rep"]:
                mismatches.append(f"[{r['session']} DT] Script={r['dt_corr']}/{r['rows']} vs Report={r['rep_dt_rep']}/{r['rows']}")

        print("-" * len(header))
        tot_lr_acc = f"{(tot_lr / tot_rows) * 100:.1f}%"
        tot_dt_acc = f"{(tot_dt / tot_rows) * 100:.1f}%"
        print(f"{'OVERALL':<7} | {'8 Sessions':<20} | {'—':<10} | {tot_rows:>4} | {tot_lr}/{tot_rows} ({tot_lr_acc}) | {tot_dt}/{tot_rows} ({tot_dt_acc}) |")

        print("\nComparison against docs/instructor_report.md Section 5 Values:")
        if not mismatches:
            print(f"  >>> PERFECT MATCH: Every single LR and DT session score under {regime_name} matches docs/instructor_report.md Section 5 exactly!")
        else:
            print(f"  >>> Found {len(mismatches)} mismatch(es) under {regime_name}:")
            for m in mismatches:
                print(f"      * {m}")

    # -------------------------------------------------------------------------
    # Test 4 Per-Rep Breakdown (Duration & LR Prediction)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("TEST 4 (without_weights.mov) PER-REP DURATION AND LR PREDICTIONS (REGIME B)")
    print("=" * 90)
    t4_records = [rec for rec in prediction_records if rec["session"] == "Test 4"]
    print(f"{'Rep':<6} | {'Arm':<6} | {'Duration (s)':<12} | {'LR Fit367 Pred':<15} | {'Ground Truth':<12} | {'Correct?'}")
    print("-" * 75)
    for rec in t4_records:
        rep_lbl = f"Rep {rec['rep_number']}"
        is_corr = "CORRECT" if rec["pred_lr_fit367"] == rec["ground_truth"] else "WRONG"
        print(f"{rep_lbl:<6} | {rec['arm']:<6} | {rec['duration_sec']:<12.3f} | {rec['pred_lr_fit367']:<15} | {rec['ground_truth']:<12} | {is_corr}")

    # -------------------------------------------------------------------------
    # Step 6: Section 6.2 Duration/Frames Drop Comparison (Tests 1-4)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("SECTION 6.2 ISOLATION EXPERIMENT: LR WITHOUT DURATION / FRAMES (TESTS 1-4)")
    print("=" * 90)

    for regime_name, summary_rows in [
        ("Regime A (Fit 293)", summary_rows_a),
        ("Regime B (Fit 367)", summary_rows_b),
    ]:
        print(f"\n--- {regime_name} ---")
        print(f"{'Session':<7} | {'Video':<20} | {'Rows':<4} | {'Orig LR (22)':<12} | {'Kin-Only LR (20)':<16} | {'Report Sec 6.2':<15} | {'Match?'}")
        print("-" * 90)

        tot_orig = 0
        tot_kin = 0
        tot_rep = 0
        kin_mismatches = []

        for r in summary_rows[:4]:  # Tests 1-4
            tot_orig += r["lr_corr"]
            tot_kin += r["kin_corr"]
            tot_rep += r["rep_kin_rep"]

            orig_str = f"{r['lr_corr']}/{r['rows']}"
            kin_str = f"{r['kin_corr']}/{r['rows']}"
            rep_str = f"{r['rep_kin_rep']}/{r['rows']}"
            is_match = "MATCH" if r["kin_corr"] == r["rep_kin_rep"] else "MISMATCH"
            if not is_match == "MATCH":
                kin_mismatches.append(f"{r['session']}: Script={kin_str} vs Report={rep_str}")

            print(f"{r['session']:<7} | {r['video']:<20} | {r['rows']:>4} | {orig_str:<12} | {kin_str:<16} | {rep_str:<15} | {is_match}")

        print("-" * 90)
        tot_orig_str = f"{tot_orig}/80 ({(tot_orig/80)*100:.1f}%)"
        tot_kin_str = f"{tot_kin}/80 ({(tot_kin/80)*100:.1f}%)"
        tot_rep_str = f"{tot_rep}/80 ({(tot_rep/80)*100:.1f}%)"
        print(f"{'TOTAL':<7} | {'4 Sessions':<20} | {80:>4} | {tot_orig_str:<12} | {tot_kin_str:<16} | {tot_rep_str:<15} |")

        if not kin_mismatches:
            print(f"  >>> Kinematic-only LR values match Section 6.2 exactly under {regime_name}!")
        else:
            print(f"  >>> Kinematic-only LR mismatches under {regime_name}: {kin_mismatches}")

    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE. All numbers reproduced directly from repo files.")
    print("=" * 80)


if __name__ == "__main__":
    main()
