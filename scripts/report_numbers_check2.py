#!/usr/bin/env python3
"""scripts/report_numbers_check2.py

Round-2 evidence gathering for docs/instructor_report.md.
Reuses the same code path as scripts/eval_day_one.py.
Read-only: does not modify any model, dataset, or documentation file.
Saves full output to docs/evidence/round2_output.txt.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for p in [str(REPO_ROOT), str(SCRIPT_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from scripts.eval_day_one import (
        PROJECT_ROOT, TRAIN_CSV_MAP, TEST_SESSIONS, RANDOM_STATE,
        load_ground_truth_labels, assign_group_ids, build_pipeline_lr, build_dt_clf,
    )
except ImportError:
    from eval_day_one import (
        PROJECT_ROOT, TRAIN_CSV_MAP, TEST_SESSIONS, RANDOM_STATE,
        load_ground_truth_labels, assign_group_ids, build_pipeline_lr, build_dt_clf,
    )


def print_header(title: str, out):
    line = "\n" + "=" * 100 + "\n" + title + "\n" + "=" * 100
    print(line)
    out.append(line)


def pprint(msg: str, out):
    print(msg)
    out.append(msg)


def load_training_data():
    dfs = []
    for src, path in TRAIN_CSV_MAP.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing training CSV: {path}")
        d = pd.read_csv(path)
        d["source_video"] = src
        dfs.append(d)
    raw = pd.concat(dfs, ignore_index=True)
    if "discard_reason" not in raw.columns:
        raw["discard_reason"] = "clean"
    else:
        raw["discard_reason"] = raw["discard_reason"].fillna("clean")
    raw.loc[raw["video_label"] == "unlabeled", "video_label"] = "good"
    df_clean = raw[raw["discard_reason"] != "ABORTED_RETURNED_TO_REST"].copy().reset_index(drop=True)
    df_clean, _, _ = assign_group_ids(df_clean)

    drop_admin = [
        "quality_status", "quality", "quality_faults", "discard_reason",
        "source_video", "session_id", "rep_number",
        "start_frame", "end_frame", "start_time_sec", "end_time_sec",
        "group_id", "video_label",
    ]
    drop_constant = ["exercise", "arm_variation"]
    df_clean["arm"] = (df_clean["arm"] == "right").astype(int)
    feature_cols = [c for c in df_clean.columns if c not in drop_admin + drop_constant]
    kin_cols = [c for c in feature_cols if c not in ["duration_sec", "rep_frames_count"]]

    return raw, df_clean, feature_cols, kin_cols


def main():
    output_lines = []

    gt_labels = load_ground_truth_labels()
    raw_train, df_clean, feature_cols, kin_cols = load_training_data()

    X_all = df_clean[feature_cols].copy()
    y_all = df_clean["video_label"].copy()

    # Fit Regime B: all 367 clean rows
    lr_22 = build_pipeline_lr(random_state=RANDOM_STATE).fit(X_all, y_all)
    lr_20 = build_pipeline_lr(random_state=RANDOM_STATE).fit(X_all[kin_cols], y_all)

    classes = list(lr_22.named_steps["clf"].classes_)
    good_idx = classes.index("good")

    # =========================================================================
    # ITEM a: Test 4 per-row detail
    # =========================================================================
    print_header("[Item a] Test 4 (without_weights.mov): per-row detail in order", output_lines)
    t4_info = TEST_SESSIONS[3]
    t4_df = pd.read_csv(t4_info["path"])

    msg = f"File   : {t4_info['path'].relative_to(PROJECT_ROOT)} ({len(t4_df)} rows)"
    pprint(msg, output_lines)
    msg = "Code   : t4_df[['rep_number','arm','duration_sec','mean_torso_dev','max_torso_dev','max_upper_arm_dev','mean_shoulder_tilt']]"
    pprint(msg, output_lines)
    pprint("Plus   : lr_22.predict / lr_22.predict_proba(..., good_idx)", output_lines)
    pprint("", output_lines)

    t4_feat = t4_df.copy()
    t4_feat["arm"] = (t4_feat["arm"] == "right").astype(int)
    lr_preds = lr_22.predict(t4_feat[feature_cols])
    lr_probs = lr_22.predict_proba(t4_feat[feature_cols])[:, good_idx]

    # Sort by rep_number then arm for display
    t4_sorted = t4_df.copy()
    t4_sorted["pred_lr"] = lr_preds
    t4_sorted["prob_good"] = lr_probs

    hdr = (f"{'Rep':>4} | {'Arm':<6} | {'duration_sec':>12} | {'mean_torso_dev':>14} | "
           f"{'max_torso_dev':>13} | {'max_upper_arm_dev':>17} | {'mean_shoulder_tilt':>18} | "
           f"{'pred_lr':<15} | {'P(good)':>8}")
    pprint(hdr, output_lines)
    pprint("-" * len(hdr), output_lines)

    for _, row in t4_sorted.iterrows():
        line = (f"{int(row['rep_number']):>4} | {row['arm']:<6} | {row['duration_sec']:>12.3f} | "
                f"{row['mean_torso_dev']:>14.2f} | {row['max_torso_dev']:>13.2f} | "
                f"{row['max_upper_arm_dev']:>17.2f} | {row['mean_shoulder_tilt']:>18.3f} | "
                f"{row['pred_lr']:<15} | {row['prob_good']*100:>7.1f}%")
        pprint(line, output_lines)

    # =========================================================================
    # ITEM b: One-row-per-source comparison table
    # =========================================================================
    print_header("[Item b] Cross-source feature means (4 training videos + Tests 1-8)", output_lines)

    STAT_COLS = ["duration_sec", "mean_torso_dev", "max_torso_dev",
                 "max_upper_arm_dev", "mean_shoulder_tilt", "max_shoulder_tilt"]

    pprint(f"Code : df.groupby('source')[cols].mean() across training CSVs and test CSVs", output_lines)
    pprint(f"Cols : {STAT_COLS}", output_lines)
    pprint("", output_lines)

    # Header
    col_w = 12
    source_w = 32
    hdr_parts = [f"{'Source':<{source_w}}"] + [f"{c:>{col_w}}" for c in STAT_COLS]
    hdr = " | ".join(hdr_parts)
    sep = "-" * len(hdr)
    pprint(hdr, output_lines)
    pprint(sep, output_lines)

    def print_row(label: str, df: pd.DataFrame):
        vals = []
        for c in STAT_COLS:
            if c in df.columns:
                vals.append(f"{df[c].mean():>{col_w}.3f}")
            else:
                vals.append(f"{'N/A':>{col_w}}")
        parts = [f"{label:<{source_w}}"] + vals
        line = " | ".join(parts)
        pprint(line, output_lines)

    # 4 training videos (from df_clean, groupby source_video using raw_train)
    # Reconstruct source_video label on df_clean from raw_train index mapping
    # Simpler: load from TRAIN_CSV_MAP directly
    for src, path in TRAIN_CSV_MAP.items():
        d = pd.read_csv(path)
        d2 = d[d.get("discard_reason", pd.Series(["clean"] * len(d))).fillna("clean") != "ABORTED_RETURNED_TO_REST"]
        label = f"TRAIN: {src}"
        print_row(label, d2)

    pprint(sep, output_lines)

    # Tests 1-8
    for info in TEST_SESSIONS:
        d = pd.read_csv(info["path"])
        label = f"{info['session']}: {info['video']}"
        print_row(label, d)

    # =========================================================================
    # ITEM c: Training rows with duration_sec < 0.8
    # =========================================================================
    print_header("[Item c] All training rows with duration_sec < 0.8 s", output_lines)

    pprint(f"Code : raw_train[raw_train['duration_sec'] < 0.8] (all 4 training CSVs merged, before ABORTED drop)", output_lines)

    # reload raw_train with original columns
    all_raw = []
    for src, path in TRAIN_CSV_MAP.items():
        d = pd.read_csv(path)
        d["_source"] = src
        all_raw.append(d)
    raw_all = pd.concat(all_raw, ignore_index=True)

    sub_lt08 = raw_all[raw_all["duration_sec"] < 0.8].copy()
    if len(sub_lt08) == 0:
        pprint("RESULT: No rows found with duration_sec < 0.8 s", output_lines)
    else:
        display_cols = ["_source", "rep_number", "arm", "discard_reason",
                        "start_time_sec", "end_time_sec", "rep_frames_count", "quality_status", "duration_sec"]
        for c in display_cols:
            if c not in sub_lt08.columns:
                sub_lt08[c] = "MISSING"
        pprint(f"Found {len(sub_lt08)} row(s):", output_lines)
        hdr2 = " | ".join([f"{c:<22}" for c in display_cols])
        pprint(hdr2, output_lines)
        pprint("-" * len(hdr2), output_lines)
        for _, row in sub_lt08.iterrows():
            vals = " | ".join([f"{str(row[c]):<22}" for c in display_cols])
            pprint(vals, output_lines)

    # =========================================================================
    # ITEM d: Test 5 prediction counts for 20-feature LR
    # =========================================================================
    print_header("[Item d] Test 5 (without_weights2.mov): prediction counts for 20-feature LR (fit 367)", output_lines)
    t5_info = TEST_SESSIONS[4]
    t5_df = pd.read_csv(t5_info["path"])
    t5_feat = t5_df.copy()
    t5_feat["arm"] = (t5_feat["arm"] == "right").astype(int)

    pprint(f"File   : {t5_info['path'].relative_to(PROJECT_ROOT)} ({len(t5_df)} rows)", output_lines)
    pprint("Code   : pd.Series(lr_20.predict(t5_feat[kin_cols])).value_counts()", output_lines)
    pprint("", output_lines)

    p20 = lr_20.predict(t5_feat[kin_cols])
    counts = pd.Series(p20).value_counts()
    for cls_name, cnt in counts.items():
        line = f"  {cls_name:<20}: {cnt:>3} / {len(t5_df)} ({cnt/len(t5_df)*100:.1f}%)"
        pprint(line, output_lines)

    pprint("", output_lines)
    pprint("Per-row predictions:", output_lines)
    pprint(f"{'Rep':>4} | {'Arm':<6} | {'20-feat pred':<20} | {'22-feat pred':<20}", output_lines)
    pprint("-" * 60, output_lines)
    p22 = lr_22.predict(t5_feat[feature_cols])
    for i, (_, row) in enumerate(t5_df.iterrows()):
        pprint(f"{int(row['rep_number']):>4} | {row['arm']:<6} | {p20[i]:<20} | {p22[i]:<20}", output_lines)

    # =========================================================================
    # Save output
    # =========================================================================
    output_path = PROJECT_ROOT / "docs" / "evidence" / "round2_output.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write("\n".join(output_lines))
    print(f"\n[SAVED] Full output written to {output_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
