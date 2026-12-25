#!/usr/bin/env python3
"""Compare 60 fps (all frames) vs 30 fps (every second frame) on recorded videos.

Runs the existing offline pipeline twice per video on the same machine and
settings:
  1. All frames (native timestamps)
  2. Every second frame (real source timestamps preserved by setting fps = src_fps / 2)

Scores both runs with:
  - Frozen original classifier (models/curl_form_classifier.joblib, 22 features)
    - At 30 fps: reported as-is AND with rep_frames_count doubled (* 2)
  - candidate_d15 (15 features, default from sibling worktree)

Does NOT modify any source videos, models, or thresholds.
Do NOT run without explicit VIDEO PROCESSING APPROVED authorization
(see docs/agent_rule_no_video_reprocessing.md).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.batch.aggregation import (
    extract_rep_features_from_csvs,
    load_label_mapping,
    save_consolidated_dataset,
)
from src.camera.camera import Camera
from src.main import parse_args, run_pipeline
from src.pose.estimator import PoseEstimator


DEFAULT_TEST_VIDEOS: List[Tuple[str, str]] = [
    ("Test 1", "data/testing/test1/testing_curl_input/testing_curls2.mov"),
    ("Test 2", "data/testing/test2/testing_curl_input2/testing_curls.mov"),
    ("Test 3", "data/testing/test3/testing_curl_input3/my_curls.mov"),
    ("Test 4", "data/testing/test4/testing_curl_input4/without_weights.mov"),
    ("Test 5", "data/testing/test5/testing_curl_input5/without_weights2.mov"),
    ("Test 8", "data/testing/test8/testing_curl_input8/swing2.mov"),
]

DEFAULT_ORIGINAL_MODEL = "models/curl_form_classifier.joblib"
DEFAULT_ORIGINAL_META = "models/curl_form_classifier_meta.json"
DEFAULT_CANDIDATE_MODEL = (
    "../gym-form-coach-retrain-sessions/experiments/retrain_dec7/candidate_d15.joblib"
)
DEFAULT_CANDIDATE_META = (
    "../gym-form-coach-retrain-sessions/experiments/retrain_dec7/candidate_d15_meta.json"
)
DEFAULT_LABELS_FILE = "data/testing/test_labels.csv"

PASS_MAX_CORRECT_DROP = 4


class EverySecondFrameCamera(Camera):
    """Camera wrapper that yields every 2nd frame while preserving real timestamps.

    In src/main.py:
        frame_idx += 1
        elapsed_sec = (frame_idx - 1) / camera.fps
    Reporting fps = source_fps / 2.0 produces exact real timestamps for frames
    0, 2, 4, ... -> 0, 2/src_fps, 4/src_fps, ...
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._emitted_count = 0

    @property
    def fps(self) -> float:
        return self._fps / 2.0

    def read_frame(self, return_timestamp: bool = False):
        if self._emitted_count > 0:
            # Skip one intervening source frame without decoding/resizing pixels.
            if not self.grab_frame():
                if return_timestamp:
                    return False, None, 0.0
                return False, None
        result = super().read_frame(return_timestamp=return_timestamp)
        if result[0]:
            self._emitted_count += 1
        return result


class TimedPoseEstimator(PoseEstimator):
    """PoseEstimator wrapper that accumulates wall-clock time spent in estimate()."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.total_pose_sec: float = 0.0
        self.pose_frames: int = 0

    def estimate(self, frame_bgr, timestamp_sec=None, frame_index=None):
        t0 = time.perf_counter()
        result = super().estimate(
            frame_bgr,
            timestamp_sec=timestamp_sec,
            frame_index=frame_index,
        )
        self.total_pose_sec += time.perf_counter() - t0
        self.pose_frames += 1
        return result


def build_offline_args(video_path: str, raw_csv_path: str) -> argparse.Namespace:
    """Match src/batch/batch_processor.py offline pipeline settings exactly."""
    pipeline_args = [
        "--video", video_path,
        "--direct-active",
        "--skip-practice-calibration",
        "--target-reps", "999",
        "--playback-speed", "0.0",
        "--record-csv", raw_csv_path,
        "--filter-cutoff", "6.0",
        "--filter-order", "4",
        "--batch-mode",
        "--max-missing-frames", "180",
        "--max-missing-duration", "3.0",
        "--headless",
    ]
    return parse_args(pipeline_args)


def run_single_pass(
    video_path: Path,
    out_dir: Path,
    label: str,
    step: int,
) -> Dict[str, Any]:
    """Run one offline pipeline pass (step=1 all frames, step=2 every 2nd frame)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = out_dir / "angles.csv"
    filtered_csv = out_dir / "angles_filtered.csv"
    reps_csv = out_dir / "angles_reps.csv"
    dataset_csv = out_dir / "curls_dataset_reps.csv"

    parsed = build_offline_args(str(video_path), str(raw_csv))

    pose_instances: List[TimedPoseEstimator] = []

    def make_estimator(*args: Any, **kwargs: Any) -> TimedPoseEstimator:
        est = TimedPoseEstimator(*args, **kwargs)
        pose_instances.append(est)
        return est

    camera_cls = EverySecondFrameCamera if step == 2 else Camera

    t0 = time.perf_counter()
    with patch("src.main.Camera", camera_cls), patch("src.main.PoseEstimator", make_estimator):
        exit_code = run_pipeline(parsed)
    wall_sec = time.perf_counter() - t0

    if exit_code != 0:
        raise RuntimeError(f"run_pipeline failed with exit code {exit_code} for {video_path} (step={step})")

    total_pose_sec = sum(e.total_pose_sec for e in pose_instances)
    pose_frames = sum(e.pose_frames for e in pose_instances)
    pose_ms_per_frame = (total_pose_sec / pose_frames * 1000.0) if pose_frames > 0 else float("nan")

    rep_records: List[Dict[str, Any]] = []
    if reps_csv.is_file():
        rep_records = extract_rep_features_from_csvs(
            filtered_csv_path=str(filtered_csv),
            reps_csv_path=str(reps_csv),
            source_video=video_path.name,
            video_label=label,
        )
    save_consolidated_dataset(rep_records, str(dataset_csv))

    return {
        "step": step,
        "frames_processed": pose_frames,
        "wall_time_sec": round(wall_sec, 3),
        "total_pose_sec": round(total_pose_sec, 3),
        "pose_ms_per_frame": round(pose_ms_per_frame, 3) if not np.isnan(pose_ms_per_frame) else None,
        "raw_csv": str(raw_csv),
        "filtered_csv": str(filtered_csv),
        "reps_csv": str(reps_csv),
        "dataset_csv": str(dataset_csv),
    }


def filter_kept_reps(df: pd.DataFrame) -> pd.DataFrame:
    """Exclude ABORTED_RETURNED_TO_REST, matching src/inference/analyze_video.py."""
    if df.empty:
        return df.copy()
    if "discard_reason" in df.columns:
        reasons = df["discard_reason"].fillna("").astype(str).str.strip().str.upper()
        return df.loc[reasons != "ABORTED_RETURNED_TO_REST"].copy().reset_index(drop=True)
    return df.copy().reset_index(drop=True)


def score_reps(
    df: pd.DataFrame,
    model_path: Path,
    meta_path: Path,
    double_rep_frames: bool = False,
) -> pd.DataFrame:
    """Score kept rep rows with a frozen joblib classifier and metadata JSON."""
    kept = filter_kept_reps(df)
    if kept.empty:
        return pd.DataFrame(
            columns=["arm", "rep_number", "start_time_sec", "min_elbow_angle", "predicted_class", "video_label"]
        )

    with meta_path.open("r", encoding="utf-8") as mf:
        meta = json.load(mf)
    feature_names: List[str] = meta["feature_names"]

    feats = kept.copy()
    raw_arms = feats["arm"].astype(str).str.lower().str.strip()
    feats["arm"] = raw_arms.map(lambda v: 1 if v in ("right", "1") else 0)
    if double_rep_frames and "rep_frames_count" in feats.columns:
        feats["rep_frames_count"] = feats["rep_frames_count"].astype(float) * 2.0

    missing = sorted(set(feature_names).difference(feats.columns))
    if missing:
        raise ValueError(f"Missing feature columns for {model_path.name}: {missing}")

    clf = joblib.load(model_path)
    preds = clf.predict(feats.loc[:, feature_names])

    out = pd.DataFrame({
        "arm": raw_arms.map(lambda v: "right" if v in ("right", "1") else "left"),
        "rep_number": kept["rep_number"].astype(int),
        "start_time_sec": kept["start_time_sec"].astype(float) if "start_time_sec" in kept.columns else np.nan,
        "min_elbow_angle": kept["min_elbow_angle"].astype(float) if "min_elbow_angle" in kept.columns else np.nan,
        "video_label": kept["video_label"].astype(str).str.strip().str.lower(),
        "predicted_class": [str(p) for p in preds],
    })
    return out


def pair_and_diff(
    df60: pd.DataFrame,
    df30: pd.DataFrame,
) -> Dict[str, Any]:
    """Compare predictions and peak elbow angle (min_elbow_angle) between 60 and 30 fps."""
    merged = df60.merge(
        df30,
        on=["arm", "rep_number"],
        suffixes=("_60", "_30"),
        how="inner",
    )
    changed_rows: List[Dict[str, Any]] = []
    angle_diffs: List[Dict[str, Any]] = []

    for _, row in merged.iterrows():
        diff_deg = (
            round(float(row["min_elbow_angle_30"] - row["min_elbow_angle_60"]), 3)
            if pd.notna(row["min_elbow_angle_60"]) and pd.notna(row["min_elbow_angle_30"])
            else None
        )
        angle_diffs.append({
            "arm": row["arm"],
            "rep_number": int(row["rep_number"]),
            "min_elbow_60": round(float(row["min_elbow_angle_60"]), 3) if pd.notna(row["min_elbow_angle_60"]) else None,
            "min_elbow_30": round(float(row["min_elbow_angle_30"]), 3) if pd.notna(row["min_elbow_angle_30"]) else None,
            "diff_30_minus_60_deg": diff_deg,
        })
        if row["predicted_class_60"] != row["predicted_class_30"]:
            changed_rows.append({
                "arm": row["arm"],
                "rep_number": int(row["rep_number"]),
                "pred_60": row["predicted_class_60"],
                "pred_30": row["predicted_class_30"],
            })

    valid_diffs = [abs(d["diff_30_minus_60_deg"]) for d in angle_diffs if d["diff_30_minus_60_deg"] is not None]
    return {
        "n_paired": int(len(merged)),
        "n_changed": int(len(changed_rows)),
        "changed_predictions": changed_rows,
        "peak_elbow_angle_diffs": angle_diffs,
        "mean_abs_peak_elbow_diff_deg": round(float(np.mean(valid_diffs)), 3) if valid_diffs else None,
        "max_abs_peak_elbow_diff_deg": round(float(np.max(valid_diffs)), 3) if valid_diffs else None,
    }


def evaluate_pass_rule(video_reports: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Apply pre-registered pass rule.

    PASS iff:
      1. Every video has the exact same rep count at 30 fps as at 60 fps.
      2. For each model (original as-is, candidate_d15), total correct rows
         fall by no more than 4 (correct_60 - correct_30 <= 4).
    """
    rep_count_mismatches = [
        vr["session"] for vr in video_reports if vr["rep_count_60"] != vr["rep_count_30"]
    ]

    orig_c60 = sum(vr["models"]["original"]["correct_60"] for vr in video_reports)
    orig_c30 = sum(vr["models"]["original"]["correct_30"] for vr in video_reports)
    orig_d30 = sum(vr["models"]["original_repframes_x2"]["correct_30"] for vr in video_reports)
    cand_c60 = sum(vr["models"]["candidate_d15"]["correct_60"] for vr in video_reports)
    cand_c30 = sum(vr["models"]["candidate_d15"]["correct_30"] for vr in video_reports)

    orig_drop = orig_c60 - orig_c30
    orig_x2_drop = orig_c60 - orig_d30
    cand_drop = cand_c60 - cand_c30

    passed = (
        len(rep_count_mismatches) == 0
        and orig_drop <= PASS_MAX_CORRECT_DROP
        and cand_drop <= PASS_MAX_CORRECT_DROP
    )
    return {
        "verdict": "PASS" if passed else "FAIL",
        "max_allowed_correct_drop": PASS_MAX_CORRECT_DROP,
        "rep_count_mismatches": rep_count_mismatches,
        "original": {"correct_60": orig_c60, "correct_30": orig_c30, "drop": orig_drop},
        "original_repframes_x2": {"correct_60": orig_c60, "correct_30": orig_d30, "drop": orig_x2_drop},
        "candidate_d15": {"correct_60": cand_c60, "correct_30": cand_c30, "drop": cand_drop},
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare 60 fps vs 30 fps offline pipeline runs on day-one Tests 1-5 and 8."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/fps_60_vs_30_output",
        help="Directory for comparison outputs (original files untouched).",
    )
    parser.add_argument("--labels-file", type=str, default=DEFAULT_LABELS_FILE)
    parser.add_argument("--original-model", type=str, default=DEFAULT_ORIGINAL_MODEL)
    parser.add_argument("--original-meta", type=str, default=DEFAULT_ORIGINAL_META)
    parser.add_argument("--candidate-model", type=str, default=DEFAULT_CANDIDATE_MODEL)
    parser.add_argument("--candidate-meta", type=str, default=DEFAULT_CANDIDATE_META)
    parser.add_argument(
        "--sessions",
        nargs="*",
        default=None,
        help="Optional subset of sessions to run (e.g. 'Test 1' 'Test 2'). Defaults to Tests 1-5 and 8.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify paths and configuration without opening or processing any video.",
    )
    args = parser.parse_args()

    out_root = Path(args.output_dir).resolve()
    orig_model = Path(args.original_model).resolve()
    orig_meta = Path(args.original_meta).resolve()
    cand_model = Path(args.candidate_model).resolve()
    cand_meta = Path(args.candidate_meta).resolve()
    label_mapping = load_label_mapping(args.labels_file)

    selected = DEFAULT_TEST_VIDEOS
    if args.sessions:
        want = {s.strip().lower() for s in args.sessions}
        selected = [(s, p) for s, p in DEFAULT_TEST_VIDEOS if s.lower() in want]

    if not selected:
        print("[ERROR] No matching sessions selected.", file=sys.stderr)
        return 1

    # Validate files exist before starting.
    for path in (orig_model, orig_meta, cand_model, cand_meta):
        if not path.is_file():
            print(f"[ERROR] Missing required file: {path}", file=sys.stderr)
            return 1
    for session_name, rel_video in selected:
        v_path = (REPO_ROOT / rel_video).resolve()
        if not v_path.is_file():
            print(f"[ERROR] Missing video for {session_name}: {v_path}", file=sys.stderr)
            return 1

    if args.dry_run:
        print("[DRY RUN] All videos, labels, and models verified. No videos processed.")
        for session_name, rel_video in selected:
            v_name = Path(rel_video).name
            lbl = label_mapping.get(v_name.lower(), "unlabeled")
            print(f"  - {session_name}: {rel_video} (label={lbl})")
        print(f"  - original model:  {orig_model}")
        print(f"  - candidate_d15:   {cand_model}")
        print(f"  - output dir:      {out_root}")
        return 0

    out_root.mkdir(parents=True, exist_ok=True)
    video_reports: List[Dict[str, Any]] = []

    for session_name, rel_video in selected:
        v_path = (REPO_ROOT / rel_video).resolve()
        v_stem = v_path.stem
        label = label_mapping.get(v_path.name.lower(), "unlabeled")

        print(f"\n=== {session_name}: {v_path.name} (label={label}) ===")
        res60 = run_single_pass(v_path, out_root / v_stem / "fps60_all_frames", label=label, step=1)
        res30 = run_single_pass(v_path, out_root / v_stem / "fps30_every_2nd", label=label, step=2)

        df60 = pd.read_csv(res60["dataset_csv"])
        df30 = pd.read_csv(res30["dataset_csv"])

        s_orig_60 = score_reps(df60, orig_model, orig_meta, double_rep_frames=False)
        s_orig_30 = score_reps(df30, orig_model, orig_meta, double_rep_frames=False)
        s_orig_30_x2 = score_reps(df30, orig_model, orig_meta, double_rep_frames=True)

        s_cand_60 = score_reps(df60, cand_model, cand_meta, double_rep_frames=False)
        s_cand_30 = score_reps(df30, cand_model, cand_meta, double_rep_frames=False)

        orig_diff = pair_and_diff(s_orig_60, s_orig_30)
        orig_x2_diff = pair_and_diff(s_orig_60, s_orig_30_x2)
        cand_diff = pair_and_diff(s_cand_60, s_cand_30)

        vr = {
            "session": session_name,
            "video": v_path.name,
            "label": label,
            "rep_count_60": int(len(s_orig_60)),
            "rep_count_30": int(len(s_orig_30)),
            "fps60": res60,
            "fps30": res30,
            "peak_elbow_angle_diffs": orig_diff["peak_elbow_angle_diffs"],
            "mean_abs_peak_elbow_diff_deg": orig_diff["mean_abs_peak_elbow_diff_deg"],
            "max_abs_peak_elbow_diff_deg": orig_diff["max_abs_peak_elbow_diff_deg"],
            "models": {
                "original": {
                    "correct_60": int((s_orig_60["predicted_class"] == s_orig_60["video_label"]).sum()),
                    "correct_30": int((s_orig_30["predicted_class"] == s_orig_30["video_label"]).sum()),
                    "n_changed": orig_diff["n_changed"],
                    "changed_predictions": orig_diff["changed_predictions"],
                },
                "original_repframes_x2": {
                    "correct_60": int((s_orig_60["predicted_class"] == s_orig_60["video_label"]).sum()),
                    "correct_30": int((s_orig_30_x2["predicted_class"] == s_orig_30_x2["video_label"]).sum()),
                    "n_changed": orig_x2_diff["n_changed"],
                    "changed_predictions": orig_x2_diff["changed_predictions"],
                },
                "candidate_d15": {
                    "correct_60": int((s_cand_60["predicted_class"] == s_cand_60["video_label"]).sum()),
                    "correct_30": int((s_cand_30["predicted_class"] == s_cand_30["video_label"]).sum()),
                    "n_changed": cand_diff["n_changed"],
                    "changed_predictions": cand_diff["changed_predictions"],
                },
            },
        }
        video_reports.append(vr)

        # Save incremental progress after each video
        partial_path = out_root / "comparison_report_partial.json"
        with partial_path.open("w", encoding="utf-8") as pf:
            json.dump({"videos": video_reports}, pf, indent=2)

    summary = evaluate_pass_rule(video_reports)
    report = {"summary": summary, "videos": video_reports}
    report_path = out_root / "comparison_report.json"
    with report_path.open("w", encoding="utf-8") as rf:
        json.dump(report, rf, indent=2)

    print("\n" + "=" * 78)
    print(f"VERDICT: {summary['verdict']}")
    print(f"Rep count mismatches: {summary['rep_count_mismatches']}")
    print(f"original:              60fps={summary['original']['correct_60']} | 30fps={summary['original']['correct_30']} | drop={summary['original']['drop']}")
    print(f"original (rep_fr x2):  60fps={summary['original_repframes_x2']['correct_60']} | 30fps={summary['original_repframes_x2']['correct_30']} | drop={summary['original_repframes_x2']['drop']}")
    print(f"candidate_d15:         60fps={summary['candidate_d15']['correct_60']} | 30fps={summary['candidate_d15']['correct_30']} | drop={summary['candidate_d15']['drop']}")
    print(f"Saved report -> {report_path}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
