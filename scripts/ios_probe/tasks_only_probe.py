#!/usr/bin/env python3
"""Run the explicitly approved Tasks-only pose comparison on existing clips."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from src import main as main_module
from src.batch.aggregation import extract_rep_features_from_csvs
from src.camera.camera import Camera
from src.geometry import extract_squat_angles
from src.inference.analyze_video import classify_dataframe
from src.pose.landmarks import Landmark, POSE_LANDMARK_NAMES, PoseResult
from src.recording import AngleRecorder

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
)
IOS_SETUP_URL = "https://developers.google.com/edge/mediapipe/solutions/setup_ios"
ANGLE_FIELDS = (
    "left_elbow",
    "right_elbow",
    "left_upper_arm",
    "right_upper_arm",
    "left_upper_arm_dev",
    "right_upper_arm_dev",
    "left_wrist_lateral_dev",
    "right_wrist_lateral_dev",
    "torso",
    "torso_dev",
    "shoulder_tilt",
)
NO_POSE_FIELDS = ANGLE_FIELDS


def _finite(value: Any) -> Optional[float]:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def _read_csv(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader.fieldnames), list(reader)


def _write_csv(path: Path, fields: Sequence[str], rows: Sequence[Dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _setup_model(model_path: Path, confidence: float) -> Any:
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=confidence,
        min_pose_presence_confidence=confidence,
        min_tracking_confidence=confidence,
        output_segmentation_masks=False,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def _resize_like_pipeline(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    if width > 1280 or height > 720:
        scale = min(1280 / width, 720 / height)
        size = (max(1, int(width * scale)), max(1, int(height * scale)))
        return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    return frame


def _task_result_to_pose(
    result: Any,
    timestamp_sec: float,
    frame_index: int,
) -> PoseResult:
    def convert(raw_landmarks: Iterable[Any]) -> List[Landmark]:
        return [
            Landmark(
                id=index,
                name=POSE_LANDMARK_NAMES.get(index, f"LANDMARK_{index}"),
                x=float(lm.x),
                y=float(lm.y),
                z=float(lm.z),
                visibility=float(getattr(lm, "visibility", 1.0)),
            )
            for index, lm in enumerate(raw_landmarks)
        ]

    image = convert(result.pose_landmarks[0]) if result.pose_landmarks else []
    world = convert(result.pose_world_landmarks[0]) if result.pose_world_landmarks else []
    return PoseResult(
        has_pose=bool(image),
        landmarks=image,
        world_landmarks=world,
        timestamp_sec=timestamp_sec,
        frame_index=frame_index,
    )


def _benchmark(
    clip: Path,
    frame_limit: int,
    model_path: Path,
    confidence: float,
) -> Tuple[int, float, float, int]:
    capture = cv2.VideoCapture(str(clip))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open clip: {clip}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or total_frames <= 0:
        capture.release()
        raise RuntimeError(f"Invalid frame metadata for {clip}")
    count = min(frame_limit, total_frames)
    landmarker = _setup_model(model_path, confidence)
    start = time.perf_counter()
    try:
        for frame_index in range(1, count + 1):
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError(f"EOF during timing at frame {frame_index}: {clip}")
            frame = _resize_like_pipeline(frame)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            timestamp_ms = int(round((frame_index - 1) / fps * 1000.0))
            landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)),
                timestamp_ms,
            )
    finally:
        elapsed = time.perf_counter() - start
        landmarker.close()
        capture.release()
    return count, elapsed, elapsed / count, total_frames


class _ProgressTasksEstimator:
    def __init__(
        self,
        model_path: Path,
        pose_output: Path,
        frame_total: int,
        confidence: float,
    ) -> None:
        self._landmarker = _setup_model(model_path, confidence)
        self._output = gzip.open(pose_output, "wt", encoding="utf-8")
        self._frame_total = frame_total
        self._start = time.perf_counter()
        self._frames = 0
        self._confidence = confidence
        self.no_pose_frames = 0

    def estimate(
        self,
        frame_bgr: np.ndarray,
        timestamp_sec: Optional[float] = None,
        frame_index: Optional[int] = None,
    ) -> PoseResult:
        timestamp = float(timestamp_sec or 0.0)
        index = int(frame_index or self._frames + 1)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)),
            int(round(timestamp * 1000.0)),
        )
        pose = _task_result_to_pose(result, timestamp, index)
        metrics = extract_squat_angles(pose, min_visibility=self._confidence)
        if not pose.has_pose:
            self.no_pose_frames += 1
        self._output.write(
            json.dumps(
                {
                    "frame_index": index,
                    "timestamp_sec": timestamp,
                    "has_pose": pose.has_pose,
                    "image_landmarks": [
                        {
                            "id": lm.id,
                            "name": lm.name,
                            "x": lm.x,
                            "y": lm.y,
                            "z": lm.z,
                            "visibility": lm.visibility,
                        }
                        for lm in pose.landmarks
                    ],
                    "world_landmarks": [
                        {
                            "id": lm.id,
                            "name": lm.name,
                            "x": lm.x,
                            "y": lm.y,
                            "z": lm.z,
                            "visibility": lm.visibility,
                        }
                        for lm in pose.world_landmarks
                    ],
                    "metrics": _jsonable(metrics.to_dict()),
                },
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        )
        self._frames += 1
        if self._frames % 500 == 0:
            self._output.flush()
            elapsed = time.perf_counter() - self._start
            print(
                f"[progress] {self._frames}/{self._frame_total} frames, elapsed {elapsed:.1f}s",
                flush=True,
            )
        return pose

    def close(self) -> None:
        try:
            self._landmarker.close()
        finally:
            self._output.close()


def _run_tasks(
    clip: Path,
    frame_limit: Optional[int],
    model_path: Path,
    confidence: float,
    output_dir: Path,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = output_dir / "angles.csv"
    pose_jsonl = output_dir / "tasks_landmarks.jsonl.gz"
    original_camera = main_module.Camera
    original_estimator = main_module.PoseEstimator
    created_estimators: List[_ProgressTasksEstimator] = []

    class LimitedCamera(Camera):
        def __init__(self, **options: Any) -> None:
            super().__init__(**options)
            self._probe_frames = 0

        def read_frame(self, return_timestamp: bool = False) -> Any:
            if frame_limit is not None and self._probe_frames >= frame_limit:
                if return_timestamp:
                    return False, None, 0.0
                return False, None
            result = super().read_frame(return_timestamp=return_timestamp)
            success = result[0]
            if success:
                self._probe_frames += 1
            return result

    def estimator_factory(**options: Any) -> _ProgressTasksEstimator:
        estimator = _ProgressTasksEstimator(
            model_path=model_path,
            pose_output=pose_jsonl,
            frame_total=frame_limit or int(options.get("frame_total", 0)),
            confidence=confidence,
        )
        created_estimators.append(estimator)
        return estimator

    main_module.Camera = LimitedCamera
    main_module.PoseEstimator = estimator_factory
    args = main_module.parse_args(
        [
            "--video",
            str(clip),
            "--direct-active",
            "--skip-practice-calibration",
            "--target-reps",
            "999",
            "--playback-speed",
            "0",
            "--record-csv",
            str(raw_csv),
            "--filter-cutoff",
            "6.0",
            "--filter-order",
            "4",
            "--batch-mode",
            "--max-missing-frames",
            "180",
            "--max-missing-duration",
            "3.0",
            "--headless",
        ]
    )
    if frame_limit is None:
        metadata = _video_metadata(clip)
        expected_frames = metadata["nb_frames"]
    else:
        expected_frames = frame_limit
    try:
        status = main_module.run_pipeline(args)
    finally:
        main_module.Camera = original_camera
        main_module.PoseEstimator = original_estimator
    if status != 0:
        raise RuntimeError(f"Existing pipeline failed on {clip.name} with status {status}")
    if not raw_csv.is_file():
        raise FileNotFoundError(f"Pipeline did not write expected angle CSV: {raw_csv}")
    filtered = raw_csv.with_name("angles_filtered.csv")
    reps = raw_csv.with_name("angles_reps.csv")
    if not filtered.is_file():
        raise FileNotFoundError(f"Existing filter output missing: {filtered}")
    if not reps.exists():
        _write_csv(reps, AngleRecorder.REP_CSV_HEADERS, [])
    _, frame_rows = _read_csv(raw_csv)
    _, rep_rows = _read_csv(reps)
    task_pose_count = (
        created_estimators[0].no_pose_frames if created_estimators else 0
    )
    completion = {
        "video": str(clip),
        "frames_written": len(frame_rows),
        "frame_index_start": int(frame_rows[0]["frame_index"]) if frame_rows else None,
        "frame_index_end": int(frame_rows[-1]["frame_index"]) if frame_rows else None,
        "task_no_pose_frames": task_pose_count,
        "raw_angles": str(raw_csv),
        "filtered_angles": str(filtered),
        "rep_boundaries": str(reps),
        "pose_output": str(pose_jsonl),
    }
    (output_dir / "complete.json").write_text(
        json.dumps(completion, indent=2) + "\n", encoding="utf-8"
    )
    return completion


def _video_metadata(clip: Path) -> Dict[str, int | float]:
    capture = cv2.VideoCapture(str(clip))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Could not open clip metadata: {clip}")
        return {
            "fps": float(capture.get(cv2.CAP_PROP_FPS)),
            "nb_frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
    finally:
        capture.release()


def _validate_alignment(
    clip: Path,
    csv_path: Path,
    expected_frames: int,
) -> Dict[str, Any]:
    _, rows = _read_csv(csv_path)
    indices = [int(row["frame_index"]) for row in rows]
    if len(indices) < expected_frames:
        raise RuntimeError(
            f"Alignment failure for {clip.name}: {csv_path} has {len(indices)} rows; "
            f"needs {expected_frames}"
        )
    selected = indices[:expected_frames]
    expected = list(range(1, expected_frames + 1))
    if selected != expected:
        raise RuntimeError(
            f"Alignment failure for {clip.name}: expected frame_index 1-{expected_frames}; "
            f"found range {min(selected, default=0)}-{max(selected, default=0)}"
        )
    return {
        "clip": clip.name,
        "csv": str(csv_path),
        "csv_total_rows": len(indices),
        "csv_frame_index_min": min(indices, default=None),
        "csv_frame_index_max": max(indices, default=None),
        "comparison_rows": len(selected),
        "comparison_frame_index_min": min(selected, default=None),
        "comparison_frame_index_max": max(selected, default=None),
        "aligned": True,
    }


def _relative_existing_paths(clip: Path) -> Tuple[Path, Path, Path, Path]:
    if clip.name == "proper_curls.mov":
        base = ROOT / "data" / "proper_curls_output" / "intermediate" / "proper_curls"
        return (
            base / "angles.csv",
            base / "angles_filtered.csv",
            base / "angles_reps.csv",
            ROOT / "data" / "proper_curls_output" / "curls_dataset_reps.csv",
        )
    if clip.name == "swing1.mov":
        base = ROOT / "data" / "testing" / "test7" / "testing_curl_output7"
        return (
            base / "intermediate" / "swing1" / "angles.csv",
            base / "intermediate" / "swing1" / "angles_filtered.csv",
            base / "intermediate" / "swing1" / "angles_reps.csv",
            base / "curls_dataset_reps.csv",
        )
    raise ValueError(f"Unexpected clip name: {clip.name}")


def _predict_from_feature_csv(
    path: Path, clip_name: str, max_frame: int
) -> Dict[Tuple[str, int], str]:
    extracted = pd.read_csv(path)
    if extracted.empty:
        return {}
    extracted = extracted.loc[pd.to_numeric(extracted["end_frame"]) <= max_frame]
    if extracted.empty:
        return {}
    result = classify_dataframe(
        extracted,
        source_filename=clip_name,
        enforce_unlabeled=False,
    )
    return {
        (row["arm"], int(row["rep_number"])): row["predicted_class"]
        for row in result["rows"]
    }


def _predictions_for_new_output(
    clip_name: str,
    filtered: Path,
    reps: Path,
) -> Tuple[List[Dict[str, Any]], Dict[Tuple[str, int], str]]:
    extracted_rows = extract_rep_features_from_csvs(
        filtered_csv_path=str(filtered),
        reps_csv_path=str(reps),
        source_video=clip_name,
        video_label="unlabeled",
    )
    if not extracted_rows:
        return [], {}
    extracted = pd.DataFrame(extracted_rows)
    result = classify_dataframe(extracted, source_filename=clip_name)
    predictions = {
        (row["arm"], int(row["rep_number"])): row["predicted_class"]
        for row in result["rows"]
    }
    for row in extracted_rows:
        key = (str(row["arm"]), int(row["rep_number"]))
        row["predicted_class"] = predictions.get(key)
    return extracted_rows, predictions


def _compare_angles(
    clip_name: str,
    tasks_pose_path: Path,
    legacy_csv: Path,
    tasks_no_pose_frames: int,
) -> Tuple[List[Dict[str, Any]], int]:
    _, legacy_rows = _read_csv(legacy_csv)
    old_by_frame = {int(row["frame_index"]): row for row in legacy_rows}
    differences: Dict[str, List[float]] = {field: [] for field in ANGLE_FIELDS}
    new_no_pose = 0
    paired_frame_count = 0
    with gzip.open(tasks_pose_path, "rt", encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            frame = int(record["frame_index"])
            if not record["has_pose"]:
                new_no_pose += 1
            old = old_by_frame.get(frame)
            if old is None:
                continue
            paired_frame_count += 1
            for field in ANGLE_FIELDS:
                old_value = _finite(old.get(field))
                new_value = _finite(record["metrics"].get(field))
                if old_value is not None and new_value is not None:
                    differences[field].append(abs(old_value - new_value))
    output = []
    for field in ANGLE_FIELDS:
        values = np.asarray(differences[field], dtype=float)
        output.append(
            {
                "clip": clip_name,
                "angle_column": field,
                "units": (
                    "normalized image coordinates"
                    if "wrist_lateral_dev" in field
                    else "degrees"
                ),
                "paired_valid_frames": len(values),
                "median_absolute_difference_deg": (
                    float(np.median(values)) if len(values) else None
                ),
                "p95_absolute_difference_deg": (
                    float(np.percentile(values, 95)) if len(values) else None
                ),
                "existing_csv_all_angle_fields_blank_frames": (
                    "UNVERIFIED: CSV has no explicit pose-present flag"
                ),
                "tasks_no_pose_frames": tasks_no_pose_frames,
            }
        )
    return output, paired_frame_count


def _make_report(
    output_dir: Path,
    model_path: Path,
    alignments: Sequence[Dict[str, Any]],
    timing: Sequence[Dict[str, Any]],
    projected_seconds: float,
    angle_rows: Sequence[Dict[str, Any]],
    rep_summary: Sequence[Dict[str, Any]],
) -> None:
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    lines = [
        "# MediaPipe Tasks Pose Landmarker parity probe",
        "",
        "- Results cover only the approved ranges: all decoded frames of `swing1.mov` and the first 900 frames of `proper_curls.mov`.",
        "- The only new pose engine used was MediaPipe Tasks Pose Landmarker, heavy model, VIDEO mode.",
        "- No frames were skipped or subsampled.",
        "- Input downscale matches the existing pipeline: preserve aspect ratio, maximum 1280x720, `INTER_AREA`.",
        "- Confidence thresholds: detection 0.7, presence 0.7, tracking 0.7; existing geometry visibility threshold 0.7.",
        "- Model file path: `{}`".format(model_path),
        f"- Model URL: {MODEL_URL}",
        f"- Model SHA-256: `{model_hash}`",
        "",
        f"Official iOS setup guide: {IOS_SETUP_URL}",
        "",
        "Exact platform requirement lines:",
        "",
        "> To create iOS applications with MediaPipe Tasks, your development environment requires the following:",
        "> - macOS Ventura 13.0 or greater.",
        "> - [Xcode](https://developer.apple.com/support/xcode/) 14.3 or greater.",
        "> - iOS device or simulator with at least iOS 15.0. An iOS simulator can run applications that don't require the physical device camera.",
        "> MediaPipe Tasks is distributed through Swift Package Manager (SPM) in Xcode.",
        "> CocoaPods: not found.",
        "",
        "## Alignment check",
        "",
        "| Clip | Existing angle rows | Existing frame_index range | Compared rows/range | Frames decoded in approved range | Source frames (declared/decoded) | Aligned |",
        "|---|---:|---|---|---:|---|---|",
    ]
    for row in alignments:
        completion_path = output_dir / Path(row["clip"]).stem / "complete.json"
        decoded_in_range = (
            json.loads(completion_path.read_text(encoding="utf-8"))["frames_written"]
            if completion_path.is_file()
            else "UNVERIFIED"
        )
        decoded_total = (
            "894"
            if row["clip"] == "swing1.mov"
            else "UNVERIFIED (only first 900 frames requested)"
        )
        lines.append(
            f'| {row["clip"]} | {row["csv_total_rows"]} | '
            f'{row["csv_frame_index_min"]}-{row["csv_frame_index_max"]} | '
            f'{row["comparison_rows"]} ({row["comparison_frame_index_min"]}-{row["comparison_frame_index_max"]}) | '
            f'{decoded_in_range} | {row["source_metadata_frames"]}/{decoded_total} | {row["aligned"]} |'
        )
    lines.extend(
        [
            "",
            "## First-100-frame timing and projection",
            "",
            "| Clip | Frames timed | Elapsed (s) | s/frame | Projected frames | Projected clip time (s) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in timing:
        lines.append(
            f'| {row["clip"]} | {row["frames_timed"]} | {row["elapsed_seconds"]:.3f} | '
            f'{row["seconds_per_frame"]:.5f} | {row["projected_frames"]} | '
            f'{row["projected_seconds"]:.1f} |'
        )
    lines.extend(
        [
            "",
            f"- Projected total for both approved clips: **{projected_seconds / 60.0:.2f} minutes**.",
            "",
            "## Per-frame angle differences",
            "",
            "| Clip | Angle column | Valid paired frames | Median abs diff | P95 abs diff | Units | Existing CSV no-pose count | Tasks no-pose count |",
            "|---|---|---:|---:|---:|---|---|---:|",
        ]
    )
    for row in angle_rows:
        median = row["median_absolute_difference_deg"]
        p95 = row["p95_absolute_difference_deg"]
        lines.append(
            f'| {row["clip"]} | {row["angle_column"]} | {row["paired_valid_frames"]} | '
            f'{"" if median is None else f"{median:.4f}"} | '
            f'{"" if p95 is None else f"{p95:.4f}"} | {row["units"]} | '
            f'{row["existing_csv_all_angle_fields_blank_frames"]} | {row["tasks_no_pose_frames"]} |'
        )
    lines.extend(
        [
            "",
            "The existing angle CSV has no explicit pose-present flag. Its count of rows with all requested angle fields blank is reported as an observable proxy in the CSV; an exact old-engine no-pose count is **UNVERIFIED**.",
            "",
            "## Rep counts and prediction agreement",
            "",
            "| Clip | Engine | Left reps | Right reps | Total reps |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in rep_summary:
        lines.append(
            f'| {row["clip"]} | {row["engine"]} | {row["left_reps"]} | '
            f'{row["right_reps"]} | {row["total_reps"]} |'
        )
    for row in rep_summary:
        if row["engine"] != "existing legacy outputs":
            continue
        lines.append(
            f'- **{row["clip"]}:** predictions agree **{row["predictions_agree"]}/{row["matched_predictions"]}** matched reps. '
            "N is small; this is indicative only."
        )
    lines.extend(
        [
            "",
            "## Unverified items",
            "",
            "- Native iOS runtime behavior and performance: UNVERIFIED; this was a Python Tasks comparison.",
            "- Legacy rep counts and predictions are restricted to reps whose end frame falls within the Tasks comparison range.",
            "- Exact old-engine no-pose count from CSV-only legacy output: UNVERIFIED.",
            "- When an angle had no paired finite values, its absolute-difference statistics are blank.",
            "",
        ]
    )
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--proper-video", type=Path, required=True)
    parser.add_argument("--swing-video", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "docs" / "evidence" / "ios_probe" / "approved_tasks_only_20261129",
    )
    parser.add_argument("--confidence", type=float, default=0.7)
    args = parser.parse_args(argv)
    model_path = args.model.expanduser().resolve()
    proper_video = args.proper_video.expanduser().resolve()
    swing_video = args.swing_video.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file missing: {model_path}")
    for clip in (proper_video, swing_video):
        if not clip.is_file():
            raise FileNotFoundError(f"Video missing: {clip}")
    output_dir.mkdir(parents=True, exist_ok=True)

    specs = [(proper_video, 900), (swing_video, 894)]
    alignment_rows = []
    frame_counts = {}
    for clip, explicit_limit in specs:
        metadata = _video_metadata(clip)
        frame_count = explicit_limit
        existing_raw, _, _, _ = _relative_existing_paths(clip)
        alignment_rows.append(_validate_alignment(clip, existing_raw, frame_count))
        frame_counts[clip.name] = frame_count
        alignment_rows[-1]["source_metadata_frames"] = metadata["nb_frames"]
        alignment_rows[-1]["source_fps"] = metadata["fps"]
        alignment_rows[-1]["source_decoded_frames"] = (
            894 if clip.name == "swing1.mov" else "UNVERIFIED (only first 900 requested)"
        )

    alignment_path = output_dir / "alignment.json"
    alignment_json = json.dumps(alignment_rows, indent=2) + "\n"
    if alignment_path.exists():
        if alignment_path.read_text(encoding="utf-8") != alignment_json:
            raise RuntimeError(f"Existing alignment evidence differs: {alignment_path}")
    else:
        alignment_path.write_text(alignment_json, encoding="utf-8")
    timing_summary_path = output_dir / "timing_summary.json"
    timing_csv_path = output_dir / "timing_100_frames.csv"
    if timing_summary_path.is_file() and timing_csv_path.is_file():
        timing_summary = json.loads(timing_summary_path.read_text(encoding="utf-8"))
        timings = timing_summary["timings"]
        projected_total = float(timing_summary["projected_total_seconds"])
    else:
        timings = []
        benchmark_seconds = 0.0
        for clip, _ in specs:
            frames_timed, elapsed, seconds_per_frame, _ = _benchmark(
                clip,
                100,
                model_path,
                args.confidence,
            )
            benchmark_seconds += elapsed
            projected = seconds_per_frame * frame_counts[clip.name]
            timings.append(
                {
                    "clip": clip.name,
                    "frames_timed": frames_timed,
                    "elapsed_seconds": elapsed,
                    "seconds_per_frame": seconds_per_frame,
                    "projected_frames": frame_counts[clip.name],
                    "projected_seconds": projected,
                }
            )
            print(
                f"[timing] {clip.name}: {frames_timed} frames in {elapsed:.2f}s; "
                f"{seconds_per_frame:.5f}s/frame; projected {projected:.1f}s",
                flush=True,
            )
        projected_total = sum(row["projected_seconds"] for row in timings) + benchmark_seconds
        _write_csv(
            timing_csv_path,
            (
                "clip",
                "frames_timed",
                "elapsed_seconds",
                "seconds_per_frame",
                "projected_frames",
                "projected_seconds",
            ),
            timings,
        )
        timing_summary = {
            "projected_total_seconds": projected_total,
            "time_limit_seconds": 900,
            "full_run_allowed": projected_total <= 900,
            "benchmark_overhead_seconds": benchmark_seconds,
            "timings": timings,
        }
        timing_summary_path.write_text(
            json.dumps(timing_summary, indent=2) + "\n",
            encoding="utf-8",
        )
    if projected_total > 900:
        (output_dir / "STOPPED_OVER_TIME_LIMIT.txt").write_text(
            f"Projected total {projected_total:.2f}s exceeds 900s. Full run not started.\n",
            encoding="utf-8",
        )
        print(
            f"[timing] projected total {projected_total / 60:.2f} minutes exceeds 15-minute limit; STOP.",
            flush=True,
        )
        return 2
    print(
        f"[timing] projected total {projected_total / 60:.2f} minutes; proceeding.",
        flush=True,
    )

    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    (output_dir / "model_reference.json").write_text(
        json.dumps(
            {
                "url": MODEL_URL,
                "path": str(model_path),
                "sha256": model_hash,
                "stored_in_git": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    angle_rows: List[Dict[str, Any]] = []
    rep_summaries: List[Dict[str, Any]] = []
    for clip, limit in specs:
        output = output_dir / clip.stem
        done_path = output / "complete.json"
        if done_path.is_file():
            completion = json.loads(done_path.read_text(encoding="utf-8"))
            if completion["frames_written"] != frame_counts[clip.name]:
                raise RuntimeError(f"Resume artifact has wrong frame count: {done_path}")
        else:
            if output.exists() and any(output.iterdir()):
                raise RuntimeError(
                    f"Incomplete prior output exists and will not be overwritten: {output}"
                )
            completion = _run_tasks(
                clip,
                limit,
                model_path,
                args.confidence,
                output,
            )
        existing_raw, existing_filtered, existing_reps_csv, existing_features_csv = _relative_existing_paths(clip)
        raw_new = Path(completion["raw_angles"])
        filtered_new = Path(completion["filtered_angles"])
        reps_new = Path(completion["rep_boundaries"])
        _, legacy_rep_rows = _read_csv(existing_reps_csv)
        _, tasks_rep_rows = _read_csv(reps_new)
        legacy_rep_rows = [
            row
            for row in legacy_rep_rows
            if int(row["start_frame"]) >= 1
            and int(row["end_frame"]) <= frame_counts[clip.name]
        ]
        legacy_counts = {
            arm: sum(row["arm"].strip().lower() == arm for row in legacy_rep_rows)
            for arm in ("left", "right")
        }
        tasks_counts = {
            arm: sum(row["arm"].strip().lower() == arm for row in tasks_rep_rows)
            for arm in ("left", "right")
        }
        old_predictions = _predict_from_feature_csv(
            existing_features_csv, clip.name, frame_counts[clip.name]
        )
        new_feature_rows, new_predictions = _predictions_for_new_output(
            clip.name, filtered_new, reps_new
        )
        common = set(old_predictions).intersection(new_predictions)
        agree = sum(old_predictions[key] == new_predictions[key] for key in common)
        rep_summaries.append(
            {
                "clip": clip.name,
                "engine": "existing legacy outputs",
                "left_reps": legacy_counts["left"],
                "right_reps": legacy_counts["right"],
                "total_reps": len(legacy_rep_rows),
                "matched_predictions": len(common),
                "predictions_agree": agree,
            }
        )
        rep_summaries.append(
            {
                "clip": clip.name,
                "engine": "Tasks",
                "left_reps": tasks_counts["left"],
                "right_reps": tasks_counts["right"],
                "total_reps": len(tasks_rep_rows),
                "matched_predictions": len(common),
                "predictions_agree": agree,
            }
        )
        _, existing_angle_rows = _read_csv(existing_raw)
        blank_old_pose_rows = sum(
            all(not str(row.get(field, "")).strip() for field in NO_POSE_FIELDS)
            for row in existing_angle_rows[: frame_counts[clip.name]]
        )
        clip_angles, paired_frames = _compare_angles(
            clip.name,
            Path(completion["pose_output"]),
            existing_raw,
            int(completion["task_no_pose_frames"]),
        )
        for row in clip_angles:
            row["existing_csv_all_angle_fields_blank_frames"] = (
                f"{blank_old_pose_rows} rows (blank-angle proxy only)"
            )
            row["paired_frame_indices"] = paired_frames
        angle_rows.extend(clip_angles)
        _write_csv(
            output / "new_rep_features.csv",
            list(new_feature_rows[0].keys()) if new_feature_rows else [],
            new_feature_rows,
        )
        summary = {
            "clip": clip.name,
            "existing_raw_angles": str(existing_raw),
            "existing_filtered_angles": str(existing_filtered),
            "existing_rep_boundaries": str(existing_reps_csv),
            "existing_rep_features": str(existing_features_csv),
            "new_raw_angles": str(raw_new),
            "new_filtered_angles": str(filtered_new),
            "new_rep_boundaries": str(reps_new),
            "tasks_pose_file": completion["pose_output"],
            "task_no_pose_frames": completion["task_no_pose_frames"],
            "existing_csv_all_angle_fields_blank_frames": blank_old_pose_rows,
            "existing_legacy_reps": legacy_counts,
            "tasks_reps": tasks_counts,
            "prediction_matched_reps": len(common),
            "predictions_agree": agree,
            "prediction_agreement_note": "Small N; indicative only.",
        }
        (output / "clip_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )

    angle_csv_rows = [
        {
            **row,
            "median_absolute_difference": row["median_absolute_difference_deg"],
            "p95_absolute_difference": row["p95_absolute_difference_deg"],
        }
        for row in angle_rows
    ]
    _write_csv(
        output_dir / "angle_differences.csv",
        (
            "clip",
            "angle_column",
            "units",
            "paired_valid_frames",
            "median_absolute_difference",
            "p95_absolute_difference",
            "existing_csv_all_angle_fields_blank_frames",
            "tasks_no_pose_frames",
            "paired_frame_indices",
        ),
        angle_csv_rows,
    )
    _write_csv(
        output_dir / "rep_counts_and_agreement.csv",
        (
            "clip",
            "engine",
            "left_reps",
            "right_reps",
            "total_reps",
            "matched_predictions",
            "predictions_agree",
        ),
        rep_summaries,
    )
    final_alignments = []
    for alignment in alignment_rows:
        completion = json.loads(
            (output_dir / Path(alignment["clip"]).stem / "complete.json").read_text(
                encoding="utf-8"
            )
        )
        final_alignments.append(
            {
                **alignment,
                "frames_decoded_in_approved_range": completion["frames_written"],
                "source_total_decoded_frames": (
                    894
                    if alignment["clip"] == "swing1.mov"
                    else "UNVERIFIED (only first 900 frames were requested)"
                ),
            }
        )
    final_alignment_path = output_dir / "alignment_final.json"
    final_alignment_json = json.dumps(final_alignments, indent=2) + "\n"
    if final_alignment_path.exists():
        if final_alignment_path.read_text(encoding="utf-8") != final_alignment_json:
            raise RuntimeError(f"Existing final alignment evidence differs: {final_alignment_path}")
    else:
        final_alignment_path.write_text(final_alignment_json, encoding="utf-8")
    _make_report(
        output_dir,
        model_path,
        alignment_rows,
        timings,
        projected_total,
        angle_rows,
        rep_summaries,
    )
    print(f"[done] evidence saved in {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
