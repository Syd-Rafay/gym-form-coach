#!/usr/bin/env python3
"""Compare legacy MediaPipe Pose with Tasks Pose Landmarker on existing clips."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs" / "evidence" / "ios_probe"
IOS_SETUP_URL = "https://developers.google.com/edge/mediapipe/solutions/setup_ios"
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import cv2
import mediapipe as mp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import main as main_module  # noqa: E402
from src.batch.aggregation import extract_rep_features_from_csvs  # noqa: E402
from src.geometry import extract_squat_angles  # noqa: E402
from src.inference.analyze_video import classify_dataframe  # noqa: E402
from src.pose.estimator import PoseEstimator  # noqa: E402
from src.pose.landmarks import Landmark, POSE_LANDMARK_NAMES, PoseResult  # noqa: E402


ANGLE_FIELDS = (
    "left_knee",
    "right_knee",
    "left_hip",
    "right_hip",
    "left_torso",
    "right_torso",
    "torso",
    "left_elbow",
    "right_elbow",
    "left_upper_arm",
    "right_upper_arm",
    "left_upper_arm_dev",
    "right_upper_arm_dev",
    "torso_dev",
    "shoulder_tilt",
)


def _json_value(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


def _landmark_rows(landmarks: Sequence[Landmark]) -> List[Dict[str, Any]]:
    return [
        {
            "id": landmark.id,
            "name": landmark.name,
            "x": landmark.x,
            "y": landmark.y,
            "z": landmark.z,
            "visibility": landmark.visibility,
        }
        for landmark in landmarks
    ]


def _record_pose(
    sink: gzip.GzipFile,
    pose: PoseResult,
    min_visibility: float,
) -> None:
    metrics = extract_squat_angles(pose, min_visibility=min_visibility)
    record = {
        "frame_index": pose.frame_index,
        "timestamp_sec": pose.timestamp_sec,
        "has_pose": pose.has_pose,
        "image_landmarks": _landmark_rows(pose.landmarks),
        "world_landmarks": _landmark_rows(pose.world_landmarks),
        "metrics": _json_value(metrics.to_dict()),
    }
    sink.write((json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n").encode())


class RecordingLegacyPoseEstimator(PoseEstimator):
    """Unmodified legacy estimator with compressed per-frame raw capture."""

    def __init__(
        self,
        capture_path: Path,
        min_visibility: float,
        progress_total: Optional[int] = None,
        **options: Any,
    ) -> None:
        super().__init__(
            static_image_mode=False,
            model_complexity=options["model_complexity"],
            smooth_landmarks=True,
            min_detection_confidence=options["min_detection_confidence"],
            min_tracking_confidence=options["min_tracking_confidence"],
        )
        self._capture_path = capture_path
        self._min_visibility = min_visibility
        self._sink = gzip.open(capture_path, "wb")
        self._progress_total = progress_total
        self._progress_start = time.perf_counter()
        self._processed = 0

    def estimate(
        self,
        frame_bgr: np.ndarray,
        timestamp_sec: Optional[float] = None,
        frame_index: Optional[int] = None,
    ) -> PoseResult:
        pose = super().estimate(frame_bgr, timestamp_sec, frame_index)
        _record_pose(self._sink, pose, self._min_visibility)
        self._processed += 1
        if self._processed % 500 == 0:
            total = self._progress_total or "unknown"
            elapsed = time.perf_counter() - self._progress_start
            print(
                f"[progress] legacy {self._processed}/{total} frames, elapsed {elapsed:.1f}s",
                flush=True,
            )
        return pose

    def close(self) -> None:
        try:
            super().close()
        finally:
            self._sink.close()


class RecordingTasksPoseEstimator:
    """MediaPipe Tasks VIDEO adapter returning the repository's PoseResult type."""

    def __init__(
        self,
        model_path: Path,
        capture_path: Path,
        min_visibility: float,
        min_detection_confidence: float,
        min_tracking_confidence: float,
        progress_total: Optional[int] = None,
    ) -> None:
        self._min_visibility = min_visibility
        self._sink = gzip.open(capture_path, "wb")
        self._progress_total = progress_total
        self._progress_start = time.perf_counter()
        self._processed = 0
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_segmentation_masks=False,
        )
        self._landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)

    @staticmethod
    def _convert_landmarks(raw_landmarks: Iterable[Any]) -> List[Landmark]:
        converted = []
        for index, landmark in enumerate(raw_landmarks):
            converted.append(
                Landmark(
                    id=index,
                    name=POSE_LANDMARK_NAMES.get(index, f"LANDMARK_{index}"),
                    x=float(landmark.x),
                    y=float(landmark.y),
                    z=float(landmark.z),
                    visibility=float(getattr(landmark, "visibility", 1.0)),
                )
            )
        return converted

    def estimate(
        self,
        frame_bgr: np.ndarray,
        timestamp_sec: Optional[float] = None,
        frame_index: Optional[int] = None,
    ) -> PoseResult:
        timestamp_ms = int(round(max(0.0, timestamp_sec or 0.0) * 1000.0))
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(frame_rgb),
        )
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        image_landmarks = (
            self._convert_landmarks(result.pose_landmarks[0])
            if result.pose_landmarks
            else []
        )
        world_landmarks = (
            self._convert_landmarks(result.pose_world_landmarks[0])
            if result.pose_world_landmarks
            else []
        )
        pose = PoseResult(
            has_pose=bool(image_landmarks),
            landmarks=image_landmarks,
            world_landmarks=world_landmarks,
            timestamp_sec=timestamp_sec,
            frame_index=frame_index,
        )
        _record_pose(self._sink, pose, self._min_visibility)
        self._processed += 1
        if self._processed % 500 == 0:
            total = self._progress_total or "unknown"
            elapsed = time.perf_counter() - self._progress_start
            print(
                f"[progress] tasks {self._processed}/{total} frames, elapsed {elapsed:.1f}s",
                flush=True,
            )
        return pose

    def close(self) -> None:
        try:
            self._landmarker.close()
        finally:
            self._sink.close()


def _read_jsonl_gz(path: Path) -> Iterable[Dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def _finite_number(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _write_csv(path: Path, fields: Sequence[str], rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_angle_comparisons(
    clip_name: str,
    legacy_path: Path,
    tasks_path: Path,
    output_rows: List[Dict[str, Any]],
) -> None:
    from itertools import zip_longest

    paired_values: Dict[str, List[float]] = {field: [] for field in ANGLE_FIELDS}
    no_pose = {"legacy": 0, "tasks": 0}
    frame_count = 0

    missing = object()
    for legacy, tasks in zip_longest(
        _read_jsonl_gz(legacy_path), _read_jsonl_gz(tasks_path), fillvalue=missing
    ):
        if legacy is missing or tasks is missing:
            raise RuntimeError(f"Engine frame counts differ for {clip_name}")
        frame_count += 1
        if legacy["frame_index"] != tasks["frame_index"]:
            raise RuntimeError(
                f"Frame-index mismatch for {clip_name}: "
                f"{legacy['frame_index']} != {tasks['frame_index']}"
            )
        if legacy["timestamp_sec"] != tasks["timestamp_sec"]:
            raise RuntimeError(f"Timestamp mismatch for {clip_name}, frame {legacy['frame_index']}")
        no_pose["legacy"] += not legacy["has_pose"]
        no_pose["tasks"] += not tasks["has_pose"]
        for field in ANGLE_FIELDS:
            left = _finite_number(legacy["metrics"].get(field))
            right = _finite_number(tasks["metrics"].get(field))
            if left is not None and right is not None:
                paired_values[field].append(abs(left - right))

    if frame_count == 0:
        raise RuntimeError(f"No frames captured for {clip_name}")
    for field in ANGLE_FIELDS:
        values = np.asarray(paired_values[field], dtype=float)
        output_rows.append(
            {
                "clip": clip_name,
                "angle": field,
                "paired_frames": len(values),
                "median_absolute_difference_deg": (
                    float(np.median(values)) if len(values) else None
                ),
                "p95_absolute_difference_deg": (
                    float(np.percentile(values, 95)) if len(values) else None
                ),
                "legacy_frames_without_pose": no_pose["legacy"],
                "tasks_frames_without_pose": no_pose["tasks"],
            }
        )


def _numeric(value: Any) -> Optional[float]:
    return _finite_number(value)


def _make_model_vectors(
    extracted: pd.DataFrame,
    classifier_result: Dict[str, Any],
    feature_names: Sequence[str],
) -> List[Dict[str, Any]]:
    predictions = {
        (row["arm"], row["rep_number"]): row for row in classifier_result["rows"]
    }

    records: List[Dict[str, Any]] = []
    for _, source in extracted.iterrows():
        arm = str(source["arm"]).strip().lower()
        rep_number = int(source["rep_number"])
        prediction = predictions.get((arm, rep_number))
        vector: Dict[str, Any] = {}
        for feature in feature_names:
            if feature == "arm":
                vector[feature] = 1 if arm in ("right", "1") else 0
            else:
                vector[feature] = _numeric(source[feature])
        records.append(
            {
                "arm": arm,
                "rep_number": rep_number,
                "quality_status": source.get("quality_status"),
                "discard_reason": source.get("discard_reason"),
                "predicted_class": prediction["predicted_class"] if prediction else None,
                "confidence": prediction["confidence"] if prediction else None,
                "probabilities": prediction["probabilities"] if prediction else {},
                "features": vector,
            }
        )
    return records


def _run_existing_pipeline(
    clip_path: Path,
    engine: str,
    model_path: Path,
    output_dir: Path,
    frame_total: int,
    confidence: float = 0.7,
) -> Tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    pose_output = output_dir / f"landmarks_{engine}.jsonl.gz"
    raw_angles = output_dir / "angles.csv"
    args = main_module.parse_args(
        [
            "--video",
            str(clip_path),
            "--direct-active",
            "--skip-practice-calibration",
            "--target-reps",
            "999",
            "--playback-speed",
            "0.0",
            "--record-csv",
            str(raw_angles),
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
    original_estimator = main_module.PoseEstimator
    if engine == "legacy":
        main_module.PoseEstimator = lambda **options: RecordingLegacyPoseEstimator(
            capture_path=pose_output,
            min_visibility=confidence,
            progress_total=frame_total,
            **options,
        )
    elif engine == "tasks":
        main_module.PoseEstimator = lambda **options: RecordingTasksPoseEstimator(
            model_path=model_path,
            capture_path=pose_output,
            min_visibility=confidence,
            min_detection_confidence=options["min_detection_confidence"],
            min_tracking_confidence=options["min_tracking_confidence"],
            progress_total=frame_total,
        )
    else:
        raise ValueError(f"Unknown engine: {engine}")

    try:
        status = main_module.run_pipeline(args)
    finally:
        main_module.PoseEstimator = original_estimator
    if status != 0:
        raise RuntimeError(f"Existing pipeline returned {status} for {clip_path.name} ({engine})")

    filtered_angles = raw_angles.with_name(f"{raw_angles.stem}_filtered.csv")
    rep_boundaries = raw_angles.with_name(f"{raw_angles.stem}_reps.csv")
    if not filtered_angles.is_file():
        raise FileNotFoundError(f"Existing filter output not generated: {filtered_angles}")
    if not rep_boundaries.is_file():
        _write_csv(rep_boundaries, main_module.AngleRecorder.REP_CSV_HEADERS, [])
    return pose_output, filtered_angles, rep_boundaries


def _read_clip_info(video: Path, limit_seconds: float) -> Tuple[float, int, int, int]:
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Unable to open clip: {video}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    if not math.isfinite(fps) or fps <= 0 or frame_count <= 0:
        raise RuntimeError(f"Invalid frame metadata for {video}")
    limited_frames = min(frame_count, int(math.ceil(limit_seconds * fps)))
    return fps, width, height, limited_frames


def _resize_like_camera(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    source_height, source_width = frame.shape[:2]
    if source_width > width or source_height > height:
        scale = min(width / source_width, height / source_height)
        target_width = max(1, int(source_width * scale))
        target_height = max(1, int(source_height * scale))
        return cv2.resize(
            frame,
            (target_width, target_height),
            interpolation=cv2.INTER_AREA,
        )
    return frame


def _benchmark_engine(
    video: Path,
    engine: str,
    model_path: Path,
    frame_limit: int = 100,
) -> Tuple[int, float]:
    fps, _, _, total_frames = _read_clip_info(video, 60.0)
    sample_count = min(frame_limit, total_frames)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open clip for benchmark: {video}")
    estimator: Any = None
    try:
        if engine == "legacy":
            estimator = PoseEstimator(
                static_image_mode=False,
                model_complexity=2,
                smooth_landmarks=True,
                min_detection_confidence=0.7,
                min_tracking_confidence=0.7,
            )
        else:
            options = mp.tasks.vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.7,
                min_pose_presence_confidence=0.7,
                min_tracking_confidence=0.7,
                output_segmentation_masks=False,
            )
            estimator = mp.tasks.vision.PoseLandmarker.create_from_options(options)

        start = time.perf_counter()
        for frame_index in range(1, sample_count + 1):
            success, frame = capture.read()
            if not success or frame is None:
                raise RuntimeError(f"Unexpected EOF benchmarking {video.name} at frame {frame_index}")
            frame = _resize_like_camera(frame, 1280, 720)
            timestamp_sec = (frame_index - 1) / fps
            if engine == "legacy":
                estimator.estimate(frame, timestamp_sec, frame_index)
            else:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                estimator.detect_for_video(
                    mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=np.ascontiguousarray(rgb),
                    ),
                    int(round(timestamp_sec * 1000.0)),
                )
        elapsed = time.perf_counter() - start
        return sample_count, elapsed
    finally:
        capture.release()
        if estimator is not None:
            estimator.close()


def _trim_first_seconds(
    source: Path,
    destination: Path,
    fps: float,
    total_frames: int,
    limit_seconds: float,
) -> None:
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open source for trimming: {source}")
    fourcc = cv2.VideoWriter_fourcc(*"FFV1")
    writer = cv2.VideoWriter(str(destination), fourcc, fps, (1280, 720))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Unable to create lossless trimmed video: {destination}")
    maximum_frames = min(total_frames, int(math.ceil(limit_seconds * fps)))
    written = 0
    try:
        while written < maximum_frames:
            success, frame = capture.read()
            if not success or frame is None:
                break
            writer.write(_resize_like_camera(frame, 1280, 720))
            written += 1
    finally:
        capture.release()
        writer.release()
    if written != maximum_frames:
        raise RuntimeError(
            f"Trimmed frame count mismatch for {source}: expected {maximum_frames}, got {written}"
        )


def _write_timing_report(
    rows: Sequence[Dict[str, Any]],
    projected_seconds: float,
    video_frames: Dict[str, int],
    limit_seconds: float,
) -> None:
    path = EVIDENCE / "timing_100_frames.csv"
    _write_csv(
        path,
        (
            "clip",
            "engine",
            "frames_timed",
            "elapsed_seconds",
            "seconds_per_frame",
            "projected_seconds_for_clip",
            "projected_frames_for_clip",
        ),
        rows,
    )
    lines = [
        "# 100-frame engine timing",
        "",
        f"- Probe window: first {limit_seconds:g} seconds of each clip.",
        "- Timings include sequential decode, the same aspect-preserving 720p resize, and inference; model initialization is excluded.",
        "- Projected duration sums measured seconds/frame × each engine's clip frame count. It excludes only small report-writing overhead.",
        f"- Projected total across all four clip/engine passes: **{projected_seconds / 60.0:.2f} minutes**.",
        "",
        "| Clip | Engine | Timed frames | Elapsed (s) | s/frame | Projected clip pass (s) | Frames in 60s window |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f'| {row["clip"]} | {row["engine"]} | {row["frames_timed"]} | '
            f'{row["elapsed_seconds"]:.3f} | {row["seconds_per_frame"]:.5f} | '
            f'{row["projected_seconds_for_clip"]:.1f} | {row["projected_frames_for_clip"]} |'
        )
    status = (
        "STOP: projected runtime exceeds 25 minutes; full probe was not started."
        if projected_seconds > 25 * 60
        else "Runtime is within 25 minutes; full probe may proceed."
    )
    lines.extend(["", f"- **Decision:** {status}", ""])
    (EVIDENCE / "timing_100_frames.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def _extract_and_predict(
    clip_name: str,
    engine: str,
    filtered_angles: Path,
    rep_boundaries: Path,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    extracted_rows = extract_rep_features_from_csvs(
        filtered_csv_path=str(filtered_angles),
        reps_csv_path=str(rep_boundaries),
        source_video=clip_name,
        video_label="unlabeled",
    )
    if not extracted_rows:
        return [], {"left": 0, "right": 0}
    extracted = pd.DataFrame(extracted_rows)
    with (ROOT / "models" / "curl_form_classifier_meta.json").open(
        "r", encoding="utf-8"
    ) as metadata_file:
        feature_names = json.load(metadata_file)["feature_names"]
    kept = extracted
    if "discard_reason" in extracted.columns:
        kept = extracted.loc[
            ~extracted["discard_reason"]
            .astype(str)
            .str.upper()
            .eq("ABORTED_RETURNED_TO_REST")
        ]
    prediction = (
        classify_dataframe(extracted, source_filename=clip_name)
        if not kept.empty
        else {"rows": []}
    )
    vectors = _make_model_vectors(extracted, prediction, feature_names)
    for row in vectors:
        row["clip"] = clip_name
        row["engine"] = engine
    counts = {
        arm: sum(str(row.get("arm", "")).lower() == arm for row in extracted_rows)
        for arm in ("left", "right")
    }
    return vectors, counts


def _paired_feature_differences(
    clip_name: str,
    legacy_rows: Sequence[Dict[str, Any]],
    tasks_rows: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    legacy = {(row["arm"], row["rep_number"]): row for row in legacy_rows}
    tasks = {(row["arm"], row["rep_number"]): row for row in tasks_rows}
    shared = sorted(set(legacy).intersection(tasks))
    all_features = list(legacy_rows[0]["features"]) if legacy_rows else (
        list(tasks_rows[0]["features"]) if tasks_rows else []
    )
    differences = []
    for feature in all_features:
        if feature == "arm":
            continue
        percentages = []
        for key in shared:
            legacy_value = _numeric(legacy[key]["features"].get(feature))
            tasks_value = _numeric(tasks[key]["features"].get(feature))
            if legacy_value is None or tasks_value is None:
                continue
            scale = (abs(legacy_value) + abs(tasks_value)) / 2.0
            percentages.append(
                0.0 if scale == 0.0 else abs(legacy_value - tasks_value) / scale * 100.0
            )
        differences.append(
            {
                "clip": clip_name,
                "feature": feature,
                "paired_reps": len(percentages),
                "mean_symmetric_relative_difference_pct": (
                    float(np.mean(percentages)) if percentages else None
                ),
            }
        )
    return sorted(
        differences,
        key=lambda row: (
            row["mean_symmetric_relative_difference_pct"] is None,
            -(row["mean_symmetric_relative_difference_pct"] or 0.0),
        ),
    )


def _write_report(
    report_path: Path,
    model_sha256: str,
    angle_rows: Sequence[Dict[str, Any]],
    feature_rows: Sequence[Dict[str, Any]],
    rep_rows: Sequence[Dict[str, Any]],
) -> None:
    lines = [
        "# Python pose-engine parity probe",
        "",
        f"- iOS setup guide: {IOS_SETUP_URL}",
        "- Minimum iOS: **iOS 15.0 or later**.",
        "- Xcode: **14.3 or later**.",
        "- CocoaPods: **not found** in the official setup guide; it specifies Swift Package Manager.",
        "",
        "Exact lines from the guide:",
        "",
        "> To create iOS applications with MediaPipe Tasks, your development environment requires the following:",
        "> - macOS Ventura 13.0 or greater.",
        "> - [Xcode](https://developer.apple.com/support/xcode/) 14.3 or greater.",
        "> - iOS device or simulator with at least iOS 15.0. An iOS simulator can run applications that don't require the physical device camera.",
        "> MediaPipe Tasks is distributed through Swift Package Manager (SPM) in Xcode.",
        "",
        "CocoaPods requirement: **not found** on the official setup guide.",
        "",
        f"- Official model page: https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker#models",
        "- Model: `pose_landmarker_heavy.task`",
        f"- Model URL: {POSE_MODEL_URL}",
        f"- Model SHA-256: `{model_sha256}`",
        "- Model file remained outside Git.",
        "- All reported results cover the first 60 seconds only; every decoded frame in that interval is processed for both engines.",
        "- Preprocessing: existing `Camera` video path; 1920x1080 to 1280x720, aspect-preserving `INTER_AREA`; 1280x720 inputs unchanged.",
        "- Confidence: offline legacy detection/tracking 0.7/0.7; Tasks detection/presence/tracking 0.7/0.7/0.7.",
        "- Tasks running mode: VIDEO; timestamps are the existing pipeline's `(frame_index - 1) / fps` values converted to nearest milliseconds.",
        "- Downstream: `src.main.run_pipeline`, `src.recording.filter.filter_csv`, `src.batch.aggregation.extract_rep_features_from_csvs`, and `src.inference.analyze_video.classify_dataframe`, unmodified.",
        "- Angle table uses paired finite values only. Elbow angles use world landmarks; other angle fields are computed by the existing image-landmark metrics.",
        "- Feature shift is mean symmetric relative difference: `abs(L-T) / ((abs(L)+abs(T))/2) * 100`; zero-vs-zero is 0%. `arm` is categorical and excluded from rankings.",
        "- Prediction matches are paired by `(arm, rep_number)`; unmatched repetitions are not included in the agreement denominator.",
        "- UNVERIFIED: native iOS runtime behavior and performance; the probe runs both Python engines.",
        "",
        "## Per-angle differences",
        "",
        "| Clip | Angle | Paired frames | Median abs diff (deg) | P95 abs diff (deg) | Legacy no-pose frames | Tasks no-pose frames |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in angle_rows:
        median = "" if row["median_absolute_difference_deg"] is None else f'{row["median_absolute_difference_deg"]:.4f}'
        p95 = "" if row["p95_absolute_difference_deg"] is None else f'{row["p95_absolute_difference_deg"]:.4f}'
        lines.append(
            f'| {row["clip"]} | {row["angle"]} | {row["paired_frames"]} | {median} | {p95} | '
            f'{row["legacy_frames_without_pose"]} | {row["tasks_frames_without_pose"]} |'
        )

    lines.extend(["", "## Rep counts and prediction agreement", ""])
    lines.append("| Clip | Engine | Left reps | Right reps | Total |")
    lines.append("|---|---|---:|---:|---:|")
    for row in rep_rows:
        lines.append(
            f'| {row["clip"]} | {row["engine"]} | {row["left_reps"]} | '
            f'{row["right_reps"]} | {row["total_reps"]} |'
        )
    for clip in sorted({row["clip"] for row in rep_rows}):
        counts = {row["engine"]: row for row in rep_rows if row["clip"] == clip}
        legacy = counts.get("legacy", {})
        tasks = counts.get("tasks", {})
        matched = legacy.get("matched_predictions", 0)
        agree = legacy.get("predictions_agree", 0)
        equal = (
            legacy.get("left_reps") == tasks.get("left_reps")
            and legacy.get("right_reps") == tasks.get("right_reps")
        )
        lines.append(
            f'- **{clip}:** per-arm rep counts equal: **{equal}**; predictions agree: '
            f'**{agree}/{matched}** matched reps.'
        )

    lines.extend(["", "## Five largest relative feature differences per clip", ""])
    for clip in sorted({row["clip"] for row in feature_rows}):
        lines.append(f"### {clip}")
        lines.append("")
        lines.append("| Rank | Feature | Mean symmetric relative difference | Paired reps |")
        lines.append("|---:|---|---:|---:|")
        rows = [row for row in feature_rows if row["clip"] == clip][:5]
        for rank, row in enumerate(rows, start=1):
            difference = row["mean_symmetric_relative_difference_pct"]
            formatted = "" if difference is None else f"{difference:.3f}%"
            lines.append(f'| {rank} | {row["feature"]} | {formatted} | {row["paired_reps"]} |')
        lines.append("")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proper-video", type=Path, required=True)
    parser.add_argument("--swing-video", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--limit-seconds", type=float, default=60.0)
    args = parser.parse_args(argv)

    videos = (args.proper_video.expanduser().resolve(), args.swing_video.expanduser().resolve())
    model_path = args.model.expanduser().resolve()
    output_dir = EVIDENCE / "first_60_seconds"
    if not model_path.is_file():
        raise FileNotFoundError(f"Heavy model file not found: {model_path}")
    if args.limit_seconds <= 0:
        raise ValueError("--limit-seconds must be positive")
    for video in videos:
        if not video.is_file():
            raise FileNotFoundError(f"Input clip not found: {video}")

    EVIDENCE.mkdir(parents=True, exist_ok=True)
    model_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
    (EVIDENCE / "model_reference.json").write_text(
        json.dumps(
            {
                "model_file": "pose_landmarker_heavy.task",
                "url": POSE_MODEL_URL,
                "models_page": "https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker#models",
                "sha256": model_sha256,
                "local_path": str(model_path),
                "stored_in_git": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    clip_infos = {
        video.name: _read_clip_info(video, args.limit_seconds) for video in videos
    }
    timing_rows: List[Dict[str, Any]] = []
    for video in videos:
        fps, _, _, frame_count = clip_infos[video.name]
        for engine in ("legacy", "tasks"):
            frames_timed, elapsed = _benchmark_engine(video, engine, model_path, 100)
            seconds_per_frame = elapsed / frames_timed
            projected = seconds_per_frame * frame_count
            timing_rows.append(
                {
                    "clip": video.name,
                    "engine": engine,
                    "frames_timed": frames_timed,
                    "elapsed_seconds": elapsed,
                    "seconds_per_frame": seconds_per_frame,
                    "projected_seconds_for_clip": projected,
                    "projected_frames_for_clip": frame_count,
                }
            )
            print(
                f"[timing] {video.name} {engine}: {frames_timed} frames in "
                f"{elapsed:.2f}s ({seconds_per_frame:.5f}s/frame)",
                flush=True,
            )
    projected_total = sum(row["projected_seconds_for_clip"] for row in timing_rows)
    _write_timing_report(
        timing_rows,
        projected_total,
        {name: info[3] for name, info in clip_infos.items()},
        args.limit_seconds,
    )
    print(
        f"[timing] projected total: {projected_total / 60.0:.2f} minutes",
        flush=True,
    )
    if projected_total > 25 * 60:
        print("[timing] STOP: projected total exceeds 25 minutes; skipping full run.", flush=True)
        return 2

    angle_rows: List[Dict[str, Any]] = []
    feature_rows: List[Dict[str, Any]] = []
    rep_rows: List[Dict[str, Any]] = []
    rep_vectors: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    summary: Dict[str, Any] = {
        "ios_setup": {
            "url": IOS_SETUP_URL,
            "minimum_ios": "iOS 15.0 or later",
            "xcode": "14.3 or later",
            "cocoapods": "not found",
            "source_lines": [
                "To create iOS applications with MediaPipe Tasks, your development environment requires the following:",
                "macOS Ventura 13.0 or greater.",
                "[Xcode](https://developer.apple.com/support/xcode/) 14.3 or greater.",
                "iOS device or simulator with at least iOS 15.0. An iOS simulator can run applications that don't require the physical device camera.",
                "MediaPipe Tasks is distributed through Swift Package Manager (SPM) in Xcode.",
            ],
        },
        "model": {"url": POSE_MODEL_URL, "sha256": model_sha256},
        "analysis_window_seconds": args.limit_seconds,
        "timing_csv": str((EVIDENCE / "timing_100_frames.csv").relative_to(ROOT)),
        "clips": {},
    }

    for video in videos:
        clip_name = video.name
        summary["clips"][clip_name] = {}
        print(f"\n=== {clip_name} ===", flush=True)
        fps, _, _, frame_count = clip_infos[clip_name]
        with tempfile.TemporaryDirectory(prefix="ios_pose_probe_") as temp_dir:
            trimmed_path = Path(temp_dir) / f"{video.stem}_first_{int(args.limit_seconds)}s.avi"
            _trim_first_seconds(
                video,
                trimmed_path,
                fps,
                frame_count,
                args.limit_seconds,
            )
            for engine in ("legacy", "tasks"):
                engine_dir = output_dir / video.stem / engine
                pose_capture = engine_dir / f"landmarks_{engine}.jsonl.gz"
                raw_angles = engine_dir / "angles.csv"
                filtered_angles = engine_dir / "angles_filtered.csv"
                rep_boundaries = engine_dir / "angles_reps.csv"
                if not (
                    pose_capture.is_file()
                    and filtered_angles.is_file()
                    and rep_boundaries.is_file()
                ):
                    pose_capture, filtered_angles, rep_boundaries = _run_existing_pipeline(
                        clip_path=trimmed_path,
                        engine=engine,
                        model_path=model_path,
                        output_dir=engine_dir,
                        frame_total=frame_count,
                    )
                else:
                    stored_frames = sum(1 for _ in _read_jsonl_gz(pose_capture))
                    if stored_frames != frame_count:
                        raise RuntimeError(
                            f"Existing saved output has {stored_frames}/{frame_count} frames: {pose_capture}"
                        )
                vectors, detected_counts = _extract_and_predict(
                    clip_name=clip_name,
                    engine=engine,
                    filtered_angles=filtered_angles,
                    rep_boundaries=rep_boundaries,
                )
                rep_vectors[(clip_name, engine)] = vectors
                left_reps = detected_counts["left"]
                right_reps = detected_counts["right"]
                summary["clips"][clip_name][engine] = {
                    "pose_capture": str(pose_capture.relative_to(ROOT)),
                    "filtered_angles": str(filtered_angles.relative_to(ROOT)),
                    "rep_boundaries": str(rep_boundaries.relative_to(ROOT)),
                    "left_reps": left_reps,
                    "right_reps": right_reps,
                    "total_reps": len(vectors),
                    "predictions": vectors,
                }
                rep_rows.append(
                    {
                        "clip": clip_name,
                        "engine": engine,
                        "left_reps": left_reps,
                        "right_reps": right_reps,
                        "total_reps": len(vectors),
                        "matched_predictions": 0,
                        "predictions_agree": 0,
                    }
                )
                print(
                    f"{engine}: processed {frame_count}/{frame_count} frames; "
                    f"reps left={left_reps}, right={right_reps}",
                    flush=True,
                )

        clip_angle_rows: List[Dict[str, Any]] = []
        _write_angle_comparisons(
            clip_name,
            output_dir / video.stem / "legacy" / "landmarks_legacy.jsonl.gz",
            output_dir / video.stem / "tasks" / "landmarks_tasks.jsonl.gz",
            clip_angle_rows,
        )
        angle_rows.extend(clip_angle_rows)
        top_differences = _paired_feature_differences(
            clip_name,
            rep_vectors[(clip_name, "legacy")],
            rep_vectors[(clip_name, "tasks")],
        )
        feature_rows.extend(top_differences)
        legacy_predictions = {
            (row["arm"], row["rep_number"]): row["predicted_class"]
            for row in rep_vectors[(clip_name, "legacy")]
        }
        tasks_predictions = {
            (row["arm"], row["rep_number"]): row["predicted_class"]
            for row in rep_vectors[(clip_name, "tasks")]
        }
        shared_reps = set(legacy_predictions).intersection(tasks_predictions)
        agree = sum(legacy_predictions[key] == tasks_predictions[key] for key in shared_reps)
        for row in rep_rows:
            if row["clip"] == clip_name and row["engine"] == "legacy":
                row["matched_predictions"] = len(shared_reps)
                row["predictions_agree"] = agree
        summary["clips"][clip_name]["comparison"] = {
            "per_arm_rep_counts_equal": (
                summary["clips"][clip_name]["legacy"]["left_reps"]
                == summary["clips"][clip_name]["tasks"]["left_reps"]
                and summary["clips"][clip_name]["legacy"]["right_reps"]
                == summary["clips"][clip_name]["tasks"]["right_reps"]
            ),
            "matched_predictions": len(shared_reps),
            "predictions_agree": agree,
            "top_5_relative_features": top_differences[:5],
            "angles": clip_angle_rows,
        }

    _write_csv(
        EVIDENCE / "angle_differences.csv",
        (
            "clip",
            "angle",
            "paired_frames",
            "median_absolute_difference_deg",
            "p95_absolute_difference_deg",
            "legacy_frames_without_pose",
            "tasks_frames_without_pose",
        ),
        angle_rows,
    )
    vector_fields = [
        "clip",
        "engine",
        "arm",
        "quality_status",
        "discard_reason",
        "rep_number",
        "predicted_class",
        "confidence",
        "probabilities",
        *json.loads(
            (ROOT / "models" / "curl_form_classifier_meta.json").read_text(
                encoding="utf-8"
            )
        )["feature_names"],
    ]
    vector_rows = []
    for rows in rep_vectors.values():
        for row in rows:
            vector_rows.append(
                {
                    "clip": row["clip"],
                    "engine": row["engine"],
                    "arm": row["arm"],
                    "quality_status": row["quality_status"],
                    "discard_reason": row["discard_reason"],
                    "rep_number": row["rep_number"],
                    "predicted_class": row["predicted_class"],
                    "confidence": row["confidence"],
                    "probabilities": json.dumps(row["probabilities"], sort_keys=True),
                    **row["features"],
                }
            )
    _write_csv(EVIDENCE / "rep_features_predictions.csv", vector_fields, vector_rows)
    _write_csv(
        EVIDENCE / "feature_relative_differences.csv",
        (
            "clip",
            "feature",
            "paired_reps",
            "mean_symmetric_relative_difference_pct",
        ),
        feature_rows,
    )
    _write_csv(
        EVIDENCE / "rep_counts_and_agreement.csv",
        (
            "clip",
            "engine",
            "left_reps",
            "right_reps",
            "total_reps",
            "matched_predictions",
            "predictions_agree",
        ),
        rep_rows,
    )
    (EVIDENCE / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _write_report(
        EVIDENCE / "report.md",
        model_sha256,
        angle_rows,
        feature_rows,
        rep_rows,
    )
    print(f"\nEvidence written to {EVIDENCE}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
