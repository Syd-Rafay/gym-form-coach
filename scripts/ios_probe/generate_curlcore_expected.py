#!/usr/bin/env python3
"""Generate CurlCore goldens from saved CSV and landmark artifacts only."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from src.batch.aggregation import _safe_float, extract_rep_features_from_csvs
from src.geometry.metrics import extract_squat_angles
from src.pose.landmarks import Landmark, PoseResult
from src.recording.filter import (
    DEFAULT_CUTOFF_HZ,
    DEFAULT_ORDER,
    DEFAULT_SAMPLE_RATE_HZ,
    _ANGLE_COLUMNS,
    apply_filter_to_series,
    design_butter_lowpass,
)


EVIDENCE = ROOT / "docs/evidence/ios_probe"
SOURCE = EVIDENCE / "approved_tasks_only_20261129"
OUTPUT = EVIDENCE / "curlcore_expected"
MODEL_EXPORT = EVIDENCE / "lr_model_export.json"
MODEL_PATH = ROOT / "models/curl_form_classifier.joblib"
LR_REFERENCE = EVIDENCE / "lr_sklearn_reference.csv"
LR_SUMMARY = EVIDENCE / "lr_math_check_summary.json"
CLIPS = ("proper_curls", "swing1")
FEATURE_NAMES = (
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
)


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_jsonl_gz(path: Path, records: Iterator[dict[str, Any]]) -> int:
    count = 0
    with path.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="\n") as text:
                for record in records:
                    text.write(
                        json.dumps(
                            _jsonable(record),
                            separators=(",", ":"),
                            allow_nan=False,
                        )
                        + "\n"
                    )
                    count += 1
    return count


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {_relative(path)}")
        return list(reader.fieldnames), list(reader)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(_jsonable(value), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _load_pose(record: dict[str, Any]) -> PoseResult:
    def landmarks(rows: list[dict[str, Any]]) -> list[Landmark]:
        return [
            Landmark(
                id=int(row["id"]),
                name=str(row["name"]),
                x=float(row["x"]),
                y=float(row["y"]),
                z=float(row["z"]),
                visibility=float(row["visibility"]),
            )
            for row in rows
        ]

    return PoseResult(
        has_pose=bool(record["has_pose"]),
        landmarks=landmarks(record["image_landmarks"]),
        world_landmarks=landmarks(record["world_landmarks"]),
        timestamp_sec=float(record["timestamp_sec"]),
        frame_index=int(record["frame_index"]),
    )


def _geometry_records(clip: str, path: Path, digest: str) -> Iterator[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            pose_record = json.loads(line)
            metrics = extract_squat_angles(
                _load_pose(pose_record), min_visibility=0.7
            ).to_dict()
            yield {
                "clip": clip,
                "input_path": _relative(path),
                "input_sha256": digest,
                "frame_index": int(pose_record["frame_index"]),
                "timestamp_sec": float(pose_record["timestamp_sec"]),
                "metrics": metrics,
            }


def _filter_rate(rows: list[dict[str, str]], headers: list[str]) -> float:
    effective_rate = DEFAULT_SAMPLE_RATE_HZ
    if "timestamp_sec" not in headers or len(rows) < 10:
        return effective_rate
    timestamps: list[float] = []
    for row in rows:
        value = row.get("timestamp_sec", "").strip()
        if value:
            try:
                timestamps.append(float(value))
            except ValueError:
                pass
    if len(timestamps) < 10:
        return effective_rate
    differences = np.diff(timestamps)
    positive = differences[differences > 0.001]
    if len(positive) < 8:
        return effective_rate
    median_delta = float(np.median(positive))
    if median_delta <= 0.002:
        return effective_rate
    inferred_rate = round(1.0 / median_delta, 1)
    return inferred_rate if inferred_rate > 0 else effective_rate


def _filter_records(
    raw_path: Path,
    saved_path: Path,
    digest: str,
) -> tuple[Iterator[dict[str, Any]], dict[str, Any]]:
    headers, raw_rows = _read_csv(raw_path)
    saved_headers, saved_rows = _read_csv(saved_path)
    if headers != saved_headers:
        raise ValueError(
            f"filter header mismatch: {_relative(saved_path)} expected {headers!r}, "
            f"actual {saved_headers!r}"
        )
    if len(raw_rows) != len(saved_rows):
        raise ValueError(
            f"filter row-count mismatch: {_relative(saved_path)} expected "
            f"{len(raw_rows)}, actual {len(saved_rows)}"
        )

    rate = _filter_rate(raw_rows, headers)
    nyquist = rate / 2.0
    cutoff = DEFAULT_CUTOFF_HZ
    if cutoff >= nyquist:
        cutoff = max(0.1, nyquist * 0.8)
    sos = design_butter_lowpass(cutoff, rate, DEFAULT_ORDER)
    angle_columns = [column for column in _ANGLE_COLUMNS if column in headers]
    computed: dict[str, np.ndarray] = {}
    for column in angle_columns:
        values: list[float | None] = []
        for row in raw_rows:
            raw_value = row.get(column, "").strip()
            if raw_value and raw_value.lower() != "none":
                try:
                    values.append(float(raw_value))
                except ValueError:
                    values.append(None)
            else:
                values.append(None)
        computed[column] = apply_filter_to_series(values, sos)

    def records() -> Iterator[dict[str, Any]]:
        for index, (raw_row, saved_row) in enumerate(
            zip(raw_rows, saved_rows), start=0
        ):
            full_precision: dict[str, float | None] = {}
            formatted: dict[str, str] = {}
            for column in angle_columns:
                value = float(computed[column][index])
                serialized = f"{value:.4f}" if math.isfinite(value) else ""
                expected_saved = saved_row.get(column, "")
                if serialized != expected_saved:
                    raise ValueError(
                        f"filter formatted mismatch: file={_relative(saved_path)} "
                        f"row={index + 2} field={column} expected={expected_saved!r} "
                        f"actual={serialized!r}"
                    )
                full_precision[column] = value if math.isfinite(value) else None
                formatted[column] = serialized
            for column in headers:
                if column not in angle_columns and raw_row.get(column, "") != saved_row.get(column, ""):
                    raise ValueError(
                        f"filter copied-field mismatch: file={_relative(saved_path)} "
                        f"row={index + 2} field={column} expected={raw_row.get(column)!r} "
                        f"actual={saved_row.get(column)!r}"
                    )
            yield {
                "source_path": _relative(raw_path),
                "source_sha256": digest,
                "saved_output_path": _relative(saved_path),
                "row_number": index + 2,
                "frame_index": raw_row.get("frame_index", ""),
                "full_precision": full_precision,
                "formatted": formatted,
            }

    summary = {
        "raw_path": _relative(raw_path),
        "raw_sha256": digest,
        "saved_output_path": _relative(saved_path),
        "rows": len(raw_rows),
        "sample_rate_hz": rate,
        "cutoff_hz": cutoff,
        "filter_order": DEFAULT_ORDER,
        "sos_sections": len(sos),
        "default_padtype": "odd",
        "default_padlen_samples": 3
        * (
            2 * len(sos)
            + 1
            - min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))
        ),
        "angle_columns": angle_columns,
        "formatted_csv_exact": True,
    }
    return records(), summary


def _format2(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else ""


def _format3(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else ""


def _numeric_series(rows: list[dict[str, str]], field: str) -> np.ndarray:
    values = [_safe_float(row.get(field)) for row in rows]
    return np.asarray([value for value in values if value is not None], dtype=float)


def _feature_reference(
    filtered_path: Path,
    reps_path: Path,
    feature_path: Path,
    digest_by_path: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    frame_headers, frame_rows = _read_csv(filtered_path)
    rep_headers, rep_rows = _read_csv(reps_path)
    feature_headers, saved_features = _read_csv(feature_path)
    source_videos = {
        row.get("source_video", "").strip()
        for row in saved_features
    }
    if len(source_videos) != 1 or not next(iter(source_videos), ""):
        raise ValueError(
            f"missing or inconsistent source_video metadata: {_relative(feature_path)}"
        )
    source_video = next(iter(source_videos))
    generated = extract_rep_features_from_csvs(
        str(filtered_path),
        str(reps_path),
        source_video=source_video,
        video_label="unlabeled",
    )
    if len(generated) != len(saved_features):
        raise ValueError(
            f"feature row-count mismatch: {_relative(feature_path)} expected "
            f"{len(saved_features)}, actual {len(generated)}"
        )

    parsed_frames: list[tuple[int, float, dict[str, str]]] = []
    for row in frame_rows:
        try:
            frame_index = int(row.get("frame_index", 0))
            timestamp = float(row.get("timestamp_sec", 0.0))
            parsed_frames.append((frame_index, timestamp, row))
        except (ValueError, TypeError):
            continue

    records: list[dict[str, Any]] = []
    exact_fields = (
        "rep_number",
        "arm",
        "start_frame",
        "end_frame",
        "start_time_sec",
        "end_time_sec",
        "duration_sec",
        "quality",
        "quality_status",
        "quality_faults",
        "discard_reason",
    )
    for row_index, (boundary, actual) in enumerate(
        zip(rep_rows, saved_features), start=2
    ):
        try:
            rep_number = int(boundary.get("rep_number", 0))
            arm = boundary.get("arm", "unknown").lower()
            start_frame = int(boundary.get("start_frame", 0))
            end_frame = int(boundary.get("end_frame", 0))
            start_time = float(boundary.get("start_time_sec", 0.0))
            end_time = float(boundary.get("end_time_sec", 0.0))
            duration = float(
                boundary.get(
                    "duration_sec", max(0.0, end_time - start_time)
                )
            )
        except (ValueError, TypeError):
            continue

        selected: list[dict[str, str]] = []
        if start_frame > 0 and end_frame >= start_frame:
            selected = [
                row
                for frame, _, row in parsed_frames
                if start_frame <= frame <= end_frame
            ]
        if not selected and end_time > start_time:
            selected = [
                row
                for _, timestamp, row in parsed_frames
                if start_time <= timestamp <= end_time
            ]
        if not selected:
            selected = [
                row
                for _, _, row in parsed_frames
                if row.get("rep_number") == str(rep_number)
            ]

        if arm == "left":
            elbow, upper, wrist = "left_elbow", "left_upper_arm_dev", "left_wrist_lateral_dev"
            contra_elbow, contra_upper = "right_elbow", "right_upper_arm_dev"
        else:
            elbow, upper, wrist = "right_elbow", "right_upper_arm_dev", "right_wrist_lateral_dev"
            contra_elbow, contra_upper = "left_elbow", "left_upper_arm_dev"

        elbow_values = _numeric_series(selected, elbow)
        upper_values = _numeric_series(selected, upper)
        wrist_values = _numeric_series(selected, wrist)
        torso_values = _numeric_series(selected, "torso_dev")
        shoulder_values = _numeric_series(selected, "shoulder_tilt")
        contra_elbow_values = _numeric_series(selected, contra_elbow)
        contra_upper_values = _numeric_series(selected, contra_upper)

        def minimum(values: np.ndarray) -> float | None:
            return float(np.min(values)) if len(values) else None

        def maximum(values: np.ndarray) -> float | None:
            return float(np.max(values)) if len(values) else None

        def mean(values: np.ndarray) -> float | None:
            return float(np.mean(values)) if len(values) else None

        def deviation(values: np.ndarray) -> float | None:
            return float(np.std(values)) if len(values) else None

        min_elbow = minimum(elbow_values)
        max_elbow = maximum(elbow_values)
        min_contra = minimum(contra_elbow_values)
        max_contra = maximum(contra_elbow_values)
        values: dict[str, float | None] = {
            "min_elbow_angle": min_elbow,
            "max_elbow_angle": max_elbow,
            "rom_elbow_angle": (
                max_elbow - min_elbow
                if min_elbow is not None and max_elbow is not None
                else None
            ),
            "mean_elbow_angle": mean(elbow_values),
            "std_elbow_angle": deviation(elbow_values),
            "max_upper_arm_dev": maximum(upper_values),
            "mean_upper_arm_dev": mean(upper_values),
            "std_upper_arm_dev": deviation(upper_values),
            "max_wrist_lateral_dev": maximum(wrist_values),
            "mean_wrist_lateral_dev": mean(wrist_values),
            "max_torso_dev": maximum(torso_values),
            "mean_torso_dev": mean(torso_values),
            "std_torso_dev": deviation(torso_values),
            "max_shoulder_tilt": maximum(shoulder_values),
            "mean_shoulder_tilt": mean(shoulder_values),
            "min_contra_elbow_angle": min_contra,
            "max_contra_elbow_angle": max_contra,
            "mean_contra_elbow_angle": mean(contra_elbow_values),
            "max_contra_upper_arm_dev": maximum(contra_upper_values),
        }
        formatted = {
            key: _format2(value) for key, value in values.items()
        }
        formatted.update(
            {
                "start_time_sec": _format3(start_time),
                "end_time_sec": _format3(end_time),
                "duration_sec": _format3(duration),
            }
        )
        formatted.update(
            {
                key: boundary.get(key, "")
                for key in exact_fields
                if key not in ("start_time_sec", "end_time_sec", "duration_sec")
            }
        )
        formatted["rep_frames_count"] = str(len(selected))
        formatted.update(
            {
                "source_video": source_video,
                "video_label": "unlabeled",
                "exercise": (selected[0].get("exercise", "bicep_curl") or "bicep_curl")
                if selected
                else (frame_rows[0].get("exercise", "bicep_curl") or "bicep_curl"),
                "arm_variation": (selected[0].get("arm_variation", "supinated") or "supinated")
                if selected
                else (frame_rows[0].get("arm_variation", "supinated") or "supinated"),
                "session_id": selected[0].get("session_id", "") if selected else frame_rows[0].get("session_id", ""),
            }
        )
        if "predicted_class" in feature_headers:
            formatted["predicted_class"] = actual.get("predicted_class", "")
        for field in feature_headers:
            expected = formatted.get(field, "")
            observed = actual.get(field, "")
            if expected != observed:
                raise ValueError(
                    f"feature formatted mismatch: file={_relative(feature_path)} "
                    f"row={row_index} field={field} expected={expected!r} actual={observed!r}"
                )
        records.append(
            {
                "source_path": _relative(feature_path),
                "source_sha256": digest_by_path[_relative(feature_path)],
                "rep_number": rep_number,
                "arm": arm,
                "frame_range": [start_frame, end_frame],
                "full_precision_features": values,
                "formatted_row": formatted,
            }
        )

    summary = {
        "filtered_path": _relative(filtered_path),
        "filtered_sha256": digest_by_path[_relative(filtered_path)],
        "rep_boundaries_path": _relative(reps_path),
        "rep_boundaries_sha256": digest_by_path[_relative(reps_path)],
        "saved_feature_path": _relative(feature_path),
        "saved_feature_sha256": digest_by_path[_relative(feature_path)],
        "rep_rows": len(records),
        "formatted_csv_exact": True,
        "frame_headers": frame_headers,
        "rep_headers": rep_headers,
    }
    return records, summary


def _feature_csv_paths(summary: dict[str, Any]) -> list[Path]:
    return [ROOT / row["source"] for row in summary["source_csvs"]]


def _model_records(
    feature_paths: list[Path],
    digest_by_path: dict[str, str],
    model: dict[str, Any],
) -> Iterator[dict[str, Any]]:
    with LR_REFERENCE.open(newline="", encoding="utf-8") as source:
        references = {
            (row["source"], int(row["csv_row"])): row
            for row in csv.DictReader(source)
        }
    classes = model["classifier"]["classes"]
    for path in feature_paths:
        relative = _relative(path)
        headers, rows = _read_csv(path)
        if not set(FEATURE_NAMES).issubset(headers):
            raise ValueError(f"Feature CSV missing model inputs: {relative}")
        for row_number, row in enumerate(rows, start=2):
            reference = references.get((relative, row_number))
            if reference is None:
                raise ValueError(
                    f"Missing sklearn reference: file={relative} row={row_number}"
                )
            yield {
                "source_path": relative,
                "source_sha256": digest_by_path[relative],
                "csv_row": row_number,
                "features": {name: row.get(name, "") for name in FEATURE_NAMES},
                "predicted_class": reference["predicted_class"],
                "probabilities": {
                    class_name: float(reference[f"p_{class_name}"])
                    for class_name in classes
                },
            }


def _collect_sources() -> tuple[set[Path], list[tuple[Path, Path, Path]]]:
    sources: set[Path] = {
        MODEL_EXPORT,
        MODEL_PATH,
        LR_REFERENCE,
        LR_SUMMARY,
    }
    filter_pairs: list[tuple[Path, Path, Path]] = []
    data_raw = sorted((ROOT / "data").rglob("angles.csv"))
    probe_raw = [SOURCE / clip / "angles.csv" for clip in CLIPS]
    for raw_path in data_raw + probe_raw:
        filtered = raw_path.with_name("angles_filtered.csv")
        reps = raw_path.with_name("angles_reps.csv")
        if filtered.is_file() and reps.is_file():
            sources.update((raw_path, filtered, reps))
            filter_pairs.append((raw_path, filtered, reps))
    for clip in CLIPS:
        sources.add(SOURCE / clip / "tasks_landmarks.jsonl.gz")
    feature_summary = json.loads(LR_SUMMARY.read_text(encoding="utf-8"))
    sources.update(_feature_csv_paths(feature_summary))
    missing = sorted(path for path in sources if not path.is_file())
    if missing:
        raise FileNotFoundError(
            "Missing saved reference inputs: "
            + ", ".join(str(path) for path in missing)
        )
    return sources, filter_pairs


def generate() -> Path:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite expected values: {OUTPUT}")
    sources, filter_pairs = _collect_sources()
    digests = { _relative(path): _sha256(path) for path in sorted(sources) }
    model = json.loads(MODEL_EXPORT.read_text(encoding="utf-8"))
    if digests[_relative(MODEL_PATH)] != model["source_model_sha256"]:
        raise ValueError(
            "Model SHA-256 mismatch: export="
            f"{model['source_model_sha256']} actual={digests[_relative(MODEL_PATH)]}"
        )
    if model["feature_names"] != list(FEATURE_NAMES):
        raise ValueError("Model export feature order differs from CurlCore feature order")

    summary = json.loads(LR_SUMMARY.read_text(encoding="utf-8"))
    temporary_parent = EVIDENCE
    with tempfile.TemporaryDirectory(
        prefix=".curlcore_expected_", dir=temporary_parent
    ) as temporary:
        stage = Path(temporary)
        geometry_summary = []
        for clip in CLIPS:
            pose_path = SOURCE / clip / "tasks_landmarks.jsonl.gz"
            count = _write_jsonl_gz(
                stage / f"geometry_{clip}.jsonl.gz",
                _geometry_records(clip, pose_path, digests[_relative(pose_path)]),
            )
            geometry_summary.append(
                {
                    "clip": clip,
                    "source_path": _relative(pose_path),
                    "source_sha256": digests[_relative(pose_path)],
                    "frames": count,
                }
            )

        filter_summaries = []
        filter_records_path = stage / "filter_full_precision.jsonl.gz"
        with filter_records_path.open("wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed:
                with io.TextIOWrapper(compressed, encoding="utf-8", newline="\n") as text:
                    filter_record_count = 0
                    for raw_path, filtered_path, _ in filter_pairs:
                        records, file_summary = _filter_records(
                            raw_path,
                            filtered_path,
                            digests[_relative(raw_path)],
                        )
                        filter_summaries.append(file_summary)
                        for record in records:
                            text.write(
                                json.dumps(
                                    _jsonable(record),
                                    separators=(",", ":"),
                                    allow_nan=False,
                                )
                                + "\n"
                            )
                            filter_record_count += 1

        feature_sets = [
            (
                "proper_curls_legacy",
                ROOT / "data/proper_curls_output/intermediate/proper_curls/angles_filtered.csv",
                ROOT / "data/proper_curls_output/intermediate/proper_curls/angles_reps.csv",
                ROOT / "data/proper_curls_output/curls_dataset_reps.csv",
            ),
            (
                "swing1_legacy",
                ROOT / "data/testing/test7/testing_curl_output7/intermediate/swing1/angles_filtered.csv",
                ROOT / "data/testing/test7/testing_curl_output7/intermediate/swing1/angles_reps.csv",
                ROOT / "data/testing/test7/testing_curl_output7/curls_dataset_reps.csv",
            ),
            (
                "proper_curls_tasks",
                SOURCE / "proper_curls/angles_filtered.csv",
                SOURCE / "proper_curls/angles_reps.csv",
                SOURCE / "proper_curls/new_rep_features.csv",
            ),
            (
                "swing1_tasks",
                SOURCE / "swing1/angles_filtered.csv",
                SOURCE / "swing1/angles_reps.csv",
                SOURCE / "swing1/new_rep_features.csv",
            ),
        ]
        feature_summaries = []
        feature_records: list[dict[str, Any]] = []
        for label, filtered, reps, feature_csv in feature_sets:
            rows, feature_summary = _feature_reference(
                filtered, reps, feature_csv, digests
            )
            feature_summary["dataset"] = label
            feature_summaries.append(feature_summary)
            feature_records.extend(rows)
        _write_jsonl_gz(
            stage / "feature_full_precision.jsonl.gz",
            iter(feature_records),
        )

        feature_paths = _feature_csv_paths(summary)
        model_count = _write_jsonl_gz(
            stage / "lr_expected.jsonl.gz",
            _model_records(feature_paths, digests, model),
        )

        boundary_summaries = []
        for clip in CLIPS:
            task_reps = SOURCE / clip / "angles_reps.csv"
            _, rows = _read_csv(task_reps)
            boundary_summaries.append(
                {
                    "engine": "Tasks",
                    "clip": clip,
                    "source_path": _relative(task_reps),
                    "source_sha256": digests[_relative(task_reps)],
                    "rep_rows": len(rows),
                    "replay_status": "saved boundaries; Python replay verified before CurlCore work",
                }
            )
        boundary_summaries.extend(
            [
                {
                    "engine": "legacy",
                    "clip": clip,
                    "replay_status": "UNVERIFIED: legacy pose landmarks and complete detector inputs are not saved",
                }
                for clip in CLIPS
            ]
        )
        manifest = {
            "schema_version": 1,
            "description": "Golden values generated only from saved CSV/JSON/JSONL.GZ artifacts; no video or pose engine APIs are used.",
            "model_source_sha256": digests[_relative(MODEL_PATH)],
            "input_files": [
                {"path": path, "sha256": digest}
                for path, digest in sorted(digests.items())
            ],
            "geometry": geometry_summary,
            "filter": {
                "source_output_pairs": filter_summaries,
                "rows": filter_record_count,
            },
            "features": feature_summaries,
            "lr_rows": model_count,
            "rep_boundaries": boundary_summaries,
            "rep_detector_input_order": "raw online metrics -> smoothing/state machine -> record boundaries -> offline zero-phase filter",
            "numeric_tolerance": 1e-6,
        }
        _write_json(stage / "manifest.json", manifest)
        os.rename(stage, OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(generate())
