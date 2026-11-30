#!/usr/bin/env python3
"""Verify the CurlCore end-to-end pipeline using saved pose/artifact files only."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/evidence/ios_probe"
SAVED = EVIDENCE / "approved_tasks_only_20261129"
EXPECTED = EVIDENCE / "curlcore_expected"
MODEL = EVIDENCE / "lr_model_export.json"
PACKAGE = ROOT / "ios/CurlCore"
BUILD = PACKAGE / ".build"
TOLERANCE = 1e-6


def fail(message: str) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(1)


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        return list(reader.fieldnames or []), list(reader)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_checker() -> Path:
    BUILD.mkdir(parents=True, exist_ok=True)
    binary = BUILD / "curlcore-pipeline-check"
    sources = [
        "Geometry.swift",
        "RepDetection.swift",
        "AngleFilter.swift",
        "FeatureAggregation.swift",
        "LogisticRegression.swift",
        "Pipeline.swift",
    ]
    command = [
        "swiftc", "-module-cache-path", str(BUILD / "module-cache"),
        *(str(PACKAGE / "Sources/CurlCore" / source) for source in sources),
        str(PACKAGE / "Sources/CurlCorePipelineCheck/main.swift"),
        "-o", str(binary),
    ]
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    if result.returncode:
        fail(f"swiftc failed:\n{result.stdout}{result.stderr}")
    return binary


def read_jsonl_gz(path: Path) -> list[dict[str, object]]:
    with gzip.open(path, "rt", encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def compare_geometry(expected: object, actual: object, context: str, stats: dict[str, object]) -> None:
    if expected is None or actual is None:
        if expected is not actual:
            fail(f"{context}: expected={expected!r} actual={actual!r}")
        return
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            fail(f"{context}: expected={expected!r} actual={actual!r}")
        for index, (left, right) in enumerate(zip(expected, actual)):
            compare_geometry(left, right, f"{context}[{index}]", stats)
        return
    difference = abs(float(expected) - float(actual))
    stats["numeric_values"] = int(stats["numeric_values"]) + 1
    if difference > float(stats["largest"]):
        stats["largest"] = difference
        stats["largest_at"] = context
    if difference > TOLERANCE:
        fail(f"{context}: expected={expected!r} actual={actual!r} difference={difference:.17g}")


def check_clip(clip: str, binary: Path, manifest: dict[str, object], feature_refs: dict[str, list[dict[str, object]]],
              lr_refs: dict[tuple[str, int], dict[str, object]]) -> dict[str, object]:
    saved_root = SAVED / clip
    raw_path = saved_root / "angles.csv"
    filtered_path = saved_root / "angles_filtered.csv"
    reps_path = saved_root / "angles_reps.csv"
    feature_path = saved_root / "new_rep_features.csv"
    pose_path = saved_root / "tasks_landmarks.jsonl.gz"
    raw_headers, raw_rows = read_csv(raw_path)
    filtered_headers, filtered_rows = read_csv(filtered_path)
    _, saved_boundaries = read_csv(reps_path)
    feature_headers, saved_features = read_csv(feature_path)

    input_rows = {row["path"]: row for row in manifest["input_files"]}
    for path in (raw_path, filtered_path, reps_path, feature_path, pose_path):
        relative = path.relative_to(ROOT).as_posix()
        expected_hash = input_rows.get(relative, {}).get("sha256")
        if expected_hash is not None and digest(path) != expected_hash:
            fail(f"{clip}: input hash mismatch: {relative}")

    poses = read_jsonl_gz(pose_path)
    request = {
        "poses": poses,
        "frame_metadata": {
            key: raw_rows[0].get(key, "")
            for key in ("exercise", "session_id", "arm_variation")
        },
        "source_video": f"{clip}.mov",
    }
    execution = subprocess.run(
        [str(binary), str(MODEL)],
        input=json.dumps(request),
        text=True,
        capture_output=True,
        cwd=ROOT,
    )
    if execution.returncode:
        fail(f"{clip}: pipeline execution failed:\n{execution.stderr}")
    actual = json.loads(execution.stdout)
    if not (len(actual["raw_rows"]) == len(actual["filtered_rows"]) == len(poses) == len(raw_rows) == len(filtered_rows)):
        fail(f"{clip}: frame row count mismatch poses={len(poses)} raw={len(raw_rows)} "
             f"actual={len(actual['raw_rows'])} filtered={len(filtered_rows)} "
             f"actual_filtered={len(actual['filtered_rows'])}")

    geometry_refs = read_jsonl_gz(EXPECTED / f"geometry_{clip}.jsonl.gz")
    geometry_stats: dict[str, object] = {"numeric_values": 0, "largest": 0.0, "largest_at": ""}
    for frame_offset, (frame, expected_geometry, generated, saved) in enumerate(
        zip(poses, geometry_refs, actual["raw_rows"], raw_rows)
    ):
        if expected_geometry["frame_index"] != frame["frame_index"]:
            fail(f"{clip}: geometry frame reference mismatch at frame {frame['frame_index']}")
        if expected_geometry["metrics"].keys() != actual["geometry_metrics"][frame_offset].keys():
            fail(f"{clip}: geometry metric fields differ at frame {frame['frame_index']}")
        for name, value in expected_geometry["metrics"].items():
            compare_geometry(
                value,
                actual["geometry_metrics"][frame_offset].get(name),
                f"{clip}: geometry frame={frame['frame_index']} field={name}",
                geometry_stats,
            )
        for name in raw_headers:
            if generated.get(name, "") != saved.get(name, ""):
                fail(f"{clip}: raw formatted mismatch frame={frame['frame_index']} field={name} "
                     f"expected={saved.get(name)!r} actual={generated.get(name)!r}")

    boundaries = actual["boundaries"]
    if len(boundaries) != len(saved_boundaries):
        fail(f"{clip}: boundary count expected={len(saved_boundaries)} actual={len(boundaries)}")
    boundary_fields = (
        "rep_number", "arm", "start_frame", "end_frame", "start_time_sec",
        "end_time_sec", "duration_sec", "quality", "quality_status",
        "quality_faults", "discard_reason",
    )
    for index, (expected, observed) in enumerate(zip(saved_boundaries, boundaries), start=2):
        for name in boundary_fields:
            if name in ("start_time_sec", "end_time_sec", "duration_sec"):
                difference = abs(float(expected[name]) - float(observed[name]))
                if difference > TOLERANCE:
                    fail(f"{clip}: boundary row={index} field={name} expected={expected[name]} "
                         f"actual={observed[name]} difference={difference}")
                if observed[name] != expected[name]:
                    fail(f"{clip}: boundary formatted row={index} field={name} "
                         f"expected={expected[name]!r} actual={observed[name]!r}")
            elif expected.get(name, "") != observed.get(name, ""):
                fail(f"{clip}: boundary row={index} field={name} "
                     f"expected={expected.get(name)!r} actual={observed.get(name)!r}")

    for frame_index, (expected, observed) in enumerate(zip(filtered_rows, actual["filtered_rows"]), start=2):
        for name in filtered_headers:
            if expected.get(name, "") != observed.get(name, ""):
                fail(f"{clip}: filtered row={frame_index} field={name} "
                     f"expected={expected.get(name)!r} actual={observed.get(name)!r}")

    feature_key = feature_path.relative_to(ROOT).as_posix()
    references = feature_refs.get(feature_key, [])
    if not (len(references) == len(saved_features) == len(actual["features"])):
        fail(f"{clip}: feature count expected={len(references)} saved={len(saved_features)} "
             f"actual={len(actual['features'])}")
    feature_numeric_values = 0
    largest_feature = 0.0
    for row_index, (expected, saved, observed) in enumerate(
        zip(references, saved_features, actual["features"]), start=2
    ):
        for name, value in expected["full_precision_features"].items():
            actual_value = observed["full_precision_features"].get(name)
            if value is None or actual_value is None:
                if value != actual_value:
                    fail(f"{clip}: feature row={row_index} field={name} expected={value!r} actual={actual_value!r}")
                continue
            difference = abs(float(value) - float(actual_value))
            feature_numeric_values += 1
            largest_feature = max(largest_feature, difference)
            if difference > TOLERANCE:
                fail(f"{clip}: feature row={row_index} field={name} expected={value} "
                     f"actual={actual_value} difference={difference}")
        for name in feature_headers:
            if name == "predicted_class":
                continue
            expected_text = expected["formatted_row"].get(name, "")
            actual_text = observed["formatted_row"].get(name, "")
            if expected_text != actual_text or saved.get(name, "") != actual_text:
                fail(f"{clip}: feature formatted row={row_index} field={name} "
                     f"expected={expected_text!r} actual={actual_text!r} saved={saved.get(name)!r}")

    predictions = actual["predictions"]
    if len(predictions) != len(saved_features):
        fail(f"{clip}: prediction count expected={len(saved_features)} actual={len(predictions)}")
    largest_probability = 0.0
    prediction_matches = 0
    for index, (prediction, saved) in enumerate(zip(predictions, saved_features), start=2):
        key = (feature_key, index)
        reference = lr_refs.get(key)
        if reference is None:
            fail(f"{clip}: missing LR reference for {feature_key} row {index}")
        if prediction["predicted_class"] != reference["predicted_class"]:
            fail(f"{clip}: prediction class row={index} expected={reference['predicted_class']} "
                 f"actual={prediction['predicted_class']}")
        if prediction["predicted_class"] != saved.get("predicted_class", ""):
            fail(f"{clip}: saved prediction class mismatch row={index} "
                 f"expected={saved.get('predicted_class')!r} actual={prediction['predicted_class']!r}")
        prediction_matches += 1
        classes = json.loads(MODEL.read_text(encoding="utf-8"))["classifier"]["classes"]
        for class_index, class_name in enumerate(classes):
            difference = abs(prediction["probabilities"][class_index] - reference["probabilities"][class_name])
            largest_probability = max(largest_probability, difference)
            if difference > TOLERANCE:
                fail(f"{clip}: probability row={index} class={class_name} "
                     f"expected={reference['probabilities'][class_name]} "
                     f"actual={prediction['probabilities'][class_index]} difference={difference}")

    return {
        "clip": clip,
        "frames": len(poses),
        "reps": len(boundaries),
        "features": len(references),
        "predictions": prediction_matches,
        "predicted_class_matches": f"{prediction_matches}/{len(saved_features)}",
        "geometry_values": geometry_stats["numeric_values"],
        "largest_geometry_difference": geometry_stats["largest"],
        "feature_numeric_values": feature_numeric_values,
        "largest_feature_difference": largest_feature,
        "largest_probability_difference": largest_probability,
    }


def run() -> None:
    manifest = json.loads((EXPECTED / "manifest.json").read_text(encoding="utf-8"))
    feature_refs: dict[str, list[dict[str, object]]] = {}
    for row in read_jsonl_gz(EXPECTED / "feature_full_precision.jsonl.gz"):
        feature_refs.setdefault(str(row["source_path"]), []).append(row)
    lr_refs = {
        (row["source_path"], int(row["csv_row"])): row
        for row in read_jsonl_gz(EXPECTED / "lr_expected.jsonl.gz")
    }
    binary = compile_checker()
    summaries = [
        check_clip(clip, binary, manifest, feature_refs, lr_refs)
        for clip in ("proper_curls", "swing1")
    ]
    summary_path = EVIDENCE / "curlcore_stage7_pipeline_summary.json"
    summary_text = json.dumps(summaries, indent=2) + "\n"
    if summary_path.exists():
        if summary_path.read_text(encoding="utf-8") != summary_text:
            fail(f"saved stage evidence differs from this run; refusing to overwrite: {summary_path}")
    else:
        summary_path.write_text(summary_text, encoding="utf-8")
    for summary in summaries:
        print(
            f"PASS end-to-end {summary['clip']}: frames={summary['frames']}, reps={summary['reps']}, "
            f"features={summary['features']}, predictions={summary['predictions']}, "
            f"predicted_class={summary['predicted_class_matches']}, "
            f"largest_geometry_difference={summary['largest_geometry_difference']:.17g}, "
            f"largest_feature_difference={summary['largest_feature_difference']:.17g}, "
            f"largest_probability_difference={summary['largest_probability_difference']:.17g}"
        )


if __name__ == "__main__":
    run()
