#!/usr/bin/env python3
"""Compare direct-swiftc CurlCore rep boundaries with saved boundary CSVs."""

from __future__ import annotations

import csv
import gzip
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import types

ROOT = Path(__file__).resolve().parents[2]
SAVED = ROOT / "docs/evidence/ios_probe/approved_tasks_only_20261129"
PACKAGE = ROOT / "ios/CurlCore"
BUILD = PACKAGE / ".build"
BOUNDARY_FIELDS = (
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
def fail(message: str) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(1)


def _load_python_pipeline():
    for package, path in (
        ("src", "src"),
        ("src.pose", "src/pose"),
        ("src.geometry", "src/geometry"),
        ("src.exercise", "src/exercise"),
    ):
        module = types.ModuleType(package)
        module.__path__ = [str(ROOT / path)]
        sys.modules[package] = module

    def load(name: str, relative_path: str):
        spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
        if spec is None or spec.loader is None:
            fail(f"cannot load Python reference module: {relative_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    landmarks = load("src.pose.landmarks", "src/pose/landmarks.py")
    load("src.geometry.angle", "src/geometry/angle.py")
    load("src.geometry.joint_angles", "src/geometry/joint_angles.py")
    load("src.geometry.body_geometry", "src/geometry/body_geometry.py")
    geometry = load("src.geometry.metrics", "src/geometry/metrics.py")
    tempo = load("src.exercise.tempo", "src/exercise/tempo.py")
    load("src.exercise.config", "src/exercise/config.py")
    load("src.exercise.rep_result", "src/exercise/rep_result.py")
    load("src.exercise.smoothing", "src/exercise/smoothing.py")
    state_machine = load(
        "src.exercise.curl_state_machine",
        "src/exercise/curl_state_machine.py",
    )
    tracker_module = load("src.exercise.curl_tracker", "src/exercise/curl_tracker.py")
    return landmarks, geometry, tempo, state_machine, tracker_module


PYTHON_PIPELINE = _load_python_pipeline()


def python_reference(clip: str) -> list[dict[str, object]]:
    landmarks, geometry, tempo, state_machine, tracker_module = PYTHON_PIPELINE
    with (ROOT / "data/ideal_curl_profile.json").open(encoding="utf-8") as source:
        profile = json.load(source)
    config = profile["recommended_coach_config"]
    tempo_data = profile["tempo"]
    concentric = float(tempo_data["concentric_sec"]["mean"])
    peak = float(tempo_data["peak_hold_sec"]["mean"])
    eccentric = float(tempo_data["eccentric_sec"]["mean"])
    concentric_stats = tempo_data["concentric_sec"]
    eccentric_stats = tempo_data["eccentric_sec"]
    tolerance = round(
        max(
            concentric - float(concentric_stats["min"]),
            float(concentric_stats["max"]) - concentric,
            eccentric - float(eccentric_stats["min"]),
            float(eccentric_stats["max"]) - eccentric,
            1.60,
        ),
        2,
    )
    target = tempo.TempoTarget(
        concentric_sec=round(concentric, 2),
        peak_hold_sec=round(peak, 2),
        eccentric_sec=round(eccentric, 2),
        tolerance_sec=tolerance,
        min_total_rep_sec=round(float(tempo_data["total_duration_sec"]["min"]) * 0.80, 2),
        max_total_rep_sec=round(float(tempo_data["total_duration_sec"]["max"]) * 1.30, 2),
    )
    thresholds = state_machine.CurlThresholds(
        extension_angle=float(config["extension_angle"]),
        curling_angle=float(config["curling_angle"]),
        contraction_angle=float(config["contraction_angle"]),
        uncurling_angle=float(config["uncurling_angle"]),
        min_rep_frames=4,
        min_contraction_frames=2,
        max_missing_frames=180,
        min_rep_duration_sec=float(config["min_rep_duration_sec"]),
        max_missing_duration_sec=3.0,
        tempo_target=target,
        use_wave_detector=True,
        wave_peak_angle=float(config["wave_peak_angle"]),
        wave_rest_angle=float(config["wave_rest_angle"]),
        max_upper_arm_deviation_deg=float(config["max_upper_arm_swing_deg"]),
        max_torso_deviation_deg=float(config["max_torso_sway_deg"]),
        max_elbow_deviation_3d=float(config["max_elbow_deviation_3d"]),
        enforce_validity_rejection=False,
    )
    tracker = tracker_module.BicepCurlTracker(thresholds=thresholds, smoothing_alpha=0.65)
    records: list[dict[str, object]] = []
    path = SAVED / clip / "tasks_landmarks.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)

            def read_landmarks(key: str):
                return [
                    landmarks.Landmark(
                        id=int(item["id"]),
                        name=str(item["name"]),
                        x=float(item["x"]),
                        y=float(item["y"]),
                        z=float(item["z"]),
                        visibility=float(item["visibility"]),
                    )
                    for item in row[key]
                ]

            pose = landmarks.PoseResult(
                has_pose=bool(row["has_pose"]),
                landmarks=read_landmarks("image_landmarks"),
                world_landmarks=read_landmarks("world_landmarks"),
                timestamp_sec=float(row["timestamp_sec"]),
                frame_index=int(row["frame_index"]),
            )
            metrics = geometry.extract_squat_angles(pose, min_visibility=0.7)
            result = tracker.update(
                metrics.left_elbow,
                metrics.right_elbow,
                float(row["timestamp_sec"]),
                metrics.left_upper_arm,
                metrics.right_upper_arm,
                metrics.left_wrist_pos,
                metrics.right_wrist_pos,
                left_wrist_3d=metrics.left_wrist_3d,
                right_wrist_3d=metrics.right_wrist_3d,
                body_scale=metrics.body_scale,
                left_shoulder_pos=metrics.left_shoulder_pos,
                right_shoulder_pos=metrics.right_shoulder_pos,
                left_shoulder_3d_x=metrics.left_shoulder_3d_x,
                right_shoulder_3d_x=metrics.right_shoulder_3d_x,
                left_elbow_pos=metrics.left_elbow_pos,
                right_elbow_pos=metrics.right_elbow_pos,
                left_elbow_3d=metrics.left_elbow_3d,
                right_elbow_3d=metrics.right_elbow_3d,
                torso_angle=metrics.torso,
            )
            for side in ("left", "right"):
                if getattr(result, f"{side}_rep_completed"):
                    rep = getattr(result, f"latest_{side}_rep")
                    records.append(
                        {
                            "rep_number": rep.rep_number,
                            "arm": side,
                            "end_frame": int(row["frame_index"]),
                            "start_time_sec": rep.start_time,
                            "end_time_sec": rep.end_time,
                            "duration_sec": rep.duration,
                            "quality": rep.quality,
                            "quality_status": rep.quality_status,
                            "quality_faults": ";".join(rep.quality_faults),
                            "discard_reason": rep.discard_reason,
                        }
                    )
    return records


def check_clip(clip: str) -> tuple[int, float]:
    binary = BUILD / "curlcore-geometry-check"
    command = [
        "swiftc",
        "-module-cache-path",
        str(BUILD / "module-cache"),
        str(PACKAGE / "Sources/CurlCore/Geometry.swift"),
        str(PACKAGE / "Sources/CurlCore/RepDetection.swift"),
        str(PACKAGE / "Sources/CurlCoreGeometryCheck/main.swift"),
        "-o",
        str(binary),
    ]
    compiled = subprocess.run(command, capture_output=True, text=True, check=False)
    if compiled.returncode:
        fail(f"swiftc failed ({compiled.returncode}):\n{compiled.stderr}")

    pose_path = SAVED / clip / "tasks_landmarks.jsonl.gz"
    expected_path = SAVED / clip / "angles_reps.csv"
    with gzip.open(pose_path, "rt", encoding="utf-8") as source:
        result = subprocess.run(
            [str(binary)],
            input=source.read(),
            capture_output=True,
            text=True,
            check=False,
        )
    if result.returncode:
        fail(f"{clip}: checker failed ({result.returncode}):\n{result.stderr}")
    actual = [
        boundary
        for line in result.stdout.splitlines()
        for boundary in json.loads(line).get("rep_boundaries", [])
    ]
    with expected_path.open(newline="", encoding="utf-8") as source:
        expected = list(csv.DictReader(source))
    expected.sort(key=lambda row: (int(row["end_frame"]), row["arm"], int(row["rep_number"])))
    actual.sort(key=lambda row: (int(row["end_frame"]), row["arm"], int(row["rep_number"])))
    python_rows = python_reference(clip)
    python_rows.sort(key=lambda row: (int(row["end_frame"]), str(row["arm"]), int(row["rep_number"])))
    if len(actual) != len(expected):
        fail(f"{clip}: boundary rows expected={len(expected)}, actual={len(actual)}")
    if len(python_rows) != len(expected):
        fail(f"{clip}: Python reference rows expected={len(expected)}, actual={len(python_rows)}")

    max_difference = 0.0
    for row_index, (want, got, python_row) in enumerate(
        zip(expected, actual, python_rows),
        start=2,
    ):
        for field in BOUNDARY_FIELDS:
            if field in ("start_time_sec", "end_time_sec", "duration_sec"):
                expected_value = float(python_row[field])
                actual_value = float(got[field])
                difference = abs(expected_value - actual_value)
                max_difference = max(max_difference, difference)
                if difference > 1e-6:
                    fail(
                        f"{clip}/angles_reps.csv row={row_index} field={field}: "
                        f"expected={expected_value!r}, actual={actual_value!r}, "
                        f"absolute_difference={difference:.17g}"
                    )
            elif field in ("start_frame", "end_frame"):
                if str(got[field]) != want[field]:
                    fail(
                        f"{clip}/angles_reps.csv row={row_index} field={field}: "
                        f"expected={want[field]!r}, actual={got[field]!r}"
                    )
            elif str(got[field]) != str(want[field]):
                fail(
                    f"{clip}/angles_reps.csv row={row_index} field={field}: "
                    f"expected={want[field]!r}, actual={got[field]!r}"
                )
            if field in ("quality", "quality_status", "quality_faults", "discard_reason"):
                if got[field] != python_row[field]:
                    fail(
                        f"{clip}/angles_reps.csv row={row_index} field={field}: "
                        f"Python expected={python_row[field]!r}, Swift actual={got[field]!r}"
                    )
                if got[field] != want[field]:
                    fail(
                        f"{clip}/angles_reps.csv row={row_index} field={field}: "
                        f"saved expected={want[field]!r}, Swift actual={got[field]!r}"
                    )
            elif field in ("start_time_sec", "end_time_sec", "duration_sec"):
                formatted = f"{actual_value:.3f}"
                if formatted != want[field]:
                    fail(
                        f"{clip}/angles_reps.csv row={row_index} field={field}: "
                        f"saved formatted expected={want[field]!r}, Swift formatted={formatted!r}"
                    )
    return len(expected), max_difference


def main() -> None:
    results = [check_clip(clip) for clip in ("proper_curls", "swing1")]
    print(
        "PASS boundaries: "
        f"rows={sum(rows for rows, _ in results)} "
        f"(proper_curls={results[0][0]}, swing1={results[1][0]}), "
        f"largest_absolute_difference={max(diff for _, diff in results):.17g}"
    )


if __name__ == "__main__":
    main()
