#!/usr/bin/env python3
"""Compare CurlCore geometry against committed saved-artifact references."""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/evidence/ios_probe"
SAVED = EVIDENCE / "approved_tasks_only_20261129"
EXPECTED = EVIDENCE / "curlcore_expected"
TOLERANCE = 1e-6


def fail(message: str) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(1)


def compare_value(expected, actual, *, context: str, stats: dict[str, float | int]) -> None:
    if expected is None or actual is None:
        if expected is not actual:
            fail(f"{context}: expected={expected!r}, actual={actual!r}")
        return
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if not isinstance(actual, (int, float)) or isinstance(actual, bool):
            fail(f"{context}: expected numeric {expected!r}, actual={actual!r}")
        difference = abs(float(expected) - float(actual))
        stats["numeric_values"] += 1
        stats["max_difference"] = max(float(stats["max_difference"]), difference)
        if difference > TOLERANCE:
            fail(
                f"{context}: expected={expected!r}, actual={actual!r}, "
                f"absolute_difference={difference:.17g}"
            )
        return
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            fail(f"{context}: expected={expected!r}, actual={actual!r}")
        for index, (expected_item, actual_item) in enumerate(zip(expected, actual)):
            compare_value(
                expected_item,
                actual_item,
                context=f"{context}[{index}]",
                stats=stats,
            )
        return
    if expected != actual:
        fail(f"{context}: expected={expected!r}, actual={actual!r}")


def check_clip(clip: str) -> tuple[int, int, float]:
    input_path = SAVED / clip / "tasks_landmarks.jsonl.gz"
    expected_path = EXPECTED / f"geometry_{clip}.jsonl.gz"
    package = ROOT / "ios/CurlCore"
    build = package / ".build"
    build.mkdir(exist_ok=True)
    binary = build / "curlcore-geometry-check"
    command = [
        "swiftc",
        "-module-cache-path",
        str(build / "module-cache"),
        str(package / "Sources/CurlCore/Geometry.swift"),
        str(package / "Sources/CurlCoreGeometryCheck/main.swift"),
        "-o",
        str(binary),
    ]
    compile_result = subprocess.run(
        command,
        text=True,
        capture_output=True,
        check=False,
    )
    if compile_result.returncode:
        fail(f"swiftc failed ({compile_result.returncode}):\n{compile_result.stderr}")
    with gzip.open(input_path, "rt", encoding="utf-8") as source:
        input_text = source.read()
    run = subprocess.run(
        [str(binary)],
        input=input_text,
        text=True,
        capture_output=True,
        check=False,
    )
    if run.returncode:
        fail(f"{clip}: Swift checker failed ({run.returncode}):\n{run.stderr}")
    actual_rows = [json.loads(line) for line in run.stdout.splitlines()]
    with gzip.open(expected_path, "rt", encoding="utf-8") as source:
        expected_rows = [json.loads(line) for line in source]
    if len(actual_rows) != len(expected_rows):
        fail(
            f"{clip}: row count expected={len(expected_rows)}, "
            f"actual={len(actual_rows)}"
        )

    stats: dict[str, float | int] = {"numeric_values": 0, "max_difference": 0.0}
    for row_index, (expected, actual) in enumerate(zip(expected_rows, actual_rows), start=1):
        for key in ("frame_index", "timestamp_sec"):
            compare_value(
                expected[key],
                actual.get(key),
                context=f"{clip} row={row_index} field={key}",
                stats=stats,
            )
        if expected["metrics"].keys() != actual.get("metrics", {}).keys():
            fail(f"{clip} row={row_index}: metric field set differs")
        for field, expected_value in expected["metrics"].items():
            compare_value(
                expected_value,
                actual["metrics"][field],
                context=f"{clip} frame={expected['frame_index']} field={field}",
                stats=stats,
            )
    return len(expected_rows), int(stats["numeric_values"]), float(stats["max_difference"])


def main() -> None:
    totals = [check_clip(clip) for clip in ("proper_curls", "swing1")]
    frames = sum(item[0] for item in totals)
    values = sum(item[1] for item in totals)
    maximum = max(item[2] for item in totals)
    print(
        f"PASS geometry: frames={frames} (proper_curls={totals[0][0]}, "
        f"swing1={totals[1][0]}), numeric_values={values}, "
        f"largest_absolute_difference={maximum:.17g}"
    )


if __name__ == "__main__":
    main()
