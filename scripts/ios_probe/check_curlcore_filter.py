#!/usr/bin/env python3
"""Compare CurlCore filtering against saved raw and filtered CSV artifacts."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
EXPECTED = ROOT / "docs/evidence/ios_probe/curlcore_expected"
SAVED_TASKS = ROOT / "docs/evidence/ios_probe/approved_tasks_only_20261129"
BUILD = ROOT / "ios/CurlCore/.build"
TOLERANCE = 1e-6


def fail(message: str) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(1)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            fail(f"{path}: CSV has no headers")
        return list(reader.fieldnames), list(reader)


def compile_checker() -> Path:
    package = ROOT / "ios/CurlCore"
    BUILD.mkdir(exist_ok=True)
    binary = BUILD / "curlcore-filter-check"
    command = [
        "swiftc",
        "-module-cache-path",
        str(BUILD / "module-cache"),
        str(package / "Sources/CurlCore/AngleFilter.swift"),
        str(package / "Sources/CurlCoreFilterCheck/main.swift"),
        "-o",
        str(binary),
    ]
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    if result.returncode:
        fail(f"swiftc failed ({result.returncode}):\n{result.stderr}")
    return binary


def main() -> None:
    manifest = json.loads((EXPECTED / "manifest.json").read_text(encoding="utf-8"))
    manifest_hashes = {item["path"]: item["sha256"] for item in manifest["input_files"]}
    raw_paths = sorted((ROOT / "data").glob("**/intermediate/**/angles.csv"))
    raw_paths += sorted(SAVED_TASKS.glob("*/angles.csv"))
    if len(raw_paths) != 17:
        fail(f"expected 17 raw angle CSVs, found {len(raw_paths)}")

    expected_by_path: dict[str, list[dict]] = {}
    with gzip.open(EXPECTED / "filter_full_precision.jsonl.gz", "rt", encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            expected_by_path.setdefault(record["source_path"], []).append(record)

    binary = compile_checker()
    total_rows = 0
    total_values = 0
    largest_difference = 0.0
    for raw_path in raw_paths:
        raw_rel = raw_path.relative_to(ROOT).as_posix()
        saved_path = raw_path.with_name("angles_filtered.csv")
        saved_rel = saved_path.relative_to(ROOT).as_posix()
        for path, rel in ((raw_path, raw_rel), (saved_path, saved_rel)):
            expected_hash = manifest_hashes.get(rel)
            if expected_hash is None:
                fail(f"{rel}: missing from committed input manifest")
            actual_hash = sha256(path)
            if actual_hash != expected_hash:
                fail(f"{rel}: SHA-256 expected={expected_hash}, actual={actual_hash}")

        headers, raw_rows = load_csv(raw_path)
        saved_headers, saved_rows = load_csv(saved_path)
        if headers != saved_headers:
            fail(f"{saved_rel}: headers differ from raw CSV")
        if len(raw_rows) != len(saved_rows):
            fail(f"{saved_rel}: expected {len(raw_rows)} rows, got {len(saved_rows)}")

        request = json.dumps(
            {"headers": headers, "rows": raw_rows},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        run = subprocess.run(
            [str(binary)],
            input=request,
            text=True,
            capture_output=True,
            check=False,
        )
        if run.returncode:
            fail(f"{raw_rel}: Swift checker failed ({run.returncode}):\n{run.stderr}")
        actual = json.loads(run.stdout)
        expected_rows = expected_by_path.get(raw_rel)
        if expected_rows is None:
            fail(f"{raw_rel}: no full-precision reference rows")
        if len(actual["rows"]) != len(raw_rows) or len(expected_rows) != len(raw_rows):
            fail(
                f"{raw_rel}: row count expected={len(raw_rows)}, "
                f"Swift={len(actual['rows'])}, reference={len(expected_rows)}"
            )

        for index, (raw, saved, output, precision, expected) in enumerate(
            zip(raw_rows, saved_rows, actual["rows"], actual["full_precision"], expected_rows),
            start=2,
        ):
            if expected["saved_output_path"] != saved_rel:
                fail(f"{raw_rel} row={index}: reference points to unexpected output")
            if set(output) != set(headers):
                fail(f"{raw_rel} row={index}: Swift output field set differs from CSV")
            for field in headers:
                if field not in actual["angle_columns"]:
                    if raw[field] != saved[field] or raw[field] != output[field]:
                        fail(
                            f"{raw_rel} row={index} field={field}: copied value mismatch "
                            f"raw={raw[field]!r}, saved={saved[field]!r}, Swift={output[field]!r}"
                        )
            for field in actual["angle_columns"]:
                expected_value = expected["full_precision"][field]
                actual_value = precision[field]
                if expected_value is None or actual_value is None:
                    if expected_value is not actual_value:
                        fail(
                            f"{raw_rel} row={index} field={field}: "
                            f"expected={expected_value!r}, actual={actual_value!r}"
                        )
                else:
                    difference = abs(float(expected_value) - float(actual_value))
                    total_values += 1
                    largest_difference = max(largest_difference, difference)
                    if difference > TOLERANCE:
                        fail(
                            f"{raw_rel} row={index} field={field}: "
                            f"expected={expected_value:.17g}, actual={actual_value:.17g}, "
                            f"absolute_difference={difference:.17g}"
                        )
                expected_formatted = expected["formatted"][field]
                if output[field] != expected_formatted or output[field] != saved[field]:
                    fail(
                        f"{raw_rel} row={index} field={field}: formatted value "
                        f"expected={expected_formatted!r}, saved={saved[field]!r}, "
                        f"Swift={output[field]!r}"
                    )

        total_rows += len(raw_rows)
        print(
            f"PASS {raw_rel}: rows={len(raw_rows)}, "
            f"sample_rate_hz={actual['sample_rate_hz']}, cutoff_hz={actual['cutoff_hz']}"
        )

    print(
        f"PASS filter: datasets={len(raw_paths)}, rows={total_rows}, "
        f"numeric_values={total_values}, largest_absolute_difference={largest_difference:.17g}"
    )


if __name__ == "__main__":
    main()
