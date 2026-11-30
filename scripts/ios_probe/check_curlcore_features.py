#!/usr/bin/env python3
"""Compare CurlCore feature aggregation with frozen saved-artifact references."""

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
EXPECTED = EVIDENCE / "curlcore_expected"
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
    binary = BUILD / "curlcore-feature-check"
    command = [
        "swiftc", "-module-cache-path", str(BUILD / "module-cache"),
        str(PACKAGE / "Sources/CurlCore/FeatureAggregation.swift"),
        str(PACKAGE / "Sources/CurlCoreFeatureCheck/main.swift"),
        "-o", str(binary),
    ]
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    if result.returncode:
        fail(f"swiftc failed:\n{result.stdout}{result.stderr}")
    return binary


def run() -> None:
    manifest = json.loads((EXPECTED / "manifest.json").read_text(encoding="utf-8"))
    with gzip.open(EXPECTED / "feature_full_precision.jsonl.gz", "rt", encoding="utf-8") as source:
        references = [json.loads(line) for line in source]
    by_source: dict[str, list[dict[str, object]]] = {}
    for row in references:
        by_source.setdefault(str(row["source_path"]), []).append(row)

    binary = compile_checker()
    total_rows = numeric_values = 0
    largest = 0.0
    largest_location = ""
    formatted_fields = 0
    for dataset in manifest["features"]:
        filtered_path = ROOT / dataset["filtered_path"]
        boundary_path = ROOT / dataset["rep_boundaries_path"]
        feature_path = ROOT / dataset["saved_feature_path"]
        for path, key in (
            (filtered_path, "filtered_sha256"),
            (boundary_path, "rep_boundaries_sha256"),
            (feature_path, "saved_feature_sha256"),
        ):
            if digest(path) != dataset[key]:
                fail(f"source hash mismatch: {path}")
        frame_headers, frames = read_csv(filtered_path)
        rep_headers, boundaries = read_csv(boundary_path)
        feature_headers, saved_rows = read_csv(feature_path)
        records = by_source.get(feature_path.relative_to(ROOT).as_posix(), [])
        if not (len(boundaries) == len(saved_rows) == len(records)):
            fail(f"row count mismatch: {feature_path}: boundaries={len(boundaries)} "
                 f"saved={len(saved_rows)} references={len(records)}")
        clip = "proper_curls" if "proper_curls" in dataset["dataset"] else "swing1"
        request = {
            "frames": frames,
            "boundaries": boundaries,
            "source_video": f"{clip}.mov",
        }
        result = subprocess.run(
            [str(binary)], input=json.dumps(request), text=True, capture_output=True, cwd=ROOT
        )
        if result.returncode:
            fail(f"Swift feature checker failed for {feature_path}:\n{result.stderr}")
        actual_rows = json.loads(result.stdout)
        if len(actual_rows) != len(records):
            fail(f"Swift row count mismatch: {feature_path}: expected={len(records)} actual={len(actual_rows)}")
        for row_number, (actual, reference, saved) in enumerate(
            zip(actual_rows, records, saved_rows), start=2
        ):
            actual_full = actual["full_precision_features"]
            expected_full = reference["full_precision_features"]
            for name, expected in expected_full.items():
                observed = actual_full.get(name)
                if expected is None or observed is None:
                    if expected != observed:
                        fail(f"feature nil mismatch: file={feature_path} row={row_number} "
                             f"field={name} expected={expected!r} actual={observed!r}")
                    continue
                difference = abs(float(expected) - float(observed))
                numeric_values += 1
                if difference > largest:
                    largest = difference
                    largest_location = f"{feature_path}:row {row_number}:{name}"
                if difference > TOLERANCE:
                    fail(f"numeric mismatch: file={feature_path} row={row_number} field={name} "
                         f"expected={expected!r} actual={observed!r} difference={difference}")
            for name, expected in reference["formatted_row"].items():
                if name == "predicted_class":
                    continue
                observed = actual["formatted_row"].get(name, "")
                if observed != expected or observed != saved.get(name, ""):
                    fail(f"formatted mismatch: file={feature_path} row={row_number} field={name} "
                         f"expected={expected!r} actual={observed!r} saved={saved.get(name)!r}")
                formatted_fields += 1
            total_rows += 1
    print(
        f"PASS features: datasets={len(manifest['features'])}, rows={total_rows}, "
        f"numeric_values={numeric_values}, formatted_fields={formatted_fields}, "
        f"largest_absolute_difference={largest:.17g} at {largest_location or 'none'}"
    )


if __name__ == "__main__":
    run()
