#!/usr/bin/env python3
"""Verify Swift CurlCore LR inference against frozen sklearn probabilities."""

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
MODEL = EVIDENCE / "lr_model_export.json"
MODEL_SOURCE = ROOT / "models/curl_form_classifier.joblib"
PACKAGE = ROOT / "ios/CurlCore"
BUILD = PACKAGE / ".build"
TOLERANCE = 1e-6


def fail(message: str) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(1)


def compile_checker() -> Path:
    BUILD.mkdir(parents=True, exist_ok=True)
    binary = BUILD / "curlcore-lr-check"
    command = [
        "swiftc", "-module-cache-path", str(BUILD / "module-cache"),
        str(PACKAGE / "Sources/CurlCore/LogisticRegression.swift"),
        str(PACKAGE / "Sources/CurlCoreLRCheck/main.swift"),
        "-o", str(binary),
    ]
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    if result.returncode:
        fail(f"swiftc failed:\n{result.stdout}{result.stderr}")
    return binary


def run() -> None:
    model = json.loads(MODEL.read_text(encoding="utf-8"))
    actual_hash = hashlib.sha256(MODEL_SOURCE.read_bytes()).hexdigest()
    if actual_hash != model["source_model_sha256"]:
        fail(f"shipped model hash mismatch: expected={model['source_model_sha256']} actual={actual_hash}")
    classes = model["classifier"]["classes"]
    with gzip.open(EXPECTED / "lr_expected.jsonl.gz", "rt", encoding="utf-8") as source:
        references = [json.loads(line) for line in source]

    source_cache: dict[str, list[dict[str, str]]] = {}
    seen_sources: dict[str, str] = {}
    rows: list[dict[str, str]] = []
    for reference in references:
        relative = reference["source_path"]
        path = ROOT / relative
        expected_hash = reference["source_sha256"]
        observed_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if observed_hash != expected_hash:
            fail(f"feature CSV hash mismatch: {relative}")
        if relative not in source_cache:
            with path.open(newline="", encoding="utf-8-sig") as source:
                reader = csv.DictReader(source)
                source_cache[relative] = list(reader)
            seen_sources[relative] = observed_hash
        row_index = int(reference["csv_row"]) - 2
        try:
            row = source_cache[relative][row_index]
        except IndexError:
            fail(f"feature row missing: {relative} row={reference['csv_row']}")
        rows.append(row)

    binary = compile_checker()
    result = subprocess.run(
        [str(binary), str(MODEL)],
        input=json.dumps(rows),
        text=True,
        capture_output=True,
        cwd=ROOT,
    )
    if result.returncode:
        fail(f"Swift LR checker failed:\n{result.stderr}")
    actual = json.loads(result.stdout)
    if len(actual) != len(references):
        fail(f"prediction count mismatch: expected={len(references)} actual={len(actual)}")

    matches = 0
    largest = 0.0
    largest_location = ""
    for index, (prediction, reference) in enumerate(zip(actual, references), start=1):
        if prediction["predicted_class"] == reference["predicted_class"]:
            matches += 1
        else:
            fail(
                f"class mismatch: source={reference['source_path']} row={reference['csv_row']} "
                f"expected={reference['predicted_class']} actual={prediction['predicted_class']}"
            )
        for class_index, class_name in enumerate(classes):
            difference = abs(
                prediction["probabilities"][class_index]
                - reference["probabilities"][class_name]
            )
            if difference > largest:
                largest = difference
                largest_location = (
                    f"{reference['source_path']}:row {reference['csv_row']}:{class_name}"
                )
            if difference > TOLERANCE:
                fail(
                    f"probability mismatch: source={reference['source_path']} "
                    f"row={reference['csv_row']} class={class_name} "
                    f"expected={reference['probabilities'][class_name]:.17g} "
                    f"actual={prediction['probabilities'][class_index]:.17g} "
                    f"difference={difference:.17g}"
                )

    summary = {
        "datasets": len(seen_sources),
        "rows_compared": len(references),
        "class_matches": matches,
        "largest_absolute_probability_difference": largest,
        "largest_difference_at": largest_location,
        "model_sha256": actual_hash,
        "tolerance": TOLERANCE,
    }
    summary_path = EVIDENCE / "curlcore_stage6_lr_summary.json"
    if summary_path.exists():
        fail(f"refusing to overwrite stage evidence: {summary_path}")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"PASS LR: datasets={summary['datasets']}, rows={len(references)}, "
        f"class_matches={matches}/{len(references)}, "
        f"largest_absolute_probability_difference={largest:.17g} at {largest_location}"
    )


if __name__ == "__main__":
    run()
