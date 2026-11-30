#!/usr/bin/env python3
"""Check exported LR predictions using only Python's standard-library math."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "docs/evidence/ios_probe/lr_model_export.json"
DEFAULT_ORACLE = ROOT / "docs/evidence/ios_probe/lr_sklearn_reference.csv"
DEFAULT_OUTPUT = ROOT / "docs/evidence/ios_probe/lr_math_check.csv"
FEATURE_CSV_ROOTS = (ROOT / "data", ROOT / "docs/evidence")


def _read_model(path: Path) -> dict[str, Any]:
    model = json.loads(path.read_text(encoding="utf-8"))
    feature_names = model["feature_names"]
    preprocessing = model["preprocessing"]
    classifier = model["classifier"]
    if len(feature_names) != 22:
        raise ValueError(f"Expected 22 features; found {len(feature_names)}")
    if len(preprocessing["imputer_statistics"]) != len(feature_names):
        raise ValueError("Imputer statistics do not match feature count")
    for key in ("mean", "scale"):
        if len(preprocessing["standard_scaler"][key]) != len(feature_names):
            raise ValueError(f"Scaler {key} does not match feature count")
    if len(classifier["coefficients"]) != len(classifier["classes"]):
        raise ValueError("Coefficient rows do not match class count")
    if any(len(row) != len(feature_names) for row in classifier["coefficients"]):
        raise ValueError("Coefficient columns do not match feature count")
    if len(classifier["intercepts"]) != len(classifier["classes"]):
        raise ValueError("Intercept count does not match class count")
    return model


def _feature_csvs() -> list[Path]:
    found: set[Path] = set()
    for root in FEATURE_CSV_ROOTS:
        if root.exists():
            found.update(root.rglob("*.csv"))
    return sorted(found)


def _numeric(value: str | None) -> float | None:
    if value is None or value.strip() == "":
        return None
    result = float(value)
    if math.isnan(result):
        return None
    if not math.isfinite(result):
        raise ValueError(f"Non-finite feature value is unsupported: {value!r}")
    return result


def _vector(row: dict[str, str], model: dict[str, Any]) -> list[float]:
    feature_names = model["feature_names"]
    values: list[float | None] = []
    for name in feature_names:
        value = row.get(name)
        if name == "arm":
            normalized = (value or "").strip().lower()
            if normalized in ("left", "0"):
                values.append(0.0)
            elif normalized in ("right", "1"):
                values.append(1.0)
            else:
                raise ValueError(f"Unexpected arm value: {value!r}")
        else:
            values.append(_numeric(value))

    medians = model["preprocessing"]["imputer_statistics"]
    imputed = [
        medians[index] if value is None else value
        for index, value in enumerate(values)
    ]
    scaler = model["preprocessing"]["standard_scaler"]
    return [
        (value - scaler["mean"][index]) / scaler["scale"][index]
        for index, value in enumerate(imputed)
    ]


def _predict(row: dict[str, str], model: dict[str, Any]) -> tuple[str, list[float]]:
    vector = _vector(row, model)
    classifier = model["classifier"]
    logits = [
        classifier["intercepts"][class_index]
        + sum(weight * value for weight, value in zip(weights, vector))
        for class_index, weights in enumerate(classifier["coefficients"])
    ]
    peak = max(logits)
    exponentials = [math.exp(logit - peak) for logit in logits]
    denominator = sum(exponentials)
    probabilities = [value / denominator for value in exponentials]
    classes = classifier["classes"]
    return classes[max(range(len(classes)), key=probabilities.__getitem__)], probabilities


def _load_oracle(path: Path, classes: list[str]) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        required = {"source", "csv_row", "predicted_class"} | {
            f"p_{class_name}" for class_name in classes
        }
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Oracle is missing columns: {sorted(missing)}")
        return {
            f'{row["source"]}#{row["csv_row"]}': row
            for row in reader
        }


def run(model_path: Path, oracle_path: Path, output_path: Path) -> dict[str, Any]:
    model_path = model_path.expanduser().resolve()
    oracle_path = oracle_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    model = _read_model(model_path)
    model_file = ROOT / model["source_model_path"]
    actual_hash = hashlib.sha256(model_file.read_bytes()).hexdigest()
    if actual_hash != model["source_model_sha256"]:
        raise ValueError(
            f"Shipped model checksum mismatch: expected {model['source_model_sha256']}, "
            f"found {actual_hash}"
        )

    classes = model["classifier"]["classes"]
    oracle = _load_oracle(oracle_path, classes)
    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing check output: {output_path}"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = matched = 0
    largest_probability_difference = 0.0
    per_file: list[dict[str, Any]] = []
    seen: set[str] = set()
    mismatches: list[dict[str, Any]] = []

    with output_path.open("w", newline="", encoding="utf-8") as destination:
        fields = [
            "source",
            "csv_row",
            "python_class",
            "sklearn_class",
            "class_match",
            "max_probability_difference",
        ] + [f"python_p_{class_name}" for class_name in classes]
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        for path in _feature_csvs():
            relative = path.relative_to(ROOT).as_posix()
            file_total = file_matches = 0
            with path.open(newline="", encoding="utf-8-sig") as source:
                reader = csv.DictReader(source)
                feature_names = model["feature_names"]
                if not set(feature_names).issubset(reader.fieldnames or []):
                    continue
                for csv_row, row in enumerate(reader, start=2):
                    key = f"{relative}#{csv_row}"
                    if key not in oracle:
                        raise ValueError(f"Missing sklearn reference row: {key}")
                    if key in seen:
                        raise ValueError(f"Duplicate feature-row key: {key}")
                    seen.add(key)
                    python_class, probabilities = _predict(row, model)
                    reference = oracle[key]
                    sklearn_class = reference["predicted_class"]
                    difference = max(
                        abs(probabilities[index] - float(reference[f"p_{class_name}"]))
                        for index, class_name in enumerate(classes)
                    )
                    class_match = python_class == sklearn_class
                    total += 1
                    file_total += 1
                    largest_probability_difference = max(
                        largest_probability_difference, difference
                    )
                    if class_match:
                        matched += 1
                        file_matches += 1
                    else:
                        mismatches.append(
                            {
                                "source": relative,
                                "csv_row": csv_row,
                                "python_class": python_class,
                                "sklearn_class": sklearn_class,
                            }
                        )
                    writer.writerow(
                        {
                            "source": relative,
                            "csv_row": csv_row,
                            "python_class": python_class,
                            "sklearn_class": sklearn_class,
                            "class_match": str(class_match).lower(),
                            "max_probability_difference": f"{difference:.17g}",
                            **{
                                f"python_p_{class_name}": f"{probabilities[index]:.17g}"
                                for index, class_name in enumerate(classes)
                            },
                        }
                    )
            if file_total:
                per_file.append(
                    {
                        "source": relative,
                        "rows": file_total,
                        "matching_classes": file_matches,
                    }
                )

    missing_rows = set(oracle).difference(seen)
    if missing_rows:
        raise ValueError(
            f"Oracle has {len(missing_rows)} rows with no feature CSV; "
            f"first: {sorted(missing_rows)[:3]}"
        )
    result = {
        "feature_rows_compared": total,
        "matching_classes": matched,
        "class_mismatches": mismatches,
        "largest_absolute_probability_difference": largest_probability_difference,
        "source_csv_count": len(per_file),
        "source_csvs": per_file,
        "all_classes_match": matched == total,
        "math_check_csv": (
            output_path.relative_to(ROOT).as_posix()
            if output_path.is_relative_to(ROOT)
            else str(output_path)
        ),
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-json", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--oracle-csv", type=Path, default=DEFAULT_ORACLE)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run(args.model_json, args.oracle_csv, args.output_csv)
    print(json.dumps(result, indent=2))
    return 0 if result["all_classes_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
