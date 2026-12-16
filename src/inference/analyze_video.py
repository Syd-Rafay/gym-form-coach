"""Offline, single-video inference using the saved curl form classifier."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import os
import tempfile
from typing import Any, Callable, Dict, List, Optional

import joblib
import pandas as pd

from src.batch.batch_processor import batch_process_videos


ProgressCallback = Callable[[str, int], None]


def _notify(callback: Optional[ProgressCallback], stage: str, percent: int) -> None:
    if callback is not None:
        callback(stage, percent)


def _optional_float(value: Any) -> Optional[float]:
    if pd.isna(value):
        return None
    return float(value)


def _discard_reason(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def _failed_result(video_path: Path, error: Exception) -> Dict[str, Any]:
    """Return a non-partial result after a processing failure."""
    return {
        "schema_version": 1,
        "status": "failed",
        "video_filename": video_path.name,
        "scope_note": None,
        "rows": [],
        "summary": {
            "n_rows": 0,
            "class_counts": {},
            "class_fractions": {},
        },
        "warnings": [],
        "error": str(error),
    }


def classify_dataframe(
    extracted: pd.DataFrame,
    source_filename: str,
    progress_callback: Optional[ProgressCallback] = None,
    enforce_unlabeled: bool = True,
) -> Dict[str, Any]:
    """Run preprocessing and classifier inference on an extracted repetitions DataFrame."""
    project_root = Path(__file__).resolve().parents[2]
    model_path = project_root / "models" / "curl_form_classifier.joblib"
    metadata_path = project_root / "models" / "curl_form_classifier_meta.json"
    if not model_path.is_file():
        raise FileNotFoundError(f"Classifier artifact not found: {model_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Classifier metadata not found: {metadata_path}")

    with metadata_path.open("r", encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)
    feature_names = metadata.get("feature_names")
    if not isinstance(feature_names, list) or not all(isinstance(name, str) for name in feature_names):
        raise ValueError("Classifier metadata has no valid feature_names list")
    if len(feature_names) != 22:
        raise ValueError(f"Classifier metadata must contain 22 features, found {len(feature_names)}")
    scope_note = metadata.get("scope_note")
    if not isinstance(scope_note, str):
        raise ValueError("Classifier metadata has no valid scope_note")

    if extracted.empty:
        raise RuntimeError("No repetition rows found in data")

    if enforce_unlabeled:
        if "video_label" not in extracted.columns or not (extracted["video_label"] == "unlabeled").all():
            raise RuntimeError("Expected existing extraction to use the video label 'unlabeled'")

    if "arm" not in extracted.columns:
        raise ValueError("Missing required column: 'arm'")

    expected_columns = set(feature_names)
    missing_columns = expected_columns.difference(extracted.columns)
    if missing_columns:
        raise ValueError(f"Missing required classifier feature columns: {sorted(missing_columns)}")

    raw_arms = extracted["arm"].astype(str).str.lower().str.strip()
    unexpected_arms = sorted(set(raw_arms).difference({"left", "right", "0", "1"}))
    if unexpected_arms:
        raise ValueError(f"Expected only left/right arms, found: {unexpected_arms}")
    extracted = extracted.copy()
    extracted["arm"] = raw_arms.map(lambda v: 1 if v in ("right", "1") else 0)

    if "discard_reason" in extracted.columns:
        reasons = extracted["discard_reason"].map(_discard_reason)
        aborted = reasons.str.upper().eq("ABORTED_RETURNED_TO_REST")
        kept = extracted.loc[~aborted].copy()
        kept_reasons = reasons.loc[~aborted]
    else:
        kept = extracted.copy()
        kept_reasons = pd.Series([""] * len(kept), index=kept.index)
        aborted = pd.Series([False] * len(extracted), index=extracted.index)

    if kept.empty:
        raise RuntimeError("No rows remain after excluding ABORTED_RETURNED_TO_REST")

    _notify(progress_callback, "predicting", 90)

    classifier = joblib.load(model_path)
    classifier_features = kept.loc[:, feature_names]
    if classifier_features.columns.tolist() != feature_names:
        raise AssertionError("Prediction feature order differs from classifier metadata")
    probabilities = classifier.predict_proba(classifier_features)
    predicted_classes = classifier.predict(classifier_features)
    class_names = [str(class_name) for class_name in classifier.classes_]

    rows: List[Dict[str, Any]] = []
    for (_, row), predicted_class, probability_row, discard_reason in zip(
        kept.iterrows(), predicted_classes, probabilities, kept_reasons
    ):
        probability_dict = {
            class_name: float(probability)
            for class_name, probability in zip(class_names, probability_row)
        }
        rows.append({
            "arm": "right" if int(row["arm"]) == 1 else "left",
            "rep_number": int(row["rep_number"]) if "rep_number" in row and pd.notna(row["rep_number"]) else len(rows) + 1,
            "predicted_class": str(predicted_class),
            "confidence": float(max(probability_row)),
            "probabilities": probability_dict,
            "discard_reason": discard_reason,
            "start_time_sec": _optional_float(row["start_time_sec"]) if "start_time_sec" in row else None,
            "end_time_sec": _optional_float(row["end_time_sec"]) if "end_time_sec" in row else None,
        })

    class_counts = Counter(row["predicted_class"] for row in rows)
    n_rows = len(rows)
    warnings: List[str] = []
    discarded_count = int(aborted.sum())
    if discarded_count:
        warnings.append(
            f"Discarded {discarded_count} row(s) with discard_reason ABORTED_RETURNED_TO_REST."
        )
    arm_counts = Counter(row["arm"] for row in rows)
    for arm_name in ("left", "right"):
        if arm_counts[arm_name] < 3:
            warnings.append(f"Fewer than 3 kept reps for {arm_name} arm: {arm_counts[arm_name]}.")
    recovered_count = int(kept_reasons.str.lower().eq("recovered_occlusion").sum())
    if recovered_count:
        warnings.append(f"Included {recovered_count} occlusion-recovered row(s).")

    result = {
        "schema_version": 1,
        "status": "ok",
        "video_filename": source_filename,
        "scope_note": scope_note,
        "rows": rows,
        "summary": {
            "n_rows": n_rows,
            "class_counts": {class_name: int(class_counts[class_name]) for class_name in class_names},
            "class_fractions": {
                class_name: class_counts[class_name] / n_rows for class_name in class_names
            },
        },
        "warnings": warnings,
    }
    from src.inference.feedback import generate_feedback

    result["feedback"] = generate_feedback(result, original_df=extracted)
    _notify(progress_callback, "done", 100)
    return result


def analyze_video(
    video_path: str | Path,
    output_dir: str | Path,
    progress_callback: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    """Analyze one video with the saved classifier and return a JSON-ready dict.

    The existing batch processor owns video extraction, filtering, and feature
    aggregation. This wrapper only stages one symlinked input video so that the
    existing batch API sees exactly one file, then applies the saved classifier.
    """
    source_path = Path(video_path).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()

    try:
        _notify(progress_callback, "started", 0)
        if not source_path.is_file():
            raise FileNotFoundError(f"Video file not found: {source_path}")

        destination.mkdir(parents=True, exist_ok=True)
        # batch_process_videos accepts a directory. A temporary directory holding
        # only this symlink preserves its one-video behavior without duplicating
        # the batch processor's pipeline arguments or flags.
        with tempfile.TemporaryDirectory(prefix="gym-form-coach-input-") as staging_dir:
            staged_video = Path(staging_dir) / source_path.name
            os.symlink(source_path, staged_video)
            batch_summary = batch_process_videos(
                video_dir=str(staging_dir),
                output_dir=str(destination),
            )

        if batch_summary.get("total_videos_found") != 1:
            raise RuntimeError(f"Expected one staged video, got {batch_summary.get('total_videos_found')}")
        if batch_summary.get("videos_processed") not in (None, 1):
            raise RuntimeError(f"Expected one processed video, got {batch_summary.get('videos_processed')}")

        _notify(progress_callback, "extraction_done", 50)

        video_summaries = batch_summary.get("videos", [])
        if len(video_summaries) != 1:
            raise RuntimeError(f"Expected one video summary, got {len(video_summaries)}")
        filtered_csv = Path(video_summaries[0]["filtered_csv"])
        if not filtered_csv.is_file():
            raise RuntimeError(f"Existing extraction did not produce a filtered CSV: {filtered_csv}")

        _notify(progress_callback, "filtering_done", 75)

        extracted_csv = Path(batch_summary["final_csv"])
        if not extracted_csv.is_file():
            raise RuntimeError(f"Existing extraction did not produce a consolidated CSV: {extracted_csv}")
        extracted = pd.read_csv(extracted_csv)

        return classify_dataframe(
            extracted=extracted,
            source_filename=source_path.name,
            progress_callback=progress_callback,
            enforce_unlabeled=True,
        )
    except Exception as error:
        _notify(progress_callback, "done", 100)
        return _failed_result(source_path, error)
    except Exception as error:
        _notify(progress_callback, "done", 100)
        return _failed_result(source_path, error)
