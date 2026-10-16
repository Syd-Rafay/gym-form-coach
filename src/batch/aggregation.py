"""Per-rep feature aggregation and label merge module.

Transforms frame-level filtered angle time series and companion rep boundary CSVs
into a single consolidated table where each row represents one repetition, with
comprehensive biomechanical aggregates, quality classifications, and human labels.
"""

from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np


CONSOLIDATED_HEADERS: Tuple[str, ...] = (
    "source_video",
    "video_label",
    "rep_number",
    "arm",
    "quality_status",
    "quality",
    "quality_faults",
    "discard_reason",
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
    "start_time_sec",
    "end_time_sec",
    "duration_sec",
    "start_frame",
    "end_frame",
    "rep_frames_count",
    "exercise",
    "arm_variation",
    "session_id",
)


def load_label_mapping(labels_path: Optional[str]) -> Dict[str, str]:
    """Parse a label-list file mapping video filename to intended label.

    Supports:
    - CSV/TSV with header (e.g. video,label or filename,label or source_video,label)
    - CSV/TSV without header (col 0: filename, col 1: label)
    - Colon-delimited lines (e.g. "video.mp4: good")
    - JSON mapping (e.g. {"video.mp4": "good"})

    Returns:
        Dict[str, str]: Normalized mapping from lowercase basename -> label string.
    """
    mapping: Dict[str, str] = {}
    if not labels_path or not os.path.isfile(labels_path):
        return mapping

    # Check for JSON format
    try:
        with open(labels_path, mode="r", encoding="utf-8") as f:
            content = f.read().strip()
        if content.startswith("{") and content.endswith("}"):
            data = json.loads(content)
            for k, v in data.items():
                clean_k = os.path.basename(str(k)).strip().lower()
                mapping[clean_k] = str(v).strip()
            return mapping
    except Exception:
        pass

    # Read as lines / delimited text
    with open(labels_path, mode="r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]

    if not lines:
        return mapping

    # Detect delimiter
    first_line = lines[0]
    delimiter = ","
    if "\t" in first_line:
        delimiter = "\t"
    elif ":" in first_line and "," not in first_line:
        delimiter = ":"

    reader = csv.reader(lines, delimiter=delimiter)
    rows = list(reader)

    # Check if first row is a header
    start_idx = 0
    header_candidates = {"video", "filename", "file", "source_video", "video_name", "clip"}
    if rows and any(c.strip().lower() in header_candidates for c in rows[0]):
        start_idx = 1

    for row in rows[start_idx:]:
        if len(row) >= 2:
            key = os.path.basename(row[0].strip()).lower()
            val = row[1].strip()
            if key:
                mapping[key] = val
        elif len(row) == 1 and ":" in row[0]:
            parts = row[0].split(":", 1)
            key = os.path.basename(parts[0].strip()).lower()
            val = parts[1].strip()
            if key:
                mapping[key] = val

    return mapping


def _safe_float(val: Any) -> Optional[float]:
    """Parse string/float into float, returning None for missing or invalid."""
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() == "none" or s.lower() == "nan":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def extract_rep_features_from_csvs(
    filtered_csv_path: str,
    reps_csv_path: str,
    source_video: str,
    video_label: str = "unlabeled",
) -> List[Dict[str, Any]]:
    """Slice filtered frame-by-frame metrics using rep boundaries and compute aggregations.

    Args:
        filtered_csv_path: Path to the zero-phase Butterworth smoothed angle CSV.
        reps_csv_path: Path to the companion reps summary CSV.
        source_video: Filename of the source video.
        video_label: Ground-truth human label assigned to the video.

    Returns:
        List[Dict[str, Any]]: List of dictionary rows formatted to CONSOLIDATED_HEADERS.
    """
    if not os.path.isfile(reps_csv_path):
        return []

    # Read rep boundaries
    with open(reps_csv_path, mode="r", encoding="utf-8") as rf:
        rep_reader = csv.DictReader(rf)
        if rep_reader.fieldnames is None:
            return []
        rep_rows = list(rep_reader)

    if not rep_rows:
        return []

    # Read frame-level filtered angles (fallback to raw if filtered missing)
    target_frame_csv = filtered_csv_path
    if not os.path.isfile(target_frame_csv):
        raw_fallback = filtered_csv_path.replace("_filtered.csv", ".csv")
        if os.path.isfile(raw_fallback):
            target_frame_csv = raw_fallback
        else:
            return []

    with open(target_frame_csv, mode="r", encoding="utf-8") as ff:
        frame_reader = csv.DictReader(ff)
        if frame_reader.fieldnames is None:
            return []
        frame_rows = list(frame_reader)

    if not frame_rows:
        return []

    # Parse numeric frames for fast index lookups
    parsed_frames: List[Tuple[int, float, Dict[str, str]]] = []
    for r in frame_rows:
        try:
            f_idx = int(r.get("frame_index", 0))
            ts = float(r.get("timestamp_sec", 0.0))
            parsed_frames.append((f_idx, ts, r))
        except (ValueError, TypeError):
            continue

    records: List[Dict[str, Any]] = []

    for boundary in rep_rows:
        try:
            rep_num = int(boundary.get("rep_number", 0))
            arm = boundary.get("arm", "unknown").lower()
            start_frame = int(boundary.get("start_frame", 0))
            end_frame = int(boundary.get("end_frame", 0))
            start_time = float(boundary.get("start_time_sec", 0.0))
            end_time = float(boundary.get("end_time_sec", 0.0))
            dur = float(boundary.get("duration_sec", max(0.0, end_time - start_time)))
            quality = boundary.get("quality", "UNKNOWN")
            quality_status = boundary.get("quality_status", "UNKNOWN")
            quality_faults = boundary.get("quality_faults", "")
            discard_reason = boundary.get("discard_reason", "")
        except (ValueError, TypeError):
            continue

        # Slice frames within rep boundary
        matching_rows: List[Dict[str, str]] = []
        if start_frame > 0 and end_frame >= start_frame:
            matching_rows = [r for f_idx, _, r in parsed_frames if start_frame <= f_idx <= end_frame]

        # Fallback to timestamp window if frame index matching yielded nothing
        if not matching_rows and end_time > start_time:
            matching_rows = [r for _, ts, r in parsed_frames if start_time <= ts <= end_time]

        # Fallback to rep_number matching if present in frame rows
        if not matching_rows:
            matching_rows = [r for _, _, r in parsed_frames if r.get("rep_number") == str(rep_num)]

        rep_frames_count = len(matching_rows)

        # Signal mapping according to active arm
        if arm == "left":
            elbow_col = "left_elbow"
            upper_arm_dev_col = "left_upper_arm_dev"
            wrist_dev_col = "left_wrist_lateral_dev"
            contra_elbow_col = "right_elbow"
            contra_upper_dev_col = "right_upper_arm_dev"
        else:
            elbow_col = "right_elbow"
            upper_arm_dev_col = "right_upper_arm_dev"
            wrist_dev_col = "right_wrist_lateral_dev"
            contra_elbow_col = "left_elbow"
            contra_upper_dev_col = "left_upper_arm_dev"

        # Extract numeric series for each signal
        def _get_series(col: str) -> np.ndarray:
            if not matching_rows:
                return np.array([], dtype=float)
            vals = [_safe_float(r.get(col)) for r in matching_rows]
            filtered = [v for v in vals if v is not None]
            return np.array(filtered, dtype=float)

        elbow_series = _get_series(elbow_col)
        upper_dev_series = _get_series(upper_arm_dev_col)
        wrist_dev_series = _get_series(wrist_dev_col)
        torso_dev_series = _get_series("torso_dev")
        shoulder_tilt_series = _get_series("shoulder_tilt")
        contra_elbow_series = _get_series(contra_elbow_col)
        contra_upper_dev_series = _get_series(contra_upper_dev_col)

        # Compute aggregates
        min_elbow = float(np.min(elbow_series)) if len(elbow_series) > 0 else None
        max_elbow = float(np.max(elbow_series)) if len(elbow_series) > 0 else None
        mean_elbow = float(np.mean(elbow_series)) if len(elbow_series) > 0 else None
        std_elbow = float(np.std(elbow_series)) if len(elbow_series) > 0 else None
        rom_elbow = (max_elbow - min_elbow) if (min_elbow is not None and max_elbow is not None) else None

        max_upper_dev = float(np.max(upper_dev_series)) if len(upper_dev_series) > 0 else None
        mean_upper_dev = float(np.mean(upper_dev_series)) if len(upper_dev_series) > 0 else None
        std_upper_dev = float(np.std(upper_dev_series)) if len(upper_dev_series) > 0 else None

        max_wrist_dev = float(np.max(wrist_dev_series)) if len(wrist_dev_series) > 0 else None
        mean_wrist_dev = float(np.mean(wrist_dev_series)) if len(wrist_dev_series) > 0 else None

        max_torso_dev = float(np.max(torso_dev_series)) if len(torso_dev_series) > 0 else None
        mean_torso_dev = float(np.mean(torso_dev_series)) if len(torso_dev_series) > 0 else None
        std_torso_dev = float(np.std(torso_dev_series)) if len(torso_dev_series) > 0 else None

        max_sh_tilt = float(np.max(shoulder_tilt_series)) if len(shoulder_tilt_series) > 0 else None
        mean_sh_tilt = float(np.mean(shoulder_tilt_series)) if len(shoulder_tilt_series) > 0 else None

        min_contra_elbow = float(np.min(contra_elbow_series)) if len(contra_elbow_series) > 0 else None
        max_contra_elbow = float(np.max(contra_elbow_series)) if len(contra_elbow_series) > 0 else None
        mean_contra_elbow = float(np.mean(contra_elbow_series)) if len(contra_elbow_series) > 0 else None
        max_contra_upper_dev = float(np.max(contra_upper_dev_series)) if len(contra_upper_dev_series) > 0 else None

        # Sample metadata from first frame row
        first_row = matching_rows[0] if matching_rows else (frame_rows[0] if frame_rows else {})
        exercise = first_row.get("exercise", "bicep_curl") or "bicep_curl"
        arm_variation = first_row.get("arm_variation", "supinated") or "supinated"
        session_id = first_row.get("session_id", "")

        def _fmt2(val: Optional[float]) -> str:
            return f"{val:.2f}" if val is not None else ""

        def _fmt3(val: Optional[float]) -> str:
            return f"{val:.3f}" if val is not None else ""

        record: Dict[str, Any] = {
            "source_video": os.path.basename(source_video),
            "video_label": video_label,
            "rep_number": rep_num,
            "arm": arm,
            "quality_status": quality_status,
            "quality": quality,
            "quality_faults": quality_faults,
            "discard_reason": discard_reason,
            "min_elbow_angle": _fmt2(min_elbow),
            "max_elbow_angle": _fmt2(max_elbow),
            "rom_elbow_angle": _fmt2(rom_elbow),
            "mean_elbow_angle": _fmt2(mean_elbow),
            "std_elbow_angle": _fmt2(std_elbow),
            "max_upper_arm_dev": _fmt2(max_upper_dev),
            "mean_upper_arm_dev": _fmt2(mean_upper_dev),
            "std_upper_arm_dev": _fmt2(std_upper_dev),
            "max_wrist_lateral_dev": _fmt2(max_wrist_dev),
            "mean_wrist_lateral_dev": _fmt2(mean_wrist_dev),
            "max_torso_dev": _fmt2(max_torso_dev),
            "mean_torso_dev": _fmt2(mean_torso_dev),
            "std_torso_dev": _fmt2(std_torso_dev),
            "max_shoulder_tilt": _fmt2(max_sh_tilt),
            "mean_shoulder_tilt": _fmt2(mean_sh_tilt),
            "min_contra_elbow_angle": _fmt2(min_contra_elbow),
            "max_contra_elbow_angle": _fmt2(max_contra_elbow),
            "mean_contra_elbow_angle": _fmt2(mean_contra_elbow),
            "max_contra_upper_arm_dev": _fmt2(max_contra_upper_dev),
            "start_time_sec": _fmt3(start_time),
            "end_time_sec": _fmt3(end_time),
            "duration_sec": _fmt3(dur),
            "start_frame": start_frame,
            "end_frame": end_frame,
            "rep_frames_count": rep_frames_count,
            "exercise": exercise,
            "arm_variation": arm_variation,
            "session_id": session_id,
        }
        records.append(record)

    return records


def save_consolidated_dataset(
    records: Sequence[Dict[str, Any]],
    output_path: str,
    headers: Sequence[str] = CONSOLIDATED_HEADERS,
) -> str:
    """Save aggregated repetition records into the final consolidated CSV file.

    Args:
        records: List of per-rep feature dicts.
        output_path: Target CSV file path.
        headers: Column headers.

    Returns:
        str: Absolute path to the saved CSV file.
    """
    parent_dir = os.path.dirname(output_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    with open(output_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(headers))
        writer.writeheader()
        for r in records:
            # Filter to defined headers
            filtered_row = {k: r.get(k, "") for k in headers}
            writer.writerow(filtered_row)

    return os.path.abspath(output_path)
