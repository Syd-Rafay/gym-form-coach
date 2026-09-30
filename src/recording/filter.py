"""Offline zero-phase Butterworth filter for post-processing recorded angle CSVs.

Applies a 4th-order zero-phase (forward-backward) Butterworth low-pass filter
to each numeric angle column in a recorded CSV.  Leaves metadata / categorical
columns untouched and writes a parallel ``_filtered.csv`` next to the original.

Design rationale
----------------
* **Post-hoc angle filtering** is chosen over coordinate-level filtering:
  MediaPipe already applies Kalman smoothing at the landmark level
  (``smooth_landmarks=True``).  Residual jitter that survives that stage is
  most naturally corrected on the scalar angle time-series, where the signal
  semantics are clear and a single pass cleans all derived quantities.

* **Butterworth 4th order, 6 Hz cutoff at 60 fps** (``Wn = 0.2`` normalised):
  - Human curl rep frequency: 0.5–2 Hz fundamental.
  - 3rd harmonic upper bound: ~6 Hz.
  - Preserves movement shape; attenuates landmark noise above 6 Hz.

* **``sosfiltfilt``** (zero-phase second-order-sections) is used instead of
  ``lfilter`` to avoid phase delay distortion in the smoothed signal.
"""

from __future__ import annotations

import csv
import os
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy.signal import butter, sosfiltfilt
    _SCIPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    _SCIPY_AVAILABLE = False

# ---------------------------------------------------------------------------
# Columns that carry numeric angle/deviation values and should be filtered.
# Metadata / categorical columns are explicitly excluded.
# ---------------------------------------------------------------------------
_ANGLE_COLUMNS: Tuple[str, ...] = (
    "left_knee",
    "right_knee",
    "left_hip",
    "right_hip",
    "torso",
    "left_elbow",
    "right_elbow",
    "left_upper_arm",
    "right_upper_arm",
    "left_upper_arm_dev",
    "right_upper_arm_dev",
    "left_wrist_lateral_dev",
    "right_wrist_lateral_dev",
    "torso_dev",
    "shoulder_tilt",
    "left_shoulder_x",
    "left_shoulder_y",
    "right_shoulder_x",
    "right_shoulder_y",
)

# Minimum number of samples required for sosfiltfilt.
# sosfiltfilt needs > 3 * padlen where padlen = 3*(2*order+1) for order=4 → 27
_MIN_SAMPLES_FOR_FILTER = 30

# Default filter parameters
DEFAULT_ORDER: int = 4
DEFAULT_CUTOFF_HZ: float = 6.0
DEFAULT_SAMPLE_RATE_HZ: float = 60.0


def design_butter_lowpass(
    cutoff_hz: float = DEFAULT_CUTOFF_HZ,
    sample_rate_hz: float = DEFAULT_SAMPLE_RATE_HZ,
    order: int = DEFAULT_ORDER,
) -> object:
    """Return a second-order sections (SOS) Butterworth low-pass filter.

    Args:
        cutoff_hz: Filter cutoff frequency in Hz.
        sample_rate_hz: Sampling rate of the input signal in Hz.
        order: Filter order (default 4; applied zero-phase → 8th-order roll-off).

    Returns:
        SOS array for use with ``sosfiltfilt``.

    Raises:
        RuntimeError: If scipy is not available.
        ValueError: If cutoff_hz >= sample_rate_hz / 2.
    """
    if not _SCIPY_AVAILABLE:
        raise RuntimeError(
            "scipy is required for offline filtering. "
            "Install with: pip install scipy"
        )
    nyquist = sample_rate_hz / 2.0
    if cutoff_hz >= nyquist:
        raise ValueError(
            f"cutoff_hz ({cutoff_hz}) must be < nyquist ({nyquist}). "
            f"Reduce cutoff or raise sample_rate_hz."
        )
    Wn = cutoff_hz / nyquist
    sos = butter(order, Wn, btype="low", analog=False, output="sos")
    return sos


def apply_filter_to_series(
    values: Sequence[Optional[float]],
    sos: object,
) -> np.ndarray:
    """Apply zero-phase filter to a 1-D series that may contain NaNs.

    Strategy:
    - NaN gaps are linearly interpolated before filtering so the filter does
      not blow up, then NaN is restored at the original missing positions.
    - If the series has fewer than ``_MIN_SAMPLES_FOR_FILTER`` non-NaN values
      the raw values are returned unchanged.

    Args:
        values: Sequence of float-or-None per-frame values.
        sos: SOS filter coefficients from ``design_butter_lowpass``.

    Returns:
        np.ndarray: Filtered float array (NaN preserved where input was None).
    """
    arr = np.array([v if v is not None else np.nan for v in values], dtype=float)
    nan_mask = np.isnan(arr)
    valid_count = int(np.sum(~nan_mask))

    if valid_count < _MIN_SAMPLES_FOR_FILTER:
        return arr  # Not enough data — return raw (NaN retained)

    # Linear interpolation across NaN gaps for filtering
    x = np.arange(len(arr), dtype=float)
    interp_arr = np.interp(x, x[~nan_mask], arr[~nan_mask])

    filtered = sosfiltfilt(sos, interp_arr)

    # Re-apply NaN where original was missing
    filtered[nan_mask] = np.nan
    return filtered


def filter_csv(
    input_path: str,
    output_path: Optional[str] = None,
    cutoff_hz: float = DEFAULT_CUTOFF_HZ,
    sample_rate_hz: float = DEFAULT_SAMPLE_RATE_HZ,
    order: int = DEFAULT_ORDER,
    angle_columns: Tuple[str, ...] = _ANGLE_COLUMNS,
) -> str:
    """Read a raw angle CSV, apply zero-phase Butterworth filter, write ``_filtered.csv``.

    The output file has the same columns as the input, with filtered values
    replacing the angle columns.  All metadata columns (``exercise``,
    ``session_id``, ``arm_variation``, ``rep_number``, ``timestamp_sec``,
    ``frame_index``) are copied verbatim.

    Args:
        input_path: Path to the raw recorded CSV.
        output_path: Explicit output path.  Defaults to
            ``<input_stem>_filtered.csv`` in the same directory.
        cutoff_hz: Low-pass cutoff frequency in Hz (default 6.0).
        sample_rate_hz: Recording frame rate in Hz (default 60.0).
        order: Butterworth filter order (default 4).
        angle_columns: Tuple of column names to filter.

    Returns:
        str: Path to the written filtered CSV.

    Raises:
        FileNotFoundError: If ``input_path`` does not exist.
        RuntimeError: If scipy is unavailable.
    """
    if not _SCIPY_AVAILABLE:
        raise RuntimeError("scipy is required for filter_csv(). pip install scipy")

    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    if output_path is None:
        stem, _ = os.path.splitext(input_path)
        output_path = f"{stem}_filtered.csv"

    # Read all rows
    with open(input_path, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no headers: {input_path}")
        fieldnames: List[str] = list(reader.fieldnames)
        rows: List[Dict[str, str]] = list(reader)

    if not rows:
        warnings.warn(f"[filter_csv] Input CSV is empty: {input_path}", stacklevel=2)
        # Write empty filtered CSV
        with open(output_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
        return output_path

    # Optionally infer actual frame rate from timestamp_sec if timestamps exist
    effective_fs = sample_rate_hz
    if "timestamp_sec" in fieldnames and len(rows) >= 10:
        ts_list: List[float] = []
        for r in rows:
            ts_str = r.get("timestamp_sec", "").strip()
            if ts_str:
                try:
                    ts_list.append(float(ts_str))
                except ValueError:
                    pass
        if len(ts_list) >= 10:
            diffs = np.diff(ts_list)
            pos_diffs = diffs[diffs > 0.001]
            if len(pos_diffs) >= 8:
                median_dt = float(np.median(pos_diffs))
                if median_dt > 0.002:  # <= 500 fps
                    inferred_fs = round(1.0 / median_dt, 1)
                    if sample_rate_hz == DEFAULT_SAMPLE_RATE_HZ and inferred_fs > 0:
                        effective_fs = inferred_fs

    # Design filter, clamping cutoff if effective sample rate is low
    nyquist = effective_fs / 2.0
    effective_cutoff = cutoff_hz
    if effective_cutoff >= nyquist:
        effective_cutoff = max(0.1, nyquist * 0.8)
        warnings.warn(
            f"[filter_csv] cutoff_hz ({cutoff_hz} Hz) >= nyquist ({nyquist:.1f} Hz) "
            f"for sample rate {effective_fs:.1f} Hz. Clamping cutoff to {effective_cutoff:.2f} Hz.",
            stacklevel=2,
        )
    sos = design_butter_lowpass(cutoff_hz=effective_cutoff, sample_rate_hz=effective_fs, order=order)

    # Identify which angle columns actually exist in this CSV
    active_angle_cols = [c for c in angle_columns if c in fieldnames]
    if not active_angle_cols:
        warnings.warn(
            f"[filter_csv] No angle columns found in {input_path}. "
            "Writing unmodified copy.",
            stacklevel=2,
        )

    # Extract column series as Optional[float]
    col_series: Dict[str, List[Optional[float]]] = {}
    for col in active_angle_cols:
        series: List[Optional[float]] = []
        for row in rows:
            raw = row.get(col, "").strip()
            if raw and raw.lower() != "none":
                try:
                    series.append(float(raw))
                except ValueError:
                    series.append(None)
            else:
                series.append(None)
        col_series[col] = series

    # Apply filter to each series
    filtered_series: Dict[str, np.ndarray] = {}
    for col, series in col_series.items():
        filtered_series[col] = apply_filter_to_series(series, sos)

    # Write output CSV
    parent_dir = os.path.dirname(output_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    with open(output_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, row in enumerate(rows):
            out_row = dict(row)
            for col in active_angle_cols:
                val = filtered_series[col][i]
                out_row[col] = f"{val:.4f}" if not np.isnan(val) else ""
            writer.writerow(out_row)

    n_rows = len(rows)
    n_cols = len(active_angle_cols)
    print(
        f"[filter_csv] Wrote {n_rows} rows, {n_cols} filtered columns → {output_path}"
    )
    return output_path
