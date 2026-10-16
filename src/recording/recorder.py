"""CSV angle recording module for offline curl-form inspection and research.

Allows recording time-series angle metrics (knees, hips, torso) to structured CSV files.
"""

import csv
from dataclasses import dataclass, field
from datetime import datetime
import os
from typing import Any, Dict, List, Optional, TextIO, Tuple
import uuid
import warnings

from ..geometry.metrics import SquatObservationMetrics


@dataclass
class RepBoundary:
    """Repetition frame and temporal boundary record."""

    rep_number: int
    arm: str
    start_frame: int
    end_frame: int
    start_time_sec: float
    end_time_sec: float
    duration_sec: float
    quality: str = "GOOD"
    quality_status: str = "VALID"
    quality_faults: List[str] = field(default_factory=list)
    discard_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert rep boundary to dictionary representation."""
        return {
            "rep_number": self.rep_number,
            "arm": self.arm,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "start_time_sec": round(self.start_time_sec, 3),
            "end_time_sec": round(self.end_time_sec, 3),
            "duration_sec": round(self.duration_sec, 3),
            "quality": self.quality,
            "quality_status": self.quality_status,
            "quality_faults": ";".join(self.quality_faults) if self.quality_faults else "",
            "discard_reason": self.discard_reason,
        }


class AngleRecorder:
    """Manages recording of real-time joint angle metrics to a CSV file."""

    CSV_HEADERS = [
        "timestamp_sec",
        "frame_index",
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
        "exercise",
        "session_id",
        "arm_variation",
        "rep_number",
    ]

    REP_CSV_HEADERS = [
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
    ]

    def __init__(
        self,
        output_dir: str = "data",
        default_prefix: str = "curl_angles",
        session_id: Optional[str] = None,
        auto_filter: bool = True,
        filter_cutoff_hz: float = 6.0,
        filter_order: int = 4,
    ) -> None:
        """Initialize recorder with output directory, naming prefix, and filtering options.

        Args:
            output_dir: Directory where CSV files are saved.
            default_prefix: Filename prefix for auto-generated filenames.
            session_id: Optional session identifier.
            auto_filter: Whether to automatically generate a _filtered.csv on stop.
            filter_cutoff_hz: Low-pass cutoff frequency in Hz for offline filtering.
            filter_order: Butterworth filter order for offline filtering.
        """
        self.output_dir = output_dir
        self.default_prefix = default_prefix
        self.session_id: str = session_id or f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self.auto_filter: bool = auto_filter
        self.filter_cutoff_hz: float = filter_cutoff_hz
        self.filter_order: int = filter_order
        self._last_filtered_filepath: Optional[str] = None
        self._is_recording: bool = False
        self._current_filepath: Optional[str] = None
        self._file: Optional[TextIO] = None
        self._writer: Optional[csv.writer] = None
        self._frames_recorded: int = 0
        self._last_recorded_frame_idx: Optional[int] = None
        self.rep_boundaries: List[RepBoundary] = []
        self._frame_timestamp_map: Dict[int, float] = {}

    @property
    def is_recording(self) -> bool:
        """Return True if actively recording."""
        return self._is_recording

    @property
    def current_filepath(self) -> Optional[str]:
        """Return current recording filepath if active, else None."""
        return self._current_filepath

    @property
    def last_filtered_filepath(self) -> Optional[str]:
        """Return path to the last generated companion filtered CSV, if any."""
        return self._last_filtered_filepath

    @property
    def frames_recorded(self) -> int:
        """Return number of frames recorded in the current session."""
        return self._frames_recorded

    def find_frame_for_timestamp(self, target_ts: float) -> Optional[int]:
        """Find the frame index closest to the given timestamp."""
        if not self._frame_timestamp_map:
            return None
        return min(
            self._frame_timestamp_map.keys(),
            key=lambda f: abs(self._frame_timestamp_map[f] - target_ts),
        )

    def record_rep_boundary(
        self,
        rep_number: int,
        start_frame: int,
        end_frame: int,
        start_time_sec: float,
        end_time_sec: float,
        duration_sec: Optional[float] = None,
        arm: str = "bilateral",
        quality: str = "GOOD",
        quality_status: str = "VALID",
        quality_faults: Optional[List[str]] = None,
        discard_reason: str = "",
    ) -> RepBoundary:
        """Register a completed repetition boundary in memory.

        Args:
            rep_number: Integer rep sequence number.
            start_frame: Frame index when rep flexion began.
            end_frame: Frame index when rep completed.
            start_time_sec: Timestamp in seconds of rep start.
            end_time_sec: Timestamp in seconds of rep completion.
            duration_sec: Optional duration in seconds.
            arm: Arm identifier ("left", "right", "bilateral").
            quality: Execution quality ("GOOD" or "BAD").
            quality_status: Status label ("VALID" or "REJECTED").
            quality_faults: Optional list of identified technique faults.
            discard_reason: Reason the rep was discarded mid-cycle (batch mode only).

        Returns:
            RepBoundary: Created or updated boundary record.
        """
        dur = duration_sec if duration_sec is not None else max(0.0, end_time_sec - start_time_sec)
        boundary = RepBoundary(
            rep_number=rep_number,
            arm=arm,
            start_frame=start_frame,
            end_frame=end_frame,
            start_time_sec=start_time_sec,
            end_time_sec=end_time_sec,
            duration_sec=dur,
            quality=quality,
            quality_status=quality_status,
            quality_faults=list(quality_faults or []),
            discard_reason=discard_reason,
        )
        # Deduplicate by (start_time_sec, arm) with a ±0.2 s tolerance to
        # guard against double-fires from the same rep event.  Using start-time
        # instead of rep_number avoids the collision that occurred when every
        # validity-rejected rep was assigned rep_number=0 in live mode.
        _DEDUP_WINDOW_SEC: float = 0.2
        existing_idx = next(
            (
                i
                for i, b in enumerate(self.rep_boundaries)
                if b.arm == arm and abs(b.start_time_sec - start_time_sec) < _DEDUP_WINDOW_SEC
            ),
            None,
        )
        if existing_idx is not None:
            existing = self.rep_boundaries[existing_idx]
            warnings.warn(
                f"record_rep_boundary: dedup collision on arm='{arm}' "
                f"start_time={start_time_sec:.3f}s (existing rep_number={existing.rep_number}, "
                f"new rep_number={rep_number}). Keeping new boundary.",
                stacklevel=2,
            )
            self.rep_boundaries[existing_idx] = boundary
        else:
            self.rep_boundaries.append(boundary)
        return boundary

    def start(self, filepath: Optional[str] = None) -> str:
        """Start a new recording session.

        Args:
            filepath: Optional explicit path for CSV file. If None, auto-generates
                      a timestamped filename inside self.output_dir.

        Returns:
            str: Path to the active CSV file.
        """
        if self._is_recording:
            self.stop()

        if filepath is not None:
            target_path = filepath
        else:
            timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{self.default_prefix}_{timestamp_str}.csv"
            target_path = os.path.join(self.output_dir, filename)

        parent_dir = os.path.dirname(target_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

        self._file = open(target_path, mode="w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self.CSV_HEADERS)
        self._file.flush()

        self._current_filepath = target_path
        self._is_recording = True
        self._frames_recorded = 0
        self._last_recorded_frame_idx = None
        self.rep_boundaries = []
        self._frame_timestamp_map = {}

        return target_path

    def record_frame(
        self,
        frame_idx: int,
        timestamp_sec: float,
        metrics: SquatObservationMetrics,
        exercise: str = "bicep_curl",
        session_id: Optional[str] = None,
        rep_number: Optional[int] = None,
        arm_variation: Optional[str] = None,
    ) -> None:
        """Record a single frame's metrics into the active CSV file.

        Args:
            frame_idx: Frame sequence index (integer).
            timestamp_sec: Elapsed or wall-clock timestamp in seconds.
            metrics: Calculated joint angle metrics.
            exercise: Name of exercise being performed (default: "bicep_curl").
            session_id: Optional session identifier.
            rep_number: Integer rep number in progress (or None if between reps).
            arm_variation: Grip variation or arm identifier.
        """
        if not self._is_recording or self._writer is None or self._file is None:
            return

        # Ensure frame deduplication
        if frame_idx is not None and frame_idx == self._last_recorded_frame_idx:
            return

        # Populate frame→timestamp map; used by find_frame_for_timestamp()
        # to convert RepResult.start_time into a frame index for rep boundary logging.
        self._frame_timestamp_map[frame_idx] = timestamp_sec

        def _fmt(val: Optional[float]) -> str:
            return f"{val:.2f}" if val is not None else ""

        left_sh_x = metrics.left_shoulder_pos[0] if metrics.left_shoulder_pos is not None else None
        left_sh_y = metrics.left_shoulder_pos[1] if metrics.left_shoulder_pos is not None else None
        right_sh_x = metrics.right_shoulder_pos[0] if metrics.right_shoulder_pos is not None else None
        right_sh_y = metrics.right_shoulder_pos[1] if metrics.right_shoulder_pos is not None else None

        effective_session_id = session_id or self.session_id
        effective_variation = arm_variation or ""
        effective_rep_str = str(rep_number) if rep_number is not None else ""

        row = [
            f"{timestamp_sec:.3f}",
            str(frame_idx),
            _fmt(metrics.left_knee),
            _fmt(metrics.right_knee),
            _fmt(metrics.left_hip),
            _fmt(metrics.right_hip),
            _fmt(metrics.torso),
            _fmt(metrics.left_elbow),
            _fmt(metrics.right_elbow),
            _fmt(metrics.left_upper_arm),
            _fmt(metrics.right_upper_arm),
            _fmt(metrics.left_upper_arm_dev),
            _fmt(metrics.right_upper_arm_dev),
            _fmt(metrics.left_wrist_lateral_dev),
            _fmt(metrics.right_wrist_lateral_dev),
            _fmt(metrics.torso_dev),
            _fmt(metrics.shoulder_tilt),
            _fmt(left_sh_x),
            _fmt(left_sh_y),
            _fmt(right_sh_x),
            _fmt(right_sh_y),
            exercise,
            effective_session_id,
            effective_variation,
            effective_rep_str,
        ]

        self._writer.writerow(row)
        self._frames_recorded += 1
        self._last_recorded_frame_idx = frame_idx

        # Flush periodically to ensure data is preserved
        if self._frames_recorded % 30 == 0:
            self._file.flush()

    def stop(self, filter_output: Optional[bool] = None) -> Optional[str]:
        """Stop the active recording session and close the file.

        Writes a companion reps summary CSV if rep boundaries were captured,
        and optionally writes a companion zero-phase Butterworth filtered CSV.

        Args:
            filter_output: Whether to generate a companion _filtered.csv.
                           Defaults to self.auto_filter.

        Returns:
            Optional[str]: Path to the saved raw CSV file, or None if was not recording.
        """
        if not self._is_recording:
            return None

        saved_path = self._current_filepath
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None

        # Write companion reps summary CSV if rep boundaries were captured
        if saved_path and self.rep_boundaries:
            reps_path = saved_path.replace(".csv", "_reps.csv")
            try:
                parent_dir = os.path.dirname(reps_path)
                if parent_dir:
                    os.makedirs(parent_dir, exist_ok=True)
                with open(reps_path, mode="w", newline="", encoding="utf-8") as rf:
                    writer = csv.writer(rf)
                    writer.writerow(self.REP_CSV_HEADERS)
                    for b in self.rep_boundaries:
                        writer.writerow([
                            str(b.rep_number),
                            b.arm,
                            str(b.start_frame),
                            str(b.end_frame),
                            f"{b.start_time_sec:.3f}",
                            f"{b.end_time_sec:.3f}",
                            f"{b.duration_sec:.3f}",
                            b.quality,
                            b.quality_status,
                            ";".join(b.quality_faults),
                            b.discard_reason,
                        ])
            except Exception as e:
                print(f"[WARN] Failed to write companion reps CSV: {e}")

        # Stage 3: Generate companion zero-phase filtered CSV
        should_filter = self.auto_filter if filter_output is None else filter_output
        self._last_filtered_filepath = None
        if should_filter and saved_path and os.path.isfile(saved_path) and self._frames_recorded > 0:
            try:
                from .filter import filter_csv
                self._last_filtered_filepath = filter_csv(
                    input_path=saved_path,
                    cutoff_hz=self.filter_cutoff_hz,
                    order=self.filter_order,
                )
            except Exception as e:
                warnings.warn(f"[AngleRecorder] Failed to generate filtered CSV: {e}", stacklevel=2)

        self._writer = None
        self._is_recording = False
        self._current_filepath = None
        self._last_recorded_frame_idx = None
        return saved_path

    def toggle(self, filepath: Optional[str] = None) -> Tuple[bool, Optional[str]]:
        """Toggle recording state on or off.

        Args:
            filepath: Optional destination path when starting.

        Returns:
            Tuple[bool, Optional[str]]: (New recording state, Filepath if started or stopped).
        """
        if self._is_recording:
            saved_path = self.stop()
            return False, saved_path
        else:
            started_path = self.start(filepath)
            return True, started_path

    def __enter__(self) -> "AngleRecorder":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit releasing open files."""
        self.stop()

