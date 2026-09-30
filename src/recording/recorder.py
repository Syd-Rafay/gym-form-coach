"""CSV angle recording module for offline curl-form inspection and research.

Allows recording time-series angle metrics (knees, hips, torso) to structured CSV files.
"""

import csv
from datetime import datetime
import os
from typing import Optional, TextIO, Tuple

from ..geometry.metrics import SquatObservationMetrics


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
    ]

    def __init__(
        self,
        output_dir: str = "data",
        default_prefix: str = "curl_angles",
    ) -> None:
        """Initialize recorder with output directory and naming prefix.

        Args:
            output_dir: Directory where CSV files are saved.
            default_prefix: Filename prefix for auto-generated filenames.
        """
        self.output_dir = output_dir
        self.default_prefix = default_prefix
        self._is_recording: bool = False
        self._current_filepath: Optional[str] = None
        self._file: Optional[TextIO] = None
        self._writer: Optional[csv.writer] = None
        self._frames_recorded: int = 0

    @property
    def is_recording(self) -> bool:
        """Return True if actively recording."""
        return self._is_recording

    @property
    def current_filepath(self) -> Optional[str]:
        """Return current recording filepath if active, else None."""
        return self._current_filepath

    @property
    def frames_recorded(self) -> int:
        """Return number of frames recorded in the current session."""
        return self._frames_recorded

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

        return target_path

    def record_frame(
        self,
        frame_idx: int,
        timestamp_sec: float,
        metrics: SquatObservationMetrics,
    ) -> None:
        """Record a single frame's metrics into the active CSV file.

        Args:
            frame_idx: Frame sequence index (integer).
            timestamp_sec: Elapsed or wall-clock timestamp in seconds.
            metrics: Calculated joint angle metrics.
        """
        if not self._is_recording or self._writer is None or self._file is None:
            return

        def _fmt(val: Optional[float]) -> str:
            return f"{val:.2f}" if val is not None else ""

        left_sh_x = metrics.left_shoulder_pos[0] if metrics.left_shoulder_pos is not None else None
        left_sh_y = metrics.left_shoulder_pos[1] if metrics.left_shoulder_pos is not None else None
        right_sh_x = metrics.right_shoulder_pos[0] if metrics.right_shoulder_pos is not None else None
        right_sh_y = metrics.right_shoulder_pos[1] if metrics.right_shoulder_pos is not None else None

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
        ]

        self._writer.writerow(row)
        self._frames_recorded += 1

        # Flush periodically to ensure data is preserved
        if self._frames_recorded % 30 == 0:
            self._file.flush()

    def stop(self) -> Optional[str]:
        """Stop the active recording session and close the file.

        Returns:
            Optional[str]: Path to the saved CSV file, or None if was not recording.
        """
        if not self._is_recording:
            return None

        saved_path = self._current_filepath
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None

        self._writer = None
        self._is_recording = False
        self._current_filepath = None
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
