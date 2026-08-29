"""Dual-arm bicep curl exercise tracker coordinating smoothing and state machines."""

from dataclasses import dataclass
from typing import Optional

from .curl_state_machine import CurlState, CurlStateMachine, CurlThresholds
from .rep_result import RepResult
from .smoothing import AngleSmoothingFilter


@dataclass
class CurlTrackingResult:
    """Consolidated state and repetition tracking output for both arms."""

    left_state: CurlState
    right_state: CurlState
    left_reps: int
    right_reps: int
    left_raw_angle: Optional[float] = None
    right_raw_angle: Optional[float] = None
    left_smoothed_angle: Optional[float] = None
    right_smoothed_angle: Optional[float] = None
    left_rep_completed: bool = False
    right_rep_completed: bool = False
    latest_left_rep: Optional[RepResult] = None
    latest_right_rep: Optional[RepResult] = None


class BicepCurlTracker:
    """Manages independent smoothing and state machines for left and right bicep curls."""

    def __init__(
        self,
        thresholds: Optional[CurlThresholds] = None,
        smoothing_alpha: float = 0.65,
    ) -> None:
        """Initialize the dual-arm bicep curl tracker.

        Args:
            thresholds: Configurable angle thresholds for state transitions.
            smoothing_alpha: Exponential smoothing factor (default: 0.65).
        """
        self.thresholds = thresholds or CurlThresholds()
        self.smoothing_alpha = smoothing_alpha

        # Left Arm components
        self._left_filter = AngleSmoothingFilter(
            alpha=smoothing_alpha,
            max_missing_frames=self.thresholds.max_missing_frames,
        )
        self._left_machine = CurlStateMachine(thresholds=self.thresholds, side="left")

        # Right Arm components
        self._right_filter = AngleSmoothingFilter(
            alpha=smoothing_alpha,
            max_missing_frames=self.thresholds.max_missing_frames,
        )
        self._right_machine = CurlStateMachine(thresholds=self.thresholds, side="right")

    @property
    def left_reps(self) -> int:
        """Total completed left arm repetitions."""
        return self._left_machine.rep_count

    @property
    def right_reps(self) -> int:
        """Total completed right arm repetitions."""
        return self._right_machine.rep_count

    @property
    def left_state(self) -> CurlState:
        """Current left arm movement state."""
        return self._left_machine.state

    @property
    def right_state(self) -> CurlState:
        """Current right arm movement state."""
        return self._right_machine.state

    @property
    def last_left_rep(self) -> Optional[RepResult]:
        """Most recent completed left arm rep result."""
        return self._left_machine.last_rep_result

    @property
    def last_right_rep(self) -> Optional[RepResult]:
        """Most recent completed right arm rep result."""
        return self._right_machine.last_rep_result

    def update(
        self,
        left_elbow_raw: Optional[float],
        right_elbow_raw: Optional[float],
        timestamp_sec: float = 0.0,
    ) -> CurlTrackingResult:
        """Process new frame elbow angles through smoothing and state machines.

        Args:
            left_elbow_raw: Measured left elbow angle in degrees (or None).
            right_elbow_raw: Measured right elbow angle in degrees (or None).
            timestamp_sec: Current frame timestamp in seconds.

        Returns:
            CurlTrackingResult: Current tracking state, smoothed angles, and rep counts.
        """
        # 1. Temporal Smoothing
        left_smoothed = self._left_filter.filter(left_elbow_raw)
        right_smoothed = self._right_filter.filter(right_elbow_raw)

        # 2. State Machine Evaluation (using smoothed signals)
        left_state, left_reps, left_rep_done = self._left_machine.update(
            left_smoothed, timestamp_sec=timestamp_sec
        )
        right_state, right_reps, right_rep_done = self._right_machine.update(
            right_smoothed, timestamp_sec=timestamp_sec
        )

        return CurlTrackingResult(
            left_state=left_state,
            right_state=right_state,
            left_reps=left_reps,
            right_reps=right_reps,
            left_raw_angle=left_elbow_raw,
            right_raw_angle=right_elbow_raw,
            left_smoothed_angle=left_smoothed,
            right_smoothed_angle=right_smoothed,
            left_rep_completed=left_rep_done,
            right_rep_completed=right_rep_done,
            latest_left_rep=self._left_machine.last_rep_result if left_rep_done else None,
            latest_right_rep=self._right_machine.last_rep_result if right_rep_done else None,
        )

    def reset(self) -> None:
        """Reset filters and state machines for both arms."""
        self._left_filter.reset()
        self._right_filter.reset()
        self._left_machine.reset()
        self._right_machine.reset()
