"""Dual-arm bicep curl exercise tracker coordinating smoothing and state machines."""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .config import ExerciseConfig
from .curl_state_machine import CurlState, CurlStateMachine, CurlThresholds
from .rep_result import RepResult
from .smoothing import AngleSmoothingFilter
from .tempo import TempoTarget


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
    left_detector_angle: Optional[float] = None
    right_detector_angle: Optional[float] = None
    left_rep_completed: bool = False
    right_rep_completed: bool = False
    latest_left_rep: Optional[RepResult] = None
    latest_right_rep: Optional[RepResult] = None
    left_upper_arm_deviation: float = 0.0
    right_upper_arm_deviation: float = 0.0
    left_wrist_lateral_deviation: float = 0.0
    right_wrist_lateral_deviation: float = 0.0
    left_quality_status: str = "VALID"
    right_quality_status: str = "VALID"
    left_counted: bool = True
    right_counted: bool = True
    left_quality: str = "GOOD"
    right_quality: str = "GOOD"
    left_quality_faults: List[str] = field(default_factory=list)
    right_quality_faults: List[str] = field(default_factory=list)
    left_concentric_duration: float = 0.0
    right_concentric_duration: float = 0.0
    left_peak_duration: float = 0.0
    right_peak_duration: float = 0.0
    left_eccentric_duration: float = 0.0
    right_eccentric_duration: float = 0.0
    left_phase_duration: float = 0.0
    right_phase_duration: float = 0.0
    left_tempo_status: str = "ON_PACE"
    right_tempo_status: str = "ON_PACE"
    left_tempo_feedback: Optional[str] = None
    right_tempo_feedback: Optional[str] = None


class BicepCurlTracker:
    """Manages independent smoothing and state machines for left and right bicep curls."""

    def __init__(
        self,
        thresholds: Optional[CurlThresholds] = None,
        smoothing_alpha: float = 0.65,
        tempo_target: Optional[TempoTarget] = None,
        median_window: Optional[int] = None,
        config: Optional[ExerciseConfig] = None,
    ) -> None:
        """Initialize the dual-arm bicep curl tracker.

        Args:
            thresholds: Configurable angle thresholds for state transitions.
            smoothing_alpha: Exponential smoothing factor (default: 0.65).
            tempo_target: Optional target cadence for repetition movement phases.
            median_window: Optional median filter window size (default: 3 when smoothing, 1 when alpha=1.0).
            config: Optional comprehensive ExerciseConfig instance.
        """
        if config is not None:
            self.config = config
            if thresholds is not None:
                self.config.thresholds = thresholds
            if tempo_target is not None:
                self.config.tempo_target = tempo_target
                self.config.thresholds.tempo_target = tempo_target
        else:
            init_thresholds = thresholds or CurlThresholds()
            if tempo_target is not None:
                init_thresholds.tempo_target = tempo_target
            self.config = ExerciseConfig(
                thresholds=init_thresholds,
                tempo_target=tempo_target,
            )

        self.config.add_thresholds_listener(self._on_config_thresholds_changed)
        self.smoothing_alpha = smoothing_alpha

        if median_window is None:
            # When smoothing_alpha >= 1.0 (deterministic unit test mode), disable median pre-filtering.
            med_win = 1 if smoothing_alpha >= 1.0 else 3
        else:
            med_win = median_window

        # Left Arm components
        self._left_filter = AngleSmoothingFilter(
            alpha=smoothing_alpha,
            max_missing_frames=self.thresholds.max_missing_frames,
            median_window=med_win,
        )
        self._left_machine = CurlStateMachine(thresholds=self.thresholds, side="left")

        # Right Arm components
        self._right_filter = AngleSmoothingFilter(
            alpha=smoothing_alpha,
            max_missing_frames=self.thresholds.max_missing_frames,
            median_window=med_win,
        )
        self._right_machine = CurlStateMachine(thresholds=self.thresholds, side="right")

    @property
    def thresholds(self) -> CurlThresholds:
        """Configurable angle thresholds for state transitions."""
        return self.config.thresholds

    @thresholds.setter
    def thresholds(self, val: CurlThresholds) -> None:
        self.config.thresholds = val
        if hasattr(self, "_left_machine"):
            self._left_machine.thresholds = val
        if hasattr(self, "_right_machine"):
            self._right_machine.thresholds = val

    def _on_config_thresholds_changed(self, new_thresholds: CurlThresholds) -> None:
        if hasattr(self, "_left_machine"):
            self._left_machine.thresholds = new_thresholds
        if hasattr(self, "_right_machine"):
            self._right_machine.thresholds = new_thresholds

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

    def discard_in_progress_reps(self) -> None:
        """Discard uncompleted repetition cycles across both arms without resetting completed counts."""
        self._left_machine.discard_in_progress_rep()
        self._right_machine.discard_in_progress_rep()

    def apply_thresholds(self, thresholds: CurlThresholds) -> None:
        """Update tracker and state machine thresholds with newly calibrated values."""
        self.thresholds = thresholds

    def update(
        self,
        left_elbow_raw: Optional[float],
        right_elbow_raw: Optional[float],
        timestamp_sec: float = 0.0,
        left_upper_arm_angle: Optional[float] = None,
        right_upper_arm_angle: Optional[float] = None,
        left_wrist_pos: Optional[Tuple[float, float]] = None,
        right_wrist_pos: Optional[Tuple[float, float]] = None,
        baseline_left_upper_arm: Optional[float] = None,
        baseline_right_upper_arm: Optional[float] = None,
        left_wrist_3d: Optional[Tuple[float, float, float]] = None,
        right_wrist_3d: Optional[Tuple[float, float, float]] = None,
        body_scale: Optional[float] = None,
        left_shoulder_pos: Optional[Tuple[float, float]] = None,
        right_shoulder_pos: Optional[Tuple[float, float]] = None,
        left_shoulder_3d_x: Optional[float] = None,
        right_shoulder_3d_x: Optional[float] = None,
        left_elbow_pos: Optional[Tuple[float, float]] = None,
        right_elbow_pos: Optional[Tuple[float, float]] = None,
        left_elbow_3d: Optional[Tuple[float, float, float]] = None,
        right_elbow_3d: Optional[Tuple[float, float, float]] = None,
        torso_angle: Optional[float] = None,
        baseline_torso_angle: Optional[float] = None,
    ) -> CurlTrackingResult:
        """Process new frame elbow angles and limb signals through smoothing and state machines.

        Args:
            left_elbow_raw: Measured left elbow angle in degrees (or None).
            right_elbow_raw: Measured right elbow angle in degrees (or None).
            timestamp_sec: Current frame timestamp in seconds.
            left_upper_arm_angle: Angle of left upper arm relative to vertical.
            right_upper_arm_angle: Angle of right upper arm relative to vertical.
            left_wrist_pos: Normalized (x, y) coordinates of left wrist.
            right_wrist_pos: Normalized (x, y) coordinates of right wrist.
            baseline_left_upper_arm: Anchored baseline left upper arm angle.
            baseline_right_upper_arm: Anchored baseline right upper arm angle.
            left_wrist_3d: Optional metric (x, y, z) coordinates of left wrist in world space.
            right_wrist_3d: Optional metric (x, y, z) coordinates of right wrist in world space.
            body_scale: Optional user proportions scale factor relative to nominal size.
            left_shoulder_pos: Optional normalized (x, y) coordinates of left shoulder.
            right_shoulder_pos: Optional normalized (x, y) coordinates of right shoulder.
            left_shoulder_3d_x: Optional metric 3D X coordinate of left shoulder in world space.
            right_shoulder_3d_x: Optional metric 3D X coordinate of right shoulder in world space.
            left_elbow_pos: Optional normalized (x, y) coordinates of left elbow.
            right_elbow_pos: Optional normalized (x, y) coordinates of right elbow.
            left_elbow_3d: Optional metric (x, y, z) coordinates of left elbow in world space.
            right_elbow_3d: Optional metric (x, y, z) coordinates of right elbow in world space.
            torso_angle: Optional measured torso lean/sway angle in degrees.
            baseline_torso_angle: Optional reference upright torso angle.

        Returns:
            CurlTrackingResult: Current tracking state, smoothed angles, telemetry, and rep counts.
        """
        # 1. Temporal Smoothing
        left_smoothed, left_detector = self._left_filter.filter_pair(left_elbow_raw)
        right_smoothed, right_detector = self._right_filter.filter_pair(right_elbow_raw)

        # 2. Detector path preserves true contraction minima for rep counting,
        #    while the UI/display path remains visually stable.
        left_state, left_reps, left_rep_done = self._left_machine.update(
            left_detector if left_elbow_raw is not None else None,
            timestamp_sec=timestamp_sec,
            upper_arm_angle=left_upper_arm_angle,
            wrist_pos=left_wrist_pos,
            baseline_upper_arm_angle=baseline_left_upper_arm,
            wrist_3d=left_wrist_3d,
            body_scale=body_scale,
            shoulder_pos=left_shoulder_pos,
            shoulder_3d_x=left_shoulder_3d_x,
            contra_shoulder_pos=right_shoulder_pos,
            contra_shoulder_3d_x=right_shoulder_3d_x,
            elbow_pos=left_elbow_pos,
            elbow_3d=left_elbow_3d,
            torso_angle=torso_angle,
            baseline_torso_angle=baseline_torso_angle,
        )
        right_state, right_reps, right_rep_done = self._right_machine.update(
            right_detector if right_elbow_raw is not None else None,
            timestamp_sec=timestamp_sec,
            upper_arm_angle=right_upper_arm_angle,
            wrist_pos=right_wrist_pos,
            baseline_upper_arm_angle=baseline_right_upper_arm,
            wrist_3d=right_wrist_3d,
            body_scale=body_scale,
            shoulder_pos=right_shoulder_pos,
            shoulder_3d_x=right_shoulder_3d_x,
            contra_shoulder_pos=left_shoulder_pos,
            contra_shoulder_3d_x=left_shoulder_3d_x,
            elbow_pos=right_elbow_pos,
            elbow_3d=right_elbow_3d,
            torso_angle=torso_angle,
            baseline_torso_angle=baseline_torso_angle,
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
            left_detector_angle=left_detector,
            right_detector_angle=right_detector,
            left_rep_completed=left_rep_done,
            right_rep_completed=right_rep_done,
            latest_left_rep=self._left_machine.last_rep_result if left_rep_done else None,
            latest_right_rep=self._right_machine.last_rep_result if right_rep_done else None,
            left_upper_arm_deviation=self._left_machine.current_upper_arm_deviation,
            right_upper_arm_deviation=self._right_machine.current_upper_arm_deviation,
            left_wrist_lateral_deviation=self._left_machine.current_wrist_lateral_deviation,
            right_wrist_lateral_deviation=self._right_machine.current_wrist_lateral_deviation,
            left_quality_status=(
                self._left_machine.last_rep_result.quality_status
                if self._left_machine.last_rep_result
                else "VALID"
            ),
            right_quality_status=(
                self._right_machine.last_rep_result.quality_status
                if self._right_machine.last_rep_result
                else "VALID"
            ),
            left_counted=(
                self._left_machine.last_rep_result.counted
                if self._left_machine.last_rep_result
                else True
            ),
            right_counted=(
                self._right_machine.last_rep_result.counted
                if self._right_machine.last_rep_result
                else True
            ),
            left_quality=(
                self._left_machine.last_rep_result.quality
                if self._left_machine.last_rep_result
                else "GOOD"
            ),
            right_quality=(
                self._right_machine.last_rep_result.quality
                if self._right_machine.last_rep_result
                else "GOOD"
            ),
            left_quality_faults=(
                self._left_machine.last_rep_result.quality_faults
                if self._left_machine.last_rep_result
                else []
            ),
            right_quality_faults=(
                self._right_machine.last_rep_result.quality_faults
                if self._right_machine.last_rep_result
                else []
            ),
            left_concentric_duration=self._left_machine.concentric_duration,
            right_concentric_duration=self._right_machine.concentric_duration,
            left_peak_duration=self._left_machine.peak_duration,
            right_peak_duration=self._right_machine.peak_duration,
            left_eccentric_duration=self._left_machine.eccentric_duration,
            right_eccentric_duration=self._right_machine.eccentric_duration,
            left_phase_duration=self._left_machine.current_phase_duration,
            right_phase_duration=self._right_machine.current_phase_duration,
            left_tempo_status=self._left_machine.live_tempo_status,
            right_tempo_status=self._right_machine.live_tempo_status,
            left_tempo_feedback=self._left_machine.live_tempo_feedback,
            right_tempo_feedback=self._right_machine.live_tempo_feedback,
        )

    def reset(self) -> None:
        """Reset filters and state machines for both arms."""
        self._left_filter.reset()
        self._right_filter.reset()
        self._left_machine.reset()
        self._right_machine.reset()

