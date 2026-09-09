"""Bilateral squat exercise tracker coordinating smoothing and state machine."""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .config import ExerciseConfig, build_squat_config
from .rep_result import RepResult
from .smoothing import AngleSmoothingFilter
from .squat_state_machine import SquatDepthValidityRule, SquatState, SquatStateMachine, SquatThresholds
from .tempo import TempoTarget


@dataclass
class SquatTrackingResult:
    """Consolidated state and repetition tracking output for a bilateral squat.

    Structurally mirrors CurlTrackingResult's field-naming conventions,
    but represents a SINGLE bilateral movement stream rather than
    independent left/right arm streams (squat has one combined state,
    not two).
    """

    state: SquatState
    reps: int
    raw_angle: Optional[float] = None
    smoothed_angle: Optional[float] = None
    detector_angle: Optional[float] = None
    rep_completed: bool = False
    latest_rep: Optional[RepResult] = None
    knee_valgus_deviation: float = 0.0
    torso_deviation: float = 0.0
    quality_status: str = "VALID"
    counted: bool = True
    quality: str = "GOOD"
    quality_faults: List[str] = field(default_factory=list)
    concentric_duration: float = 0.0
    peak_duration: float = 0.0
    eccentric_duration: float = 0.0
    phase_duration: float = 0.0
    tempo_status: str = "ON_PACE"
    tempo_feedback: Optional[str] = None


# Field mapping from proposal → SquatStateMachine source (all confirmed present):
#   state              → machine.state
#   reps               → machine.rep_count
#   raw_angle          → raw knee_angle input (passed directly, not from machine)
#   smoothed_angle     → AngleSmoothingFilter.filter_pair() → ui_smoothed
#   detector_angle     → AngleSmoothingFilter.filter_pair() → detector (fed to state machine)
#     NOTE: detector_angle added beyond proposal — matches CurlTrackingResult which also
#     tracks the separate detector angle alongside the UI smoothed angle.
#   rep_completed      → rep_done flag from machine.update() return tuple
#   latest_rep         → machine.last_rep_result (when rep_completed)
#   knee_valgus_deviation → machine.current_knee_valgus_deviation
#   torso_deviation    → machine.current_torso_deviation
#   quality_status     → machine.last_rep_result.quality_status (default "VALID")
#   counted            → machine.last_rep_result.counted (default True)
#   quality            → machine.last_rep_result.quality (default "GOOD")
#   quality_faults     → machine.last_rep_result.quality_faults (default [])
#   concentric_duration → machine.concentric_duration
#   peak_duration      → machine.peak_duration
#   eccentric_duration → machine.eccentric_duration
#   phase_duration     → machine.current_phase_duration
#   tempo_status       → machine.live_tempo_status
#   tempo_feedback     → machine.live_tempo_feedback


class SquatTracker:
    """Manages angle smoothing and SquatStateMachine for bilateral squat tracking.

    Structural counterpart to BicepCurlTracker, but tracks ONE combined
    bilateral movement stream instead of independent left/right arms.
    """

    def __init__(
        self,
        thresholds: Optional[SquatThresholds] = None,
        smoothing_alpha: float = 0.65,
        tempo_target: Optional[TempoTarget] = None,
        median_window: Optional[int] = None,
        config: Optional[ExerciseConfig] = None,
    ) -> None:
        """Initialize the bilateral squat tracker.

        Args:
            thresholds: Configurable squat thresholds for state transitions.
            smoothing_alpha: Exponential smoothing factor (default: 0.65).
            tempo_target: Optional target cadence for repetition movement phases.
            median_window: Optional median filter window size (default: 3 when smoothing,
                1 when alpha=1.0).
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
            # When no config is provided, build the canonical squat config.
            # Construct init_thresholds first so tempo_target can be patched
            # onto it before it is passed to build_squat_config() — mirroring
            # BicepCurlTracker's else-branch exactly:
            #   init_thresholds = thresholds or CurlThresholds()
            #   if tempo_target: init_thresholds.tempo_target = tempo_target
            #   self.config = ExerciseConfig(thresholds=init_thresholds, ...)
            # build_squat_config(tempo_target=...) is the squat equivalent:
            # it threads the value through to both SquatThresholds and ExerciseConfig.
            init_thresholds = thresholds or SquatThresholds(validity_rule=SquatDepthValidityRule())
            if tempo_target is not None:
                init_thresholds.tempo_target = tempo_target
            self.config = build_squat_config(tempo_target=tempo_target)
            # Override with user-supplied thresholds if given
            if thresholds is not None:
                self.config.thresholds = init_thresholds

        # Register listener: when config.thresholds is reassigned, cascade to
        # the internal state machine — preserving reference-drift-safety guarantee
        # that was verified for curl in Subtask 2.3.
        self.config.add_thresholds_listener(self._on_config_thresholds_changed)
        self.smoothing_alpha = smoothing_alpha

        if median_window is None:
            # When smoothing_alpha >= 1.0 (deterministic unit test mode), disable
            # median pre-filtering — matching BicepCurlTracker's exact behaviour.
            med_win = 1 if smoothing_alpha >= 1.0 else 3
        else:
            med_win = median_window

        # Single filter for the bilateral knee angle
        self._filter = AngleSmoothingFilter(
            alpha=smoothing_alpha,
            max_missing_frames=self.thresholds.max_missing_frames,
            median_window=med_win,
        )

        # Single bilateral state machine (not a left/right pair)
        self._machine = SquatStateMachine(thresholds=self.thresholds)

    # ------------------------------------------------------------------
    # Thresholds cascade (mirrors BicepCurlTracker exactly)
    # ------------------------------------------------------------------

    @property
    def thresholds(self) -> SquatThresholds:
        """Configurable squat thresholds for state transitions."""
        return self.config.thresholds

    @thresholds.setter
    def thresholds(self, val: SquatThresholds) -> None:
        self.config.thresholds = val
        if hasattr(self, "_machine"):
            self._machine.thresholds = val

    def _on_config_thresholds_changed(self, new_thresholds: SquatThresholds) -> None:
        """Listener: cascade config.thresholds reassignment to the internal state machine."""
        if hasattr(self, "_machine"):
            self._machine.thresholds = new_thresholds

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    @property
    def reps(self) -> int:
        """Total completed squat repetitions."""
        return self._machine.rep_count

    @property
    def state(self) -> SquatState:
        """Current bilateral squat movement phase."""
        return self._machine.state

    @property
    def last_rep(self) -> Optional[RepResult]:
        """Most recent completed repetition result."""
        return self._machine.last_rep_result

    def discard_in_progress_rep(self) -> None:
        """Discard uncompleted repetition cycle without resetting completed count."""
        self._machine.discard_in_progress_rep()

    def apply_thresholds(self, thresholds: SquatThresholds) -> None:
        """Update tracker and state machine thresholds with newly calibrated values."""
        self.thresholds = thresholds

    # ------------------------------------------------------------------
    # Frame processing (named `update` to match BicepCurlTracker convention)
    # ------------------------------------------------------------------

    def update(
        self,
        knee_angle: Optional[float],
        timestamp_sec: float = 0.0,
        hip_angle: Optional[float] = None,
        hip_pos: Optional[Tuple[float, float]] = None,
        torso_angle: Optional[float] = None,
        knee_pos: Optional[Tuple[float, float]] = None,
        ankle_pos: Optional[Tuple[float, float]] = None,
        body_scale: Optional[float] = None,
    ) -> SquatTrackingResult:
        """Process a new frame through the smoothing filter and squat state machine.

        Args:
            knee_angle: Measured knee angle in degrees (or None if lost).
            timestamp_sec: Current frame timestamp in seconds.
            hip_angle: Optional measured hip flexion angle in degrees.
            hip_pos: Optional normalized (x, y) coordinates of hip landmark.
            torso_angle: Optional measured torso lean/sway angle in degrees.
            knee_pos: Optional normalized (x, y) coordinates of knee landmark.
            ankle_pos: Optional normalized (x, y) coordinates of ankle landmark.
            body_scale: Optional user proportions scale factor relative to nominal size.

        Returns:
            SquatTrackingResult: Current tracking state, smoothed angle, telemetry,
            and rep count.
        """
        # 1. Temporal smoothing — dual-path (UI-display vs. peak-preserving detector)
        smoothed, detector = self._filter.filter_pair(knee_angle)

        # 2. Detector path preserves true extension/flexion extrema for rep counting,
        #    while the UI/display smoothed angle remains visually stable.
        _, rep_count, rep_done = self._machine.update(
            knee_angle=detector,
            timestamp_sec=timestamp_sec,
            hip_angle=hip_angle,
            hip_pos=hip_pos,
            torso_angle=torso_angle,
            knee_pos=knee_pos,
            ankle_pos=ankle_pos,
            body_scale=body_scale,
        )

        last_rep = self._machine.last_rep_result

        return SquatTrackingResult(
            state=self._machine.state,
            reps=rep_count,
            raw_angle=knee_angle,
            smoothed_angle=smoothed,
            detector_angle=detector,
            rep_completed=rep_done,
            latest_rep=last_rep if rep_done else None,
            knee_valgus_deviation=self._machine.current_knee_valgus_deviation,
            torso_deviation=self._machine.current_torso_deviation,
            quality_status=last_rep.quality_status if last_rep else "VALID",
            counted=last_rep.counted if last_rep else True,
            quality=last_rep.quality if last_rep else "GOOD",
            quality_faults=last_rep.quality_faults if last_rep else [],
            concentric_duration=self._machine.concentric_duration,
            peak_duration=self._machine.peak_duration,
            eccentric_duration=self._machine.eccentric_duration,
            phase_duration=self._machine.current_phase_duration,
            tempo_status=self._machine.live_tempo_status,
            tempo_feedback=self._machine.live_tempo_feedback,
        )

    def reset(self) -> None:
        """Reset the filter and state machine."""
        self._filter.reset()
        self._machine.reset()
