"""Squat state machine and bilateral movement tracking.

Implements the finite state machine, thresholds, validity rules, and cadence
evaluations for bodyweight squats using knee/hip/torso biomechanics.
"""

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List, Optional, Tuple

from .config import (
    PhaseBoundaryAngles,
    WorkingPhaseDirection,
    MinPhaseDurations,
    RepValidityRule,
    RepValidationContext,
    TempoTarget,
)
from .rep_result import RepResult
from .tempo import (
    TempoStatus,
    evaluate_phase_cadence,
    evaluate_rep_tempo,
)


class SquatState(str, Enum):
    """Phases of a bodyweight squat movement."""

    STANDING = "STANDING"        # Legs extended, upright starting position
    DESCENDING = "DESCENDING"    # Actively bending knees/hips downward
    BOTTOM = "BOTTOM"            # At or near peak squat depth
    ASCENDING = "ASCENDING"      # Rising back toward standing


class SquatDepthValidityRule(RepValidityRule):
    """Squat movement gate: verifies genuine hip descent and rejects
    knee-valgus collapse or insufficient depth, mirroring the role
    WristRisesValidityRule plays for bicep curl.

    IMPORTANT NOTE: This fault-check logic is a reasonable first draft based
    on the heuristic geometric fields in RepValidationContext — it is NOT a
    biomechanically validated coaching rule.
    """

    name: str = "squat_depth"

    def __call__(self, ctx: RepValidationContext, thresholds: Any) -> Tuple[bool, List[str]]:
        is_genuine = True
        rejection_faults: List[str] = []

        if not getattr(thresholds, "enable_movement_gate", True):
            return True, []

        # 1. Hip vertical descent (reject partial reps / knee-only bends)
        if ctx.start_hip_y is not None and ctx.max_hip_y is not None:
            descent = ctx.max_hip_y - ctx.start_hip_y
            min_descent = getattr(thresholds, "min_hip_descent_norm", 0.08)
            if descent < min_descent:
                is_genuine = False
                rejection_faults.append(
                    f"INSUFFICIENT_HIP_DESCENT ({descent:.2f} < {min_descent:.2f})"
                )

        # 2. Knee valgus (lateral knee-cave) deviation
        max_valgus = getattr(thresholds, "max_knee_valgus_deviation_deg", 12.0)
        if ctx.max_knee_valgus_dev > max_valgus:
            is_genuine = False
            rejection_faults.append(
                f"EXCESSIVE_KNEE_VALGUS ({ctx.max_knee_valgus_dev:.1f}deg > {max_valgus:.1f}deg)"
            )

        # 3. Excessive forward torso lean
        max_torso_dev = getattr(thresholds, "max_torso_deviation_deg", 20.0)
        if ctx.max_torso_angle is not None and ctx.max_torso_angle > max_torso_dev:
            is_genuine = False
            rejection_faults.append(
                f"EXCESSIVE_TORSO_LEAN ({ctx.max_torso_angle:.1f}deg > {max_torso_dev:.1f}deg)"
            )

        return is_genuine, rejection_faults


@dataclass
class SquatThresholds:
    """Angle and timing threshold configuration for Squat state tracking.

    Mirrors the structural contract CurlThresholds satisfies for
    ExerciseConfig's __setattr__ cascade (phase_boundary_angles,
    working_phase_direction, min_phase_durations, validity_rule,
    tempo_target must all be present as attributes) and the generic
    fields CurlStateMachine.update() reads from self.thresholds for
    velocity gating and phase timing. Fault-check fields are
    squat-native (knee/hip/torso) rather than curl's elbow/wrist fields.
    """

    # --- Required cascade contract (read by ExerciseConfig.__setattr__) ---
    phase_boundary_angles: PhaseBoundaryAngles = field(
        default_factory=lambda: PhaseBoundaryAngles(
            rest=160.0,
            entering_movement=140.0,
            peak=85.0,
            leaving_peak=100.0,
        )
    )
    working_phase_direction: WorkingPhaseDirection = WorkingPhaseDirection.ANGLE_DECREASING
    min_phase_durations: MinPhaseDurations = field(default_factory=MinPhaseDurations)
    validity_rule: Optional[RepValidityRule] = None
    tempo_target: Optional[TempoTarget] = None

    # --- Velocity / hysteresis gating ---
    velocity_threshold_deg_per_sec: float = 20.0
    release_velocity_threshold_deg_per_sec: float = 15.0
    min_release_rise_deg: float = 6.0

    # --- Missing-frame tolerance ---
    max_missing_frames: int = 15
    max_missing_duration_sec: float = 0.5

    # --- Hold / duration timing ---
    min_contraction_frames: int = 3
    min_contraction_hold_sec: float = 0.15
    min_rep_duration_sec: float = 0.8
    min_rep_frames: int = 6

    # --- Movement gate toggle ---
    enable_movement_gate: bool = True

    # --- Squat-native fault thresholds ---
    max_knee_valgus_deviation_deg: float = 12.0
    max_torso_deviation_deg: float = 20.0
    min_hip_descent_norm: float = 0.08

    # --- Wave detector ---
    use_wave_detector: bool = False


def _calculate_knee_valgus_deviation(
    hip_pos: Optional[Tuple[float, float]],
    knee_pos: Optional[Tuple[float, float]],
    ankle_pos: Optional[Tuple[float, float]],
    rep_start_knee_pos: Optional[Tuple[float, float]] = None,
) -> float:
    """Calculate lateral knee valgus deviation in degrees.

    Measures the knee's horizontal (x-axis) deviation from the hip-ankle line
    (or lateral drift from rep-start knee position if hip/ankle landmarks are unavailable).
    Does NOT use a 3-point interior angle formula.
    """
    if knee_pos is None:
        return 0.0

    kx, ky = float(knee_pos[0]), float(knee_pos[1])

    if hip_pos is not None and ankle_pos is not None:
        hx, hy = float(hip_pos[0]), float(hip_pos[1])
        ax, ay = float(ankle_pos[0]), float(ankle_pos[1])
        dy = ay - hy
        if abs(dy) > 1e-5:
            t = (ky - hy) / dy
            expected_x = hx + t * (ax - hx)
            horizontal_dev = abs(kx - expected_x)
            thigh_span = max(0.15, math.hypot(kx - hx, ky - hy))
            return math.degrees(math.atan2(horizontal_dev, thigh_span))

    if rep_start_knee_pos is not None:
        # NOTE: This fallback is NOT scale-invariant — it uses a fixed 0.25 denominator
        # rather than a measured body-proportional quantity (unlike the primary branch
        # which self-normalizes via atan2(horizontal_dev, thigh_span)).
        horizontal_drift = abs(kx - float(rep_start_knee_pos[0]))
        return math.degrees(math.atan2(horizontal_drift, 0.25))

    return 0.0


class SquatStateMachine:
    """Bilateral finite state machine tracking bodyweight squat repetitions and movement phases."""

    def __init__(
        self,
        thresholds: Optional[SquatThresholds] = None,
        side: str = "body",
        initial_state: SquatState = SquatState.STANDING,
    ) -> None:
        """Initialize squat state machine with thresholds, side identifier, and initial state.

        Args:
            thresholds: Angle and timing threshold configuration (uses defaults if None).
            side: Body/bilateral identifier (defaults to "body").
            initial_state: Initial state of the machine (default: STANDING).
        """
        self.thresholds: SquatThresholds = thresholds or SquatThresholds()
        self.side: str = side
        self._state: SquatState = initial_state
        self._rep_count: int = 0
        self._last_valid_angle: Optional[float] = None
        self._frames_in_current_rep: int = 0
        self._contraction_counter: int = 0
        self._missing_frames_counter: int = 0
        self._has_confirmed_extension: bool = False
        self._min_angle_in_rep: float = 180.0
        self._rep_start_angle: float = 180.0
        self._rep_start_time: float = 0.0
        self._last_rep_result: Optional[RepResult] = None
        self._last_validation_context: Optional[RepValidationContext] = None

        # Velocity / hysteresis tracking state
        self._prev_angle: Optional[float] = None
        self._prev_timestamp: Optional[float] = None
        self._velocity_ema: float = 0.0
        self._negative_velocity_frames: int = 0
        self._positive_velocity_frames: int = 0
        self._velocity_near_zero_frames: int = 0
        self._min_angle_before_release: Optional[float] = None

        # Squat-native kinematic tracking state
        self._last_standing_hip_y: Optional[float] = None
        self._rep_start_hip_y: Optional[float] = None
        self._max_hip_y_in_rep: Optional[float] = None
        self._last_standing_knee_pos: Optional[Tuple[float, float]] = None
        self._rep_start_knee_pos: Optional[Tuple[float, float]] = None
        self._current_knee_valgus_dev: float = 0.0
        self._max_knee_valgus_dev_in_rep: float = 0.0
        self._min_hip_angle_in_rep: Optional[float] = None

        # Torso stability state
        self._baseline_torso_angle: Optional[float] = None
        self._current_torso_deviation: float = 0.0
        self._max_torso_dev_in_rep: float = 0.0

        # Wall-clock timing & phase duration state
        self._phase_start_time: float = 0.0
        self._eccentric_start_time: Optional[float] = None
        self._eccentric_duration: float = 0.0
        self._peak_start_time: Optional[float] = None
        self._peak_duration: float = 0.0
        self._concentric_start_time: Optional[float] = None
        self._concentric_duration: float = 0.0
        self._contraction_start_time: Optional[float] = None
        self._last_seen_timestamp: Optional[float] = None
        self._current_phase_duration: float = 0.0
        self._live_tempo_status: TempoStatus = TempoStatus.ON_PACE
        self._live_tempo_feedback: Optional[str] = None

    @property
    def state(self) -> SquatState:
        """Return the active movement phase."""
        return self._state

    @property
    def rep_count(self) -> int:
        """Return the count of fully completed repetitions."""
        return self._rep_count

    @property
    def last_rep_result(self) -> Optional[RepResult]:
        """Return the most recently completed repetition record."""
        return self._last_rep_result

    @property
    def last_valid_angle(self) -> Optional[float]:
        """Return the last processed valid knee angle."""
        return self._last_valid_angle

    @property
    def frames_in_current_rep(self) -> int:
        """Return number of frames accumulated in current rep cycle."""
        return self._frames_in_current_rep

    @property
    def has_confirmed_extension(self) -> bool:
        """Return whether legs have established a valid upright standing baseline."""
        return self._has_confirmed_extension

    @property
    def current_torso_deviation(self) -> float:
        """Return the latest frame torso angular deviation from baseline."""
        return self._current_torso_deviation

    @property
    def max_torso_dev_in_rep(self) -> float:
        """Return the maximum torso angular deviation recorded in the current rep."""
        return self._max_torso_dev_in_rep

    @property
    def current_knee_valgus_deviation(self) -> float:
        """Return the latest frame knee valgus angular deviation."""
        return self._current_knee_valgus_dev

    @property
    def max_knee_valgus_deviation_in_rep(self) -> float:
        """Return the maximum knee valgus angular deviation recorded in the current rep."""
        return self._max_knee_valgus_dev_in_rep

    @property
    def concentric_duration(self) -> float:
        """Return duration in seconds of ascending/lifting phase for latest rep."""
        return self._concentric_duration

    @property
    def peak_duration(self) -> float:
        """Return duration in seconds of bottom peak depth hold for latest rep."""
        return self._peak_duration

    @property
    def eccentric_duration(self) -> float:
        """Return duration in seconds of descending/lowering phase for latest rep."""
        return self._eccentric_duration

    @property
    def current_phase_duration(self) -> float:
        """Return elapsed duration in seconds within the active movement phase."""
        return self._current_phase_duration

    @property
    def live_tempo_status(self) -> str:
        """Return active phase pacing status string ('ON_PACE', 'TOO_FAST', 'TOO_SLOW')."""
        return (
            self._live_tempo_status.value
            if isinstance(self._live_tempo_status, TempoStatus)
            else str(self._live_tempo_status)
        )

    @property
    def live_tempo_feedback(self) -> Optional[str]:
        """Return live coaching pace cue for current phase."""
        return self._live_tempo_feedback

    @property
    def min_hip_angle_in_rep(self) -> Optional[float]:
        """Return the minimum hip angle observed in the current rep."""
        return self._min_hip_angle_in_rep

    @property
    def rep_start_hip_y(self) -> Optional[float]:
        """Return the hip vertical coordinate anchored at rep start."""
        return self._rep_start_hip_y

    @property
    def max_hip_y_in_rep(self) -> Optional[float]:
        """Return the deepest vertical hip coordinate recorded during the current rep."""
        return self._max_hip_y_in_rep

    @property
    def last_validation_context(self) -> Optional[RepValidationContext]:
        """Return the RepValidationContext evaluated for the latest rep."""
        return self._last_validation_context

    def discard_in_progress_rep(self) -> None:
        """Discard any uncompleted repetition cycle (e.g. upon session pause or dropout)."""
        if self._state != SquatState.STANDING:
            self._state = SquatState.STANDING
            self._frames_in_current_rep = 0
            self._contraction_counter = 0
            self._min_angle_in_rep = 180.0
            self._rep_start_hip_y = None
            self._max_hip_y_in_rep = None
            self._rep_start_knee_pos = None
            self._current_knee_valgus_dev = 0.0
            self._max_knee_valgus_dev_in_rep = 0.0
            self._min_hip_angle_in_rep = None
            self._current_torso_deviation = 0.0
            self._max_torso_dev_in_rep = 0.0

            # Reset timing state
            self._concentric_start_time = None
            self._concentric_duration = 0.0
            self._peak_start_time = None
            self._peak_duration = 0.0
            self._eccentric_start_time = None
            self._eccentric_duration = 0.0
            self._contraction_start_time = None
            self._current_phase_duration = 0.0
            self._live_tempo_status = TempoStatus.ON_PACE
            self._live_tempo_feedback = None
            self._velocity_ema = 0.0
            self._negative_velocity_frames = 0
            self._positive_velocity_frames = 0
            self._velocity_near_zero_frames = 0
            self._min_angle_before_release = None

    def reset(self, initial_state: SquatState = SquatState.STANDING) -> None:
        """Reset state machine counts and phase to initial values."""
        self._state = initial_state
        self._rep_count = 0
        self._last_valid_angle = None
        self._frames_in_current_rep = 0
        self._contraction_counter = 0
        self._missing_frames_counter = 0
        self._has_confirmed_extension = False
        self._min_angle_in_rep = 180.0
        self._rep_start_angle = 180.0
        self._rep_start_time = 0.0
        self._last_rep_result = None
        self._last_validation_context = None
        self._last_standing_hip_y = None
        self._rep_start_hip_y = None
        self._max_hip_y_in_rep = None
        self._last_standing_knee_pos = None
        self._rep_start_knee_pos = None
        self._current_knee_valgus_dev = 0.0
        self._max_knee_valgus_dev_in_rep = 0.0
        self._min_hip_angle_in_rep = None
        self._baseline_torso_angle = None
        self._current_torso_deviation = 0.0
        self._max_torso_dev_in_rep = 0.0

        # Reset timing & tempo telemetry
        self._phase_start_time = 0.0
        self._concentric_start_time = None
        self._concentric_duration = 0.0
        self._peak_start_time = None
        self._peak_duration = 0.0
        self._eccentric_start_time = None
        self._eccentric_duration = 0.0
        self._contraction_start_time = None
        self._last_seen_timestamp = None
        self._current_phase_duration = 0.0
        self._live_tempo_status = TempoStatus.ON_PACE
        self._live_tempo_feedback = None
        self._velocity_ema = 0.0
        self._negative_velocity_frames = 0
        self._positive_velocity_frames = 0
        self._velocity_near_zero_frames = 0
        self._min_angle_before_release = None
        self._prev_angle = None
        self._prev_timestamp = None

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
    ) -> Tuple[SquatState, int, bool]:
        """Update the state machine with a new knee angle observation.

        Args:
            knee_angle: Measured knee angle in degrees (or None if landmark tracking was lost).
            timestamp_sec: Frame timestamp in seconds for duration measurement.
            hip_angle: Measured hip angle in degrees.
            hip_pos: Normalized (x, y) coordinates of the hip joint.
            torso_angle: Orientation angle of torso relative to vertical.
            knee_pos: Normalized (x, y) coordinates of the knee joint.
            ankle_pos: Normalized (x, y) coordinates of the ankle joint.
            body_scale: Optional user proportions scale factor relative to nominal size.

        Returns:
            Tuple[SquatState, int, bool]:
                - current_state: Active SquatState after transition.
                - rep_count: Cumulative completed repetitions.
                - rep_completed: True only on the exact frame a valid rep finishes.
        """
        angle = knee_angle
        t = self.thresholds

        # When timestamps are omitted or repeated, advance a nominal frame step
        if self._prev_timestamp is not None:
            if timestamp_sec <= self._prev_timestamp:
                timestamp_sec = self._prev_timestamp + (1.0 / 30.0)
        elif timestamp_sec < 0.0:
            timestamp_sec = 0.0

        if angle is None and self._last_seen_timestamp is not None and timestamp_sec <= self._last_seen_timestamp:
            timestamp_sec = self._last_seen_timestamp + (1.0 / 30.0)

        # 0. Compute velocity and hysteresis state before phase transitions
        if angle is not None:
            dt = 0.0
            vel = 0.0
            if self._prev_angle is not None:
                if self._prev_timestamp is not None and timestamp_sec > self._prev_timestamp:
                    dt = timestamp_sec - self._prev_timestamp
                else:
                    dt = 1.0 / 30.0
                if dt > 0.0:
                    vel = (angle - self._prev_angle) / dt
                    self._velocity_ema = 0.6 * vel + 0.4 * self._velocity_ema
                else:
                    self._velocity_ema = 0.0
            else:
                self._velocity_ema = 0.0

            if abs(self._velocity_ema) <= t.velocity_threshold_deg_per_sec:
                self._velocity_near_zero_frames += 1
                self._negative_velocity_frames = 0
                self._positive_velocity_frames = 0
            elif self._velocity_ema < -t.velocity_threshold_deg_per_sec:
                self._negative_velocity_frames += 1
                self._positive_velocity_frames = 0
                self._velocity_near_zero_frames = 0
            elif self._velocity_ema > t.velocity_threshold_deg_per_sec:
                self._positive_velocity_frames += 1
                self._negative_velocity_frames = 0
                self._velocity_near_zero_frames = 0

            _at_rest_now = (
                (angle >= t.phase_boundary_angles.rest)
                if (t.working_phase_direction == WorkingPhaseDirection.ANGLE_DECREASING)
                else (angle <= t.phase_boundary_angles.rest)
            )
            if self._state == SquatState.STANDING and _at_rest_now:
                self._negative_velocity_frames = 0
                self._positive_velocity_frames = 0
                self._velocity_near_zero_frames = 0

        # Cache baseline standing posture when at rest
        _rest_thresh = t.phase_boundary_angles.rest
        _is_dec = (t.working_phase_direction == WorkingPhaseDirection.ANGLE_DECREASING)
        _at_rest = angle is None or ((angle >= _rest_thresh) if _is_dec else (angle <= _rest_thresh))
        if self._state == SquatState.STANDING and _at_rest:
            if hip_pos is not None:
                self._last_standing_hip_y = hip_pos[1]
            if knee_pos is not None:
                self._last_standing_knee_pos = knee_pos

        # 1. Update multi-signal tracking telemetry
        if torso_angle is not None:
            if self._baseline_torso_angle is not None:
                base_torso = self._baseline_torso_angle
            else:
                if torso_angle <= 30.0:
                    self._baseline_torso_angle = torso_angle
                base_torso = torso_angle if self._baseline_torso_angle is None else self._baseline_torso_angle

            self._current_torso_deviation = abs(torso_angle - base_torso)
            if self._state != SquatState.STANDING:
                self._max_torso_dev_in_rep = max(
                    self._max_torso_dev_in_rep, self._current_torso_deviation
                )

        if hip_pos is not None:
            hy = hip_pos[1]
            if self._state != SquatState.STANDING:
                if self._rep_start_hip_y is None:
                    self._rep_start_hip_y = hy
                    self._max_hip_y_in_rep = hy
                else:
                    self._max_hip_y_in_rep = max(
                        self._max_hip_y_in_rep if self._max_hip_y_in_rep is not None else hy,
                        hy,
                    )

        if knee_pos is not None:
            if self._state != SquatState.STANDING and self._rep_start_knee_pos is None:
                self._rep_start_knee_pos = knee_pos

            self._current_knee_valgus_dev = _calculate_knee_valgus_deviation(
                hip_pos=hip_pos,
                knee_pos=knee_pos,
                ankle_pos=ankle_pos,
                rep_start_knee_pos=self._rep_start_knee_pos,
            )
            if self._state != SquatState.STANDING:
                self._max_knee_valgus_dev_in_rep = max(
                    self._max_knee_valgus_dev_in_rep, self._current_knee_valgus_dev
                )

        # 2. Handle missing landmark tracking
        if angle is None:
            if self._last_seen_timestamp is not None:
                timestamp_sec = self._last_seen_timestamp + (1.0 / 30.0)
            elif timestamp_sec <= 0.0:
                timestamp_sec = 0.0

            self._missing_frames_counter += 1
            last_seen = self._last_seen_timestamp
            elapsed_missing = 0.0 if last_seen is None else max(0.0, timestamp_sec - last_seen)
            tracking_lost = (
                self._missing_frames_counter >= t.max_missing_frames
                or (last_seen is not None and elapsed_missing >= t.max_missing_duration_sec)
            )

            if tracking_lost:
                self.discard_in_progress_rep()
                self._has_confirmed_extension = False
                self._missing_frames_counter = 0
                self._last_seen_timestamp = timestamp_sec
                self._state = SquatState.STANDING
            else:
                self._last_seen_timestamp = timestamp_sec
            return self._state, self._rep_count, False

        self._missing_frames_counter = 0
        self._last_seen_timestamp = timestamp_sec
        self._last_valid_angle = angle
        rep_completed_this_frame = False

        # Track live elapsed duration in current movement phase
        if self._phase_start_time > 0.0 and timestamp_sec >= self._phase_start_time:
            self._current_phase_duration = timestamp_sec - self._phase_start_time
        else:
            self._current_phase_duration = 0.0

        # Evaluate live tempo feedback for current phase
        target_tempo = t.tempo_target or TempoTarget()
        tempo_phase_name = "STANDING"
        if self._state == SquatState.DESCENDING:
            tempo_phase_name = "ECCENTRIC"
        elif self._state == SquatState.BOTTOM:
            tempo_phase_name = "PEAK"
        elif self._state == SquatState.ASCENDING:
            tempo_phase_name = "CONCENTRIC"

        self._live_tempo_status, self._live_tempo_feedback = evaluate_phase_cadence(
            tempo_phase_name, self._current_phase_duration, target_tempo
        )

        # 3. Check for baseline upright standing confirmation
        if not self._has_confirmed_extension:
            b = t.phase_boundary_angles
            is_decreasing = (t.working_phase_direction == WorkingPhaseDirection.ANGLE_DECREASING)
            req_ext = b.rest
            if (angle >= req_ext) if is_decreasing else (angle <= req_ext):
                self._has_confirmed_extension = True
                self._state = SquatState.STANDING
                self._phase_start_time = timestamp_sec
            else:
                self._state = SquatState.STANDING
                return self._state, self._rep_count, False

        # 4. Track excursion & minimum angle during rep
        if self._state != SquatState.STANDING:
            self._frames_in_current_rep += 1
            self._min_angle_in_rep = min(self._min_angle_in_rep, angle)
            if hip_angle is not None:
                if self._min_hip_angle_in_rep is None:
                    self._min_hip_angle_in_rep = hip_angle
                else:
                    self._min_hip_angle_in_rep = min(self._min_hip_angle_in_rep, hip_angle)

        # 5. State Transitions with hysteresis + directional velocity gating
        b = t.phase_boundary_angles
        is_decreasing = (t.working_phase_direction == WorkingPhaseDirection.ANGLE_DECREASING)

        if self._state == SquatState.STANDING:
            has_started_squat = (
                (angle < b.entering_movement and self._negative_velocity_frames >= 1)
                if is_decreasing
                else (angle > b.entering_movement and self._positive_velocity_frames >= 1)
            )
            if has_started_squat:
                self._state = SquatState.DESCENDING
                self._frames_in_current_rep = 1
                self._min_angle_in_rep = angle
                self._min_hip_angle_in_rep = hip_angle
                self._rep_start_angle = angle
                self._rep_start_time = timestamp_sec
                self._phase_start_time = timestamp_sec
                self._eccentric_start_time = timestamp_sec
                self._eccentric_duration = 0.0
                self._peak_start_time = None
                self._peak_duration = 0.0
                self._concentric_start_time = None
                self._concentric_duration = 0.0
                self._contraction_counter = 0
                self._contraction_start_time = None
                self._current_phase_duration = 0.0
                self._min_angle_before_release = angle

                # Anchor 2D starting positions
                if self._last_standing_hip_y is not None:
                    self._rep_start_hip_y = self._last_standing_hip_y
                elif hip_pos is not None:
                    self._rep_start_hip_y = hip_pos[1]
                else:
                    self._rep_start_hip_y = None

                self._max_hip_y_in_rep = self._rep_start_hip_y

                if self._last_standing_knee_pos is not None:
                    self._rep_start_knee_pos = self._last_standing_knee_pos
                elif knee_pos is not None:
                    self._rep_start_knee_pos = knee_pos
                else:
                    self._rep_start_knee_pos = None

                self._max_knee_valgus_dev_in_rep = self._current_knee_valgus_dev
                self._max_torso_dev_in_rep = self._current_torso_deviation
            else:
                self._contraction_counter = 0
                self._contraction_start_time = None

        elif self._state == SquatState.DESCENDING:
            min_angle_before_release = self._min_angle_in_rep if self._min_angle_in_rep != 180.0 else angle
            at_peak = (angle <= b.peak) if is_decreasing else (angle >= b.peak)
            returned_to_rest = (angle >= b.rest) if is_decreasing else (angle <= b.rest)
            if at_peak:
                if self._contraction_start_time is None:
                    self._contraction_start_time = timestamp_sec
                self._contraction_counter += 1

                hold_elapsed = 0.0
                if self._contraction_start_time is not None:
                    hold_elapsed = max(0.0, timestamp_sec - self._contraction_start_time)

                hold_confirmed = (
                    self._contraction_counter >= t.min_contraction_frames
                    or (
                        timestamp_sec > self._rep_start_time
                        and t.min_contraction_hold_sec > 0.0
                        and hold_elapsed >= t.min_contraction_hold_sec
                    )
                )

                if hold_confirmed:
                    self._state = SquatState.BOTTOM
                    self._eccentric_duration = max(
                        0.0,
                        timestamp_sec
                        - (self._eccentric_start_time if self._eccentric_start_time is not None else timestamp_sec),
                    )
                    self._phase_start_time = timestamp_sec
                    if self._peak_start_time is None:
                        self._peak_start_time = timestamp_sec
                    self._contraction_counter = 0
                    self._contraction_start_time = None
                    self._current_phase_duration = 0.0
                    self._min_angle_before_release = min_angle_before_release
                    self._negative_velocity_frames = 0
                    self._positive_velocity_frames = 0
                    self._velocity_near_zero_frames = 0
            elif returned_to_rest:
                # Aborted partial squat: returned to standing without reaching peak depth
                self.discard_in_progress_rep()
            else:
                self._contraction_counter = 0
                self._contraction_start_time = None

        elif self._state == SquatState.BOTTOM:
            at_peak = (angle <= b.peak) if is_decreasing else (angle >= b.peak)
            if at_peak and self._peak_start_time is not None:
                self._peak_duration = max(
                    self._peak_duration,
                    timestamp_sec - self._peak_start_time,
                )

            release_trigger_angle = b.leaving_peak
            if is_decreasing:
                release_rise = angle - (self._min_angle_in_rep if self._min_angle_in_rep != 180.0 else angle)
                release_ready = (
                    (
                        angle >= release_trigger_angle
                        and (
                            self._positive_velocity_frames >= 1
                            or self._velocity_ema > t.release_velocity_threshold_deg_per_sec
                        )
                        and release_rise >= max(t.min_release_rise_deg, 6.0)
                    )
                    or (angle >= b.rest)
                )
            else:
                release_drop = (self._min_angle_in_rep if self._min_angle_in_rep != 0.0 else angle) - angle
                release_ready = (
                    (
                        angle <= release_trigger_angle
                        and (
                            self._negative_velocity_frames >= 1
                            or self._velocity_ema < -t.release_velocity_threshold_deg_per_sec
                        )
                        and release_drop >= max(t.min_release_rise_deg, 6.0)
                    )
                    or (angle <= b.rest)
                )

            if release_ready:
                self._state = SquatState.ASCENDING
                self._phase_start_time = timestamp_sec
                if self._peak_start_time is not None and self._peak_duration > 0.0:
                    self._concentric_start_time = self._peak_start_time + self._peak_duration
                else:
                    self._peak_duration = max(
                        0.0,
                        timestamp_sec - (
                            self._peak_start_time if self._peak_start_time is not None else self._phase_start_time
                        ),
                    )
                    self._concentric_start_time = timestamp_sec
                self._contraction_counter = 0
                self._contraction_start_time = None
                self._current_phase_duration = 0.0

                # If the user already moved back through the standing threshold in the same update
                passed_rest = (angle >= b.rest) if is_decreasing else (angle <= b.rest)
                if passed_rest:
                    self._concentric_duration = max(
                        0.0,
                        timestamp_sec - self._concentric_start_time,
                    )
                    rep_duration = max(0.0, timestamp_sec - self._rep_start_time)
                    duration_ok = (
                        rep_duration >= t.min_rep_duration_sec
                        or self._frames_in_current_rep >= t.min_rep_frames
                    )
                    peak_reached = (self._min_angle_in_rep <= b.peak) if is_decreasing else (self._min_angle_in_rep >= b.peak)
                    if peak_reached and duration_ok:
                        scale_factor = body_scale if (body_scale is not None and body_scale > 0.0) else 1.0
                        val_ctx = RepValidationContext(
                            start_hip_y=self._rep_start_hip_y,
                            max_hip_y=self._max_hip_y_in_rep,
                            min_knee_angle=self._min_angle_in_rep,
                            min_hip_angle=self._min_hip_angle_in_rep,
                            max_torso_angle=self._max_torso_dev_in_rep,
                            max_knee_valgus_dev=self._max_knee_valgus_dev_in_rep,
                            scale_factor=scale_factor,
                        )
                        self._last_validation_context = val_ctx
                        if t.validity_rule is not None:
                            is_genuine_squat, rejection_faults = t.validity_rule(val_ctx, t)
                        else:
                            is_genuine_squat, rejection_faults = True, []

                        self._state = SquatState.STANDING
                        self._phase_start_time = timestamp_sec
                        self._frames_in_current_rep = 0
                        self._contraction_counter = 0
                        self._contraction_start_time = None
                        self._min_angle_in_rep = 180.0
                        self._current_torso_deviation = 0.0
                        self._max_torso_dev_in_rep = 0.0
                        self._rep_start_hip_y = None
                        self._max_hip_y_in_rep = None
                        self._rep_start_knee_pos = None
                        self._current_knee_valgus_dev = 0.0
                        self._max_knee_valgus_dev_in_rep = 0.0
                        self._min_hip_angle_in_rep = None
                        self._velocity_ema = 0.0
                        self._negative_velocity_frames = 0
                        self._positive_velocity_frames = 0
                        self._velocity_near_zero_frames = 0
                        self._min_angle_before_release = None

                        if is_genuine_squat:
                            self._rep_count += 1
                            rep_completed_this_frame = True
                            quality_faults: List[str] = []
                            full_rom = peak_reached
                            if not full_rom:
                                quality_faults.append("INCOMPLETE_ROM")
                            self._last_rep_result = RepResult(
                                rep_number=self._rep_count,
                                arm="bilateral",
                                start_time=self._rep_start_time,
                                end_time=timestamp_sec,
                                duration=rep_duration,
                                start_angle=self._rep_start_angle,
                                minimum_angle=self._min_angle_in_rep,
                                final_angle=angle,
                                range_of_motion=max(0.0, self._rep_start_angle - self._min_angle_in_rep),
                                full_rom_achieved=full_rom,
                                detected_faults=quality_faults,
                                quality_status="VALID",
                                counted=True,
                                quality="GOOD" if not quality_faults else "BAD",
                                quality_faults=quality_faults,
                                concentric_duration=self._concentric_duration,
                                peak_duration=self._peak_duration,
                                eccentric_duration=self._eccentric_duration,
                                tempo_status=TempoStatus.ON_PACE.value,
                                tempo_advisories=[],
                            )
                        else:
                            self._last_rep_result = RepResult(
                                rep_number=self._rep_count,
                                arm="bilateral",
                                start_time=self._rep_start_time,
                                end_time=timestamp_sec,
                                duration=rep_duration,
                                start_angle=self._rep_start_angle,
                                minimum_angle=self._min_angle_in_rep,
                                final_angle=angle,
                                range_of_motion=max(0.0, self._rep_start_angle - self._min_angle_in_rep),
                                full_rom_achieved=False,
                                detected_faults=rejection_faults,
                                quality_status="REJECTED",
                                counted=False,
                                quality="BAD",
                                quality_faults=rejection_faults,
                                concentric_duration=self._concentric_duration,
                                peak_duration=self._peak_duration,
                                eccentric_duration=self._eccentric_duration,
                                tempo_status=TempoStatus.ON_PACE.value,
                                tempo_advisories=[],
                            )
                        self._prev_angle = angle
                        self._prev_timestamp = timestamp_sec
                        return self._state, self._rep_count, rep_completed_this_frame

        elif self._state == SquatState.ASCENDING:
            extension_recovered = (
                (angle >= b.rest and self._positive_velocity_frames >= 1)
                if is_decreasing
                else (angle <= b.rest and self._negative_velocity_frames >= 1)
            )
            if extension_recovered:
                self._concentric_duration = max(
                    0.0,
                    timestamp_sec
                    - (self._concentric_start_time if self._concentric_start_time is not None else self._phase_start_time),
                )
                rep_duration = max(0.0, timestamp_sec - self._rep_start_time)

                # Full cycle completion check:
                # Must have reached peak squat depth and satisfied minimum duration
                duration_ok = (
                    rep_duration >= t.min_rep_duration_sec
                    or self._frames_in_current_rep >= t.min_rep_frames
                )
                peak_reached = (self._min_angle_in_rep <= b.peak) if is_decreasing else (self._min_angle_in_rep >= b.peak)

                if peak_reached and duration_ok:
                    scale_factor = body_scale if (body_scale is not None and body_scale > 0.0) else 1.0

                    # -------------------------------------------------------------
                    # STAGE 1: Genuine Repetition Detection Gate
                    # Answers: Did a genuine squat repetition cycle occur?
                    # -------------------------------------------------------------
                    val_ctx = RepValidationContext(
                        start_hip_y=self._rep_start_hip_y,
                        max_hip_y=self._max_hip_y_in_rep,
                        min_knee_angle=self._min_angle_in_rep,
                        min_hip_angle=self._min_hip_angle_in_rep,
                        max_torso_angle=self._max_torso_dev_in_rep,
                        max_knee_valgus_dev=self._max_knee_valgus_dev_in_rep,
                        scale_factor=scale_factor,
                    )
                    self._last_validation_context = val_ctx
                    if t.validity_rule is not None:
                        is_genuine_squat, rejection_faults = t.validity_rule(val_ctx, t)
                    else:
                        is_genuine_squat, rejection_faults = True, []

                    # Evaluate tempo adherence (cadence analytics)
                    rep_tempo_status, tempo_advisories = evaluate_rep_tempo(
                        concentric_duration=self._concentric_duration,
                        peak_duration=self._peak_duration,
                        eccentric_duration=self._eccentric_duration,
                        target=t.tempo_target or TempoTarget(),
                        total_rep_duration=rep_duration,
                    )

                    self._state = SquatState.STANDING
                    self._phase_start_time = timestamp_sec
                    self._velocity_ema = 0.0
                    self._negative_velocity_frames = 0
                    self._positive_velocity_frames = 0
                    self._velocity_near_zero_frames = 0
                    self._min_angle_before_release = None

                    if is_genuine_squat:
                        # ---------------------------------------------------------
                        # COUNT THE REPETITION!
                        # ---------------------------------------------------------
                        self._rep_count += 1
                        rep_completed_this_frame = True

                        # ---------------------------------------------------------
                        # STAGE 2: Repetition Quality Evaluation
                        # Answers: How well was the repetition performed?
                        # ---------------------------------------------------------
                        quality_faults: List[str] = []

                        if t.enable_movement_gate:
                            # Form Check A: Knee valgus
                            if self._max_knee_valgus_dev_in_rep > t.max_knee_valgus_deviation_deg:
                                quality_faults.append(
                                    f"EXCESSIVE_KNEE_VALGUS ({self._max_knee_valgus_dev_in_rep:.1f}deg > {t.max_knee_valgus_deviation_deg:.1f}deg)"
                                )

                            # Form Check B: Torso lean
                            if self._max_torso_dev_in_rep > t.max_torso_deviation_deg:
                                quality_faults.append(
                                    f"EXCESSIVE_TORSO_LEAN ({self._max_torso_dev_in_rep:.1f}deg > {t.max_torso_deviation_deg:.1f}deg)"
                                )

                        # Form Check C: Full ROM check
                        full_rom = (self._min_angle_in_rep <= b.peak) if is_decreasing else (self._min_angle_in_rep >= b.peak)
                        if not full_rom:
                            quality_faults.append("INCOMPLETE_ROM")

                        if rep_tempo_status != TempoStatus.ON_PACE:
                            quality_faults.extend(
                                advisory for advisory in tempo_advisories if advisory not in quality_faults
                            )
                        rep_quality = "GOOD" if len(quality_faults) == 0 else "BAD"

                        self._last_rep_result = RepResult(
                            rep_number=self._rep_count,
                            arm="bilateral",
                            start_time=self._rep_start_time,
                            end_time=timestamp_sec,
                            duration=rep_duration,
                            start_angle=self._rep_start_angle,
                            minimum_angle=self._min_angle_in_rep,
                            final_angle=angle,
                            range_of_motion=max(0.0, self._rep_start_angle - self._min_angle_in_rep),
                            full_rom_achieved=full_rom,
                            detected_faults=quality_faults,
                            quality_status="VALID",
                            counted=True,
                            quality=rep_quality,
                            quality_faults=quality_faults,
                            concentric_duration=self._concentric_duration,
                            peak_duration=self._peak_duration,
                            eccentric_duration=self._eccentric_duration,
                            tempo_status=rep_tempo_status.value,
                            tempo_advisories=tempo_advisories,
                        )
                    else:
                        if rep_tempo_status != TempoStatus.ON_PACE:
                            rejection_faults.extend(
                                advisory for advisory in tempo_advisories if advisory not in rejection_faults
                            )
                        self._last_rep_result = RepResult(
                            rep_number=self._rep_count,
                            arm="bilateral",
                            start_time=self._rep_start_time,
                            end_time=timestamp_sec,
                            duration=rep_duration,
                            start_angle=self._rep_start_angle,
                            minimum_angle=self._min_angle_in_rep,
                            final_angle=angle,
                            range_of_motion=max(0.0, self._rep_start_angle - self._min_angle_in_rep),
                            full_rom_achieved=False,
                            detected_faults=rejection_faults,
                            quality_status="REJECTED",
                            counted=False,
                            quality="BAD",
                            quality_faults=rejection_faults,
                            concentric_duration=self._concentric_duration,
                            peak_duration=self._peak_duration,
                            eccentric_duration=self._eccentric_duration,
                            tempo_status=rep_tempo_status.value,
                            tempo_advisories=tempo_advisories,
                        )
                else:
                    self._state = SquatState.STANDING
                    self._phase_start_time = timestamp_sec

                self._frames_in_current_rep = 0
                self._contraction_counter = 0
                self._contraction_start_time = None
                self._min_angle_in_rep = 180.0
                self._current_torso_deviation = 0.0
                self._max_torso_dev_in_rep = 0.0
                self._rep_start_hip_y = None
                self._max_hip_y_in_rep = None
                self._rep_start_knee_pos = None
                self._current_knee_valgus_dev = 0.0
                self._max_knee_valgus_dev_in_rep = 0.0
                self._min_hip_angle_in_rep = None
                self._velocity_ema = 0.0
                self._negative_velocity_frames = 0
                self._positive_velocity_frames = 0
                self._velocity_near_zero_frames = 0
                self._min_angle_before_release = None

            elif (angle <= b.peak) if is_decreasing else (angle >= b.peak):
                # Re-descending before reaching standing
                self._state = SquatState.BOTTOM
                self._phase_start_time = timestamp_sec
                self._peak_start_time = timestamp_sec
                self._contraction_counter = 0
                self._contraction_start_time = None

        self._prev_angle = angle
        self._prev_timestamp = timestamp_sec
        return self._state, self._rep_count, rep_completed_this_frame
