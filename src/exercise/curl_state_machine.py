"""Bicep curl finite state machine and repetition counter.

Consumes generic joint angles and tracks movement phases with hysteresis thresholds,
range-of-motion validation, baseline extension requirement, and temporal debouncing
for robust real-world repetition counting without false positives.

Also contains WaveRepDetector — a peak/valley detector that counts reps by watching
the *shape* of the angle curve (does the arm go down, hit a minimum, then come back up?)
instead of requiring the arm to pass through rigid angle gates. Enabled via
``CurlThresholds.use_wave_detector = True``.
"""

import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, List, Optional, Tuple

from .config import (
    MinPhaseDurations,
    PhaseBoundaryAngles,
    RepValidationContext,
    RepValidityRule,
    WorkingPhaseDirection,
    WristRisesValidityRule,
)
from .rep_result import RepResult
from .tempo import TempoStatus, TempoTarget, evaluate_phase_cadence, evaluate_rep_tempo


# ---------------------------------------------------------------------------
# Wave-Based Rep Detector
# ---------------------------------------------------------------------------

class _WavePhase(str, Enum):
    """Internal phase for the wave-based rep detector."""
    RESTING  = "RESTING"   # Arm near starting/extended position
    CURLING  = "CURLING"   # Angle is actively decreasing (arm going up)
    PEAKING  = "PEAKING"   # Angle near minimum; confirming the curl peak
    RETURNING = "RETURNING" # Angle rising back toward rest; waiting for confirm


class WaveRepDetector:
    """Counts bicep-curl reps using angular velocity zero-crossings and relative excursion.

    The detector now evaluates the kinematic shape of the signal instead of
    relying only on a rigid absolute angle gate. It still preserves the legacy
    "peak_angle_threshold" as a sanity check for compatibility, but the primary
    detection signal is: significant flexion excursion plus sustained negative-to-
    positive angular velocity turnaround.
    """

    def __init__(
        self,
        min_drop_deg: float = 30.0,
        peak_angle_threshold: float = 80.0,
        confirm_rise_deg: float = 15.0,
        min_rep_duration_sec: float = 0.50,
        rest_angle_threshold: float = 120.0,
        noise_buffer: int = 2,
        min_prominence_deg: float = 60.0,
        velocity_deadband_deg_per_sec: float = 15.0,
        velocity_ema_alpha: float = 0.5,
    ) -> None:
        """Initialise the wave-based rep detector.

        Args:
            min_drop_deg: Needed excursion below the local high before CURLING starts.
            peak_angle_threshold: Legacy sanity threshold; a true minimum should usually
                fall below this, but a relaxed relative-excursion path can still count
                if the motion is strong and the velocity turns around cleanly.
            confirm_rise_deg: Minimum rise after the minimum before the rep is confirmed.
            min_rep_duration_sec: Minimum total duration for a valid repetition.
            rest_angle_threshold: Angle above which the arm is considered at rest.
            noise_buffer: Number of rising frames needed before the peak is trusted.
            min_prominence_deg: Minimum flexion excursion from the start baseline to count.
            velocity_deadband_deg_per_sec: Velocity magnitude below this is treated as a pause.
            velocity_ema_alpha: Smoothing factor for angular velocity.
        """
        self.min_drop_deg = min_drop_deg
        self.peak_angle_threshold = peak_angle_threshold
        self.confirm_rise_deg = confirm_rise_deg
        self.min_rep_duration_sec = min_rep_duration_sec
        self.rest_angle_threshold = rest_angle_threshold
        self.noise_buffer = noise_buffer
        self.min_prominence_deg = min_prominence_deg
        self.velocity_deadband_deg_per_sec = velocity_deadband_deg_per_sec
        self.velocity_ema_alpha = velocity_ema_alpha

        self._phase: _WavePhase = _WavePhase.RESTING
        self._local_high: float = 180.0        # Angle at top of most recent rest
        self._local_high_time: float = 0.0     # Timestamp when local_high occurred
        self._local_min: float = 180.0         # Lowest angle seen in current curl
        self._min_angle_time: float = 0.0      # Timestamp when local_min occurred
        self._curl_start_time: float = 0.0     # Timestamp when CURLING began
        self._rep_start_angle: float = 180.0   # Angle recorded at CURLING start
        self._peak_confirmed: bool = False     # Valid peak / turnaround confirmed
        self._rise_counter: int = 0            # Consecutive rising frames after peak
        self._waiting_for_rest: bool = False   # Require extension before arming next wave
        self._prev_angle: Optional[float] = None
        self._prev_time: Optional[float] = None
        self._velocity_ema: float = 0.0
        self._turnaround_time: Optional[float] = None
        self._rep_count: int = 0

        # Stats for the most recently detected rep (passed to RepResult builder)
        self.last_rep_min_angle: float = 180.0
        self.last_rep_start_time: float = 0.0
        self.last_rep_end_time: float = 0.0
        self.last_rep_start_angle: float = 180.0

        # Per-rep phase durations populated on every confirmed rep
        self.last_rep_concentric_duration: float = 0.0
        self.last_rep_peak_duration: float = 0.0
        self.last_rep_eccentric_duration: float = 0.0

        # Internal timing anchors (reset at start of each curl cycle)
        self._hold_start_time: float = 0.0   # Timestamp when arm entered peak squeeze
        self._hold_end_time: float = 0.0     # Timestamp when arm began uncurling

    @property
    def rep_count(self) -> int:
        """Total confirmed reps."""
        return self._rep_count

    @property
    def phase(self) -> _WavePhase:
        """Current internal detection phase."""
        return self._phase

    def update(self, angle: Optional[float], timestamp_sec: float) -> bool:
        """Feed one frame's smoothed elbow angle and return True if a rep was just confirmed."""
        if angle is None:
            return False

        dt = 0.0
        velocity = 0.0
        if self._prev_angle is not None and self._prev_time is not None and timestamp_sec > self._prev_time:
            dt = timestamp_sec - self._prev_time
            velocity = (angle - self._prev_angle) / dt
            self._velocity_ema = (
                self.velocity_ema_alpha * velocity + (1.0 - self.velocity_ema_alpha) * self._velocity_ema
            )
        else:
            self._velocity_ema = 0.0

        rep_fired = False

        if self._phase == _WavePhase.RESTING:
            if angle >= self.rest_angle_threshold:
                if self._waiting_for_rest or self._local_high == 180.0:
                    self._local_high = angle
                    self._local_high_time = timestamp_sec
                    self._waiting_for_rest = False
                elif angle >= self._local_high:
                    self._local_high = angle
                    self._local_high_time = timestamp_sec
                elif (self._local_high - angle) <= 3.0:
                    self._local_high_time = timestamp_sec

            excursion = self._local_high - angle
            if (
                not self._waiting_for_rest
                and excursion >= self.min_drop_deg
                and self._velocity_ema <= -self.velocity_deadband_deg_per_sec
            ):
                self._phase = _WavePhase.CURLING
                self._local_min = angle
                self._min_angle_time = timestamp_sec
                self._curl_start_time = self._local_high_time if self._local_high_time > 0.0 else timestamp_sec
                self._rep_start_angle = self._local_high
                self._peak_confirmed = False
                self._turnaround_time = None
                self._hold_start_time = timestamp_sec
                self._hold_end_time = 0.0
                self._rise_counter = 0

        elif self._phase == _WavePhase.CURLING:
            if angle <= self._local_min:
                self._local_min = angle
                self._min_angle_time = timestamp_sec
                self._peak_confirmed = (
                    angle <= self.peak_angle_threshold
                    or (self._local_high - self._local_min) >= self.min_prominence_deg
                )
                if self._peak_confirmed and self._hold_start_time == 0.0:
                    self._hold_start_time = timestamp_sec
                self._rise_counter = 0
            else:
                self._rise_counter += 1

            if self._velocity_ema >= 0.0 and self._peak_confirmed and not self._turnaround_time:
                # Zero-crossing from negative to positive indicates the turnaround point.
                self._turnaround_time = timestamp_sec
                self._hold_end_time = timestamp_sec
                self._phase = _WavePhase.RETURNING

            if angle >= self.rest_angle_threshold and not self._peak_confirmed:
                self._phase = _WavePhase.RESTING
                self._local_high = angle
                self._local_high_time = timestamp_sec

        elif self._phase == _WavePhase.RETURNING:
            if angle >= self.rest_angle_threshold:
                elapsed = timestamp_sec - self._curl_start_time
                completed_peak = self._peak_confirmed and self._turnaround_time is not None
                if completed_peak and elapsed >= self.min_rep_duration_sec:
                    t_peak = self._min_angle_time
                    concentric_dur = max(0.2, t_peak - self._curl_start_time)
                    t_hold_start = self._hold_start_time if self._hold_start_time > 0.0 else t_peak
                    t_hold_end = self._hold_end_time if self._hold_end_time >= t_hold_start else t_peak
                    peak_dur = max(0.1, t_hold_end - t_hold_start)
                    eccentric_dur = max(0.2, timestamp_sec - t_hold_end)

                    self._rep_count += 1
                    self.last_rep_min_angle = self._local_min
                    self.last_rep_start_time = self._curl_start_time
                    self.last_rep_end_time = timestamp_sec
                    self.last_rep_start_angle = self._rep_start_angle
                    self.last_rep_concentric_duration = concentric_dur
                    self.last_rep_peak_duration = peak_dur
                    self.last_rep_eccentric_duration = eccentric_dur
                    rep_fired = True

                self._phase = _WavePhase.RESTING
                self._local_high = angle
                self._local_high_time = timestamp_sec
                self._rise_counter = 0
                self._waiting_for_rest = False
                self._turnaround_time = None
            else:
                if angle < self._local_min:
                    self._local_min = angle
                    self._min_angle_time = timestamp_sec
                    self._peak_confirmed = (
                        angle <= self.peak_angle_threshold
                        or (self._local_high - self._local_min) >= self.min_prominence_deg
                    )

        self._prev_angle = angle
        self._prev_time = timestamp_sec
        return rep_fired

    def reset(self) -> None:
        """Reset detector state (call when session resets)."""
        self._phase = _WavePhase.RESTING
        self._local_high = 180.0
        self._local_high_time = 0.0
        self._local_min = 180.0
        self._min_angle_time = 0.0
        self._curl_start_time = 0.0
        self._rep_start_angle = 180.0
        self._peak_confirmed = False
        self._hold_start_time = 0.0
        self._hold_end_time = 0.0
        self._rise_counter = 0
        self._rest_counter = 0
        self._waiting_for_rest = False
        self._prev_angle = None
        self._prev_time = None
        self._velocity_ema = 0.0
        self._turnaround_time = None
        self._rep_count = 0
        self.last_rep_min_angle = 180.0
        self.last_rep_start_time = 0.0
        self.last_rep_end_time = 0.0
        self.last_rep_start_angle = 180.0
        self.last_rep_concentric_duration = 0.0
        self.last_rep_peak_duration = 0.0
        self.last_rep_eccentric_duration = 0.0

    def discard_in_progress(self) -> None:
        """Discard an in-progress rep without resetting the total rep count."""
        self._phase = _WavePhase.RESTING
        self._local_high = 180.0
        self._local_high_time = 0.0
        self._local_min = 180.0
        self._min_angle_time = 0.0
        self._curl_start_time = 0.0
        self._rep_start_angle = 180.0
        self._peak_confirmed = False
        self._hold_start_time = 0.0
        self._hold_end_time = 0.0
        self._rise_counter = 0
        self._rest_counter = 0
        self._waiting_for_rest = True
        self._prev_time = None
        self._velocity_ema = 0.0
        self._turnaround_time = None



class CurlState(str, Enum):
    """Phases of a bicep curl movement."""

    EXTENDED = "EXTENDED"      # Arm straight / extended at starting position
    CURLING = "CURLING"        # Arm actively flexing upward
    CONTRACTED = "CONTRACTED"  # Arm at peak flexion / top of curl
    UNCURLING = "UNCURLING"    # Arm lowering downward toward extension


class CurlThresholds:
    """Configurable hysteresis angle thresholds and temporal timing for bicep curl detection.

    Acts as the single source of truth for exercise thresholds while delegating angular
    boundaries and duration limits to the v2 PhaseBoundaryAngles and MinPhaseDurations structures.
    """

    def __init__(
        self,
        # 1. New v2 generic structures (optional)
        phase_boundary_angles: Optional[PhaseBoundaryAngles] = None,
        working_phase_direction: Optional[WorkingPhaseDirection] = None,
        min_phase_durations: Optional[MinPhaseDurations] = None,
        validity_rule: Optional[RepValidityRule] = None,
        # 2. Angle thresholds (degrees, for backward compatibility)
        extension_angle: Optional[float] = None,
        curling_angle: Optional[float] = None,
        contraction_angle: Optional[float] = None,
        uncurling_angle: Optional[float] = None,
        # 3. Velocity-aware hysteresis & release parameters
        velocity_threshold_deg_per_sec: float = 15.0,
        release_velocity_threshold_deg_per_sec: float = 25.0,
        phase_hysteresis_deg: float = 10.0,
        min_release_rise_deg: float = 6.0,
        # 4. Frame counts (for backward compatibility)
        min_rep_frames: Optional[int] = None,
        min_contraction_frames: Optional[int] = None,
        max_missing_frames: Optional[int] = None,
        # 5. Durations in seconds (for backward compatibility)
        min_rep_duration_sec: Optional[float] = None,
        min_contraction_hold_sec: Optional[float] = None,
        max_missing_duration_sec: Optional[float] = None,
        tempo_target: Optional[TempoTarget] = None,
        # 6. Quality evaluation thresholds
        max_upper_arm_deviation_deg: float = 25.0,
        max_torso_deviation_deg: float = 12.0,
        max_elbow_deviation: float = 0.09,
        max_elbow_deviation_3d: float = 0.14,
        max_wrist_lateral_deviation: float = 0.12,
        max_wrist_lateral_deviation_3d: float = 0.18,
        # 7. Core rep detection / movement gate parameters
        min_wrist_vertical_travel: float = 0.08,
        max_cross_body_lateral_deviation: float = 0.20,
        max_cross_body_lateral_deviation_3d: float = 0.20,
        min_wrist_shoulder_dist: float = 0.07,
        min_wrist_contra_shoulder_dist: float = 0.12,
        max_midline_crossing_ratio: float = 0.50,
        max_wild_swing_deviation_deg: float = 42.0,
        enable_movement_gate: bool = True,
        # 8. Wave-detector settings
        use_wave_detector: bool = False,
        wave_min_drop_deg: float = 30.0,
        wave_peak_angle: float = 80.0,
        wave_confirm_rise_deg: float = 15.0,
        wave_rest_angle: float = 120.0,
        # 9. Batch/offline mode flag
        enforce_validity_rejection: bool = True,
        # 10. Occlusion recovery margin (batch mode only)
        occlusion_recovery_margin_deg: float = 50.0,
    ) -> None:
        # Working phase direction (defaults to ANGLE_DECREASING for curl)
        self.working_phase_direction: WorkingPhaseDirection = (
            working_phase_direction or WorkingPhaseDirection.ANGLE_DECREASING
        )
        # Swappable validity rule (defaults to wrist_rises rule)
        self.validity_rule: RepValidityRule = validity_rule or WristRisesValidityRule()

        # Build or wrap phase_boundary_angles
        if phase_boundary_angles is not None:
            self.phase_boundary_angles: PhaseBoundaryAngles = phase_boundary_angles
            if extension_angle is not None:
                self.phase_boundary_angles.rest = float(extension_angle)
            if curling_angle is not None:
                self.phase_boundary_angles.entering_movement = float(curling_angle)
            if contraction_angle is not None:
                self.phase_boundary_angles.peak = float(contraction_angle)
            if uncurling_angle is not None:
                self.phase_boundary_angles.leaving_peak = float(uncurling_angle)
        else:
            self.phase_boundary_angles = PhaseBoundaryAngles(
                rest=float(extension_angle) if extension_angle is not None else 140.0,
                entering_movement=float(curling_angle) if curling_angle is not None else 125.0,
                peak=float(contraction_angle) if contraction_angle is not None else 50.0,
                leaving_peak=float(uncurling_angle) if uncurling_angle is not None else 65.0,
            )

        # Build or wrap min_phase_durations
        if min_phase_durations is not None:
            self.min_phase_durations: MinPhaseDurations = min_phase_durations
            if min_rep_frames is not None:
                self.min_phase_durations.min_rep_frames = int(min_rep_frames)
            if min_contraction_frames is not None:
                self.min_phase_durations.min_contraction_frames = int(min_contraction_frames)
            if max_missing_frames is not None:
                self.min_phase_durations.max_missing_frames = int(max_missing_frames)
            if min_rep_duration_sec is not None:
                self.min_phase_durations.min_rep_duration_sec = float(min_rep_duration_sec)
            if min_contraction_hold_sec is not None:
                self.min_phase_durations.min_peak_hold_sec = float(min_contraction_hold_sec)
            if max_missing_duration_sec is not None:
                self.min_phase_durations.max_missing_duration_sec = float(max_missing_duration_sec)
        else:
            rep_frames = min_rep_frames if min_rep_frames is not None else 4
            con_frames = min_contraction_frames if min_contraction_frames is not None else 2
            rep_dur = (
                min_rep_duration_sec
                if min_rep_duration_sec is not None
                else max(0.0, (rep_frames - 1) / 30.0)
            )
            con_dur = (
                min_contraction_hold_sec
                if min_contraction_hold_sec is not None
                else (0.0 if con_frames <= 1 else (con_frames - 1) / 30.0)
            )

            self.min_phase_durations = MinPhaseDurations(
                min_rep_frames=rep_frames,
                min_peak_frames=con_frames,
                max_missing_frames=max_missing_frames if max_missing_frames is not None else 30,
                min_rep_duration_sec=rep_dur,
                min_peak_hold_sec=con_dur,
                max_missing_duration_sec=max_missing_duration_sec,
            )

        # Hysteresis and velocity parameters
        self.velocity_threshold_deg_per_sec: float = velocity_threshold_deg_per_sec
        self.release_velocity_threshold_deg_per_sec: float = release_velocity_threshold_deg_per_sec
        self.phase_hysteresis_deg: float = phase_hysteresis_deg
        self.min_release_rise_deg: float = min_release_rise_deg
        self.tempo_target: Optional[TempoTarget] = tempo_target

        # Quality evaluation thresholds
        self.max_upper_arm_deviation_deg: float = max_upper_arm_deviation_deg
        self.max_torso_deviation_deg: float = max_torso_deviation_deg
        self.max_elbow_deviation: float = max_elbow_deviation
        self.max_elbow_deviation_3d: float = max_elbow_deviation_3d
        self.max_wrist_lateral_deviation: float = max_wrist_lateral_deviation
        self.max_wrist_lateral_deviation_3d: float = max_wrist_lateral_deviation_3d

        # Movement gate thresholds
        self.min_wrist_vertical_travel: float = min_wrist_vertical_travel
        self.max_cross_body_lateral_deviation: float = max_cross_body_lateral_deviation
        self.max_cross_body_lateral_deviation_3d: float = max_cross_body_lateral_deviation_3d
        self.min_wrist_shoulder_dist: float = min_wrist_shoulder_dist
        self.min_wrist_contra_shoulder_dist: float = min_wrist_contra_shoulder_dist
        self.max_midline_crossing_ratio: float = max_midline_crossing_ratio
        self.max_wild_swing_deviation_deg: float = max_wild_swing_deviation_deg
        self.enable_movement_gate: bool = enable_movement_gate

        # Wave-detector thresholds
        self.use_wave_detector: bool = use_wave_detector
        self.wave_min_drop_deg: float = wave_min_drop_deg
        self.wave_peak_angle: float = wave_peak_angle
        self.wave_confirm_rise_deg: float = wave_confirm_rise_deg
        self.wave_rest_angle: float = wave_rest_angle

        # Batch/offline mode: when False, validity-rule failures preserve the
        # rep_number (no count undo) and use quality_status="HEURISTIC_REJECT".
        # Set to True (default) to preserve live interactive behaviour.
        self.enforce_validity_rejection: bool = enforce_validity_rejection
        self.occlusion_recovery_margin_deg: float = float(occlusion_recovery_margin_deg)

        # Validate direction-aware threshold hierarchy and timing constraints
        self.phase_boundary_angles.validate(self.working_phase_direction)

        if self.min_phase_durations.min_rep_frames < 1:
            raise ValueError(f"min_rep_frames must be >= 1, got {self.min_phase_durations.min_rep_frames}")
        if self.min_phase_durations.min_contraction_frames < 1:
            raise ValueError(f"min_contraction_frames must be >= 1, got {self.min_phase_durations.min_contraction_frames}")
        if self.min_phase_durations.max_missing_frames < 1:
            raise ValueError(f"max_missing_frames must be >= 1, got {self.min_phase_durations.max_missing_frames}")
        if self.min_phase_durations.min_rep_duration_sec < 0.0:
            raise ValueError(f"min_rep_duration_sec must be >= 0, got {self.min_phase_durations.min_rep_duration_sec}")
        if self.min_phase_durations.min_peak_hold_sec < 0.0:
            raise ValueError(f"min_contraction_hold_sec must be >= 0, got {self.min_phase_durations.min_peak_hold_sec}")

        if self.max_missing_duration_sec is None:
            self.max_missing_duration_sec = self.max_missing_frames / 30.0
        elif self.max_missing_duration_sec <= 0.0:
            raise ValueError(f"max_missing_duration_sec must be > 0, got {self.max_missing_duration_sec}")
        if self.max_torso_deviation_deg < 0.0:
            raise ValueError(f"max_torso_deviation_deg must be >= 0, got {self.max_torso_deviation_deg}")

    # -------------------------------------------------------------------------
    # Backward-Compatible Angular Threshold Properties
    # -------------------------------------------------------------------------

    @property
    def extension_angle(self) -> float:
        return self.phase_boundary_angles.rest

    @extension_angle.setter
    def extension_angle(self, val: float) -> None:
        self.phase_boundary_angles.rest = float(val)

    @property
    def curling_angle(self) -> float:
        return self.phase_boundary_angles.entering_movement

    @curling_angle.setter
    def curling_angle(self, val: float) -> None:
        self.phase_boundary_angles.entering_movement = float(val)

    @property
    def contraction_angle(self) -> float:
        return self.phase_boundary_angles.peak

    @contraction_angle.setter
    def contraction_angle(self, val: float) -> None:
        self.phase_boundary_angles.peak = float(val)

    @property
    def uncurling_angle(self) -> float:
        return self.phase_boundary_angles.leaving_peak

    @uncurling_angle.setter
    def uncurling_angle(self, val: float) -> None:
        self.phase_boundary_angles.leaving_peak = float(val)

    # -------------------------------------------------------------------------
    # Backward-Compatible Temporal / Frame Threshold Properties
    # -------------------------------------------------------------------------

    @property
    def min_rep_frames(self) -> int:
        return self.min_phase_durations.min_rep_frames

    @min_rep_frames.setter
    def min_rep_frames(self, val: int) -> None:
        self.min_phase_durations.min_rep_frames = int(val)

    @property
    def min_contraction_frames(self) -> int:
        return self.min_phase_durations.min_contraction_frames

    @min_contraction_frames.setter
    def min_contraction_frames(self, val: int) -> None:
        self.min_phase_durations.min_contraction_frames = int(val)

    @property
    def max_missing_frames(self) -> int:
        return self.min_phase_durations.max_missing_frames

    @max_missing_frames.setter
    def max_missing_frames(self, val: int) -> None:
        self.min_phase_durations.max_missing_frames = int(val)

    @property
    def min_rep_duration_sec(self) -> Optional[float]:
        return self.min_phase_durations.min_rep_duration_sec

    @min_rep_duration_sec.setter
    def min_rep_duration_sec(self, val: Optional[float]) -> None:
        self.min_phase_durations.min_rep_duration_sec = float(val) if val is not None else None

    @property
    def min_contraction_hold_sec(self) -> Optional[float]:
        return self.min_phase_durations.min_peak_hold_sec

    @min_contraction_hold_sec.setter
    def min_contraction_hold_sec(self, val: Optional[float]) -> None:
        self.min_phase_durations.min_peak_hold_sec = float(val) if val is not None else 0.0

    @property
    def max_missing_duration_sec(self) -> Optional[float]:
        return self.min_phase_durations.max_missing_duration_sec

    @max_missing_duration_sec.setter
    def max_missing_duration_sec(self, val: Optional[float]) -> None:
        self.min_phase_durations.max_missing_duration_sec = float(val) if val is not None else None


class CurlStateMachine:
    """Single-arm finite state machine tracking bicep curl repetitions and movement phases."""

    def __init__(
        self,
        thresholds: Optional[CurlThresholds] = None,
        side: str = "arm",
        initial_state: CurlState = CurlState.EXTENDED,
    ) -> None:
        """Initialize curl state machine with thresholds, side, and initial state.

        Args:
            thresholds: Angle and timing threshold configuration (uses defaults if None).
            side: Arm identifier ("left", "right", or "arm").
            initial_state: Initial state of the machine (default: EXTENDED).
        """
        self.thresholds: CurlThresholds = thresholds or CurlThresholds()
        self.side: str = side
        self._state: CurlState = initial_state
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
        self._had_gap_in_current_rep: bool = False
        self._gap_frames_in_current_rep: int = 0

        # Velocity / hysteresis tracking state (used to avoid boundary chatter and sticking-point confusion)
        self._prev_angle: Optional[float] = None
        self._prev_timestamp: Optional[float] = None
        self._velocity_ema: float = 0.0
        self._negative_velocity_frames: int = 0
        self._positive_velocity_frames: int = 0
        self._velocity_near_zero_frames: int = 0
        self._min_angle_before_release: Optional[float] = None

        # Multi-signal tracking state
        self._current_upper_arm_deviation: float = 0.0
        self._max_upper_arm_dev_in_rep: float = 0.0
        self._last_extended_upper_arm_angle: Optional[float] = None
        self._last_extended_wrist_pos: Optional[Tuple[float, float]] = None
        self._last_extended_shoulder_pos: Optional[Tuple[float, float]] = None
        self._last_extended_elbow_pos: Optional[Tuple[float, float]] = None
        self._last_extended_wrist_3d_x: Optional[float] = None
        self._last_extended_shoulder_3d_x: Optional[float] = None
        self._last_extended_elbow_3d: Optional[Tuple[float, float, float]] = None

        self._rep_start_wrist_x: Optional[float] = None
        self._rep_start_wrist_y: Optional[float] = None
        self._rep_start_shoulder_x: Optional[float] = None
        self._rep_start_elbow_pos: Optional[Tuple[float, float]] = None
        self._min_wrist_y: Optional[float] = None
        self._current_wrist_lateral_deviation: float = 0.0
        self._max_wrist_lateral_dev_in_rep: float = 0.0
        self._rep_start_wrist_3d_x: Optional[float] = None
        self._rep_start_shoulder_3d_x: Optional[float] = None
        self._rep_start_elbow_3d: Optional[Tuple[float, float, float]] = None
        self._current_wrist_lateral_dev_3d: float = 0.0
        self._max_wrist_lateral_dev_3d_in_rep: float = 0.0
        self._current_elbow_deviation: float = 0.0
        self._max_elbow_dev_in_rep: float = 0.0
        self._current_elbow_dev_3d: float = 0.0
        self._max_elbow_dev_3d_in_rep: float = 0.0
        self._min_wrist_shoulder_dist_in_rep: Optional[float] = None
        self._min_wrist_contra_shoulder_dist_in_rep: Optional[float] = None
        self._max_midline_crossing_ratio_in_rep: float = 0.0

        # Torso stability state
        self._baseline_torso_angle: Optional[float] = None
        self._current_torso_deviation: float = 0.0
        self._max_torso_dev_in_rep: float = 0.0

        # Wall-clock timing & phase duration state
        self._phase_start_time: float = 0.0
        self._concentric_start_time: Optional[float] = None
        self._concentric_duration: float = 0.0
        self._peak_start_time: Optional[float] = None
        self._peak_duration: float = 0.0
        self._eccentric_start_time: Optional[float] = None
        self._eccentric_duration: float = 0.0
        self._contraction_start_time: Optional[float] = None
        self._last_seen_timestamp: Optional[float] = None
        self._current_phase_duration: float = 0.0
        self._live_tempo_status: TempoStatus = TempoStatus.ON_PACE
        self._live_tempo_feedback: Optional[str] = None

        # Wave detector (optional alternative counting mode)
        self._wave_detector: Optional[WaveRepDetector] = (
            WaveRepDetector(
                min_drop_deg=self.thresholds.wave_min_drop_deg,
                peak_angle_threshold=self.thresholds.wave_peak_angle,
                confirm_rise_deg=self.thresholds.wave_confirm_rise_deg,
                min_rep_duration_sec=self.thresholds.min_rep_duration_sec or 0.50,
                rest_angle_threshold=self.thresholds.wave_rest_angle,
            )
            if self.thresholds.use_wave_detector else None
        )

    @property
    def state(self) -> CurlState:
        """Return the current movement state."""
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
        """Return the last processed valid angle."""
        return self._last_valid_angle

    @property
    def frames_in_current_rep(self) -> int:
        """Return number of frames accumulated in current rep cycle."""
        return self._frames_in_current_rep

    @property
    def has_confirmed_extension(self) -> bool:
        """Return whether arm has established a valid extended baseline."""
        return self._has_confirmed_extension

    @property
    def current_upper_arm_deviation(self) -> float:
        """Return the latest frame upper-arm angular deviation from baseline."""
        return self._current_upper_arm_deviation

    @property
    def max_upper_arm_deviation_in_rep(self) -> float:
        """Return the maximum upper-arm angular deviation recorded in the current rep."""
        return self._max_upper_arm_dev_in_rep

    @property
    def current_wrist_lateral_deviation(self) -> float:
        """Return the latest frame 2D lateral wrist displacement from rep start."""
        return self._current_wrist_lateral_deviation

    @property
    def max_wrist_lateral_deviation_in_rep(self) -> float:
        """Return the maximum 2D lateral wrist displacement in the current rep."""
        return self._max_wrist_lateral_dev_in_rep

    @property
    def current_torso_deviation(self) -> float:
        """Return the latest frame torso angular deviation from baseline."""
        return self._current_torso_deviation

    @property
    def max_torso_dev_in_rep(self) -> float:
        """Return the maximum torso angular deviation recorded in the current rep."""
        return self._max_torso_dev_in_rep

    @property
    def concentric_duration(self) -> float:
        """Return duration in seconds of lifting/concentric phase for latest rep."""
        return self._concentric_duration

    @property
    def peak_duration(self) -> float:
        """Return duration in seconds of peak contraction hold for latest rep."""
        return self._peak_duration

    @property
    def eccentric_duration(self) -> float:
        """Return duration in seconds of lowering/eccentric phase for latest rep."""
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

    def discard_in_progress_rep(self) -> None:
        """Discard any uncompleted repetition cycle (e.g. upon session pause or dropout)."""
        if self._state != CurlState.EXTENDED:
            self._state = CurlState.EXTENDED
            self._frames_in_current_rep = 0
            self._contraction_counter = 0
            self._min_angle_in_rep = 180.0
            self._max_upper_arm_dev_in_rep = 0.0
            self._rep_start_wrist_x = None
            self._rep_start_wrist_y = None
            self._rep_start_shoulder_x = None
            self._rep_start_elbow_pos = None
            self._min_wrist_y = None
            self._current_wrist_lateral_deviation = 0.0
            self._max_wrist_lateral_dev_in_rep = 0.0
            self._rep_start_wrist_3d_x = None
            self._rep_start_shoulder_3d_x = None
            self._rep_start_elbow_3d = None
            self._current_wrist_lateral_dev_3d = 0.0
            self._max_wrist_lateral_dev_3d_in_rep = 0.0
            self._current_elbow_deviation = 0.0
            self._max_elbow_dev_in_rep = 0.0
            self._current_elbow_dev_3d = 0.0
            self._max_elbow_dev_3d_in_rep = 0.0
            self._min_wrist_shoulder_dist_in_rep = None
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
            self._had_gap_in_current_rep = False
            self._gap_frames_in_current_rep = 0

            if self._wave_detector is not None:
                self._wave_detector.discard_in_progress()

    def _emit_discarded_rep(
        self,
        discard_reason: str,
        timestamp_sec: float,
        final_angle: Optional[float],
    ) -> bool:
        """In batch mode, build a partial RepResult for a discarded in-progress rep.

        Live mode (enforce_validity_rejection=True): always returns False (no-op).
        Batch mode: if a rep was in progress (state != EXTENDED), creates a RepResult
        with partial data, increments rep_count for a unique row ID, and returns True.

        Must be called **before** discard_in_progress_rep() so accumulated state is
        still available.
        """
        if self.thresholds.enforce_validity_rejection:
            return False  # Live mode — leave existing behaviour untouched
        if self._state == CurlState.EXTENDED:
            return False  # No rep in progress; nothing to emit

        self._rep_count += 1
        rep_duration = (
            max(0.0, timestamp_sec - self._rep_start_time)
            if self._rep_start_time > 0.0
            else 0.0
        )
        effective_final = (
            final_angle
            if final_angle is not None
            else (self._last_valid_angle or 180.0)
        )
        effective_min = (
            self._min_angle_in_rep
            if self._min_angle_in_rep != 180.0
            else effective_final
        )
        rep_start_t = (
            self._rep_start_time
            if self._rep_start_time > 0.0
            else timestamp_sec
        )

        is_recovered = (discard_reason == "recovered_occlusion")
        q_status = "HEURISTIC_REJECT" if is_recovered else "DISCARDED"
        quality_str = "BAD" if is_recovered else "DISCARDED"

        self._last_rep_result = RepResult(
            rep_number=self._rep_count,
            arm=self.side,
            start_time=rep_start_t,
            end_time=timestamp_sec,
            duration=rep_duration,
            start_angle=self._rep_start_angle,
            minimum_angle=effective_min,
            final_angle=effective_final,
            range_of_motion=max(0.0, self._rep_start_angle - effective_min),
            full_rom_achieved=False,
            detected_faults=[discard_reason],
            quality_status=q_status,
            counted=is_recovered,
            quality=quality_str,
            quality_faults=[discard_reason],
            concentric_duration=self._concentric_duration,
            peak_duration=self._peak_duration,
            eccentric_duration=self._eccentric_duration,
            tempo_status="N/A",
            tempo_advisories=[],
            discard_reason=discard_reason,
        )
        return True

    def update(
        self,
        angle: Optional[float],
        timestamp_sec: float = 0.0,
        upper_arm_angle: Optional[float] = None,
        wrist_pos: Optional[Tuple[float, float]] = None,
        baseline_upper_arm_angle: Optional[float] = None,
        wrist_3d: Optional[Tuple[float, float, float]] = None,
        body_scale: Optional[float] = None,
        shoulder_pos: Optional[Tuple[float, float]] = None,
        shoulder_3d_x: Optional[float] = None,
        contra_shoulder_pos: Optional[Tuple[float, float]] = None,
        contra_shoulder_3d_x: Optional[float] = None,
        elbow_pos: Optional[Tuple[float, float]] = None,
        elbow_3d: Optional[Tuple[float, float, float]] = None,
        torso_angle: Optional[float] = None,
        baseline_torso_angle: Optional[float] = None,
    ) -> Tuple[CurlState, int, bool]:
        """Update the state machine with a new angle observation.

        Args:
            angle: Measured elbow angle in degrees (or None if landmark tracking was lost).
            timestamp_sec: Frame timestamp in seconds for duration measurement.
            upper_arm_angle: Orientation angle of upper arm relative to vertical.
            wrist_pos: Normalized (x, y) coordinates of the wrist.
            baseline_upper_arm_angle: Anchored reference upper arm angle captured at READY.
            wrist_3d: Optional metric 3D coordinates (x, y, z) of the wrist in camera/world frame.
            body_scale: Optional user proportions scale factor relative to nominal size.
            shoulder_pos: Optional normalized (x, y) coordinates of the ipsilateral shoulder.
            shoulder_3d_x: Optional metric 3D X coordinate of the ipsilateral shoulder in world frame.
            elbow_pos: Optional normalized (x, y) coordinates of the ipsilateral elbow.
            elbow_3d: Optional metric (x, y, z) coordinates of the ipsilateral elbow in world frame.

        Returns:
            Tuple[CurlState, int, bool]:
                - current_state: Active CurlState after transition.
                - rep_count: Cumulative completed repetitions.
                - rep_completed: True only on the exact frame a valid rep finishes.
        """
        t = self.thresholds

        # When timestamps are omitted or repeated (common in legacy callers and unit tests),
        # preserve motion detection by advancing a nominal frame step instead of freezing time.
        if self._prev_timestamp is not None:
            if timestamp_sec <= self._prev_timestamp:
                timestamp_sec = self._prev_timestamp + (1.0 / 30.0)
        elif timestamp_sec < 0.0:
            timestamp_sec = 0.0

        if angle is None and self._last_seen_timestamp is not None and timestamp_sec <= self._last_seen_timestamp:
            timestamp_sec = self._last_seen_timestamp + (1.0 / 30.0)

        # 0. Compute velocity and hysteresis state before phase transitions.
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
            if self._state == CurlState.EXTENDED and _at_rest_now:
                self._negative_velocity_frames = 0
                self._positive_velocity_frames = 0
                self._velocity_near_zero_frames = 0

        # 0b. Cache extended resting position when arm is at rest
        _rest_thresh = t.phase_boundary_angles.rest
        _is_dec = (t.working_phase_direction == WorkingPhaseDirection.ANGLE_DECREASING)
        _at_rest = angle is None or ((angle >= _rest_thresh) if _is_dec else (angle <= _rest_thresh))
        if self._state == CurlState.EXTENDED and _at_rest:
            if upper_arm_angle is not None:
                self._last_extended_upper_arm_angle = upper_arm_angle
            if wrist_pos is not None:
                self._last_extended_wrist_pos = wrist_pos
            if shoulder_pos is not None:
                self._last_extended_shoulder_pos = shoulder_pos
            if elbow_pos is not None:
                self._last_extended_elbow_pos = elbow_pos
            if wrist_3d is not None:
                self._last_extended_wrist_3d_x = wrist_3d[0]
            if shoulder_3d_x is not None:
                self._last_extended_shoulder_3d_x = shoulder_3d_x
            if elbow_3d is not None:
                self._last_extended_elbow_3d = elbow_3d

        # 1. Update multi-signal tracking telemetry
        effective_base_upper = (
            baseline_upper_arm_angle
            if baseline_upper_arm_angle is not None
            else (self._last_extended_upper_arm_angle if self._last_extended_upper_arm_angle is not None else 0.0)
        )
        if upper_arm_angle is not None:
            self._current_upper_arm_deviation = abs(upper_arm_angle - effective_base_upper)
            if self._state != CurlState.EXTENDED:
                self._max_upper_arm_dev_in_rep = max(
                    self._max_upper_arm_dev_in_rep, self._current_upper_arm_deviation
                )

        if wrist_pos is not None:
            wx, wy = wrist_pos
            if self._rep_start_wrist_x is not None:
                if shoulder_pos is not None and self._rep_start_shoulder_x is not None:
                    # Body-frame relative measurement: drift in (wrist_x - shoulder_x) relative to rep start
                    rel_x = wx - shoulder_pos[0]
                    start_rel_x = self._rep_start_wrist_x - self._rep_start_shoulder_x
                    self._current_wrist_lateral_deviation = abs(rel_x - start_rel_x)
                else:
                    # Graceful fallback: pre-fix absolute image-space X delta
                    self._current_wrist_lateral_deviation = abs(wx - self._rep_start_wrist_x)
            else:
                self._current_wrist_lateral_deviation = 0.0

            if self._state != CurlState.EXTENDED:
                if self._rep_start_wrist_y is None:
                    self._rep_start_wrist_x = wx
                    self._rep_start_wrist_y = wy
                    self._rep_start_shoulder_x = shoulder_pos[0] if shoulder_pos else None
                    self._min_wrist_y = wy
                    self._current_wrist_lateral_deviation = 0.0
                    self._max_wrist_lateral_dev_in_rep = 0.0
                else:
                    self._min_wrist_y = min(
                        self._min_wrist_y if self._min_wrist_y is not None else wy,
                        wy,
                    )
                    self._max_wrist_lateral_dev_in_rep = max(
                        self._max_wrist_lateral_dev_in_rep,
                        self._current_wrist_lateral_deviation,
                    )

            if shoulder_pos is not None:
                dist_ws = math.hypot(wx - shoulder_pos[0], wy - shoulder_pos[1])
                if self._state != CurlState.EXTENDED:
                    if self._min_wrist_shoulder_dist_in_rep is None:
                        self._min_wrist_shoulder_dist_in_rep = dist_ws
                    else:
                        self._min_wrist_shoulder_dist_in_rep = min(
                            self._min_wrist_shoulder_dist_in_rep, dist_ws
                        )

            if contra_shoulder_pos is not None:
                dist_cws = math.hypot(wx - contra_shoulder_pos[0], wy - contra_shoulder_pos[1])
                if self._state != CurlState.EXTENDED:
                    if self._min_wrist_contra_shoulder_dist_in_rep is None:
                        self._min_wrist_contra_shoulder_dist_in_rep = dist_cws
                    else:
                        self._min_wrist_contra_shoulder_dist_in_rep = min(
                            self._min_wrist_contra_shoulder_dist_in_rep, dist_cws
                        )

            if shoulder_pos is not None and contra_shoulder_pos is not None:
                dx_body = contra_shoulder_pos[0] - shoulder_pos[0]
                if abs(dx_body) > 0.05:
                    ratio = (wx - shoulder_pos[0]) / dx_body
                    if self._state != CurlState.EXTENDED:
                        self._max_midline_crossing_ratio_in_rep = max(
                            self._max_midline_crossing_ratio_in_rep, ratio
                        )

        if elbow_pos is not None:
            ex, ey = elbow_pos
            if self._rep_start_elbow_pos is not None:
                drift_2d = math.hypot(ex - self._rep_start_elbow_pos[0], ey - self._rep_start_elbow_pos[1])
                self._current_elbow_deviation = drift_2d
            else:
                self._current_elbow_deviation = 0.0

            if self._state != CurlState.EXTENDED:
                if self._rep_start_elbow_pos is None:
                    self._rep_start_elbow_pos = elbow_pos
                    self._current_elbow_deviation = 0.0
                    self._max_elbow_dev_in_rep = 0.0
                else:
                    self._max_elbow_dev_in_rep = max(
                        self._max_elbow_dev_in_rep, self._current_elbow_deviation
                    )

        if wrist_3d is not None:
            wx_3d = wrist_3d[0]
            if self._rep_start_wrist_3d_x is not None:
                if shoulder_3d_x is not None and self._rep_start_shoulder_3d_x is not None:
                    # Body-frame relative measurement in 3D: drift in (wrist_3d_x - shoulder_3d_x) relative to rep start
                    rel_3d_x = wx_3d - shoulder_3d_x
                    start_rel_3d_x = self._rep_start_wrist_3d_x - self._rep_start_shoulder_3d_x
                    self._current_wrist_lateral_dev_3d = abs(rel_3d_x - start_rel_3d_x)
                else:
                    # Graceful fallback: pre-fix absolute camera-space X delta
                    self._current_wrist_lateral_dev_3d = abs(wx_3d - self._rep_start_wrist_3d_x)
            else:
                self._current_wrist_lateral_dev_3d = 0.0

            if self._state != CurlState.EXTENDED:
                if self._rep_start_wrist_3d_x is None:
                    self._rep_start_wrist_3d_x = wx_3d
                    self._rep_start_shoulder_3d_x = shoulder_3d_x
                    self._current_wrist_lateral_dev_3d = 0.0
                    self._max_wrist_lateral_dev_3d_in_rep = 0.0
                else:
                    self._max_wrist_lateral_dev_3d_in_rep = max(
                        self._max_wrist_lateral_dev_3d_in_rep,
                        self._current_wrist_lateral_dev_3d,
                    )

        if elbow_3d is not None:
            if self._rep_start_elbow_3d is not None:
                drift_3d = math.hypot(
                    elbow_3d[0] - self._rep_start_elbow_3d[0],
                    elbow_3d[1] - self._rep_start_elbow_3d[1],
                    elbow_3d[2] - self._rep_start_elbow_3d[2],
                )
                self._current_elbow_dev_3d = drift_3d
            else:
                self._current_elbow_dev_3d = 0.0

            if self._state != CurlState.EXTENDED:
                if self._rep_start_elbow_3d is None:
                    self._rep_start_elbow_3d = elbow_3d
                    self._current_elbow_dev_3d = 0.0
                    self._max_elbow_dev_3d_in_rep = 0.0
                else:
                    self._max_elbow_dev_3d_in_rep = max(
                        self._max_elbow_dev_3d_in_rep, self._current_elbow_dev_3d
                    )

        if torso_angle is not None:
            if baseline_torso_angle is not None:
                base_torso = baseline_torso_angle
            elif self._baseline_torso_angle is not None:
                base_torso = self._baseline_torso_angle
            else:
                # Only latch a default baseline when the torso is in an upright
                # standing orientation (<=30°). This rejects inverted camera startup
                # frames or a user bending down to the laptop before standing up.
                if torso_angle <= 30.0:
                    self._baseline_torso_angle = torso_angle
                base_torso = torso_angle if self._baseline_torso_angle is None else self._baseline_torso_angle

            self._current_torso_deviation = abs(torso_angle - base_torso)
            if self._state != CurlState.EXTENDED:
                self._max_torso_dev_in_rep = max(
                    self._max_torso_dev_in_rep, self._current_torso_deviation
                )

        # 2. Handle missing landmark tracking
        if angle is None:
            if self._last_seen_timestamp is not None:
                timestamp_sec = self._last_seen_timestamp + (1.0 / 30.0)
            elif timestamp_sec <= 0.0:
                timestamp_sec = 0.0

            self._missing_frames_counter += 1
            if self._state != CurlState.EXTENDED:
                self._had_gap_in_current_rep = True
                self._gap_frames_in_current_rep += 1

            last_seen = self._last_seen_timestamp
            elapsed_missing = 0.0 if last_seen is None else max(0.0, timestamp_sec - last_seen)
            tracking_lost = (
                self._missing_frames_counter >= t.max_missing_frames
                or (last_seen is not None and elapsed_missing >= t.max_missing_duration_sec)
            )

            _discarded_rep_emitted = False
            if tracking_lost:
                _discarded_rep_emitted = self._emit_discarded_rep(
                    "TRACKING_LOST_GATE", timestamp_sec, None,
                )
                self.discard_in_progress_rep()
                self._has_confirmed_extension = False
                self._missing_frames_counter = 0
                self._last_seen_timestamp = timestamp_sec
                self._state = CurlState.EXTENDED
            else:
                self._last_seen_timestamp = timestamp_sec
            return self._state, self._rep_count, _discarded_rep_emitted

        gap_just_ended = (self._missing_frames_counter > 0)
        gap_frames = self._missing_frames_counter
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
        self._live_tempo_status, self._live_tempo_feedback = evaluate_phase_cadence(
            self._state.value, self._current_phase_duration, target_tempo
        )

        # 3. Check for baseline extension confirmation
        if not self._has_confirmed_extension:
            b = t.phase_boundary_angles
            is_decreasing = (t.working_phase_direction == WorkingPhaseDirection.ANGLE_DECREASING)
            req_ext = t.wave_rest_angle if self._wave_detector is not None else b.rest
            if (angle >= req_ext) if is_decreasing else (angle <= req_ext):
                self._has_confirmed_extension = True
                self._state = CurlState.EXTENDED
                self._phase_start_time = timestamp_sec
            else:
                # Arm started in bent position or unextended pose; wait for full extension
                # before allowing any repetition cycle to initiate
                self._state = CurlState.EXTENDED
                return self._state, self._rep_count, False

        # Wave detector — drives rep counting when enabled
        if self._wave_detector is not None:
            wave_rep_fired = self._wave_detector.update(angle, timestamp_sec)
            if wave_rep_fired:
                self._rep_count += 1
                rep_completed_this_frame = True

                rep_start_t = self._wave_detector.last_rep_start_time
                rep_end_t = self._wave_detector.last_rep_end_time
                rep_duration = max(0.0, rep_end_t - rep_start_t)
                rep_min_ang = self._wave_detector.last_rep_min_angle
                rep_start_ang = self._wave_detector.last_rep_start_angle

                scale_factor = body_scale if (body_scale is not None and body_scale > 0.0) else 1.0
                quality_faults: List[str] = []

                if t.enable_movement_gate:
                    # Form Check A: Elbow position stability
                    if self._rep_start_elbow_3d is not None and self._max_elbow_dev_3d_in_rep > 0.0:
                        max_allowed_el_3d = t.max_elbow_deviation_3d
                        if self._max_elbow_dev_3d_in_rep > max_allowed_el_3d:
                            quality_faults.append(
                                f"EXCESSIVE_ELBOW_DRIFT (3D: {self._max_elbow_dev_3d_in_rep:.2f}m > {max_allowed_el_3d:.2f}m)"
                            )
                    elif self._rep_start_elbow_pos is not None:
                        max_allowed_el_2d = t.max_elbow_deviation * scale_factor
                        if self._max_elbow_dev_in_rep > max_allowed_el_2d:
                            quality_faults.append(
                                f"EXCESSIVE_ELBOW_DRIFT ({self._max_elbow_dev_in_rep:.2f} > {max_allowed_el_2d:.2f})"
                            )

                    # Form Check B: Upper-arm stability
                    if self._max_upper_arm_dev_in_rep > t.max_upper_arm_deviation_deg:
                        quality_faults.append(
                            f"EXCESSIVE_UPPER_ARM_SWING ({self._max_upper_arm_dev_in_rep:.1f}deg > {t.max_upper_arm_deviation_deg:.1f}deg)"
                        )

                    # Form Check C: Lateral wrist flare / off-axis displacement
                    if (
                        self._rep_start_wrist_3d_x is not None
                        and self._max_wrist_lateral_dev_3d_in_rep > 0.0
                    ):
                        max_allowed_lat_3d = t.max_wrist_lateral_deviation_3d
                        if self._max_wrist_lateral_dev_3d_in_rep > max_allowed_lat_3d:
                            quality_faults.append(
                                f"EXCESSIVE_LATERAL_WRIST_DISPLACEMENT (3D: {self._max_wrist_lateral_dev_3d_in_rep:.2f}m > {max_allowed_lat_3d:.2f}m)"
                            )
                    elif self._rep_start_wrist_x is not None:
                        max_allowed_lat_2d = t.max_wrist_lateral_deviation * scale_factor
                        if self._max_wrist_lateral_dev_in_rep > max_allowed_lat_2d:
                            quality_faults.append(
                                f"EXCESSIVE_LATERAL_WRIST_DISPLACEMENT ({self._max_wrist_lateral_dev_in_rep:.2f} > {max_allowed_lat_2d:.2f})"
                            )

                    # Form Check D: Torso compensation
                    if self._max_torso_dev_in_rep > t.max_torso_deviation_deg:
                        quality_faults.append(
                            f"TORSO_COMPENSATION ({self._max_torso_dev_in_rep:.1f}deg > {t.max_torso_deviation_deg:.1f}deg)"
                        )

                # Form Check E: Full ROM check
                full_rom = (
                    (rep_min_ang <= t.phase_boundary_angles.peak)
                    if (t.working_phase_direction == WorkingPhaseDirection.ANGLE_DECREASING)
                    else (rep_min_ang >= t.phase_boundary_angles.peak)
                )
                if not full_rom:
                    quality_faults.append("INCOMPLETE_ROM")

                rep_quality = "GOOD" if len(quality_faults) == 0 else "BAD"

                # Pull real phase timings from the wave detector and evaluate tempo
                wave_con = self._wave_detector.last_rep_concentric_duration
                wave_peak = self._wave_detector.last_rep_peak_duration
                wave_ecc = self._wave_detector.last_rep_eccentric_duration

                rep_tempo_status, tempo_advisories = evaluate_rep_tempo(
                    concentric_duration=wave_con,
                    peak_duration=wave_peak,
                    eccentric_duration=wave_ecc,
                    target=t.tempo_target or TempoTarget(),
                    total_rep_duration=rep_duration,
                )
                if rep_tempo_status != TempoStatus.ON_PACE:
                    quality_faults.extend(
                        advisory for advisory in tempo_advisories if advisory not in quality_faults
                    )
                rep_quality = "GOOD" if len(quality_faults) == 0 else "BAD"

                # -----------------------------------------------------------
                # STAGE 1 (Wave path): Genuine Repetition Detection Gate
                # Run the same shared validity rule as the non-wave path so
                # cross-body checks (and any future rule additions) apply
                # equally regardless of which detector is active.
                # -----------------------------------------------------------
                wave_val_ctx = RepValidationContext(
                    start_wrist_y=self._rep_start_wrist_y,
                    min_wrist_y=self._min_wrist_y,
                    start_wrist_3d_x=self._rep_start_wrist_3d_x,
                    max_wrist_lateral_dev_3d=self._max_wrist_lateral_dev_3d_in_rep,
                    start_wrist_x=self._rep_start_wrist_x,
                    max_wrist_lateral_dev_2d=self._max_wrist_lateral_dev_in_rep,
                    min_wrist_shoulder_dist=self._min_wrist_shoulder_dist_in_rep,
                    min_wrist_contra_shoulder_dist=self._min_wrist_contra_shoulder_dist_in_rep,
                    max_midline_crossing_ratio=self._max_midline_crossing_ratio_in_rep,
                    max_upper_arm_dev=self._max_upper_arm_dev_in_rep,
                    scale_factor=scale_factor,
                )
                is_genuine_wave, rejection_faults_wave = t.validity_rule(wave_val_ctx, t)

                # Reset per-rep cross-body accumulators now that they've been read
                self._min_wrist_contra_shoulder_dist_in_rep = None
                self._max_midline_crossing_ratio_in_rep = 0.0

                if not is_genuine_wave:
                    if t.enforce_validity_rejection:
                        # Live mode: undo the rep count — this motion doesn't count.
                        self._rep_count -= 1
                        _wave_rej_status = "REJECTED"
                        _wave_counted = False
                    else:
                        # Batch/offline mode: keep the monotonically-increasing rep_number
                        # so every detected cycle becomes its own dataset row.  The
                        # heuristic faults are preserved as metadata.
                        _wave_rej_status = "HEURISTIC_REJECT"
                        _wave_counted = False
                    if rep_tempo_status != TempoStatus.ON_PACE:
                        rejection_faults_wave.extend(
                            advisory for advisory in tempo_advisories
                            if advisory not in rejection_faults_wave
                        )
                    self._last_rep_result = RepResult(
                        rep_number=self._rep_count,
                        arm=self.side,
                        start_time=rep_start_t,
                        end_time=rep_end_t,
                        duration=rep_duration,
                        start_angle=rep_start_ang,
                        minimum_angle=rep_min_ang,
                        final_angle=angle,
                        range_of_motion=max(0.0, rep_start_ang - rep_min_ang),
                        full_rom_achieved=False,
                        detected_faults=rejection_faults_wave,
                        quality_status=_wave_rej_status,
                        counted=_wave_counted,
                        quality="BAD",
                        quality_faults=rejection_faults_wave,
                        concentric_duration=wave_con,
                        peak_duration=wave_peak,
                        eccentric_duration=wave_ecc,
                        tempo_status=rep_tempo_status.value,
                        tempo_advisories=tempo_advisories,
                    )
                else:
                    self._last_rep_result = RepResult(
                        rep_number=self._rep_count,
                        arm=self.side,
                        start_time=rep_start_t,
                        end_time=rep_end_t,
                        duration=rep_duration,
                        start_angle=rep_start_ang,
                        minimum_angle=rep_min_ang,
                        final_angle=angle,
                        range_of_motion=max(0.0, rep_start_ang - rep_min_ang),
                        full_rom_achieved=full_rom,
                        detected_faults=quality_faults,
                        quality_status="VALID",
                        counted=True,
                        quality=rep_quality,
                        quality_faults=quality_faults,
                        concentric_duration=wave_con,
                        peak_duration=wave_peak,
                        eccentric_duration=wave_ecc,
                        tempo_status=rep_tempo_status.value,
                        tempo_advisories=tempo_advisories,
                    )
                self._concentric_duration = wave_con
                self._peak_duration = wave_peak
                self._eccentric_duration = wave_ecc
                self._max_upper_arm_dev_in_rep = 0.0
                self._max_torso_dev_in_rep = 0.0
                self._max_elbow_dev_in_rep = 0.0
                self._max_elbow_dev_3d_in_rep = 0.0
                self._max_wrist_lateral_dev_in_rep = 0.0
                self._max_wrist_lateral_dev_3d_in_rep = 0.0

                if not t.enforce_validity_rejection:
                    self._state = CurlState.EXTENDED
                    self._frames_in_current_rep = 0
                    self._min_angle_in_rep = 180.0
                    self._rep_start_time = 0.0

                return self._state, self._rep_count, True

        # 4. Track excursion & minimum angle during rep
        if self._state != CurlState.EXTENDED:
            self._frames_in_current_rep += 1
            self._min_angle_in_rep = min(self._min_angle_in_rep, angle)

        # 5. State Transitions with hysteresis + directional velocity gating.
        b = t.phase_boundary_angles
        is_decreasing = (t.working_phase_direction == WorkingPhaseDirection.ANGLE_DECREASING)

        if self._state == CurlState.EXTENDED:
            arm_has_started_curl = (
                (angle < b.entering_movement and self._negative_velocity_frames >= 1)
                if is_decreasing
                else (angle > b.entering_movement and self._positive_velocity_frames >= 1)
            )
            if arm_has_started_curl:
                self._state = CurlState.CURLING
                self._had_gap_in_current_rep = (gap_just_ended and gap_frames >= 1)
                self._gap_frames_in_current_rep = gap_frames if (gap_just_ended and gap_frames >= 1) else 0
                self._frames_in_current_rep = 1
                self._min_angle_in_rep = angle
                self._rep_start_angle = angle
                self._rep_start_time = timestamp_sec
                self._phase_start_time = timestamp_sec
                self._concentric_start_time = timestamp_sec
                self._concentric_duration = 0.0
                self._peak_start_time = None
                self._peak_duration = 0.0
                self._eccentric_start_time = None
                self._eccentric_duration = 0.0
                self._contraction_counter = 0
                self._contraction_start_time = None
                self._current_phase_duration = 0.0
                self._max_upper_arm_dev_in_rep = self._current_upper_arm_deviation
                self._min_angle_before_release = angle

                # Anchor 2D positions from last confirmed extended posture, or current frame
                if self._last_extended_wrist_pos is not None:
                    self._rep_start_wrist_x = self._last_extended_wrist_pos[0]
                    self._rep_start_wrist_y = self._last_extended_wrist_pos[1]
                elif wrist_pos is not None:
                    self._rep_start_wrist_x = wrist_pos[0]
                    self._rep_start_wrist_y = wrist_pos[1]
                else:
                    self._rep_start_wrist_x = None
                    self._rep_start_wrist_y = None

                if self._last_extended_shoulder_pos is not None:
                    self._rep_start_shoulder_x = self._last_extended_shoulder_pos[0]
                elif shoulder_pos is not None:
                    self._rep_start_shoulder_x = shoulder_pos[0]
                else:
                    self._rep_start_shoulder_x = None

                if self._last_extended_elbow_pos is not None:
                    self._rep_start_elbow_pos = self._last_extended_elbow_pos
                elif elbow_pos is not None:
                    self._rep_start_elbow_pos = elbow_pos
                else:
                    self._rep_start_elbow_pos = None

                self._min_wrist_y = self._rep_start_wrist_y
                self._max_wrist_lateral_dev_in_rep = 0.0
                self._max_elbow_dev_in_rep = 0.0
                if wrist_pos and shoulder_pos:
                    self._min_wrist_shoulder_dist_in_rep = math.hypot(
                        wrist_pos[0] - shoulder_pos[0], wrist_pos[1] - shoulder_pos[1]
                    )
                else:
                    self._min_wrist_shoulder_dist_in_rep = None

                # Anchor 3D positions from last confirmed extended posture, or current frame
                if self._last_extended_wrist_3d_x is not None:
                    self._rep_start_wrist_3d_x = self._last_extended_wrist_3d_x
                elif wrist_3d is not None:
                    self._rep_start_wrist_3d_x = wrist_3d[0]
                else:
                    self._rep_start_wrist_3d_x = None

                if self._last_extended_shoulder_3d_x is not None:
                    self._rep_start_shoulder_3d_x = self._last_extended_shoulder_3d_x
                elif shoulder_3d_x is not None:
                    self._rep_start_shoulder_3d_x = shoulder_3d_x
                else:
                    self._rep_start_shoulder_3d_x = None

                if self._last_extended_elbow_3d is not None:
                    self._rep_start_elbow_3d = self._last_extended_elbow_3d
                elif elbow_3d is not None:
                    self._rep_start_elbow_3d = elbow_3d
                else:
                    self._rep_start_elbow_3d = None

                self._max_wrist_lateral_dev_3d_in_rep = 0.0
                self._max_elbow_dev_3d_in_rep = 0.0
                self._max_torso_dev_in_rep = self._current_torso_deviation
            else:
                self._contraction_counter = 0
                self._contraction_start_time = None

        elif self._state == CurlState.CURLING:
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
                    self._state = CurlState.CONTRACTED
                    self._concentric_duration = max(
                        0.0,
                        timestamp_sec
                        - (self._concentric_start_time if self._concentric_start_time is not None else timestamp_sec),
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
                # Aborted partial curl: returned to extension without reaching peak contraction.
                # ------------------------------------------------------------------
                # Occlusion recovery (batch mode only):
                # If there was a tracking gap during this rep AND the minimum
                # angle reached before/during the gap was within the recovery
                # margin of the peak threshold, AND the arm is currently
                # extending (positive velocity = moving away from peak),
                # this is consistent with a real rep whose peak was occluded.
                # Promote to "recovered_occlusion" instead of discarding.
                # ------------------------------------------------------------------
                _discard_reason = "ABORTED_RETURNED_TO_REST"
                if (
                    not t.enforce_validity_rejection           # batch mode only
                    and self._had_gap_in_current_rep           # tracking gap occurred
                    and self._min_angle_in_rep != 180.0        # arm entered curling range
                    and self._min_angle_in_rep <= (
                        b.peak + t.occlusion_recovery_margin_deg
                    )                                          # was plausibly near peak
                    and self._velocity_ema > 0.0               # arm is extending (descending from peak)
                ):
                    _discard_reason = "recovered_occlusion"

                _discarded = self._emit_discarded_rep(
                    _discard_reason, timestamp_sec, angle,
                )
                if _discarded:
                    rep_completed_this_frame = True
                self.discard_in_progress_rep()
            else:
                self._contraction_counter = 0
                self._contraction_start_time = None

        elif self._state == CurlState.CONTRACTED:
            # Keep the peak-hold measurement anchored to the real contraction hold; do not
            # extend it merely because the arm begins to move down before an uncurl trigger.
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
                self._state = CurlState.UNCURLING
                self._phase_start_time = timestamp_sec
                if self._peak_start_time is not None and self._peak_duration > 0.0:
                    self._eccentric_start_time = self._peak_start_time + self._peak_duration
                else:
                    self._peak_duration = max(
                        0.0,
                        timestamp_sec - (
                            self._peak_start_time if self._peak_start_time is not None else self._phase_start_time
                        ),
                    )
                    self._eccentric_start_time = timestamp_sec
                self._contraction_counter = 0
                self._contraction_start_time = None
                self._current_phase_duration = 0.0

                # If the user is already moving back through the extension threshold in the
                # same update, finalize the rep immediately instead of leaving the cycle open.
                passed_rest = (angle >= b.rest) if is_decreasing else (angle <= b.rest)
                if passed_rest:
                    self._eccentric_duration = max(
                        0.0,
                        timestamp_sec - self._eccentric_start_time,
                    )
                    rep_duration = max(0.0, timestamp_sec - self._rep_start_time)
                    duration_ok = (
                        rep_duration >= t.min_rep_duration_sec
                        or self._frames_in_current_rep >= t.min_rep_frames
                    )
                    peak_reached = (self._min_angle_in_rep <= b.peak) if is_decreasing else (self._min_angle_in_rep >= b.peak)
                    if peak_reached and duration_ok:
                        self._state = CurlState.EXTENDED
                        self._phase_start_time = timestamp_sec
                        self._frames_in_current_rep = 0
                        self._contraction_counter = 0
                        self._contraction_start_time = None
                        self._min_angle_in_rep = 180.0
                        self._max_upper_arm_dev_in_rep = 0.0
                        self._current_torso_deviation = 0.0
                        self._max_torso_dev_in_rep = 0.0
                        self._rep_start_wrist_x = None
                        self._rep_start_wrist_y = None
                        self._rep_start_shoulder_x = None
                        self._rep_start_elbow_pos = None
                        self._min_wrist_y = None
                        self._current_wrist_lateral_deviation = 0.0
                        self._max_wrist_lateral_dev_in_rep = 0.0
                        self._rep_start_wrist_3d_x = None
                        self._rep_start_shoulder_3d_x = None
                        self._rep_start_elbow_3d = None
                        self._current_wrist_lateral_dev_3d = 0.0
                        self._max_wrist_lateral_dev_3d_in_rep = 0.0
                        self._current_elbow_deviation = 0.0
                        self._max_elbow_dev_in_rep = 0.0
                        self._current_elbow_dev_3d = 0.0
                        self._max_elbow_dev_3d_in_rep = 0.0
                        self._min_wrist_shoulder_dist_in_rep = None
                        self._velocity_ema = 0.0
                        self._negative_velocity_frames = 0
                        self._positive_velocity_frames = 0
                        self._velocity_near_zero_frames = 0
                        self._min_angle_before_release = None

                        self._rep_count += 1
                        rep_completed_this_frame = True
                        scale_factor = 1.0
                        quality_faults: List[str] = []
                        full_rom = peak_reached
                        if not full_rom:
                            quality_faults.append("INCOMPLETE_ROM")
                        self._last_rep_result = RepResult(
                            rep_number=self._rep_count,
                            arm=self.side,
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
                        self._prev_angle = angle
                        self._prev_timestamp = timestamp_sec
                        return self._state, self._rep_count, rep_completed_this_frame

        elif self._state == CurlState.UNCURLING:
            extension_recovered = (
                (angle >= b.rest and self._positive_velocity_frames >= 1)
                if is_decreasing
                else (angle <= b.rest and self._negative_velocity_frames >= 1)
            )
            if extension_recovered:
                self._eccentric_duration = max(
                    0.0,
                    timestamp_sec
                    - (self._eccentric_start_time if self._eccentric_start_time is not None else self._phase_start_time),
                )
                rep_duration = max(0.0, timestamp_sec - self._rep_start_time)

                # Full cycle completion check:
                # Must have reached peak contraction and satisfied minimum duration
                duration_ok = (
                    rep_duration >= t.min_rep_duration_sec
                    or self._frames_in_current_rep >= t.min_rep_frames
                )
                peak_reached = (self._min_angle_in_rep <= b.peak) if is_decreasing else (self._min_angle_in_rep >= b.peak)

                if (
                    peak_reached
                    and duration_ok
                ):
                    scale_factor = body_scale if (body_scale is not None and body_scale > 0.0) else 1.0

                    # -------------------------------------------------------------
                    # STAGE 1: Genuine Repetition Detection Gate
                    # Answers: Did a genuine bicep curl repetition cycle occur?
                    # -------------------------------------------------------------
                    val_ctx = RepValidationContext(
                        start_wrist_y=self._rep_start_wrist_y,
                        min_wrist_y=self._min_wrist_y,
                        start_wrist_3d_x=self._rep_start_wrist_3d_x,
                        max_wrist_lateral_dev_3d=self._max_wrist_lateral_dev_3d_in_rep,
                        start_wrist_x=self._rep_start_wrist_x,
                        max_wrist_lateral_dev_2d=self._max_wrist_lateral_dev_in_rep,
                        min_wrist_shoulder_dist=self._min_wrist_shoulder_dist_in_rep,
                        min_wrist_contra_shoulder_dist=self._min_wrist_contra_shoulder_dist_in_rep,
                        max_midline_crossing_ratio=self._max_midline_crossing_ratio_in_rep,
                        max_upper_arm_dev=self._max_upper_arm_dev_in_rep,
                        scale_factor=scale_factor,
                    )
                    is_genuine_curl, rejection_faults = t.validity_rule(val_ctx, t)

                    # Evaluate tempo adherence (cadence analytics)
                    rep_tempo_status, tempo_advisories = evaluate_rep_tempo(
                        concentric_duration=self._concentric_duration,
                        peak_duration=self._peak_duration,
                        eccentric_duration=self._eccentric_duration,
                        target=t.tempo_target or TempoTarget(),
                        total_rep_duration=rep_duration,
                    )

                    self._state = CurlState.EXTENDED
                    self._phase_start_time = timestamp_sec
                    self._velocity_ema = 0.0
                    self._negative_velocity_frames = 0
                    self._positive_velocity_frames = 0
                    self._velocity_near_zero_frames = 0
                    self._min_angle_before_release = None

                    if not t.use_wave_detector:
                        if is_genuine_curl:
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
                                # Form Check A: Elbow position stability
                                if self._rep_start_elbow_3d is not None and self._max_elbow_dev_3d_in_rep > 0.0:
                                    max_allowed_el_3d = t.max_elbow_deviation_3d
                                    if self._max_elbow_dev_3d_in_rep > max_allowed_el_3d:
                                        quality_faults.append(
                                            f"EXCESSIVE_ELBOW_DRIFT (3D: {self._max_elbow_dev_3d_in_rep:.2f}m > {max_allowed_el_3d:.2f}m)"
                                        )
                                elif self._rep_start_elbow_pos is not None:
                                    max_allowed_el_2d = t.max_elbow_deviation * scale_factor
                                    if self._max_elbow_dev_in_rep > max_allowed_el_2d:
                                        quality_faults.append(
                                            f"EXCESSIVE_ELBOW_DRIFT ({self._max_elbow_dev_in_rep:.2f} > {max_allowed_el_2d:.2f})"
                                        )

                                # Form Check B: Upper-arm stability
                                if self._max_upper_arm_dev_in_rep > t.max_upper_arm_deviation_deg:
                                    quality_faults.append(
                                        f"EXCESSIVE_UPPER_ARM_SWING ({self._max_upper_arm_dev_in_rep:.1f}deg > {t.max_upper_arm_deviation_deg:.1f}deg)"
                                    )

                                # Form Check C: Lateral wrist flare / off-axis displacement
                                if (
                                    self._rep_start_wrist_3d_x is not None
                                    and self._max_wrist_lateral_dev_3d_in_rep > 0.0
                                ):
                                    max_allowed_lat_3d = t.max_wrist_lateral_deviation_3d
                                    if self._max_wrist_lateral_dev_3d_in_rep > max_allowed_lat_3d:
                                        quality_faults.append(
                                            f"EXCESSIVE_LATERAL_WRIST_DISPLACEMENT (3D: {self._max_wrist_lateral_dev_3d_in_rep:.2f}m > {max_allowed_lat_3d:.2f}m)"
                                        )
                                elif self._rep_start_wrist_x is not None:
                                    max_allowed_lat_2d = t.max_wrist_lateral_deviation * scale_factor
                                    if self._max_wrist_lateral_dev_in_rep > max_allowed_lat_2d:
                                        quality_faults.append(
                                            f"EXCESSIVE_LATERAL_WRIST_DISPLACEMENT ({self._max_wrist_lateral_dev_in_rep:.2f} > {max_allowed_lat_2d:.2f})"
                                        )

                                # Form Check D: Torso compensation
                                if self._max_torso_dev_in_rep > t.max_torso_deviation_deg:
                                    quality_faults.append(
                                        f"TORSO_COMPENSATION ({self._max_torso_dev_in_rep:.1f}deg > {t.max_torso_deviation_deg:.1f}deg)"
                                    )

                            # Form Check E: Full ROM check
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
                                arm=self.side,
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
                            self._concentric_duration = self._concentric_duration
                            self._peak_duration = self._peak_duration
                            self._eccentric_duration = self._eccentric_duration
                            self._max_upper_arm_dev_in_rep = 0.0
                            self._max_torso_dev_in_rep = 0.0
                            self._max_elbow_dev_in_rep = 0.0
                            self._max_elbow_dev_3d_in_rep = 0.0
                            self._max_wrist_lateral_dev_in_rep = 0.0
                            self._max_wrist_lateral_dev_3d_in_rep = 0.0
                        else:
                            if rep_tempo_status != TempoStatus.ON_PACE:
                                rejection_faults.extend(
                                    advisory for advisory in tempo_advisories if advisory not in rejection_faults
                                )
                            _nonwave_rej_status = (
                                "REJECTED" if t.enforce_validity_rejection else "HEURISTIC_REJECT"
                            )
                            if not t.enforce_validity_rejection:
                                # Batch mode: assign a unique sequential rep_number even for
                                # heuristic-rejected reps so every detected cycle is a
                                # distinct row in the dataset.
                                self._rep_count += 1
                                rep_completed_this_frame = True
                            self._last_rep_result = RepResult(
                                rep_number=self._rep_count,
                                arm=self.side,
                                start_time=self._rep_start_time,
                                end_time=timestamp_sec,
                                duration=rep_duration,
                                start_angle=self._rep_start_angle,
                                minimum_angle=self._min_angle_in_rep,
                                final_angle=angle,
                                range_of_motion=max(0.0, self._rep_start_angle - self._min_angle_in_rep),
                                full_rom_achieved=False,
                                detected_faults=rejection_faults,
                                quality_status=_nonwave_rej_status,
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
                    self._state = CurlState.EXTENDED
                    self._phase_start_time = timestamp_sec

                self._frames_in_current_rep = 0
                self._contraction_counter = 0
                self._contraction_start_time = None
                self._min_angle_in_rep = 180.0
                self._max_upper_arm_dev_in_rep = 0.0
                self._current_torso_deviation = 0.0
                self._max_torso_dev_in_rep = 0.0
                self._rep_start_wrist_x = None
                self._rep_start_wrist_y = None
                self._rep_start_shoulder_x = None
                self._rep_start_elbow_pos = None
                self._min_wrist_y = None
                self._current_wrist_lateral_deviation = 0.0
                self._max_wrist_lateral_dev_in_rep = 0.0
                self._rep_start_wrist_3d_x = None
                self._rep_start_shoulder_3d_x = None
                self._rep_start_elbow_3d = None
                self._current_wrist_lateral_dev_3d = 0.0
                self._max_wrist_lateral_dev_3d_in_rep = 0.0
                self._current_elbow_deviation = 0.0
                self._max_elbow_dev_in_rep = 0.0
                self._current_elbow_dev_3d = 0.0
                self._max_elbow_dev_3d_in_rep = 0.0
                self._min_wrist_shoulder_dist_in_rep = None
                self._min_wrist_contra_shoulder_dist_in_rep = None
                self._max_midline_crossing_ratio_in_rep = 0.0
                self._velocity_ema = 0.0
                self._negative_velocity_frames = 0
                self._positive_velocity_frames = 0
                self._velocity_near_zero_frames = 0
                self._min_angle_before_release = None

            elif (angle <= b.peak) if is_decreasing else (angle >= b.peak):
                # Re-curling before reaching bottom extension
                self._state = CurlState.CONTRACTED
                self._phase_start_time = timestamp_sec
                self._peak_start_time = timestamp_sec
                self._contraction_counter = 0
                self._contraction_start_time = None

        self._prev_angle = angle
        self._prev_timestamp = timestamp_sec
        return self._state, self._rep_count, rep_completed_this_frame

    def reset(self, initial_state: CurlState = CurlState.EXTENDED) -> None:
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
        self._current_upper_arm_deviation = 0.0
        self._max_upper_arm_dev_in_rep = 0.0
        self._last_extended_upper_arm_angle = None
        self._last_extended_wrist_pos = None
        self._last_extended_shoulder_pos = None
        self._last_extended_elbow_pos = None
        self._last_extended_wrist_3d_x = None
        self._last_extended_shoulder_3d_x = None
        self._last_extended_elbow_3d = None
        self._rep_start_wrist_x = None
        self._rep_start_wrist_y = None
        self._rep_start_shoulder_x = None
        self._rep_start_elbow_pos = None
        self._min_wrist_y = None
        self._current_wrist_lateral_deviation = 0.0
        self._max_wrist_lateral_dev_in_rep = 0.0
        self._rep_start_wrist_3d_x = None
        self._rep_start_shoulder_3d_x = None
        self._rep_start_elbow_3d = None
        self._current_wrist_lateral_dev_3d = 0.0
        self._max_wrist_lateral_dev_3d_in_rep = 0.0
        self._current_elbow_deviation = 0.0
        self._max_elbow_dev_in_rep = 0.0
        self._current_elbow_dev_3d = 0.0
        self._max_elbow_dev_3d_in_rep = 0.0
        self._min_wrist_shoulder_dist_in_rep = None
        self._min_wrist_contra_shoulder_dist_in_rep = None
        self._max_midline_crossing_ratio_in_rep = 0.0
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

        if self._wave_detector is not None:
            self._wave_detector.reset()
