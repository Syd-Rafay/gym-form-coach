"""Exercise configuration models and grip variation definitions.

Defines extensible exercise metadata, grip variations, and grip verification hooks.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List, Optional, Tuple

from .tempo import TempoTarget


class ExerciseType(str, Enum):
    """Supported exercise categories."""

    BICEP_CURL = "bicep_curl"
    SQUAT = "squat"


class WorkingPhaseDirection(str, Enum):
    """Direction of the primary working (concentric) movement phase."""

    ANGLE_DECREASING = "angle_decreasing"  # e.g., bicep curl (elbow angle decreases)
    ANGLE_INCREASING = "angle_increasing"  # e.g., squat/extension (angle increases)


@dataclass
class PhaseBoundaryAngles:
    """Four angular boundaries defining the repetition movement cycle."""

    rest: float = 140.0
    entering_movement: float = 125.0
    peak: float = 50.0
    leaving_peak: float = 65.0

    def validate(self, direction: WorkingPhaseDirection) -> None:
        """Validate that angular thresholds conform to direction hierarchy."""
        if direction == WorkingPhaseDirection.ANGLE_DECREASING:
            if not (self.peak < self.leaving_peak < self.entering_movement < self.rest):
                raise ValueError(
                    "Thresholds must satisfy: contraction < uncurling < curling < extension. "
                    f"Got ({self.peak}, {self.leaving_peak}, {self.entering_movement}, {self.rest})"
                )
        elif direction == WorkingPhaseDirection.ANGLE_INCREASING:
            if not (self.rest < self.entering_movement < self.leaving_peak < self.peak):
                raise ValueError(
                    "Thresholds for ANGLE_INCREASING must satisfy: rest < entering_movement < leaving_peak < peak. "
                    f"Got ({self.rest}, {self.entering_movement}, {self.leaving_peak}, {self.peak})"
                )


@dataclass
class MinPhaseDurations:
    """Consolidated temporal duration and frame limits across repetition phases."""

    min_rep_duration_sec: float = 0.50
    min_peak_hold_sec: float = 0.0
    min_rep_frames: int = 4
    min_peak_frames: int = 2
    max_missing_frames: int = 30
    max_missing_duration_sec: Optional[float] = None

    @property
    def min_contraction_frames(self) -> int:
        return self.min_peak_frames

    @min_contraction_frames.setter
    def min_contraction_frames(self, val: int) -> None:
        self.min_peak_frames = int(val)

    @property
    def min_contraction_hold_sec(self) -> float:
        return self.min_peak_hold_sec

    @min_contraction_hold_sec.setter
    def min_contraction_hold_sec(self, val: float) -> None:
        self.min_peak_hold_sec = float(val)


@dataclass
class RepValidationContext:
    """Spatial and kinematic measurements required by swappable rep validity rules."""

    # --- Bicep Curl kinematics (unchanged) ---
    start_wrist_y: Optional[float] = None
    min_wrist_y: Optional[float] = None
    start_wrist_3d_x: Optional[float] = None
    max_wrist_lateral_dev_3d: float = 0.0
    start_wrist_x: Optional[float] = None
    max_wrist_lateral_dev_2d: float = 0.0
    min_wrist_shoulder_dist: Optional[float] = None
    min_wrist_contra_shoulder_dist: Optional[float] = None
    max_midline_crossing_ratio: float = 0.0
    max_upper_arm_dev: float = 0.0

    # --- Squat kinematics (new) ---
    start_hip_y: Optional[float] = None
    max_hip_y: Optional[float] = None
    min_knee_angle: Optional[float] = None
    min_hip_angle: Optional[float] = None
    max_torso_angle: Optional[float] = None
    max_knee_valgus_dev: float = 0.0

    # --- Shared ---
    scale_factor: float = 1.0


class RepValidityRule:
    """Base strategy interface for rep movement validity verification."""

    name: str = "base"

    def __call__(self, ctx: RepValidationContext, thresholds: Any) -> Tuple[bool, List[str]]:
        raise NotImplementedError("Subclasses must implement validity predicate.")


class WristRisesValidityRule(RepValidityRule):
    """Bicep curl movement gate: verifies upward wrist travel and rejects flails/cheats."""

    name: str = "wrist_rises"

    def __call__(self, ctx: RepValidationContext, thresholds: Any) -> Tuple[bool, List[str]]:
        is_genuine = True
        rejection_faults: List[str] = []

        if not getattr(thresholds, "enable_movement_gate", True):
            return True, []

        # 1. Wrist vertical trajectory travel (reject horizontal sweeps/flails)
        if ctx.start_wrist_y is not None and ctx.min_wrist_y is not None:
            travel = ctx.start_wrist_y - ctx.min_wrist_y
            min_travel = getattr(thresholds, "min_wrist_vertical_travel", 0.08)
            if travel < min_travel:
                is_genuine = False
                rejection_faults.append(
                    f"INSUFFICIENT_WRIST_VERTICAL_TRAVEL ({travel:.2f} < {min_travel:.2f})"
                )

        # 2. Cross-body reach (diagonal reaching across midline)
        if ctx.start_wrist_3d_x is not None and ctx.max_wrist_lateral_dev_3d > 0.0:
            max_cb_3d = getattr(thresholds, "max_cross_body_lateral_deviation_3d", 0.20)
            if ctx.max_wrist_lateral_dev_3d > max_cb_3d:
                is_genuine = False
                rejection_faults.append(
                    f"EXCESSIVE_LATERAL_WRIST_DISPLACEMENT / CROSS_BODY_REACH (3D: {ctx.max_wrist_lateral_dev_3d:.2f}m > {max_cb_3d:.2f}m)"
                )

        if ctx.start_wrist_x is not None:
            max_cb_2d = getattr(thresholds, "max_cross_body_lateral_deviation", 0.20) * ctx.scale_factor
            if ctx.max_wrist_lateral_dev_2d > max_cb_2d:
                is_genuine = False
                rejection_faults.append(
                    f"EXCESSIVE_LATERAL_WRIST_DISPLACEMENT / CROSS_BODY_REACH ({ctx.max_wrist_lateral_dev_2d:.2f} > {max_cb_2d:.2f})"
                )

        # 3. Minimum wrist-to-shoulder distance (reject hand tapping ipsilateral shoulder)
        if ctx.min_wrist_shoulder_dist is not None:
            min_ws = getattr(thresholds, "min_wrist_shoulder_dist", 0.07) * ctx.scale_factor
            if ctx.min_wrist_shoulder_dist < min_ws:
                is_genuine = False
                rejection_faults.append(
                    f"WRIST_TOO_CLOSE_TO_SHOULDER ({ctx.min_wrist_shoulder_dist:.2f} < {min_ws:.2f})"
                )

        # 3b. Minimum wrist-to-opposite-shoulder distance (reject hand touching opposite shoulder)
        if ctx.min_wrist_contra_shoulder_dist is not None:
            min_contra_ws = getattr(thresholds, "min_wrist_contra_shoulder_dist", 0.12) * ctx.scale_factor
            if ctx.min_wrist_contra_shoulder_dist < min_contra_ws:
                is_genuine = False
                rejection_faults.append(
                    f"CROSS_BODY_OPPOSITE_SHOULDER_TOUCH / EXCESSIVE_LATERAL_WRIST_DISPLACEMENT ({ctx.min_wrist_contra_shoulder_dist:.2f} < {min_contra_ws:.2f})"
                )

        # 3c. Body midline crossing along inter-shoulder axis
        max_midline = getattr(thresholds, "max_midline_crossing_ratio", 0.50)
        if ctx.max_midline_crossing_ratio > max_midline:
            is_genuine = False
            rejection_faults.append(
                f"CROSS_BODY_MIDLINE_CROSSING / EXCESSIVE_LATERAL_WRIST_DISPLACEMENT ({ctx.max_midline_crossing_ratio:.2f} > {max_midline:.2f})"
            )

        # 4. Wild non-curl shoulder hoist (extreme flail)
        max_swing = getattr(thresholds, "max_wild_swing_deviation_deg", 42.0)
        if ctx.max_upper_arm_dev > max_swing:
            is_genuine = False
            rejection_faults.append(
                f"EXCESSIVE_UPPER_ARM_SWING ({ctx.max_upper_arm_dev:.1f}deg > {max_swing:.1f}deg)"
            )

        return is_genuine, rejection_faults


@dataclass
class StartingStanceCriteria:
    """Configurable normalized spatial targets and temporal parameters for starting posture."""

    # Expected normalized elbow center positions in raw camera frame (0.0 to 1.0)
    left_elbow_x: float = 0.62
    left_elbow_y: float = 0.52
    right_elbow_x: float = 0.38
    right_elbow_y: float = 0.52

    # Spatial tolerances (normalized distance radius)
    elbow_x_tolerance: float = 0.14
    elbow_y_tolerance: float = 0.16

    # Posture limits
    max_torso_tilt_deg: float = 22.0
    min_starting_elbow_angle_deg: float = 125.0

    # Framing safety boundaries (normalized)
    min_frame_bound_x: float = 0.05
    max_frame_bound_x: float = 0.95
    min_frame_bound_y: float = 0.05
    max_frame_bound_y: float = 0.95

    # Debounced readiness duration & hysteresis (frames)
    required_ready_frames: int = 12       # ~0.4s at 30 fps
    max_yellow_grace_frames: int = 2      # Brief jitter tolerance before resetting hold


class CurlGripVariation(str, Enum):
    """Supported bicep curl grip variations."""

    SUPINATED = "supinated"  # Standard underhand curl (palms upward)
    NEUTRAL = "neutral"      # Hammer curl (palms facing inward)
    PRONATED = "pronated"    # Reverse curl (palms downward)

    @classmethod
    def from_string(cls, name: str) -> "CurlGripVariation":
        """Parse string variation name case-insensitively with alias support."""
        normalized = name.strip().lower()
        if normalized in ("supinated", "standard", "underhand"):
            return cls.SUPINATED
        elif normalized in ("neutral", "hammer"):
            return cls.NEUTRAL
        elif normalized in ("pronated", "reverse", "overhand"):
            return cls.PRONATED
        raise ValueError(
            f"Unknown curl grip variation: '{name}'. "
            f"Supported variations: {[v.value for v in cls]}"
        )


class GripVerificationStatus(str, Enum):
    """Status for hand/grip orientation verification."""

    DEFERRED = "deferred"      # Explicitly deferred until hand-landmark analysis is added
    UNVERIFIED = "unverified"  # Currently running without orientation classification
    VERIFIED = "verified"      # Verified by vision model (future milestone)
    MISMATCH = "mismatch"      # Detected grip differs from requested (future milestone)


@dataclass
class GripVerificationResult:
    """Structured container for grip variation verification state."""

    requested_variation: CurlGripVariation
    observed_variation: Optional[CurlGripVariation] = None
    confidence: float = 0.0
    status: GripVerificationStatus = GripVerificationStatus.DEFERRED
    notes: str = (
        "Automatic hand-orientation verification is intentionally deferred. "
        "Session proceeds with user-selected grip configuration."
    )


class ExerciseConfig:
    """Comprehensive configuration for an exercise and its active variation."""

    def __init__(
        self,
        exercise_name: str = "bicep_curl",
        exercise_type: ExerciseType = ExerciseType.BICEP_CURL,
        display_name: str = "Bicep Curl",
        movement_type: str = "upper_body_pull",
        supported_variations: Optional[List[CurlGripVariation]] = None,
        selected_variation: CurlGripVariation = CurlGripVariation.SUPINATED,
        target_reps: int = 10,
        tracked_joints: Optional[List[str]] = None,
        target_joints: Optional[List[str]] = None,
        phase_boundary_angles: Optional[PhaseBoundaryAngles] = None,
        working_phase_direction: WorkingPhaseDirection = WorkingPhaseDirection.ANGLE_DECREASING,
        min_phase_durations: Optional[MinPhaseDurations] = None,
        validity_rule: Optional[RepValidityRule] = None,
        starting_stance_criteria: Optional[StartingStanceCriteria] = None,
        labeling_format: str = "Arm",
        thresholds: Optional[Any] = None,
        tempo_target: Optional[TempoTarget] = None,
        is_bilateral: bool = False,
    ) -> None:
        self.exercise_name = exercise_name
        self.exercise_type = exercise_type
        self.display_name = display_name
        self.movement_type = movement_type
        self.supported_variations = supported_variations or [
            CurlGripVariation.SUPINATED,
            CurlGripVariation.NEUTRAL,
            CurlGripVariation.PRONATED,
        ]
        self.selected_variation = selected_variation
        self.target_reps = target_reps
        self.tracked_joints = (
            tracked_joints
            if tracked_joints is not None
            else (
                target_joints
                if target_joints is not None
                else ["left_elbow", "right_elbow", "left_shoulder", "right_shoulder"]
            )
        )
        self.phase_boundary_angles = phase_boundary_angles or PhaseBoundaryAngles()
        self.working_phase_direction = working_phase_direction
        self.min_phase_durations = min_phase_durations or MinPhaseDurations()
        self.validity_rule = validity_rule or WristRisesValidityRule()
        self.starting_stance_criteria = starting_stance_criteria or StartingStanceCriteria()
        self.labeling_format = labeling_format
        self.tempo_target = tempo_target or TempoTarget()
        self.is_bilateral = is_bilateral

        self._thresholds_listeners: List[Any] = []

        if thresholds is not None:
            self.thresholds = thresholds
        else:
            from .curl_state_machine import CurlThresholds

            self.thresholds = CurlThresholds(
                phase_boundary_angles=self.phase_boundary_angles,
                working_phase_direction=self.working_phase_direction,
                min_phase_durations=self.min_phase_durations,
                validity_rule=self.validity_rule,
                tempo_target=self.tempo_target,
            )

    @property
    def target_joints(self) -> List[str]:
        """Backward-compatible alias for tracked_joints."""
        return self.tracked_joints

    @target_joints.setter
    def target_joints(self, val: List[str]) -> None:
        self.tracked_joints = val

    def add_thresholds_listener(self, listener: Any) -> None:
        """Register a callback for thresholds updates."""
        if not hasattr(self, "_thresholds_listeners"):
            self._thresholds_listeners = []
        if listener not in self._thresholds_listeners:
            self._thresholds_listeners.append(listener)

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if name == "thresholds" and value is not None:
            if hasattr(value, "phase_boundary_angles"):
                super().__setattr__("phase_boundary_angles", value.phase_boundary_angles)
            if hasattr(value, "working_phase_direction"):
                super().__setattr__("working_phase_direction", value.working_phase_direction)
            if hasattr(value, "min_phase_durations"):
                super().__setattr__("min_phase_durations", value.min_phase_durations)
            if hasattr(value, "validity_rule"):
                super().__setattr__("validity_rule", value.validity_rule)
            if hasattr(value, "tempo_target") and value.tempo_target is not None:
                super().__setattr__("tempo_target", value.tempo_target)
            listeners = getattr(self, "_thresholds_listeners", None)
            if listeners:
                for listener in listeners:
                    listener(value)

    def set_variation(self, variation: CurlGripVariation) -> None:
        """Update selected variation after checking support."""
        if variation not in self.supported_variations:
            raise ValueError(
                f"Variation {variation} is not supported for {self.display_name}. "
                f"Allowed: {self.supported_variations}"
            )
        self.selected_variation = variation

    @property
    def variation_display_name(self) -> str:
        """Return clean user-facing variation title."""
        names = {
            CurlGripVariation.SUPINATED: "Standard / Supinated Curl",
            CurlGripVariation.NEUTRAL: "Hammer / Neutral Curl",
            CurlGripVariation.PRONATED: "Reverse / Pronated Curl",
        }
        return names.get(self.selected_variation, self.selected_variation.value.capitalize())


from .squat_state_machine import SquatDepthValidityRule, SquatThresholds


def build_squat_config(
    target_reps: int = 10,
    tempo_target: Optional[TempoTarget] = None,
) -> "ExerciseConfig":
    """Construct an ExerciseConfig for Bodyweight Squat.

    BLOCKING ITEMS — DO NOT REMOVE THESE COMMENTS:
      1. phase_boundary_angles.peak = 85.0 is a PLACEHOLDER pending
         product sign-off on squat depth standard.
      2. starting_stance_criteria is left UNSET (not passed at all).
         Passing None here would NOT defer the decision --
         ExerciseConfig.__init__ does
         `starting_stance_criteria or StartingStanceCriteria()`, so
         None silently falls back to bicep curl's elbow-angle
         gating. Do not "fix" this by adding
         starting_stance_criteria=None -- that changes nothing and
         hides the gap. This config is NOT SAFE for the
         SETUP/READY flow until a real
         SquatStartingStanceCriteria is supplied.
      3. validity_rule is wired to SquatDepthValidityRule() on
         SquatThresholds, cascading to ExerciseConfig.validity_rule.
         Note that SquatDepthValidityRule's fault-check logic is a
         reasonable heuristic first draft based on RepValidationContext
         fields, not a biomechanically validated coaching rule.
    """
    resolved_tempo = tempo_target or TempoTarget(
        concentric_sec=1.5,
        peak_hold_sec=0.5,
        eccentric_sec=1.0,
    )

    squat_thresholds = SquatThresholds(
        tempo_target=resolved_tempo,
        validity_rule=SquatDepthValidityRule(),
    )

    return ExerciseConfig(
        exercise_name="squat",
        exercise_type=ExerciseType.SQUAT,
        display_name="Bodyweight Squat",
        movement_type="lower_body_compound",
        is_bilateral=True,
        target_reps=target_reps,
        tracked_joints=["left_knee", "right_knee", "left_hip", "right_hip", "torso"],
        working_phase_direction=WorkingPhaseDirection.ANGLE_DECREASING,
        phase_boundary_angles=squat_thresholds.phase_boundary_angles,
        min_phase_durations=squat_thresholds.min_phase_durations,
        validity_rule=squat_thresholds.validity_rule,
        labeling_format="Squat",
        thresholds=squat_thresholds,
        tempo_target=resolved_tempo,
    )
