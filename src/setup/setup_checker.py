"""Setup and calibration positioning checker.

Evaluates user positioning through a two-layer reference architecture:
- Layer 1: Adaptive User Placement (smoothly follows position and scale in camera)
- Layer 2: Invariant Ideal Exercise Guide (enforces canonical standing bicep curl starting stance)
with per-body-part regional alignment (RED/YELLOW/GREEN), strict constraint readiness gating,
and temporal hysteresis for natural webcam interaction.
"""

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from ..exercise.config import StartingStanceCriteria
from ..geometry.metrics import SquatObservationMetrics
from ..pose.landmarks import POSE_LANDMARK_NAMES, PoseResult
from .alignment_scorer import (
    AlignmentScorer,
    AlignmentScores,
    AlignmentState,
    AlignmentTolerances,
    CheckpointStatus,
    RegionalAlignment,
    SetupCheckpoint,
)
from .reference_body import (
    AdaptiveReferencePose,
    BodyProportions,
    BodyProportionsEstimator,
    UserPlacementFrame,
    generate_reference_pose,
)


class SetupCondition(str, Enum):
    """Categorized status codes for pre-exercise positioning checks."""

    MISSING_LANDMARKS = "missing_landmarks"
    OUT_OF_FRAME = "out_of_frame"
    ORIENTATION_INVALID = "orientation_invalid"
    TORSO_NOT_UPRIGHT = "torso_not_upright"
    SHOULDERS_NOT_LEVEL = "shoulders_not_level"
    LEFT_ELBOW_OFF_TARGET = "left_elbow_off_target"
    RIGHT_ELBOW_OFF_TARGET = "right_elbow_off_target"
    WRISTS_NOT_ALIGNED = "wrists_not_aligned"
    ARMS_NOT_EXTENDED = "arms_not_extended"
    ALIGNED = "aligned"


@dataclass
class SetupTargetLayout(StartingStanceCriteria):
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


@dataclass
class ExerciseBaseline:
    """Anchored reference posture and spatial landmarks captured at READY."""

    left_upper_arm_angle: Optional[float] = None
    right_upper_arm_angle: Optional[float] = None
    left_elbow_pos: Optional[Tuple[float, float]] = None
    right_elbow_pos: Optional[Tuple[float, float]] = None
    left_shoulder_pos: Optional[Tuple[float, float]] = None
    right_shoulder_pos: Optional[Tuple[float, float]] = None
    torso_angle: Optional[float] = None
    body_center_x: Optional[float] = None
    proportions: Optional[UserPlacementFrame] = None
    reference_pose: Optional[AdaptiveReferencePose] = None


@dataclass
class SetupFeedback:
    """Structured feedback result produced per-frame during setup calibration or active set."""

    condition: SetupCondition
    priority: int
    message: str
    affected_landmarks: List[str] = field(default_factory=list)
    is_aligned: bool = False
    is_hard_invalid: bool = False  # True for unrecoverable dropouts (missing pose, severe out-of-frame)
    left_elbow_aligned: bool = False
    right_elbow_aligned: bool = False
    torso_aligned: bool = False
    framing_aligned: bool = False
    left_target_pos: Tuple[float, float] = (0.62, 0.52)   # Raw camera coords
    right_target_pos: Tuple[float, float] = (0.38, 0.52)  # Raw camera coords
    left_current_pos: Optional[Tuple[float, float]] = None
    right_current_pos: Optional[Tuple[float, float]] = None
    ready_progress: float = 0.0  # 0.0 to 1.0
    scores: Optional[AlignmentScores] = None
    reference_pose: Optional[AdaptiveReferencePose] = None
    priority_arrow: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None

    # Per-Body-Part Regional Results
    regions: Dict[str, RegionalAlignment] = field(default_factory=dict)

    # Sequential Checkpoint Status
    current_checkpoint: SetupCheckpoint = SetupCheckpoint.PERSON_DETECTED
    checkpoint_statuses: List[CheckpointStatus] = field(default_factory=list)
    active_step_index: int = 1
    total_steps: int = 8
    all_checkpoints_passed: bool = False
    highlight_region: str = "body"


@dataclass
class NoiseProfile:
    """Rolling signal-noise estimate for setup and calibration tuning."""

    mean_abs_deviation_deg: float = 0.0
    std_deg: float = 0.0
    peak_noise_deg: float = 0.0
    estimated_noise_deg: float = 0.0
    sample_count: int = 0
    motion_floor_deg: float = 0.0


@dataclass
class AutoCalibrationResult:
    """Recommended threshold adjustments derived from observed motion noise."""

    noise_profile: NoiseProfile
    recommended_ready_frames: int
    recommended_min_starting_elbow_angle_deg: float
    recommended_elbow_x_tolerance: float
    recommended_elbow_y_tolerance: float
    confidence: float = 0.0
    notes: List[str] = field(default_factory=list)


class SetupChecker:
    """Evaluates user positioning against starting posture targets with regional alignment and temporal debouncing."""

    def __init__(
        self,
        layout: Optional[SetupTargetLayout] = None,
        min_visibility: float = 0.5,
        tolerances: Optional[AlignmentTolerances] = None,
    ) -> None:
        """Initialize the setup checker.

        Args:
            layout: Target layout geometry and tolerances.
            min_visibility: Minimum confidence required for key landmarks.
            tolerances: Configurable tolerances and weights for setup alignment.
        """
        self.layout: SetupTargetLayout = layout or SetupTargetLayout()
        self.min_visibility: float = min_visibility
        self.proportions_estimator: BodyProportionsEstimator = BodyProportionsEstimator(
            min_visibility=min_visibility
        )
        self.scorer: AlignmentScorer = AlignmentScorer(
            tolerances=tolerances, min_visibility=min_visibility
        )
        self._current_reference_pose: Optional[AdaptiveReferencePose] = None
        self._consecutive_ready_frames: int = 0
        self._consecutive_yellow_frames: int = 0
        self._is_confirmed_ready: bool = False
        self._missing_pose_count: int = 0
        self._noise_history: Deque[Tuple[float, float, float, float]] = deque(maxlen=60)
        self._last_noise_dict: Dict[str, float] = {}
        self._last_noise_sample: Optional[Tuple[float, ...]] = None
        self._last_noise_profile: NoiseProfile = NoiseProfile()

    @property
    def consecutive_ready_frames(self) -> int:
        """Return number of consecutive frames user has been in acceptable position."""
        return self._consecutive_ready_frames

    @property
    def is_confirmed_ready(self) -> bool:
        """True when user has held correct setup continuously for the required duration."""
        return self._is_confirmed_ready

    @property
    def ready_progress(self) -> float:
        """Return fractional readiness progress [0.0, 1.0]."""
        return min(1.0, self._consecutive_ready_frames / max(1, self.layout.required_ready_frames))

    @property
    def current_reference_pose(self) -> Optional[AdaptiveReferencePose]:
        """Return the latest adaptive reference pose."""
        return self._current_reference_pose

    def reset(self) -> None:
        """Reset internal readiness counters and proportion estimator."""
        self.proportions_estimator.reset()
        self._current_reference_pose = None
        self._consecutive_ready_frames = 0
        self._consecutive_yellow_frames = 0
        self._is_confirmed_ready = False
        self._missing_pose_count = 0
        self._noise_history.clear()
        self._last_noise_dict.clear()
        self._last_noise_sample = None
        self._last_noise_profile = NoiseProfile()

    def profile_noise(
        self,
        pose: Optional[PoseResult],
        metrics: Optional[SquatObservationMetrics],
    ) -> NoiseProfile:
        """Estimate rolling frame-to-frame jitter from the observed elbow and torso signal."""
        if pose is None or metrics is None:
            return self._last_noise_profile

        current_dict: Dict[str, float] = {}
        for name, value in (
            ("left_elbow", metrics.left_elbow),
            ("right_elbow", metrics.right_elbow),
            ("torso", metrics.torso),
        ):
            if value is None:
                continue
            numeric = float(value)
            if math.isnan(numeric) or math.isinf(numeric):
                continue
            current_dict[name] = numeric

        if not current_dict:
            return self._last_noise_profile

        values = np.asarray(list(current_dict.values()), dtype=float)
        mean_value = float(np.mean(values))
        if not self._last_noise_dict:
            self._last_noise_dict = dict(current_dict)
            self._last_noise_sample = tuple(current_dict.values())
            profile = NoiseProfile(
                mean_abs_deviation_deg=0.0,
                std_deg=0.0,
                peak_noise_deg=0.0,
                estimated_noise_deg=0.0,
                sample_count=1,
                motion_floor_deg=0.0,
            )
            self._last_noise_profile = profile
            return profile

        common_keys = [k for k in current_dict if k in self._last_noise_dict]
        if common_keys:
            delta = np.asarray([abs(current_dict[k] - self._last_noise_dict[k]) for k in common_keys], dtype=float)
        else:
            delta = np.zeros(len(current_dict), dtype=float)

        self._last_noise_dict.update(current_dict)
        self._last_noise_sample = tuple(current_dict.values())

        noise_deg = float(np.mean(delta))
        peak_noise = float(np.max(delta))
        motion_floor = max(1.0, noise_deg * 1.75, peak_noise * 0.5)

        self._noise_history.append((mean_value, float(np.mean(delta)), noise_deg, peak_noise))
        if len(self._noise_history) > 1:
            recent = np.asarray([item[2] for item in self._noise_history], dtype=float)
            mean_abs_dev = float(np.mean(np.asarray([item[1] for item in self._noise_history], dtype=float)))
            peak_noise = float(np.max(np.asarray([item[3] for item in self._noise_history], dtype=float)))
            noise_deg = float(np.std(recent)) + mean_abs_dev
            motion_floor = max(1.0, noise_deg * 1.5, peak_noise * 0.35)

        profile = NoiseProfile(
            mean_abs_deviation_deg=float(np.mean(delta)),
            std_deg=float(noise_deg),
            peak_noise_deg=float(peak_noise),
            estimated_noise_deg=float(motion_floor),
            sample_count=len(self._noise_history),
            motion_floor_deg=float(motion_floor),
        )
        self._last_noise_profile = profile
        return profile

    def auto_calibrate(
        self,
        pose: Optional[PoseResult],
        metrics: Optional[SquatObservationMetrics],
    ) -> AutoCalibrationResult:
        """Produce dataset-driven calibration adjustments for noisy environments."""
        profile = self.profile_noise(pose, metrics)
        base = self.layout

        ready_frames = base.required_ready_frames
        elbow_x_tol = base.elbow_x_tolerance
        elbow_y_tol = base.elbow_y_tolerance
        min_start = base.min_starting_elbow_angle_deg
        notes = [
            "Calibration remained at nominal setup thresholds; noise sample was not yet strong enough to justify a drift adjustment.",
        ]

        if profile.sample_count >= 5 and profile.estimated_noise_deg > 2.0:
            ready_frames = int(max(3, min(20, round(base.required_ready_frames + profile.estimated_noise_deg / 2.0))))
            elbow_x_tol = float(max(0.08, min(0.20, base.elbow_x_tolerance * (1.0 + profile.estimated_noise_deg / 30.0))))
            elbow_y_tol = float(max(0.10, min(0.24, base.elbow_y_tolerance * (1.0 + profile.estimated_noise_deg / 35.0))))
            min_start = float(max(100.0, min(base.min_starting_elbow_angle_deg, base.min_starting_elbow_angle_deg - profile.estimated_noise_deg * 0.75)))

            self.layout.required_ready_frames = ready_frames
            self.layout.elbow_x_tolerance = elbow_x_tol
            self.layout.elbow_y_tolerance = elbow_y_tol
            self.layout.min_starting_elbow_angle_deg = min_start

            notes = [
                f"Noise floor estimated at {profile.estimated_noise_deg:.1f}°; widened setup tolerances to keep the guide stable.",
                f"Readiness hold increased to {ready_frames} frames to debounce jitter.",
            ]

        if profile.estimated_noise_deg < 2.0:
            notes.append("Environment appears quiet; calibration stayed near nominal thresholds.")
        confidence = min(1.0, max(0.3, 0.5 + profile.estimated_noise_deg / 20.0))

        return AutoCalibrationResult(
            noise_profile=profile,
            recommended_ready_frames=ready_frames,
            recommended_min_starting_elbow_angle_deg=min_start,
            recommended_elbow_x_tolerance=elbow_x_tol,
            recommended_elbow_y_tolerance=elbow_y_tol,
            confidence=float(confidence),
            notes=notes,
        )

    def check(
        self,
        pose: Optional[PoseResult],
        metrics: Optional[SquatObservationMetrics],
    ) -> SetupFeedback:
        """Perform full positioning check on current frame using two-layer reference and regional constraints.

        Args:
            pose: Detected pose landmarks from PoseEstimator (in raw camera coordinates).
            metrics: Calculated joint angle metrics.

        Returns:
            SetupFeedback: Structured evaluation with actionable guidance message, regional states, and alignment scores.
        """
        left_target = (self.layout.left_elbow_x, self.layout.left_elbow_y)
        right_target = (self.layout.right_elbow_x, self.layout.right_elbow_y)

        # 1. Check for missing pose
        if pose is None or not pose.has_pose or not pose.landmarks:
            self._consecutive_ready_frames = 0
            self._consecutive_yellow_frames = 0
            self._is_confirmed_ready = False
            self._missing_pose_count += 1
            if self._missing_pose_count > 30:
                self.proportions_estimator.unlock()

            scores = self.scorer.score(None, None, None)
            return SetupFeedback(
                condition=SetupCondition.MISSING_LANDMARKS,
                priority=1,
                message="Step in front of camera to begin setup",
                affected_landmarks=["all"],
                is_hard_invalid=True,
                is_aligned=False,
                left_target_pos=left_target,
                right_target_pos=right_target,
                ready_progress=0.0,
                scores=scores,
                reference_pose=self._current_reference_pose,
                regions=scores.regions,
                current_checkpoint=SetupCheckpoint.PERSON_DETECTED,
                checkpoint_statuses=scores.checkpoint_statuses,
                active_step_index=1,
                total_steps=8,
                all_checkpoints_passed=False,
                highlight_region="body",
            )

        self._missing_pose_count = 0

        # 2. Layer 1 (Adaptive Placement): Update dynamic placement and body scale
        props = self.proportions_estimator.update(pose)

        # 3. Layer 2 (Invariant Ideal Pose): Generate ideal posture scaled/translated to user placement
        ref_pose = generate_reference_pose(props)
        self._current_reference_pose = ref_pose

        left_target = ref_pose.left_elbow
        right_target = ref_pose.right_elbow

        l_el = pose.get_landmark(13) or pose.get_landmark_by_name("LEFT_ELBOW")
        r_el = pose.get_landmark(14) or pose.get_landmark_by_name("RIGHT_ELBOW")
        left_curr = (l_el.x, l_el.y) if l_el else None
        right_curr = (r_el.x, r_el.y) if r_el else None

        # 4. Compute Per-Body-Part Regional Alignment Scores
        scores = self.scorer.score(pose, metrics, ref_pose)

        # 5. Update the live motion-noise estimate without perturbing nominal
        # readiness timing until the noise history is strong enough to justify a
        # calibration adjustment for the current environment.
        self.profile_noise(pose, metrics)

        # 6. Strict Regional Constraint Gate with Temporal Hysteresis
        if scores.all_required_green:
            # All required regions are GREEN
            self._consecutive_yellow_frames = 0
            self._consecutive_ready_frames += 1
            if self._consecutive_ready_frames >= self.layout.required_ready_frames:
                self._is_confirmed_ready = True
        elif not scores.has_red_region and scores.has_yellow_region:
            # No RED region, but brief YELLOW present
            self._consecutive_yellow_frames += 1
            if self._consecutive_yellow_frames > self.layout.max_yellow_grace_frames:
                # Sustained YELLOW resets hold
                self._consecutive_ready_frames = 0
                self._is_confirmed_ready = False
            # Otherwise (brief YELLOW), preserve existing hold progress without incrementing
        else:
            # RED region present (or severe failure) -> immediately reset hold
            self._consecutive_ready_frames = 0
            self._consecutive_yellow_frames = 0
            self._is_confirmed_ready = False

        progress = self.ready_progress

        # 6. Map Active Checkpoint to SetupCondition
        cp_map = {
            SetupCheckpoint.PERSON_DETECTED: (SetupCondition.MISSING_LANDMARKS, 1, True),
            SetupCheckpoint.FRAMING: (SetupCondition.OUT_OF_FRAME, 2, True),
            SetupCheckpoint.BODY_ORIENTATION: (SetupCondition.ORIENTATION_INVALID, 3, False),
            SetupCheckpoint.TORSO_POSTURE: (SetupCondition.TORSO_NOT_UPRIGHT, 4, False),
            SetupCheckpoint.SHOULDERS: (SetupCondition.SHOULDERS_NOT_LEVEL, 5, False),
            SetupCheckpoint.ELBOWS: (
                SetupCondition.LEFT_ELBOW_OFF_TARGET
                if scores.left_elbow_score <= scores.right_elbow_score
                else SetupCondition.RIGHT_ELBOW_OFF_TARGET,
                6,
                False,
            ),
            SetupCheckpoint.WRISTS_FOREARMS: (SetupCondition.WRISTS_NOT_ALIGNED, 7, False),
            SetupCheckpoint.STARTING_POSITION: (SetupCondition.ARMS_NOT_EXTENDED, 8, False),
            SetupCheckpoint.HOLD_STEADY: (SetupCondition.ALIGNED, 99, False),
            SetupCheckpoint.READY: (SetupCondition.ALIGNED, 99, False),
        }

        condition, priority, is_hard_invalid = cp_map.get(
            scores.current_checkpoint, (SetupCondition.ALIGNED, 99, False)
        )

        message = scores.priority_message
        if self._is_confirmed_ready:
            message = "READY! BEGIN FIRST CURL"

        return SetupFeedback(
            condition=condition,
            priority=priority,
            message=message,
            affected_landmarks=[],
            is_aligned=scores.all_required_green,
            is_hard_invalid=is_hard_invalid,
            left_elbow_aligned=scores.regions.get("left_elbow", RegionalAlignment("left_elbow", "", 0)).passed,
            right_elbow_aligned=scores.regions.get("right_elbow", RegionalAlignment("right_elbow", "", 0)).passed,
            torso_aligned=scores.regions.get("torso", RegionalAlignment("torso", "", 0)).passed,
            framing_aligned=scores.regions.get("framing", RegionalAlignment("framing", "", 0)).passed,
            left_target_pos=left_target,
            right_target_pos=right_target,
            left_current_pos=left_curr,
            right_current_pos=right_curr,
            ready_progress=progress,
            scores=scores,
            reference_pose=ref_pose,
            priority_arrow=scores.priority_arrow,
            regions=scores.regions,
            current_checkpoint=scores.current_checkpoint,
            checkpoint_statuses=scores.checkpoint_statuses,
            active_step_index=scores.active_step_index,
            total_steps=8,
            all_checkpoints_passed=scores.all_required_green,
            highlight_region=scores.highlight_region,
        )

    def check_active(
        self,
        pose: Optional[PoseResult],
        metrics: Optional[SquatObservationMetrics],
        baseline: Optional[ExerciseBaseline] = None,
    ) -> SetupFeedback:
        """Validate ongoing position and posture during ACTIVE workout mode.

        Args:
            pose: Detected pose landmarks.
            metrics: Joint angle metrics.
            baseline: Optional captured baseline posture.

        Returns:
            SetupFeedback: Evaluation status with soft advisory or hard invalidation.
        """
        left_target = (self.layout.left_elbow_x, self.layout.left_elbow_y)
        right_target = (self.layout.right_elbow_x, self.layout.right_elbow_y)
        if baseline and baseline.left_elbow_pos:
            left_target = baseline.left_elbow_pos
        if baseline and baseline.right_elbow_pos:
            right_target = baseline.right_elbow_pos

        if pose is None or not pose.has_pose or not pose.landmarks:
            return SetupFeedback(
                condition=SetupCondition.MISSING_LANDMARKS,
                priority=1,
                message="Tracking Lost — Re-enter Frame",
                affected_landmarks=["all"],
                is_hard_invalid=True,
                is_aligned=False,
                left_target_pos=left_target,
                right_target_pos=right_target,
            )

        # Soft advisory checks
        tol = self.scorer.tolerances
        torso_angle = metrics.torso if (metrics and metrics.torso is not None) else 0.0
        if torso_angle > tol.active_hard_invalid_torso_deg:
            return SetupFeedback(
                condition=SetupCondition.TORSO_NOT_UPRIGHT,
                priority=4,
                message="Excessive Lean — Straighten Up",
                affected_landmarks=["left_shoulder", "left_hip"],
                is_hard_invalid=True,
                is_aligned=False,
                left_target_pos=left_target,
                right_target_pos=right_target,
            )
        elif torso_angle > tol.active_soft_advisory_torso_deg:
            return SetupFeedback(
                condition=SetupCondition.TORSO_NOT_UPRIGHT,
                priority=4,
                message="Keep torso upright and steady",
                affected_landmarks=["left_shoulder", "left_hip"],
                is_hard_invalid=False,
                is_aligned=True,
                left_target_pos=left_target,
                right_target_pos=right_target,
            )

        return SetupFeedback(
            condition=SetupCondition.ALIGNED,
            priority=99,
            message="ACTIVE",
            affected_landmarks=[],
            is_hard_invalid=False,
            is_aligned=True,
            left_target_pos=left_target,
            right_target_pos=right_target,
        )

    def capture_baseline(
        self,
        pose: Optional[PoseResult],
        metrics: Optional[SquatObservationMetrics],
    ) -> Optional[ExerciseBaseline]:
        """Capture and anchor reference posture and spatial landmarks at READY."""
        if pose is None or not pose.has_pose or not pose.landmarks:
            return None

        l_sh = pose.get_landmark(11) or pose.get_landmark_by_name("LEFT_SHOULDER")
        r_sh = pose.get_landmark(12) or pose.get_landmark_by_name("RIGHT_SHOULDER")
        l_el = pose.get_landmark(13) or pose.get_landmark_by_name("LEFT_ELBOW")
        r_el = pose.get_landmark(14) or pose.get_landmark_by_name("RIGHT_ELBOW")

        l_sh_pos = (l_sh.x, l_sh.y) if l_sh else None
        r_sh_pos = (r_sh.x, r_sh.y) if r_sh else None
        l_el_pos = (l_el.x, l_el.y) if l_el else None
        r_el_pos = (r_el.x, r_el.y) if r_el else None

        mid_x = (l_sh.x + r_sh.x) / 2.0 if (l_sh and r_sh) else None

        return ExerciseBaseline(
            left_upper_arm_angle=metrics.left_upper_arm if metrics else None,
            right_upper_arm_angle=metrics.right_upper_arm if metrics else None,
            left_elbow_pos=l_el_pos,
            right_elbow_pos=r_el_pos,
            left_shoulder_pos=l_sh_pos,
            right_shoulder_pos=r_sh_pos,
            torso_angle=metrics.torso if metrics else None,
            body_center_x=mid_x,
            proportions=self.proportions_estimator.current_proportions,
            reference_pose=self._current_reference_pose,
        )
