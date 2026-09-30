from datetime import datetime
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List, Optional
import uuid

from ..exercise.config import ExerciseConfig, GripVerificationResult
from ..exercise.curl_state_machine import CurlThresholds
from ..exercise.rep_result import RepResult
from ..setup.setup_checker import ExerciseBaseline, SetupFeedback


class SessionState(str, Enum):
    """Session lifecycle states."""

    IDLE = "IDLE"                                # Application launched, waiting for configuration
    CONFIGURING = "CONFIGURING"                  # Selecting variation and target reps
    SIDE_CALIBRATION = "SIDE_CALIBRATION"        # One-time side profile torso calibration
    TRANSITION_TO_FRONT = "TRANSITION_TO_FRONT"  # Side confirmed; waiting for user to face front
    SETUP = "SETUP"                              # Guided front calibration / positioning overlay active
    READY = "READY"                              # Setup position verified & held; ready to start
    CALIBRATION = "CALIBRATION"                  # Practice reps to determine personal user thresholds
    ACTIVE = "ACTIVE"                            # Live exercise set in progress, counting reps
    TEMPORARILY_INVALID = "TEMPORARILY_INVALID"  # User stepped away or posture invalid during set
    RECOVERY = "RECOVERY"                        # User returned to valid posture; debouncing resume
    COMPLETE = "COMPLETE"                        # Target reps achieved, displaying set summary
    EXIT = "EXIT"                                # Session finalized, preparing to terminate


class RepCountingMode(str, Enum):
    """Modes for aggregating left and right repetitions into session completed count."""

    SIMULTANEOUS_PAIRS = "simultaneous_pairs"    # Pairs completed concurrently (min of both)
    MAX_EITHER = "max_either"                    # Higher of left or right count
    SUM_TOTAL = "sum_total"                      # Combined total reps across both arms
    LEFT_ONLY = "left_only"                      # Count only left arm reps
    RIGHT_ONLY = "right_only"                    # Count only right arm reps


@dataclass
class SideCalibrationBaseline:
    """Captured sagittal torso posture baseline from one-time side calibration."""

    sagittal_torso_angle: float = 0.0            # Measured sagittal torso angle (deg from vertical)
    profile_direction: str = "unknown"           # "left", "right", or "unknown"
    is_calibrated: bool = False                  # Whether side calibration has been completed
    timestamp_sec: float = 0.0                   # Session timestamp of calibration


@dataclass
class PracticeRepCalibration:
    """In-memory results from practice-rep calibration stage."""

    calibrated: bool = False
    valid_reps_count: int = 0
    total_attempts: int = 0
    mean_peak_angle: float = 0.0
    mean_extension_angle: float = 0.0
    mean_concentric_duration: float = 0.0
    mean_peak_duration: float = 0.0
    mean_eccentric_duration: float = 0.0
    calibrated_thresholds: Optional[CurlThresholds] = None
    valid_reps: List[RepResult] = field(default_factory=list)
    rejected_reps: List[RepResult] = field(default_factory=list)
    fallback_used: bool = False


@dataclass
class PostRepFeedback:
    """Post-repetition feedback popup summary with 3-second display fade."""

    rep_number: int = 0
    arm: str = "left"
    quality: str = "GOOD"                        # "GOOD" or "BAD"
    quality_faults: List[str] = field(default_factory=list)
    completion_timestamp_sec: float = 0.0
    fade_duration_sec: float = 3.0
    message: Optional[str] = None
    is_practice: bool = False


@dataclass
class WorkoutSession:
    """Consolidated state and telemetry for an entire exercise session."""

    exercise: ExerciseConfig
    state: SessionState = SessionState.CONFIGURING
    target_reps: int = 10
    counting_mode: RepCountingMode = RepCountingMode.SIMULTANEOUS_PAIRS
    left_reps: int = 0
    right_reps: int = 0
    reps: List[RepResult] = field(default_factory=list)
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    elapsed_time: float = 0.0
    setup_feedback: Optional[SetupFeedback] = None
    side_feedback: Optional[Any] = None
    grip_verification: Optional[GripVerificationResult] = None
    baseline: Optional[ExerciseBaseline] = None
    side_baseline: Optional[SideCalibrationBaseline] = None
    practice_calibration: Optional[PracticeRepCalibration] = None
    latest_post_rep_feedback: Optional[PostRepFeedback] = None
    session_id: str = field(
        default_factory=lambda: f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    )

    @property
    def completed_reps(self) -> int:
        """Effective completed reps for the session based on configured counting mode."""
        if self.exercise.is_bilateral:
            return len(self.reps)
        if self.counting_mode == RepCountingMode.MAX_EITHER:
            return max(self.left_reps, self.right_reps)
        elif self.counting_mode == RepCountingMode.SUM_TOTAL:
            return self.left_reps + self.right_reps
        elif self.counting_mode == RepCountingMode.LEFT_ONLY:
            return self.left_reps
        elif self.counting_mode == RepCountingMode.RIGHT_ONLY:
            return self.right_reps
        elif self.counting_mode == RepCountingMode.SIMULTANEOUS_PAIRS:
            return min(self.left_reps, self.right_reps)
        return max(self.left_reps, self.right_reps)

    @property
    def remaining_reps(self) -> int:
        """Reps remaining to reach session target."""
        return max(0, self.target_reps - self.completed_reps)

    @property
    def is_completed(self) -> bool:
        """True if the target rep goal has been met."""
        return self.completed_reps >= self.target_reps

    def add_rep(self, rep: RepResult) -> None:
        """Record a completed rep result in the session history."""
        self.reps.append(rep)
        if rep.arm == "left":
            self.left_reps = max(self.left_reps, rep.rep_number)
        elif rep.arm == "right":
            self.right_reps = max(self.right_reps, rep.rep_number)
        else:
            self.left_reps += 1
            self.right_reps += 1

    def to_summary_dict(self) -> dict:
        """Generate structured summary dictionary of the completed workout session."""
        return {
            "exercise": self.exercise.display_name,
            "variation": self.exercise.variation_display_name,
            "target_reps": self.target_reps,
            "counting_mode": self.counting_mode.value,
            "completed_reps": self.completed_reps,
            "left_reps": self.left_reps,
            "right_reps": self.right_reps,
            "elapsed_time_sec": round(self.elapsed_time, 2),
            "state": self.state.value,
            "total_reps_recorded": len(self.reps),
            "rep_details": [r.to_dict() for r in self.reps],
        }
