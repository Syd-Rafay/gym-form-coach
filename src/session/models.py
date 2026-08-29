"""Workout session data models and state lifecycle definitions."""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

from ..exercise.config import ExerciseConfig, GripVerificationResult
from ..exercise.rep_result import RepResult
from ..setup.setup_checker import SetupFeedback


class SessionState(str, Enum):
    """Session lifecycle states."""

    IDLE = "IDLE"                # Application launched, waiting for configuration
    CONFIGURING = "CONFIGURING"  # Selecting variation and target reps
    SETUP = "SETUP"              # Guided calibration / positioning overlay active
    READY = "READY"              # Setup position verified & held; ready to start
    ACTIVE = "ACTIVE"            # Live exercise set in progress, counting reps
    COMPLETE = "COMPLETE"        # Target reps achieved, displaying set summary
    EXIT = "EXIT"                # Session finalized, preparing to terminate


@dataclass
class WorkoutSession:
    """Consolidated state and telemetry for an entire exercise session."""

    exercise: ExerciseConfig
    state: SessionState = SessionState.CONFIGURING
    target_reps: int = 10
    left_reps: int = 0
    right_reps: int = 0
    reps: List[RepResult] = field(default_factory=list)
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    elapsed_time: float = 0.0
    setup_feedback: Optional[SetupFeedback] = None
    grip_verification: Optional[GripVerificationResult] = None

    @property
    def completed_reps(self) -> int:
        """Effective completed reps for the session (max of both arms or total)."""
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
            "completed_reps": self.completed_reps,
            "left_reps": self.left_reps,
            "right_reps": self.right_reps,
            "elapsed_time_sec": round(self.elapsed_time, 2),
            "state": self.state.value,
            "total_reps_recorded": len(self.reps),
            "rep_details": [r.to_dict() for r in self.reps],
        }
