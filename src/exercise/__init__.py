"""Exercise analysis, configuration models, state machines, and repetition tracking."""

from .config import (
    CurlGripVariation,
    ExerciseConfig,
    ExerciseType,
    GripVerificationResult,
    GripVerificationStatus,
    MinPhaseDurations,
    PhaseBoundaryAngles,
    RepValidationContext,
    RepValidityRule,
    StartingStanceCriteria,
    WorkingPhaseDirection,
    WristRisesValidityRule,
)
from .curl_state_machine import CurlState, CurlStateMachine, CurlThresholds
from .curl_tracker import BicepCurlTracker, CurlTrackingResult
from .rep_result import RepResult
from .smoothing import AngleSmoothingFilter
from .squat_state_machine import SquatDepthValidityRule, SquatState, SquatStateMachine, SquatThresholds
from .squat_tracker import SquatTracker, SquatTrackingResult
from .tempo import TempoStatus, TempoTarget

__all__ = [
    "ExerciseType",
    "CurlGripVariation",
    "GripVerificationStatus",
    "GripVerificationResult",
    "ExerciseConfig",
    "PhaseBoundaryAngles",
    "WorkingPhaseDirection",
    "MinPhaseDurations",
    "RepValidationContext",
    "RepValidityRule",
    "WristRisesValidityRule",
    "StartingStanceCriteria",
    "RepResult",
    "CurlState",
    "CurlThresholds",
    "CurlStateMachine",
    "AngleSmoothingFilter",
    "BicepCurlTracker",
    "CurlTrackingResult",
    "SquatDepthValidityRule",
    "SquatState",
    "SquatStateMachine",
    "SquatThresholds",
    "SquatTracker",
    "SquatTrackingResult",
    "TempoTarget",
    "TempoStatus",
]
