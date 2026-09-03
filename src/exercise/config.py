"""Exercise configuration models and grip variation definitions.

Defines extensible exercise metadata, grip variations, and grip verification hooks.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

from .curl_state_machine import CurlThresholds
from .tempo import TempoTarget


class ExerciseType(str, Enum):
    """Supported exercise categories."""

    BICEP_CURL = "bicep_curl"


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


@dataclass
class ExerciseConfig:
    """Comprehensive configuration for an exercise and its active variation."""

    exercise_type: ExerciseType = ExerciseType.BICEP_CURL
    display_name: str = "Bicep Curl"
    movement_type: str = "upper_body_pull"
    supported_variations: List[CurlGripVariation] = field(
        default_factory=lambda: [
            CurlGripVariation.SUPINATED,
            CurlGripVariation.NEUTRAL,
            CurlGripVariation.PRONATED,
        ]
    )
    selected_variation: CurlGripVariation = CurlGripVariation.SUPINATED
    target_reps: int = 10
    target_joints: List[str] = field(
        default_factory=lambda: ["left_elbow", "right_elbow", "left_shoulder", "right_shoulder"]
    )
    thresholds: CurlThresholds = field(default_factory=CurlThresholds)
    tempo_target: TempoTarget = field(default_factory=TempoTarget)

    def __post_init__(self) -> None:
        """Sync tempo target into thresholds if not explicitly assigned."""
        if self.thresholds.tempo_target is None:
            self.thresholds.tempo_target = self.tempo_target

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
