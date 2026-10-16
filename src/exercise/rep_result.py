"""Per-repetition performance and measurement data model."""

from dataclasses import dataclass, field
from typing import List


@dataclass
class RepResult:
    """Detailed record of a single completed repetition."""

    rep_number: int
    arm: str                         # "left", "right", or "bilateral"
    start_time: float                # Timestamp in seconds when curl initiated
    end_time: float                  # Timestamp in seconds when curl completed
    duration: float                  # Total movement duration (end_time - start_time)
    start_angle: float               # Elbow angle at start of upward flexion
    minimum_angle: float             # Peak contraction angle (deepest flexion reached)
    final_angle: float               # Elbow angle upon returning to extension
    range_of_motion: float           # Excursion magnitude (max(start, final) - minimum_angle)
    full_rom_achieved: bool = True   # True if both contraction and extension bounds met
    detected_faults: List[str] = field(default_factory=list)  # Form deviation flags
    quality_status: str = "VALID"    # Legacy status label ("VALID", "GOOD", "BAD", "REJECTED")
    counted: bool = True             # True if repetition satisfied genuine curl cycle and counted
    quality: str = "GOOD"            # Execution technique outcome: "GOOD" or "BAD"
    quality_faults: List[str] = field(default_factory=list)  # Form flaws and tempo defects
    concentric_duration: float = 0.0 # Duration in seconds of lifting phase
    peak_duration: float = 0.0       # Duration in seconds of peak contraction hold
    eccentric_duration: float = 0.0  # Duration in seconds of lowering phase
    tempo_status: str = "ON_PACE"    # Overall tempo assessment ("ON_PACE", "TOO_FAST", "TOO_SLOW")
    tempo_advisories: List[str] = field(default_factory=list)  # Specific tempo coaching observations
    discard_reason: str = ""  # Non-empty when rep was discarded mid-cycle (batch mode only)

    def to_dict(self) -> dict:
        """Convert rep result to dictionary for serialization or logging."""
        return {
            "rep_number": self.rep_number,
            "arm": self.arm,
            "start_time": round(self.start_time, 3),
            "end_time": round(self.end_time, 3),
            "duration": round(self.duration, 3),
            "start_angle": round(self.start_angle, 2),
            "minimum_angle": round(self.minimum_angle, 2),
            "final_angle": round(self.final_angle, 2),
            "range_of_motion": round(self.range_of_motion, 2),
            "full_rom_achieved": self.full_rom_achieved,
            "detected_faults": self.detected_faults,
            "quality_status": self.quality_status,
            "counted": self.counted,
            "quality": self.quality,
            "quality_faults": self.quality_faults,
            "concentric_duration": round(self.concentric_duration, 3),
            "peak_duration": round(self.peak_duration, 3),
            "eccentric_duration": round(self.eccentric_duration, 3),
            "tempo_status": self.tempo_status,
            "tempo_advisories": self.tempo_advisories,
            "discard_reason": self.discard_reason,
        }
