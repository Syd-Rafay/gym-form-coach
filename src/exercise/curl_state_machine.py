"""Bicep curl finite state machine and repetition counter.

Consumes generic joint angles and tracks movement phases with hysteresis thresholds.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple


class CurlState(str, Enum):
    """Phases of a bicep curl movement."""

    EXTENDED = "EXTENDED"      # Arm straight / extended at starting position
    CURLING = "CURLING"        # Arm actively flexing upward
    CONTRACTED = "CONTRACTED"  # Arm at peak flexion / top of curl
    UNCURLING = "UNCURLING"    # Arm lowering downward toward extension


@dataclass
class CurlThresholds:
    """Configurable hysteresis angle thresholds (in degrees) for bicep curl detection."""

    extension_angle: float = 145.0    # Angle >= this confirms full extension
    curling_angle: float = 130.0      # Angle < this triggers transition from EXTENDED to CURLING
    contraction_angle: float = 50.0   # Angle <= this confirms peak contraction (top of curl)
    uncurling_angle: float = 65.0     # Angle > this triggers transition from CONTRACTED to UNCURLING

    def __post_init__(self) -> None:
        """Validate threshold hierarchy consistency."""
        if not (self.contraction_angle < self.uncurling_angle < self.curling_angle < self.extension_angle):
            raise ValueError(
                "Thresholds must satisfy: contraction < uncurling < curling < extension. "
                f"Got ({self.contraction_angle}, {self.uncurling_angle}, {self.curling_angle}, {self.extension_angle})"
            )


class CurlStateMachine:
    """Single-arm finite state machine tracking bicep curl repetitions and movement phases."""

    def __init__(
        self,
        thresholds: Optional[CurlThresholds] = None,
        initial_state: CurlState = CurlState.EXTENDED,
    ) -> None:
        """Initialize curl state machine with thresholds and initial state.

        Args:
            thresholds: Angle threshold configuration (uses defaults if None).
            initial_state: Initial state of the machine (default: EXTENDED).
        """
        self.thresholds: CurlThresholds = thresholds or CurlThresholds()
        self._state: CurlState = initial_state
        self._rep_count: int = 0
        self._last_valid_angle: Optional[float] = None

    @property
    def state(self) -> CurlState:
        """Return the current movement state."""
        return self._state

    @property
    def rep_count(self) -> int:
        """Return the count of fully completed repetitions."""
        return self._rep_count

    @property
    def last_valid_angle(self) -> Optional[float]:
        """Return the last processed valid angle."""
        return self._last_valid_angle

    def update(self, angle: Optional[float]) -> Tuple[CurlState, int, bool]:
        """Update the state machine with a new angle observation.

        Args:
            angle: Measured elbow angle in degrees (or None if landmark tracking was lost).

        Returns:
            Tuple[CurlState, int, bool]:
                - current_state: Active CurlState after transition.
                - rep_count: Cumulative completed repetitions.
                - rep_completed: True only on the exact frame a rep finishes.
        """
        if angle is None:
            return self._state, self._rep_count, False

        self._last_valid_angle = angle
        rep_completed_this_frame = False
        t = self.thresholds

        if self._state == CurlState.EXTENDED:
            if angle <= t.contraction_angle:
                # Fast motion straight to peak contraction
                self._state = CurlState.CONTRACTED
            elif angle < t.curling_angle:
                self._state = CurlState.CURLING

        elif self._state == CurlState.CURLING:
            if angle <= t.contraction_angle:
                self._state = CurlState.CONTRACTED
            elif angle >= t.extension_angle:
                # Aborted partial curl: returned to extension without reaching contraction
                self._state = CurlState.EXTENDED

        elif self._state == CurlState.CONTRACTED:
            if angle >= t.extension_angle:
                # Fast motion straight to extension (full rep)
                self._state = CurlState.EXTENDED
                self._rep_count += 1
                rep_completed_this_frame = True
            elif angle > t.uncurling_angle:
                self._state = CurlState.UNCURLING

        elif self._state == CurlState.UNCURLING:
            if angle >= t.extension_angle:
                # Successful full cycle completion!
                self._state = CurlState.EXTENDED
                self._rep_count += 1
                rep_completed_this_frame = True
            elif angle <= t.contraction_angle:
                # Re-curling before reaching bottom extension
                self._state = CurlState.CONTRACTED

        return self._state, self._rep_count, rep_completed_this_frame

    def reset(self, initial_state: CurlState = CurlState.EXTENDED) -> None:
        """Reset state machine counts and phase to initial values."""
        self._state = initial_state
        self._rep_count = 0
        self._last_valid_angle = None
