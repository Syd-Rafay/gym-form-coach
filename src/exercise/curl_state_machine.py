"""Bicep curl finite state machine and repetition counter.

Consumes generic joint angles and tracks movement phases with hysteresis thresholds,
range-of-motion validation, baseline extension requirement, and temporal debouncing
for robust real-world repetition counting without false positives.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

from .rep_result import RepResult


class CurlState(str, Enum):
    """Phases of a bicep curl movement."""

    EXTENDED = "EXTENDED"      # Arm straight / extended at starting position
    CURLING = "CURLING"        # Arm actively flexing upward
    CONTRACTED = "CONTRACTED"  # Arm at peak flexion / top of curl
    UNCURLING = "UNCURLING"    # Arm lowering downward toward extension


@dataclass
class CurlThresholds:
    """Configurable hysteresis angle thresholds and temporal timing for bicep curl detection."""

    # Angular thresholds (in degrees)
    extension_angle: float = 140.0    # Angle >= this confirms full extension / resting position
    curling_angle: float = 125.0      # Angle < this triggers transition from EXTENDED to CURLING
    contraction_angle: float = 50.0   # Angle <= this confirms peak contraction (top of curl)
    uncurling_angle: float = 65.0     # Angle > this triggers transition from CONTRACTED to UNCURLING

    # Temporal & debouncing parameters (in frame counts at typical 30 fps)
    min_rep_frames: int = 4           # Minimum duration (frames) across a full cycle to reject glitches
    min_contraction_frames: int = 2   # Minimum consecutive frames in contraction zone to confirm peak
    max_missing_frames: int = 30      # Missing tracking frames before state resets to EXTENDED (~1.0s)

    def __post_init__(self) -> None:
        """Validate threshold hierarchy and temporal parameters."""
        if not (self.contraction_angle < self.uncurling_angle < self.curling_angle < self.extension_angle):
            raise ValueError(
                "Thresholds must satisfy: contraction < uncurling < curling < extension. "
                f"Got ({self.contraction_angle}, {self.uncurling_angle}, {self.curling_angle}, {self.extension_angle})"
            )
        if self.min_rep_frames < 1:
            raise ValueError(f"min_rep_frames must be >= 1, got {self.min_rep_frames}")
        if self.min_contraction_frames < 1:
            raise ValueError(f"min_contraction_frames must be >= 1, got {self.min_contraction_frames}")
        if self.max_missing_frames < 1:
            raise ValueError(f"max_missing_frames must be >= 1, got {self.max_missing_frames}")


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

    def update(
        self,
        angle: Optional[float],
        timestamp_sec: float = 0.0,
    ) -> Tuple[CurlState, int, bool]:
        """Update the state machine with a new angle observation.

        Args:
            angle: Measured elbow angle in degrees (or None if landmark tracking was lost).
            timestamp_sec: Frame timestamp in seconds for duration measurement.

        Returns:
            Tuple[CurlState, int, bool]:
                - current_state: Active CurlState after transition.
                - rep_count: Cumulative completed repetitions.
                - rep_completed: True only on the exact frame a rep finishes.
        """
        t = self.thresholds

        # 1. Handle missing landmark tracking
        if angle is None:
            self._missing_frames_counter += 1
            if self._missing_frames_counter >= t.max_missing_frames:
                # Reset active movement if tracking has been lost for too long
                self._state = CurlState.EXTENDED
                self._frames_in_current_rep = 0
                self._contraction_counter = 0
                self._has_confirmed_extension = False
                self._min_angle_in_rep = 180.0
            return self._state, self._rep_count, False

        self._missing_frames_counter = 0
        self._last_valid_angle = angle
        rep_completed_this_frame = False

        # 2. Check for baseline extension confirmation
        if not self._has_confirmed_extension:
            if angle >= t.extension_angle:
                self._has_confirmed_extension = True
                self._state = CurlState.EXTENDED
            else:
                # Arm started in bent position or unextended pose; wait for full extension
                # before allowing any repetition cycle to initiate
                self._state = CurlState.EXTENDED
                return self._state, self._rep_count, False

        # 3. Track excursion & minimum angle during rep
        if self._state != CurlState.EXTENDED:
            self._frames_in_current_rep += 1
            self._min_angle_in_rep = min(self._min_angle_in_rep, angle)

        # 4. State Transitions
        if self._state == CurlState.EXTENDED:
            if angle < t.curling_angle:
                self._state = CurlState.CURLING
                self._frames_in_current_rep = 1
                self._min_angle_in_rep = angle
                self._rep_start_angle = angle
                self._rep_start_time = timestamp_sec
                self._contraction_counter = 0
            else:
                self._contraction_counter = 0

        elif self._state == CurlState.CURLING:
            if angle <= t.contraction_angle:
                self._contraction_counter += 1
                if self._contraction_counter >= t.min_contraction_frames:
                    self._state = CurlState.CONTRACTED
                    self._contraction_counter = 0
            elif angle >= t.extension_angle:
                # Aborted partial curl: returned to extension without reaching peak contraction
                self._state = CurlState.EXTENDED
                self._frames_in_current_rep = 0
                self._contraction_counter = 0
                self._min_angle_in_rep = 180.0
            else:
                self._contraction_counter = 0

        elif self._state == CurlState.CONTRACTED:
            if angle > t.uncurling_angle:
                self._state = CurlState.UNCURLING
                self._contraction_counter = 0

        elif self._state == CurlState.UNCURLING:
            if angle >= t.extension_angle:
                # Full cycle completion check:
                # Must have reached peak contraction (min_angle <= contraction_angle)
                # and satisfied minimum frame duration
                if (
                    self._min_angle_in_rep <= t.contraction_angle
                    and self._frames_in_current_rep >= t.min_rep_frames
                ):
                    self._state = CurlState.EXTENDED
                    self._rep_count += 1
                    rep_completed_this_frame = True
                    self._last_rep_result = RepResult(
                        rep_number=self._rep_count,
                        arm=self.side,
                        start_time=self._rep_start_time,
                        end_time=timestamp_sec,
                        duration=max(0.0, timestamp_sec - self._rep_start_time),
                        start_angle=self._rep_start_angle,
                        minimum_angle=self._min_angle_in_rep,
                        final_angle=angle,
                        range_of_motion=max(
                            0.0, max(self._rep_start_angle, angle) - self._min_angle_in_rep
                        ),
                        full_rom_achieved=(
                            self._min_angle_in_rep <= t.contraction_angle
                            and angle >= t.extension_angle
                        ),
                        quality_status="VALID",
                    )
                else:
                    self._state = CurlState.EXTENDED

                self._frames_in_current_rep = 0
                self._contraction_counter = 0
                self._min_angle_in_rep = 180.0

            elif angle <= t.contraction_angle:
                # Re-curling before reaching bottom extension
                self._state = CurlState.CONTRACTED
                self._contraction_counter = 0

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
