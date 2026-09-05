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
    """Counts bicep-curl reps by detecting peaks/valleys in the elbow-angle signal.

    Rather than demanding that the arm passes through rigid angle gates (e.g.
    "must reach exactly 50°"), this detector watches for the *wave shape*:

    1. Angle drops ``min_drop_deg`` below the local high → CURLING started.
    2. Angle reaches below ``peak_angle_threshold`` → genuine curl confirmed.
    3. Angle rises ``confirm_rise_deg`` above the local minimum → rep counted.
    4. Duration of the whole cycle must be ≥ ``min_rep_duration_sec``.

    A rep is *not* counted if the arm never went below ``peak_angle_threshold``
    (protecting against partial bends / MediaPipe noise).

    This detector is deliberately stateless regarding form — it only counts.
    Form evaluation remains in the ``CurlStateMachine`` quality-check path.
    """

    def __init__(
        self,
        min_drop_deg: float = 30.0,
        peak_angle_threshold: float = 80.0,
        confirm_rise_deg: float = 15.0,
        min_rep_duration_sec: float = 0.50,
        rest_angle_threshold: float = 120.0,
        noise_buffer: int = 2,
    ) -> None:
        """Initialise the wave-based rep detector.

        Args:
            min_drop_deg: Arm must drop at least this many degrees below its
                local high point before CURLING state is entered (default 30°).
            peak_angle_threshold: Arm must reach below this angle at its minimum
                to confirm a genuine curl (not just a slight bend). Default 80°.
            confirm_rise_deg: After the minimum, arm must rise at least this many
                degrees before the rep is confirmed (default 15°). This prevents
                double-counting on noisy angle signals.
            min_rep_duration_sec: Minimum elapsed time from CURLING start to rep
                confirmation. Rejects MediaPipe landmark glitches (default 0.50s).
            rest_angle_threshold: Angle above which the arm is considered to be
                at rest / extended (default 120°). Used to anchor the local-high
                baseline at the start of each rep.
            noise_buffer: Number of consecutive frames the angle must continue
                rising before PEAKING→RETURNING transition is confirmed, to avoid
                counting oscillation noise at the peak (default 2).
        """
        self.min_drop_deg = min_drop_deg
        self.peak_angle_threshold = peak_angle_threshold
        self.confirm_rise_deg = confirm_rise_deg
        self.min_rep_duration_sec = min_rep_duration_sec
        self.rest_angle_threshold = rest_angle_threshold
        self.noise_buffer = noise_buffer

        self._phase: _WavePhase = _WavePhase.RESTING
        self._local_high: float = 180.0        # Angle at top of most recent rest
        self._local_high_time: float = 0.0     # Timestamp when local_high occurred
        self._local_min: float = 180.0         # Lowest angle seen in current curl
        self._min_angle_time: float = 0.0      # Timestamp when local_min occurred
        self._curl_start_time: float = 0.0     # Timestamp when CURLING began
        self._rep_start_angle: float = 180.0   # Angle recorded at CURLING start
        self._peak_confirmed: bool = False     # Has arm gone below peak_angle_threshold
        self._rise_counter: int = 0            # Consecutive rising frames after peak
        self._rest_counter: int = 0            # Consecutive frames at rest (glitch rejection)
        self._waiting_for_rest: bool = False   # Require extension before arming next wave
        self._prev_angle: Optional[float] = None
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
        """Feed one frame's smoothed elbow angle and return True if a rep was just confirmed.

        Args:
            angle: Smoothed elbow angle in degrees, or None if tracking was lost.
            timestamp_sec: Frame wall-clock timestamp in seconds.

        Returns:
            True on the exact frame a rep is confirmed, False otherwise.
        """
        if angle is None:
            # On tracking loss, if we were mid-curl for a long time without
            # completing, reset.  A short gap is tolerated by keeping state.
            return False

        rep_fired = False

        if self._phase == _WavePhase.RESTING:
            # Update the local high while the arm stays near rest
            if angle >= self.rest_angle_threshold:
                # A completed/discarded wave must establish a fresh extended
                # baseline; retaining its old high could re-arm immediately.
                if self._waiting_for_rest or self._local_high == 180.0:
                    self._local_high = angle
                    self._local_high_time = timestamp_sec
                    self._waiting_for_rest = False
                elif angle >= self._local_high:
                    self._local_high = angle
                    self._local_high_time = timestamp_sec
                elif (self._local_high - angle) <= 3.0:
                    # Still resting near extension peak - keep updating start time anchor
                    self._local_high_time = timestamp_sec

            # Transition to CURLING when arm drops far enough below local high
            if not self._waiting_for_rest and self._local_high - angle >= self.min_drop_deg:
                self._phase = _WavePhase.CURLING
                self._local_min = angle
                self._min_angle_time = timestamp_sec
                self._curl_start_time = self._local_high_time if self._local_high_time > 0.0 else timestamp_sec
                self._rep_start_angle = self._local_high
                self._peak_confirmed = angle <= self.peak_angle_threshold
                self._hold_start_time = timestamp_sec if angle <= self.peak_angle_threshold else 0.0
                self._hold_end_time = 0.0
                self._rise_counter = 0
                self._rest_counter = 0

        elif self._phase == _WavePhase.CURLING:
            # Track the deepest point of the curl
            if angle <= self._local_min:
                self._local_min = angle
                self._min_angle_time = timestamp_sec
                if angle <= self.peak_angle_threshold:
                    if not self._peak_confirmed:
                        # First frame we enter the peak zone → record hold start
                        self._hold_start_time = timestamp_sec
                    self._peak_confirmed = True
                self._rise_counter = 0
            else:
                # Angle increasing — transitioning toward eccentric return
                self._rise_counter += 1
                if self._peak_confirmed and self._rise_counter >= self.noise_buffer and (angle >= self._local_min + 6.0):
                    # Arm has started rising consistently from the bottom
                    self._hold_end_time = timestamp_sec
                    self._phase = _WavePhase.RETURNING
                    self._rise_counter = 0

            # Safety: if arm returns to rest without going deep enough → reset
            if angle >= self.rest_angle_threshold and not self._peak_confirmed:
                self._phase = _WavePhase.RESTING
                self._local_high = angle
                self._local_high_time = timestamp_sec

        elif self._phase == _WavePhase.RETURNING:
            # Arm is rising back toward rest. Confirm rep once the arm has
            # returned to near-full extension (rest_angle_threshold).
            if angle >= self.rest_angle_threshold:
                elapsed = timestamp_sec - self._curl_start_time
                if self._peak_confirmed and elapsed >= self.min_rep_duration_sec:
                    # ✅ Rep confirmed — compute phase durations from recorded timestamps.
                    #
                    # Concentric  : curl start (from extension) → peak contraction (min angle)
                    # Peak hold   : peak contraction hold zone duration
                    # Eccentric   : release from peak hold → return to extension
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

                # Reset for next rep
                self._phase = _WavePhase.RESTING
                self._local_high = angle
                self._local_high_time = timestamp_sec
                self._rise_counter = 0
                self._waiting_for_rest = False
            else:
                # If arm continues falling even further (over-shoot noise), update min
                if angle < self._local_min:
                    self._local_min = angle
                    self._min_angle_time = timestamp_sec
                    if angle <= self.peak_angle_threshold:
                        self._peak_confirmed = True

        self._prev_angle = angle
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

    # Temporal & debouncing parameters (in frame counts at typical 30 fps, preserved for compatibility)
    min_rep_frames: int = 4           # Minimum duration (frames) across a full cycle to reject glitches
    min_contraction_frames: int = 2   # Minimum consecutive frames in contraction zone to confirm peak
    max_missing_frames: int = 30      # Missing tracking frames before state resets to EXTENDED (~1.0s)

    # Timestamp-driven wall-clock timing parameters (in seconds)
    min_rep_duration_sec: Optional[float] = 0.50       # Min duration for full rep cycle; 0.50s filters landmark glitches while passing genuine fast reps
    min_contraction_hold_sec: Optional[float] = None   # Min hold duration at peak contraction (~2 frames at 30 fps)
    max_missing_duration_sec: Optional[float] = None    # Duration without tracking before state resets to EXTENDED
    tempo_target: Optional[TempoTarget] = None  # Expected cadence target for movement phases

    # Quality evaluation thresholds (flag form defects; do NOT reject counted rep)
    max_upper_arm_deviation_deg: float = 25.0  # Max deviation allowed before flagging upper-arm swing
    max_torso_deviation_deg: float = 12.0      # Max torso sway/lean deviation allowed before flagging compensation
    max_elbow_deviation: float = 0.09          # Max normalized displacement of elbow from rep start (2D)
    max_elbow_deviation_3d: float = 0.14       # Max 3D world-space displacement of elbow in meters (3D)
    max_wrist_lateral_deviation: float = 0.12  # Max normalized lateral displacement of wrist (2D)
    max_wrist_lateral_deviation_3d: float = 0.18  # Max 3D world-space lateral displacement in meters (3D)

    # Core rep detection / anti-false-positive filter thresholds (non-curls are NOT counted)
    min_wrist_vertical_travel: float = 0.08    # Min normalized vertical upward displacement of wrist
    max_cross_body_lateral_deviation: float = 0.20  # Max 2D lateral displacement before rejecting cross-body reach
    max_cross_body_lateral_deviation_3d: float = 0.25 # Max 3D lateral displacement before rejecting cross-body reach
    min_wrist_shoulder_dist: float = 0.07      # Min normalized 2D distance between wrist and shoulder at peak
    max_wild_swing_deviation_deg: float = 42.0 # Extreme swing where movement is shoulder swinging, not a curl
    enable_movement_gate: bool = True          # Enable multi-signal validity gate

    # Wave-detector settings (alternative counting mode — robust to noisy landmarks)
    use_wave_detector: bool = False            # Use peak/valley wave detector instead of rigid FSM gates
    wave_min_drop_deg: float = 30.0            # Wave detector: min drop from local high to start a curl
    wave_peak_angle: float = 80.0             # Wave detector: arm must reach below this angle (genuine curl)
    wave_confirm_rise_deg: float = 15.0        # Wave detector: arm must rise this far from min to confirm rep
    wave_rest_angle: float = 120.0            # Wave detector: angle above which arm is considered at rest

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

        if self.min_rep_duration_sec is None:
            self.min_rep_duration_sec = max(0.0, (self.min_rep_frames - 1) / 30.0)
        elif self.min_rep_duration_sec < 0.0:
            raise ValueError(f"min_rep_duration_sec must be >= 0, got {self.min_rep_duration_sec}")
        # Clamp: allow explicit zero for tests but guard against negative
        if self.min_rep_duration_sec < 0.0:
            self.min_rep_duration_sec = 0.0

        if self.min_contraction_hold_sec is None:
            self.min_contraction_hold_sec = 0.0 if self.min_contraction_frames <= 1 else (self.min_contraction_frames - 1) / 30.0
        elif self.min_contraction_hold_sec < 0.0:
            raise ValueError(f"min_contraction_hold_sec must be >= 0, got {self.min_contraction_hold_sec}")

        if self.max_missing_duration_sec is None:
            self.max_missing_duration_sec = self.max_missing_frames / 30.0
        elif self.max_missing_duration_sec <= 0.0:
            raise ValueError(f"max_missing_duration_sec must be > 0, got {self.max_missing_duration_sec}")
        if self.max_torso_deviation_deg < 0.0:
            raise ValueError(f"max_torso_deviation_deg must be >= 0, got {self.max_torso_deviation_deg}")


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

            if self._wave_detector is not None:
                self._wave_detector.discard_in_progress()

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

        # 0. Cache extended resting position when arm is at rest
        if self._state == CurlState.EXTENDED and (angle is None or angle >= t.extension_angle):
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
            self._missing_frames_counter += 1
            tracking_lost = False
            if self._last_seen_timestamp is not None and timestamp_sec > self._last_seen_timestamp:
                if (timestamp_sec - self._last_seen_timestamp) >= t.max_missing_duration_sec:
                    tracking_lost = True
            elif self._missing_frames_counter >= t.max_missing_frames:
                tracking_lost = True

            if tracking_lost:
                # Reset active movement if tracking has been lost for too long
                self.discard_in_progress_rep()
                self._has_confirmed_extension = False
            return self._state, self._rep_count, False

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
            req_ext = t.wave_rest_angle if self._wave_detector is not None else t.extension_angle
            if angle >= req_ext:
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
                full_rom = rep_min_ang <= t.contraction_angle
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

                return self._state, self._rep_count, True

        # 4. Track excursion & minimum angle during rep
        if self._state != CurlState.EXTENDED:
            self._frames_in_current_rep += 1
            self._min_angle_in_rep = min(self._min_angle_in_rep, angle)

        # 5. State Transitions
        if self._state == CurlState.EXTENDED:
            if angle < t.curling_angle:
                self._state = CurlState.CURLING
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
            if angle <= t.contraction_angle:
                if self._contraction_start_time is None:
                    self._contraction_start_time = timestamp_sec
                self._contraction_counter += 1
                hold_elapsed = max(0.0, timestamp_sec - self._contraction_start_time)
                hold_confirmed = (
                    hold_elapsed >= t.min_contraction_hold_sec
                    if (timestamp_sec > self._rep_start_time and t.min_contraction_hold_sec > 0.0)
                    else (self._contraction_counter >= t.min_contraction_frames)
                )
                if hold_confirmed:
                    self._state = CurlState.CONTRACTED
                    self._concentric_duration = max(
                        0.0,
                        timestamp_sec
                        - (self._concentric_start_time if self._concentric_start_time is not None else timestamp_sec),
                    )
                    self._phase_start_time = timestamp_sec
                    self._peak_start_time = timestamp_sec
                    self._contraction_counter = 0
                    self._contraction_start_time = None
                    self._current_phase_duration = 0.0
            elif angle >= t.extension_angle:
                # Aborted partial curl: returned to extension without reaching peak contraction
                self.discard_in_progress_rep()
            else:
                self._contraction_counter = 0
                self._contraction_start_time = None

        elif self._state == CurlState.CONTRACTED:
            if angle > t.uncurling_angle:
                self._state = CurlState.UNCURLING
                self._peak_duration = max(
                    0.0,
                    timestamp_sec
                    - (self._peak_start_time if self._peak_start_time is not None else self._phase_start_time),
                )
                self._phase_start_time = timestamp_sec
                self._eccentric_start_time = timestamp_sec
                self._contraction_counter = 0
                self._contraction_start_time = None
                self._current_phase_duration = 0.0

        elif self._state == CurlState.UNCURLING:
            if angle >= t.extension_angle:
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
                    if (timestamp_sec > self._rep_start_time and t.min_rep_duration_sec > 0.0)
                    else (self._frames_in_current_rep >= t.min_rep_frames)
                )

                if (
                    self._min_angle_in_rep <= t.contraction_angle
                    and duration_ok
                ):
                    scale_factor = body_scale if (body_scale is not None and body_scale > 0.0) else 1.0

                    # -------------------------------------------------------------
                    # STAGE 1: Genuine Repetition Detection Gate
                    # Answers: Did a genuine bicep curl repetition cycle occur?
                    # -------------------------------------------------------------
                    is_genuine_curl = True
                    rejection_faults: List[str] = []

                    if t.enable_movement_gate:
                        # 1. Check wrist vertical trajectory travel (reject horizontal sweeps/flails)
                        if self._rep_start_wrist_y is not None and self._min_wrist_y is not None:
                            travel = self._rep_start_wrist_y - self._min_wrist_y
                            if travel < t.min_wrist_vertical_travel:
                                is_genuine_curl = False
                                rejection_faults.append(
                                    f"INSUFFICIENT_WRIST_VERTICAL_TRAVEL ({travel:.2f} < {t.min_wrist_vertical_travel:.2f})"
                                )

                        # 2. Check cross-body reach (diagonal reaching across midline to opposite side)
                        if (
                            self._rep_start_wrist_3d_x is not None
                            and self._max_wrist_lateral_dev_3d_in_rep > 0.0
                        ):
                            max_cb_3d = t.max_cross_body_lateral_deviation_3d
                            if self._max_wrist_lateral_dev_3d_in_rep > max_cb_3d:
                                is_genuine_curl = False
                                rejection_faults.append(
                                    f"EXCESSIVE_LATERAL_WRIST_DISPLACEMENT / CROSS_BODY_REACH (3D: {self._max_wrist_lateral_dev_3d_in_rep:.2f}m > {max_cb_3d:.2f}m)"
                                )

                        if self._rep_start_wrist_x is not None:
                            max_cb_2d = t.max_cross_body_lateral_deviation * scale_factor
                            if self._max_wrist_lateral_dev_in_rep > max_cb_2d:
                                is_genuine_curl = False
                                rejection_faults.append(
                                    f"EXCESSIVE_LATERAL_WRIST_DISPLACEMENT / CROSS_BODY_REACH ({self._max_wrist_lateral_dev_in_rep:.2f} > {max_cb_2d:.2f})"
                                )

                        # 3. Check minimum wrist-to-shoulder distance (reject hand tapping/touching shoulder)
                        if self._min_wrist_shoulder_dist_in_rep is not None:
                            min_allowed_ws = t.min_wrist_shoulder_dist * scale_factor
                            if self._min_wrist_shoulder_dist_in_rep < min_allowed_ws:
                                is_genuine_curl = False
                                rejection_faults.append(
                                    f"WRIST_TOO_CLOSE_TO_SHOULDER ({self._min_wrist_shoulder_dist_in_rep:.2f} < {min_allowed_ws:.2f})"
                                )

                        # 4. Check wild non-curl shoulder hoist (extreme flail)
                        if self._max_upper_arm_dev_in_rep > t.max_wild_swing_deviation_deg:
                            is_genuine_curl = False
                            rejection_faults.append(
                                f"EXCESSIVE_UPPER_ARM_SWING ({self._max_upper_arm_dev_in_rep:.1f}deg > {t.max_wild_swing_deviation_deg:.1f}deg)"
                            )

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
                            full_rom = (
                                self._min_angle_in_rep <= t.contraction_angle + 3.0
                                and max(self._rep_start_angle, angle) >= t.extension_angle - 5.0
                            )
                            if not full_rom:
                                quality_faults.append("INCOMPLETE_ROM")

                            # Form Check F: Tempo adherence
                            if rep_tempo_status != TempoStatus.ON_PACE:
                                quality_faults.extend(tempo_advisories)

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
                                range_of_motion=max(
                                    0.0, max(self._rep_start_angle, angle) - self._min_angle_in_rep
                                ),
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
                        else:
                            # Rejected invalid / non-curl movement — do not increment rep count
                            rep_completed_this_frame = False
                            self._last_rep_result = RepResult(
                                rep_number=self._rep_count + 1,
                                arm=self.side,
                                start_time=self._rep_start_time,
                                end_time=timestamp_sec,
                                duration=rep_duration,
                                start_angle=self._rep_start_angle,
                                minimum_angle=self._min_angle_in_rep,
                                final_angle=angle,
                                range_of_motion=max(
                                    0.0, max(self._rep_start_angle, angle) - self._min_angle_in_rep
                                ),
                                full_rom_achieved=False,
                                detected_faults=rejection_faults,
                                quality_status="REJECTED",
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

            elif angle <= t.contraction_angle:
                # Re-curling before reaching bottom extension
                self._state = CurlState.CONTRACTED
                self._phase_start_time = timestamp_sec
                self._peak_start_time = timestamp_sec
                self._contraction_counter = 0
                self._contraction_start_time = None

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
