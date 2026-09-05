"""Repetition tempo targets, phase timing analytics, and pacing feedback models.

Defines:
- TempoTarget: Configurable expected durations for concentric, peak, and eccentric phases.
- TempoStatus: High-level pacing assessment (ON_PACE, TOO_FAST, TOO_SLOW).
- Evaluation helpers for live movement and completed repetition cadence.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple


class TempoStatus(str, Enum):
    """Pacing assessment for a movement phase or completed repetition."""

    ON_PACE = "ON_PACE"
    TOO_FAST = "TOO_FAST"
    TOO_SLOW = "TOO_SLOW"


@dataclass(frozen=True)
class TempoTarget:
    """Configurable target durations in seconds for repetition movement phases.

    Defaults are calibrated from real-world ~15 FPS webcam recordings where the
    wrist transit through the concentric/eccentric angular range spans 1-3 frames
    (0.06-0.20 s) while the user holds peak contraction for 0.3-2.0 s.

    Sub-phase durations (concentric/eccentric) depend heavily on frame rate and
    where the state-machine thresholds fire, so their tolerances are intentionally
    wide. The most reliable signal is total repetition duration, which is captured
    regardless of FPS.

    Attributes:
        concentric_sec: Desired lifting duration (muscle shortening).
        peak_hold_sec: Desired pause/isometric squeeze duration at maximum contraction.
        eccentric_sec: Desired lowering duration (muscle lengthening under control).
        tolerance_sec: Permissible deviation window before flagging pace deviations.
        min_total_rep_sec: Minimum total rep duration before flagging ballistic rep.
        max_total_rep_sec: Maximum total rep duration before flagging excessively slow rep.
    """

    concentric_sec: float = 0.5
    peak_hold_sec: float = 0.5
    eccentric_sec: float = 0.5
    tolerance_sec: float = 0.70
    min_total_rep_sec: float = 0.5
    max_total_rep_sec: float = 5.0

    def __post_init__(self) -> None:
        """Validate that all target durations are non-negative."""
        if self.concentric_sec < 0.0:
            raise ValueError(f"concentric_sec must be >= 0, got {self.concentric_sec}")
        if self.peak_hold_sec < 0.0:
            raise ValueError(f"peak_hold_sec must be >= 0, got {self.peak_hold_sec}")
        if self.eccentric_sec < 0.0:
            raise ValueError(f"eccentric_sec must be >= 0, got {self.eccentric_sec}")
        if self.tolerance_sec < 0.0:
            raise ValueError(f"tolerance_sec must be >= 0, got {self.tolerance_sec}")

    @property
    def total_target_duration(self) -> float:
        """Total expected duration across all active repetition phases."""
        return self.concentric_sec + self.peak_hold_sec + self.eccentric_sec


def evaluate_phase_cadence(
    phase_name: str,
    elapsed_sec: float,
    target: TempoTarget,
) -> Tuple[TempoStatus, Optional[str]]:
    """Evaluate live pacing for an active movement phase.

    Args:
        phase_name: Name of active phase ('CURLING' / 'concentric', 'CONTRACTED' / 'peak', 'UNCURLING' / 'eccentric').
        elapsed_sec: Elapsed seconds accumulated in the current phase.
        target: Active TempoTarget configuration.

    Returns:
        Tuple[TempoStatus, Optional[str]]: (Pacing status, Coaching feedback string).
    """
    normalized = phase_name.strip().upper()

    if normalized in ("CURLING", "CONCENTRIC"):
        target_sec = target.concentric_sec
        tol = target.tolerance_sec
        # Use max(0.05, ...) floor so tolerances work even at very low FPS
        min_allowed = max(0.05, target_sec - tol)
        if elapsed_sec < min_allowed:
            return TempoStatus.TOO_FAST, "Fast lift - control the movement"
        elif elapsed_sec > target_sec + tol:
            return TempoStatus.TOO_SLOW, "Power through the lift"
        return TempoStatus.ON_PACE, "Good pace - smooth lift"

    elif normalized in ("CONTRACTED", "PEAK"):
        target_sec = target.peak_hold_sec
        if elapsed_sec < target_sec:
            return TempoStatus.ON_PACE, "Squeeze and hold"
        return TempoStatus.ON_PACE, "Good squeeze"

    elif normalized in ("UNCURLING", "ECCENTRIC"):
        target_sec = target.eccentric_sec
        tol = target.tolerance_sec
        # Use max(0.05, ...) floor so tolerances work even at very low FPS
        min_allowed = max(0.05, target_sec - tol)
        if elapsed_sec < min_allowed:
            return TempoStatus.TOO_FAST, "Slow down lowering - control descent"
        elif elapsed_sec > target_sec + tol:
            return TempoStatus.TOO_SLOW, "Return to extension"
        return TempoStatus.ON_PACE, "Controlled descent"

    return TempoStatus.ON_PACE, None


def evaluate_rep_tempo(
    concentric_duration: float,
    peak_duration: float,
    eccentric_duration: float,
    target: Optional[TempoTarget] = None,
    total_rep_duration: Optional[float] = None,
) -> Tuple[TempoStatus, List[str]]:
    """Evaluate overall repetition cadence against target and produce non-rejecting advisories.

    Sub-phase durations (concentric / eccentric) depend heavily on camera frame-rate and
    where the angular thresholds happen to fire.  At 15 FPS these can be as short as one
    frame (~0.067 s) even for a perfectly controlled rep.  The primary quality signal for
    overall tempo is therefore the *total* rep duration, with sub-phase times used only to
    flag genuinely ballistic (>10 × target) movements.

    Args:
        concentric_duration: Seconds spent in concentric (lifting) phase.
        peak_duration: Seconds spent in peak contraction hold.
        eccentric_duration: Seconds spent in eccentric (lowering) phase.
        target: Configured tempo targets (uses default if None).
        total_rep_duration: Optional full rep cycle duration used for holistic pacing check.

    Returns:
        Tuple[TempoStatus, List[str]]: (Overall pacing classification, List of tempo advisory notes).
    """
    t = target or TempoTarget()
    advisories: List[str] = []
    status = TempoStatus.ON_PACE

    # -----------------------------------------------------------------------
    # Primary check: total repetition duration
    # This is reliable regardless of FPS because it spans from EXTENDED→EXTENDED.
    # -----------------------------------------------------------------------
    if total_rep_duration is not None:
        if total_rep_duration < t.min_total_rep_sec:
            advisories.append(
                f"REP_TOO_FAST (total {total_rep_duration:.2f}s < {t.min_total_rep_sec:.2f}s minimum)"
            )
            status = TempoStatus.TOO_FAST
        elif total_rep_duration > t.max_total_rep_sec:
            advisories.append(
                f"REP_TOO_SLOW (total {total_rep_duration:.2f}s > {t.max_total_rep_sec:.2f}s maximum)"
            )
            status = TempoStatus.TOO_SLOW

    # -----------------------------------------------------------------------
    # Secondary advisory checks: sub-phase durations
    # Tolerances use max(0.05, ...) so that a single-frame transition at 15 FPS
    # (~0.067 s) is not incorrectly flagged as "fast" when the target - tolerance
    # would be >= 0.20 s with a stricter floor.
    # -----------------------------------------------------------------------

    # 1. Eccentric (lowering) control is the most critical for strength & safety
    min_allowed_ecc = max(0.05, t.eccentric_sec - t.tolerance_sec)
    max_allowed_ecc = t.eccentric_sec + t.tolerance_sec

    if eccentric_duration > 0.0 and eccentric_duration < min_allowed_ecc:
        advisories.append(
            f"FAST_ECCENTRIC ({eccentric_duration:.2f}s < {min_allowed_ecc:.2f}s; target {t.eccentric_sec:.1f}s)"
        )
        if status == TempoStatus.ON_PACE:
            status = TempoStatus.TOO_FAST
    elif eccentric_duration > max_allowed_ecc:
        advisories.append(
            f"SLOW_ECCENTRIC ({eccentric_duration:.2f}s > {max_allowed_ecc:.2f}s; target {t.eccentric_sec:.1f}s)"
        )
        if status == TempoStatus.ON_PACE:
            status = TempoStatus.TOO_SLOW

    # 2. Concentric (lifting) pacing advisory
    min_allowed_con = max(0.05, t.concentric_sec - t.tolerance_sec)
    max_allowed_con = t.concentric_sec + t.tolerance_sec

    if concentric_duration > 0.0 and concentric_duration < min_allowed_con:
        advisories.append(
            f"FAST_CONCENTRIC ({concentric_duration:.2f}s < {min_allowed_con:.2f}s; target {t.concentric_sec:.1f}s)"
        )
        if status == TempoStatus.ON_PACE:
            status = TempoStatus.TOO_FAST
    elif concentric_duration > max_allowed_con:
        advisories.append(
            f"SLOW_CONCENTRIC ({concentric_duration:.2f}s > {max_allowed_con:.2f}s; target {t.concentric_sec:.1f}s)"
        )
        if status == TempoStatus.ON_PACE:
            status = TempoStatus.TOO_SLOW

    # 3. Peak hold advisory
    min_allowed_peak = max(0.05, t.peak_hold_sec - t.tolerance_sec)
    if peak_duration > 0.0 and peak_duration < min_allowed_peak and t.peak_hold_sec > 0.1:
        advisories.append(
            f"BRIEF_PEAK_HOLD ({peak_duration:.2f}s < {min_allowed_peak:.2f}s; target {t.peak_hold_sec:.1f}s)"
        )

    return status, advisories
