"""Unit tests for SquatTracker and SquatTrackingResult."""

import pytest

from src.exercise.config import ExerciseConfig, build_squat_config
from src.exercise.squat_state_machine import (
    SquatDepthValidityRule,
    SquatState,
    SquatThresholds,
)
from src.exercise.squat_tracker import SquatTracker, SquatTrackingResult


# ---------------------------------------------------------------------------
# 4a. Default construction
# ---------------------------------------------------------------------------

def test_squat_tracker_default_construction() -> None:
    """4a. SquatTracker() constructs without error and exposes a SquatThresholds-backed config."""
    tracker = SquatTracker()

    # Config must exist and thresholds must be SquatThresholds
    assert tracker.config is not None
    assert isinstance(tracker.thresholds, SquatThresholds)

    # State machine must be in the initial standing state
    assert tracker.state == SquatState.STANDING
    assert tracker.reps == 0
    assert tracker.last_rep is None


def test_squat_tracker_default_construction_no_args_uses_squat_depth_validity_rule() -> None:
    """4a-ext. Default SquatTracker's thresholds use SquatDepthValidityRule."""
    tracker = SquatTracker()
    # The default build_squat_config() wires SquatDepthValidityRule
    assert tracker.thresholds.validity_rule is not None
    assert isinstance(tracker.thresholds.validity_rule, SquatDepthValidityRule)


def test_squat_tracker_construction_with_explicit_config() -> None:
    """4a-ext. SquatTracker constructed with an explicit config uses that config's thresholds."""
    cfg = build_squat_config()
    tracker = SquatTracker(config=cfg)
    assert tracker.config is cfg
    assert tracker.thresholds is cfg.thresholds


def test_squat_tracker_construction_with_explicit_thresholds() -> None:
    """4a-ext. SquatTracker with explicit thresholds installs exactly those thresholds."""
    custom_t = SquatThresholds(validity_rule=SquatDepthValidityRule())
    tracker = SquatTracker(thresholds=custom_t)
    assert tracker.thresholds is custom_t


def test_squat_tracker_construction_tempo_target_no_thresholds_no_config() -> None:
    """4a-regression. tempo_target is threaded into thresholds when neither thresholds
    nor config is supplied (the else-branch bug that discarded tempo_target)."""
    from src.exercise.tempo import TempoTarget
    target = TempoTarget(concentric_sec=2.0, peak_hold_sec=1.0, eccentric_sec=3.0)
    tracker = SquatTracker(tempo_target=target)
    assert tracker.thresholds.tempo_target is target


# ---------------------------------------------------------------------------
# 4b. Single process_frame returns a correctly-typed SquatTrackingResult
# ---------------------------------------------------------------------------

def test_squat_tracker_update_returns_result() -> None:
    """4b. A single update() call returns a SquatTrackingResult with the expected shape."""
    tracker = SquatTracker(smoothing_alpha=1.0)  # alpha=1.0 => deterministic (no smoothing lag)

    result = tracker.update(knee_angle=170.0, timestamp_sec=0.0)

    assert result is not None
    assert isinstance(result, SquatTrackingResult)
    assert isinstance(result.state, SquatState)
    assert isinstance(result.reps, int)
    assert isinstance(result.rep_completed, bool)
    assert isinstance(result.knee_valgus_deviation, float)
    assert isinstance(result.torso_deviation, float)
    assert isinstance(result.quality_status, str)
    assert isinstance(result.counted, bool)
    assert isinstance(result.quality, str)
    assert isinstance(result.quality_faults, list)
    assert isinstance(result.concentric_duration, float)
    assert isinstance(result.peak_duration, float)
    assert isinstance(result.eccentric_duration, float)
    assert isinstance(result.phase_duration, float)
    assert isinstance(result.tempo_status, str)

    # Single standing frame: no rep completed, angle passed through
    assert result.rep_completed is False
    assert result.reps == 0
    assert result.state == SquatState.STANDING


def test_squat_tracker_update_with_none_angle_returns_result() -> None:
    """4b-ext. update() with None knee_angle (tracking lost) still returns a result."""
    tracker = SquatTracker(smoothing_alpha=1.0)
    result = tracker.update(knee_angle=None, timestamp_sec=0.0)

    assert result is not None
    assert isinstance(result, SquatTrackingResult)
    assert result.rep_completed is False
    assert result.raw_angle is None


# ---------------------------------------------------------------------------
# 4c. Full rep cycle through SquatTracker.update() — same frames as
#     test_full_pipeline_clean_squat_with_all_landmarks in test_squat_state_machine.py
# ---------------------------------------------------------------------------

def test_squat_tracker_full_rep_via_tracker() -> None:
    """4c. Full rep cycle through SquatTracker.update() counts 1 rep and fires rep_completed once.

    Uses the same synthetic frame sequence proven correct in
    test_full_pipeline_clean_squat_with_all_landmarks. Verifies the wrapper
    doesn't lose or corrupt anything the underlying state machine computes.
    """
    thresholds = SquatThresholds(validity_rule=SquatDepthValidityRule())
    # Use alpha=1.0 so no EMA lag — angles are passed deterministically to the state machine
    tracker = SquatTracker(thresholds=thresholds, smoothing_alpha=1.0)

    # (knee_angle, timestamp, hip_pos, knee_pos, ankle_pos, hip_angle, torso_angle)
    frames = [
        (170.0, 0.0, (0.50, 0.40), (0.50, 0.65), (0.50, 0.90), 170.0, 10.0),
        (165.0, 0.2, (0.50, 0.40), (0.50, 0.65), (0.50, 0.90), 165.0, 10.0),
        (130.0, 0.4, (0.50, 0.50), (0.50, 0.68), (0.50, 0.90), 130.0, 11.0),
        (100.0, 0.6, (0.50, 0.60), (0.50, 0.69), (0.50, 0.90), 100.0, 11.0),
        (80.0, 0.8, (0.50, 0.65), (0.50, 0.70), (0.50, 0.90), 80.0, 12.0),
        (80.0, 0.9, (0.50, 0.65), (0.50, 0.70), (0.50, 0.90), 80.0, 12.0),
        (80.0, 1.05, (0.50, 0.65), (0.50, 0.70), (0.50, 0.90), 80.0, 12.0),
        (105.0, 1.2, (0.50, 0.55), (0.50, 0.68), (0.50, 0.90), 105.0, 11.0),
        (135.0, 1.4, (0.50, 0.48), (0.50, 0.66), (0.50, 0.90), 135.0, 10.5),
        (165.0, 1.6, (0.50, 0.40), (0.50, 0.65), (0.50, 0.90), 165.0, 10.0),
    ]

    results = []
    for k_angle, t, hip, knee, ankle, h_angle, torso in frames:
        result = tracker.update(
            knee_angle=k_angle,
            timestamp_sec=t,
            hip_pos=hip,
            knee_pos=knee,
            ankle_pos=ankle,
            hip_angle=h_angle,
            torso_angle=torso,
        )
        results.append(result)

    # Exactly one rep should be counted
    assert tracker.reps == 1

    # rep_completed must fire exactly once
    completed_flags = [r.rep_completed for r in results]
    assert completed_flags.count(True) == 1

    # The frame that triggered completion must report the rep correctly
    completed_result = next(r for r in results if r.rep_completed)
    assert completed_result.reps == 1
    assert completed_result.quality_status == "VALID"
    assert completed_result.counted is True
    assert completed_result.latest_rep is not None
    assert completed_result.latest_rep.arm == "bilateral"

    # Final state must be STANDING
    assert results[-1].state == SquatState.STANDING


# ---------------------------------------------------------------------------
# 4d. Threshold cascade: reassigning config.thresholds propagates to _machine
# ---------------------------------------------------------------------------

def test_squat_tracker_threshold_cascade() -> None:
    """4d. Reassigning config.thresholds cascades to the internal SquatStateMachine.

    Modelled after test_tracker_and_config_threshold_identity_and_cascades in
    tests/test_exercise_config.py — confirms same reference-drift-safety guarantee.
    """
    cfg = build_squat_config()
    tracker = SquatTracker(config=cfg)

    # Initial identity: tracker.thresholds is config.thresholds is machine.thresholds
    assert tracker.thresholds is cfg.thresholds
    assert tracker._machine.thresholds is cfg.thresholds

    # Reassigning on tracker cascades to config and machine
    new_t1 = SquatThresholds(validity_rule=SquatDepthValidityRule())
    new_t1.phase_boundary_angles.peak = 90.0  # deliberately different peak
    tracker.thresholds = new_t1

    assert tracker.thresholds is new_t1
    assert cfg.thresholds is new_t1
    assert tracker._machine.thresholds is new_t1
    assert tracker._machine.thresholds.phase_boundary_angles.peak == 90.0

    # apply_thresholds also cascades
    new_t2 = SquatThresholds(validity_rule=SquatDepthValidityRule())
    new_t2.phase_boundary_angles.peak = 95.0
    tracker.apply_thresholds(new_t2)

    assert tracker.thresholds is new_t2
    assert cfg.thresholds is new_t2
    assert tracker._machine.thresholds is new_t2
    assert tracker._machine.thresholds.phase_boundary_angles.peak == 95.0

    # Reassigning on config directly cascades to machine via listener
    new_t3 = SquatThresholds(validity_rule=SquatDepthValidityRule())
    new_t3.phase_boundary_angles.peak = 100.0
    cfg.thresholds = new_t3

    assert tracker.thresholds is new_t3
    assert tracker._machine.thresholds is new_t3
    assert tracker._machine.thresholds.phase_boundary_angles.peak == 100.0
