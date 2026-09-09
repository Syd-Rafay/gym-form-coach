"""Unit and regression tests for SquatStateMachine and squat tracking components."""

import pytest
from src.exercise.config import (
    RepValidationContext,
    WorkingPhaseDirection,
    build_squat_config,
)
from src.exercise.squat_state_machine import (
    SquatDepthValidityRule,
    SquatState,
    SquatStateMachine,
    SquatThresholds,
)


def test_squat_thresholds_default_validates() -> None:
    """4a. SquatThresholds defaults pass PhaseBoundaryAngles.validate() under ANGLE_DECREASING."""
    thresholds = SquatThresholds()
    # Must not raise ValueError: peak < leaving_peak < entering_movement < rest
    # 85.0 < 100.0 < 140.0 < 160.0
    thresholds.phase_boundary_angles.validate(thresholds.working_phase_direction)
    assert thresholds.working_phase_direction == WorkingPhaseDirection.ANGLE_DECREASING


def test_clean_squat_rep_counted() -> None:
    """4b. Synthetic clean knee_angle sequence counts exactly one repetition."""
    sm = SquatStateMachine()

    # Sequence of (angle, timestamp_sec)
    frames = [
        (170.0, 0.0),   # Establishes upright standing extension baseline
        (165.0, 0.2),   # Begins slight descent
        (130.0, 0.4),   # Crosses entering_movement (140) with negative velocity -> DESCENDING
        (100.0, 0.6),   # Deepening descent
        (80.0, 0.8),    # Reaches peak depth (<= 85), contraction frame 1
        (80.0, 0.9),    # Contraction frame 2
        (80.0, 1.05),   # Contraction frame 3 & hold >= 0.15s -> BOTTOM
        (105.0, 1.2),   # Leaving peak (>= 100) with positive velocity & rise >= 6 -> ASCENDING
        (135.0, 1.4),   # Ascending upward
        (165.0, 1.6),   # Crosses rest (160) with positive velocity -> rep completed!
    ]

    completed_flags = []
    for angle, t in frames:
        state, count, rep_done = sm.update(angle, timestamp_sec=t)
        completed_flags.append(rep_done)

    assert sm.rep_count == 1
    assert completed_flags.count(True) == 1
    assert completed_flags[-1] is True  # Fired on final frame returning to rest
    assert sm.state == SquatState.STANDING

    res = sm.last_rep_result
    assert res is not None
    assert res.counted is True
    assert res.quality_status == "VALID"
    assert res.arm == "bilateral"
    assert res.minimum_angle == 80.0
    assert res.start_angle == 130.0


def test_partial_squat_rejected() -> None:
    """4c. A rep that descends but never reaches peak depth is discarded upon returning to standing."""
    sm = SquatStateMachine()

    # Sequence where user descends to 110 (never reaches peak <= 85) and returns to standing
    frames = [
        (170.0, 0.0),   # Baseline standing
        (165.0, 0.2),
        (130.0, 0.4),   # -> DESCENDING
        (110.0, 0.6),   # Partial bend, does not reach 85
        (110.0, 0.8),
        (140.0, 1.0),   # Starts standing back up
        (165.0, 1.2),   # Returns to rest without reaching peak -> rep discarded
    ]

    for angle, t in frames:
        sm.update(angle, timestamp_sec=t)

    assert sm.rep_count == 0
    assert sm.last_rep_result is None
    assert sm.state == SquatState.STANDING


def test_squat_depth_validity_rule_rejects_insufficient_descent() -> None:
    """4d. SquatDepthValidityRule rejects insufficient vertical hip descent."""
    rule = SquatDepthValidityRule()
    thresholds = SquatThresholds(min_hip_descent_norm=0.08)

    # Descent of only 0.03 (< 0.08)
    ctx = RepValidationContext(
        start_hip_y=0.50,
        max_hip_y=0.53,
    )
    is_genuine, faults = rule(ctx, thresholds)
    assert is_genuine is False
    assert any("INSUFFICIENT_HIP_DESCENT" in f for f in faults)

    # Valid descent of 0.12 (>= 0.08)
    ctx_valid = RepValidationContext(
        start_hip_y=0.50,
        max_hip_y=0.62,
    )
    is_genuine_valid, faults_valid = rule(ctx_valid, thresholds)
    assert is_genuine_valid is True
    assert len(faults_valid) == 0


def test_squat_rep_result_arm_is_bilateral() -> None:
    """4e. Every RepResult produced by SquatStateMachine has arm == 'bilateral'."""
    sm = SquatStateMachine()

    frames = [
        (170.0, 0.0),
        (165.0, 0.2),
        (130.0, 0.4),
        (80.0, 0.6),
        (80.0, 0.7),
        (80.0, 0.85),
        (105.0, 1.0),
        (165.0, 1.2),
    ]

    for angle, t in frames:
        sm.update(angle, timestamp_sec=t)

    assert sm.last_rep_result is not None
    assert sm.last_rep_result.arm == "bilateral"


def test_build_squat_config_validity_rule_no_longer_none() -> None:
    """4f. build_squat_config().validity_rule is a SquatDepthValidityRule instance."""
    cfg = build_squat_config()
    assert cfg.validity_rule is not None
    assert isinstance(cfg.validity_rule, SquatDepthValidityRule)
    assert cfg.thresholds.validity_rule is not None
    assert isinstance(cfg.thresholds.validity_rule, SquatDepthValidityRule)


def test_full_pipeline_clean_squat_with_all_landmarks() -> None:
    """Full update() pipeline with realistic landmarks across a complete clean rep cycle.

    Verifies that knee tracking straight over the foot maintains low valgus deviation
    (does not trigger EXCESSIVE_KNEE_VALGUS), start_hip_y and max_hip_y are populated
    from hip_pos, min_hip_angle is tracked, and the rep is counted as VALID.
    """
    thresholds = SquatThresholds(validity_rule=SquatDepthValidityRule())
    sm = SquatStateMachine(thresholds=thresholds)

    # Sequence of frames:
    # (knee_angle, timestamp, hip_pos, knee_pos, ankle_pos, hip_angle, torso_angle)
    frames = [
        # Upright standing extension baseline: hip at y=0.40, knee at (0.50, 0.65), ankle at (0.50, 0.90)
        (170.0, 0.0, (0.50, 0.40), (0.50, 0.65), (0.50, 0.90), 170.0, 10.0),
        (165.0, 0.2, (0.50, 0.40), (0.50, 0.65), (0.50, 0.90), 165.0, 10.0),
        # Descent starts (crosses 140 entering_movement)
        (130.0, 0.4, (0.50, 0.50), (0.50, 0.68), (0.50, 0.90), 130.0, 11.0),
        (100.0, 0.6, (0.50, 0.60), (0.50, 0.69), (0.50, 0.90), 100.0, 11.0),
        # Peak depth reached: hips deep at y=0.65 (descent=0.25 > 0.08), knee straight at x=0.50
        (80.0, 0.8, (0.50, 0.65), (0.50, 0.70), (0.50, 0.90), 80.0, 12.0),
        (80.0, 0.9, (0.50, 0.65), (0.50, 0.70), (0.50, 0.90), 80.0, 12.0),
        (80.0, 1.05, (0.50, 0.65), (0.50, 0.70), (0.50, 0.90), 80.0, 12.0),
        # Ascending back up
        (105.0, 1.2, (0.50, 0.55), (0.50, 0.68), (0.50, 0.90), 105.0, 11.0),
        (135.0, 1.4, (0.50, 0.48), (0.50, 0.66), (0.50, 0.90), 135.0, 10.5),
        # Returns to standing rest
        (165.0, 1.6, (0.50, 0.40), (0.50, 0.65), (0.50, 0.90), 165.0, 10.0),
    ]

    completed_flags = []
    for k_angle, t, hip, knee, ankle, h_angle, torso in frames:
        state, count, rep_done = sm.update(
            knee_angle=k_angle,
            timestamp_sec=t,
            hip_pos=hip,
            knee_pos=knee,
            ankle_pos=ankle,
            hip_angle=h_angle,
            torso_angle=torso,
        )
        completed_flags.append(rep_done)

    assert sm.rep_count == 1
    assert completed_flags.count(True) == 1
    assert sm.state == SquatState.STANDING

    res = sm.last_rep_result
    assert res is not None
    assert res.counted is True
    assert res.quality_status == "VALID"
    assert res.arm == "bilateral"
    assert len(res.detected_faults) == 0

    # Verify RepValidationContext was populated correctly through the full pipeline
    ctx = sm.last_validation_context
    assert ctx is not None
    assert ctx.start_hip_y == pytest.approx(0.40, abs=0.01)
    assert ctx.max_hip_y == pytest.approx(0.65, abs=0.01)
    assert ctx.min_knee_angle == 80.0
    assert ctx.min_hip_angle == 80.0
    assert ctx.max_knee_valgus_dev < 12.0
    assert ctx.max_knee_valgus_dev == pytest.approx(0.0, abs=0.5)
    assert ctx.max_torso_angle < 20.0


def test_full_pipeline_knee_valgus_rejection() -> None:
    """Full update() pipeline with artificially injected medial knee-cave trajectory.

    Verifies that knee valgus deviation triggers EXCESSIVE_KNEE_VALGUS and causes
    SquatDepthValidityRule to reject the rep (counted=False, quality_status='REJECTED').
    """
    thresholds = SquatThresholds(validity_rule=SquatDepthValidityRule())
    sm = SquatStateMachine(thresholds=thresholds)

    # Clean descent except knee caves medially (x shifts from 0.50 to 0.38 at peak depth)
    frames = [
        (170.0, 0.0, (0.50, 0.40), (0.50, 0.65), (0.50, 0.90), 170.0, 10.0),
        (165.0, 0.2, (0.50, 0.42), (0.50, 0.66), (0.50, 0.90), 165.0, 10.5),
        (130.0, 0.4, (0.50, 0.50), (0.45, 0.68), (0.50, 0.90), 130.0, 11.0),
        (100.0, 0.6, (0.50, 0.60), (0.40, 0.69), (0.50, 0.90), 100.0, 11.0),
        # Severe medial knee cave at depth: knee_x=0.38 while hip_x=0.50, ankle_x=0.50
        (80.0, 0.8, (0.50, 0.65), (0.38, 0.70), (0.50, 0.90), 80.0, 12.0),
        (80.0, 0.9, (0.50, 0.65), (0.38, 0.70), (0.50, 0.90), 80.0, 12.0),
        (80.0, 1.05, (0.50, 0.65), (0.38, 0.70), (0.50, 0.90), 80.0, 12.0),
        (105.0, 1.2, (0.50, 0.55), (0.42, 0.68), (0.50, 0.90), 105.0, 11.0),
        (135.0, 1.4, (0.50, 0.48), (0.46, 0.66), (0.50, 0.90), 135.0, 10.5),
        (165.0, 1.6, (0.50, 0.40), (0.50, 0.65), (0.50, 0.90), 165.0, 10.0),
    ]

    for k_angle, t, hip, knee, ankle, h_angle, torso in frames:
        sm.update(
            knee_angle=k_angle,
            timestamp_sec=t,
            hip_pos=hip,
            knee_pos=knee,
            ankle_pos=ankle,
            hip_angle=h_angle,
            torso_angle=torso,
        )

    # Rep should NOT be counted due to excessive knee valgus rejection
    assert sm.rep_count == 0

    res = sm.last_rep_result
    assert res is not None
    assert res.counted is False
    assert res.quality_status == "REJECTED"
    assert any("EXCESSIVE_KNEE_VALGUS" in fault for fault in res.detected_faults)

    ctx = sm.last_validation_context
    assert ctx is not None
    assert ctx.max_knee_valgus_dev > 12.0


def test_min_hip_angle_tracked_per_rep() -> None:
    """RepValidationContext uses the tracked per-rep minimum hip angle, not the final frame value."""
    thresholds = SquatThresholds(validity_rule=SquatDepthValidityRule())
    sm = SquatStateMachine(thresholds=thresholds)

    # During squat, hip_angle reaches 72.0 at bottom, but returns to 165.0 on completion frame
    frames = [
        (170.0, 0.0, (0.50, 0.40), (0.50, 0.65), (0.50, 0.90), 170.0, 10.0),
        (165.0, 0.2, (0.50, 0.42), (0.50, 0.66), (0.50, 0.90), 165.0, 10.0),
        (130.0, 0.4, (0.50, 0.50), (0.50, 0.68), (0.50, 0.90), 130.0, 10.0),
        (100.0, 0.6, (0.50, 0.60), (0.50, 0.69), (0.50, 0.90), 95.0, 10.0),
        (80.0, 0.8, (0.50, 0.65), (0.50, 0.70), (0.50, 0.90), 72.0, 10.0),   # Per-rep minimum = 72.0
        (80.0, 0.9, (0.50, 0.65), (0.50, 0.70), (0.50, 0.90), 75.0, 10.0),
        (80.0, 1.05, (0.50, 0.65), (0.50, 0.70), (0.50, 0.90), 78.0, 10.0),
        (105.0, 1.2, (0.50, 0.55), (0.50, 0.68), (0.50, 0.90), 110.0, 10.0),
        (135.0, 1.4, (0.50, 0.48), (0.50, 0.66), (0.50, 0.90), 140.0, 10.0),
        (165.0, 1.6, (0.50, 0.40), (0.50, 0.65), (0.50, 0.90), 165.0, 10.0), # Final frame hip_angle = 165.0
    ]

    for k_angle, t, hip, knee, ankle, h_angle, torso in frames:
        sm.update(
            knee_angle=k_angle,
            timestamp_sec=t,
            hip_pos=hip,
            knee_pos=knee,
            ankle_pos=ankle,
            hip_angle=h_angle,
            torso_angle=torso,
        )

    assert sm.rep_count == 1
    ctx = sm.last_validation_context
    assert ctx is not None
    # Must be tracked per-rep minimum (72.0), NOT current-frame value (165.0)
    assert ctx.min_hip_angle == 72.0
    # State machine per-rep tracking variable must be reset after completion
    assert sm.min_hip_angle_in_rep is None

