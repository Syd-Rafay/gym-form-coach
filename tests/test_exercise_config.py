"""Unit tests for ExerciseConfig and CurlGripVariation."""

import unittest

from src.exercise.config import (
    CurlGripVariation,
    ExerciseConfig,
    ExerciseType,
    GripVerificationResult,
    GripVerificationStatus,
    MinPhaseDurations,
    PhaseBoundaryAngles,
    StartingStanceCriteria,
    WorkingPhaseDirection,
    WristRisesValidityRule,
)
from src.exercise.curl_state_machine import CurlThresholds
from src.exercise.curl_tracker import BicepCurlTracker
from src.setup.setup_checker import SetupTargetLayout


class TestExerciseConfig(unittest.TestCase):
    """Test exercise configuration, variations, and grip verification hooks."""

    def test_supported_variations(self):
        """Verify all three required curl variations exist."""
        self.assertEqual(CurlGripVariation.SUPINATED.value, "supinated")
        self.assertEqual(CurlGripVariation.NEUTRAL.value, "neutral")
        self.assertEqual(CurlGripVariation.PRONATED.value, "pronated")

    def test_variation_parsing(self):
        """Test case-insensitive and alias parsing."""
        self.assertEqual(CurlGripVariation.from_string("supinated"), CurlGripVariation.SUPINATED)
        self.assertEqual(CurlGripVariation.from_string("Standard"), CurlGripVariation.SUPINATED)
        self.assertEqual(CurlGripVariation.from_string("Hammer"), CurlGripVariation.NEUTRAL)
        self.assertEqual(CurlGripVariation.from_string("neutral"), CurlGripVariation.NEUTRAL)
        self.assertEqual(CurlGripVariation.from_string("Reverse"), CurlGripVariation.PRONATED)
        self.assertEqual(CurlGripVariation.from_string("PRONATED"), CurlGripVariation.PRONATED)

        with self.assertRaises(ValueError):
            CurlGripVariation.from_string("invalid_grip")

    def test_exercise_config_defaults(self):
        config = ExerciseConfig()
        self.assertEqual(config.exercise_type, ExerciseType.BICEP_CURL)
        self.assertEqual(config.selected_variation, CurlGripVariation.SUPINATED)
        self.assertEqual(config.target_reps, 10)
        self.assertIn("Standard", config.variation_display_name)
        self.assertEqual(config.working_phase_direction, WorkingPhaseDirection.ANGLE_DECREASING)
        self.assertEqual(config.labeling_format, "Arm")
        self.assertIsInstance(config.validity_rule, WristRisesValidityRule)
        self.assertIsInstance(config.starting_stance_criteria, StartingStanceCriteria)

    def test_set_variation(self):
        config = ExerciseConfig()
        config.set_variation(CurlGripVariation.NEUTRAL)
        self.assertEqual(config.selected_variation, CurlGripVariation.NEUTRAL)
        self.assertIn("Hammer", config.variation_display_name)

    def test_grip_verification_deferred(self):
        """Verify that automatic grip verification explicitly defaults to DEFERRED."""
        ver = GripVerificationResult(requested_variation=CurlGripVariation.NEUTRAL)
        self.assertEqual(ver.status, GripVerificationStatus.DEFERRED)
        self.assertIn("deferred", ver.notes.lower())

    def test_phase_boundary_angles_validation_decreasing(self):
        """Test ANGLE_DECREASING requires peak < leaving_peak < entering_movement < rest."""
        valid_angles = PhaseBoundaryAngles(rest=140.0, entering_movement=125.0, peak=50.0, leaving_peak=65.0)
        valid_angles.validate(WorkingPhaseDirection.ANGLE_DECREASING)

        invalid_angles = PhaseBoundaryAngles(rest=140.0, entering_movement=65.0, peak=50.0, leaving_peak=125.0)
        with self.assertRaises(ValueError):
            invalid_angles.validate(WorkingPhaseDirection.ANGLE_DECREASING)

    def test_phase_boundary_angles_validation_increasing(self):
        """Test ANGLE_INCREASING requires rest < entering_movement < leaving_peak < peak."""
        valid_angles = PhaseBoundaryAngles(rest=60.0, entering_movement=75.0, leaving_peak=135.0, peak=150.0)
        valid_angles.validate(WorkingPhaseDirection.ANGLE_INCREASING)

        invalid_angles = PhaseBoundaryAngles(rest=140.0, entering_movement=125.0, leaving_peak=65.0, peak=50.0)
        with self.assertRaises(ValueError):
            invalid_angles.validate(WorkingPhaseDirection.ANGLE_INCREASING)

    def test_min_phase_durations_property_aliases(self):
        """Test backward-compatible contraction aliases on MinPhaseDurations."""
        dur = MinPhaseDurations(min_peak_frames=3, min_peak_hold_sec=0.25)
        self.assertEqual(dur.min_contraction_frames, 3)
        self.assertEqual(dur.min_contraction_hold_sec, 0.25)

        dur.min_contraction_frames = 5
        dur.min_contraction_hold_sec = 0.50
        self.assertEqual(dur.min_peak_frames, 5)
        self.assertEqual(dur.min_peak_hold_sec, 0.50)

    def test_target_joints_property_alias(self):
        """Test tracked_joints <-> target_joints alias on ExerciseConfig."""
        config = ExerciseConfig()
        self.assertEqual(config.target_joints, config.tracked_joints)

        config.target_joints = ["left_knee", "right_knee"]
        self.assertEqual(config.tracked_joints, ["left_knee", "right_knee"])

    def test_setup_target_layout_inheritance(self):
        """Test SetupTargetLayout inherits from StartingStanceCriteria with identical fields."""
        layout = SetupTargetLayout()
        self.assertIsInstance(layout, StartingStanceCriteria)
        self.assertEqual(layout.left_elbow_x, 0.62)
        self.assertEqual(layout.right_elbow_x, 0.38)
        self.assertEqual(layout.required_ready_frames, 12)

    def test_tracker_and_config_threshold_identity_and_cascades(self):
        """Verify single source of truth: exercise_config.thresholds is tracker.thresholds."""
        config = ExerciseConfig()
        tracker = BicepCurlTracker(config=config)

        # Initial identity
        self.assertIs(tracker.thresholds, config.thresholds)
        self.assertIs(tracker._left_machine.thresholds, config.thresholds)
        self.assertIs(tracker._right_machine.thresholds, config.thresholds)

        # Mutating in-place attribute updates everywhere
        tracker.thresholds.contraction_angle = 45.0
        self.assertEqual(config.thresholds.contraction_angle, 45.0)
        self.assertEqual(tracker._left_machine.thresholds.contraction_angle, 45.0)
        self.assertEqual(tracker._right_machine.thresholds.contraction_angle, 45.0)

        # Reassigning on tracker cascades to config and both machines
        new_t1 = CurlThresholds(contraction_angle=40.0, uncurling_angle=60.0, curling_angle=120.0, extension_angle=140.0)
        tracker.thresholds = new_t1
        self.assertIs(tracker.thresholds, new_t1)
        self.assertIs(config.thresholds, new_t1)
        self.assertIs(tracker._left_machine.thresholds, new_t1)
        self.assertIs(tracker._right_machine.thresholds, new_t1)

        # apply_thresholds cascades to config and both machines
        new_t2 = CurlThresholds(contraction_angle=42.0, uncurling_angle=62.0, curling_angle=122.0, extension_angle=142.0)
        tracker.apply_thresholds(new_t2)
        self.assertIs(tracker.thresholds, new_t2)
        self.assertIs(config.thresholds, new_t2)
        self.assertIs(tracker._left_machine.thresholds, new_t2)
        self.assertIs(tracker._right_machine.thresholds, new_t2)

        # Reassigning on config directly updates tracker and both machines via listener
        new_t3 = CurlThresholds(contraction_angle=44.0, uncurling_angle=64.0, curling_angle=124.0, extension_angle=144.0)
        config.thresholds = new_t3
        self.assertIs(tracker.thresholds, new_t3)
        self.assertIs(tracker._left_machine.thresholds, new_t3)
        self.assertIs(tracker._right_machine.thresholds, new_t3)


if __name__ == "__main__":
    unittest.main()
