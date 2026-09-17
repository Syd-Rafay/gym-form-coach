"""Unit tests for SetupChecker and positioning guide logic."""

import unittest

from src.geometry.metrics import SquatObservationMetrics
from src.pose.landmarks import Landmark, PoseResult
from src.setup.setup_checker import (
    AutoCalibrationResult,
    NoiseProfile,
    SetupChecker,
    SetupCondition,
    SetupTargetLayout,
)


def create_mock_pose(
    l_sh_x=0.62, l_sh_y=0.25,
    r_sh_x=0.38, r_sh_y=0.25,
    l_el_x=0.62, l_el_y=0.52,
    r_el_x=0.38, r_el_y=0.52,
    l_wr_x=0.62, l_wr_y=0.75,
    r_wr_x=0.38, r_wr_y=0.75,
    l_hip_x=0.58, l_hip_y=0.65,
    r_hip_x=0.42, r_hip_y=0.65,
    visibility=0.9,
) -> PoseResult:
    """Helper creating standardized PoseResult for setup test cases in raw camera coordinates."""
    landmarks = [
        Landmark(id=11, name="left_shoulder", x=l_sh_x, y=l_sh_y, z=0.0, visibility=visibility),
        Landmark(id=12, name="right_shoulder", x=r_sh_x, y=r_sh_y, z=0.0, visibility=visibility),
        Landmark(id=13, name="left_elbow", x=l_el_x, y=l_el_y, z=0.0, visibility=visibility),
        Landmark(id=14, name="right_elbow", x=r_el_x, y=r_el_y, z=0.0, visibility=visibility),
        Landmark(id=15, name="left_wrist", x=l_wr_x, y=l_wr_y, z=0.0, visibility=visibility),
        Landmark(id=16, name="right_wrist", x=r_wr_x, y=r_wr_y, z=0.0, visibility=visibility),
        Landmark(id=23, name="left_hip", x=l_hip_x, y=l_hip_y, z=0.0, visibility=visibility),
        Landmark(id=24, name="right_hip", x=r_hip_x, y=r_hip_y, z=0.0, visibility=visibility),
    ]
    return PoseResult(landmarks=landmarks, has_pose=True)


class TestSetupChecker(unittest.TestCase):
    """Test setup conditions, feedback generation, and debounced readiness hold."""

    def setUp(self):
        self.layout = SetupTargetLayout(required_ready_frames=5)
        self.checker = SetupChecker(layout=self.layout, min_visibility=0.5)
        self.valid_metrics = SquatObservationMetrics(
            left_elbow=155.0,
            right_elbow=155.0,
            torso=5.0,
        )

    def test_none_or_empty_pose(self):
        fb = self.checker.check(None, None)
        self.assertEqual(fb.condition, SetupCondition.MISSING_LANDMARKS)
        self.assertFalse(self.checker.is_confirmed_ready)

        fb2 = self.checker.check(PoseResult(landmarks=[], has_pose=False), None)
        self.assertEqual(fb2.condition, SetupCondition.MISSING_LANDMARKS)

    def test_low_visibility_landmarks(self):
        pose = create_mock_pose(visibility=0.2)
        fb = self.checker.check(pose, self.valid_metrics)
        self.assertEqual(fb.condition, SetupCondition.MISSING_LANDMARKS)

    def test_out_of_frame_landmarks(self):
        # Right shoulder at x=0.02 (outside [0.08, 0.92])
        pose = create_mock_pose(r_sh_x=0.02)
        fb = self.checker.check(pose, self.valid_metrics)
        self.assertEqual(fb.condition, SetupCondition.OUT_OF_FRAME)
        self.assertIn("center", fb.message.lower())

    def test_torso_not_upright(self):
        pose = create_mock_pose()
        tilted_metrics = SquatObservationMetrics(
            left_elbow=155.0,
            right_elbow=155.0,
            torso=35.0,  # exceeds max 22 deg
        )
        fb = self.checker.check(pose, tilted_metrics)
        self.assertEqual(fb.condition, SetupCondition.TORSO_NOT_UPRIGHT)
        self.assertIn("upright", fb.message.lower())

    def test_arms_not_extended(self):
        pose = create_mock_pose()
        bent_metrics = SquatObservationMetrics(
            left_elbow=80.0,  # below 125 deg starting threshold
            right_elbow=155.0,
            torso=5.0,
        )
        fb = self.checker.check(pose, bent_metrics)
        self.assertEqual(fb.condition, SetupCondition.ARMS_NOT_EXTENDED)
        self.assertIn("extend", fb.message.lower())

    def test_left_elbow_off_target(self):
        # Left elbow shifted far outwards (l_el_x=0.85 in raw camera space -> x_screen=0.15 vs target 0.38)
        # Needs to move right on the user's screen
        pose = create_mock_pose(l_el_x=0.85)
        fb = self.checker.check(pose, self.valid_metrics)
        self.assertEqual(fb.condition, SetupCondition.LEFT_ELBOW_OFF_TARGET)
        self.assertIn("right", fb.message.lower())

    def test_right_elbow_off_target(self):
        # Right elbow shifted far down (y=0.85 vs target 0.52)
        pose = create_mock_pose(r_el_y=0.85)
        fb = self.checker.check(pose, self.valid_metrics)
        self.assertEqual(fb.condition, SetupCondition.RIGHT_ELBOW_OFF_TARGET)
        self.assertIn("up", fb.message.lower())

    def test_debounced_readiness_hold(self):
        pose = create_mock_pose()

        # Frame 1 to 4: progress increases, but not confirmed yet
        for i in range(1, 5):
            fb = self.checker.check(pose, self.valid_metrics)
            self.assertEqual(fb.condition, SetupCondition.ALIGNED)
            self.assertFalse(self.checker.is_confirmed_ready)
            self.assertAlmostEqual(self.checker.ready_progress, i / 5.0)

        # Frame 5: reaches required_ready_frames (5)
        fb5 = self.checker.check(pose, self.valid_metrics)
        self.assertEqual(fb5.condition, SetupCondition.ALIGNED)
        self.assertTrue(self.checker.is_confirmed_ready)
        self.assertAlmostEqual(self.checker.ready_progress, 1.0)

    def test_interruption_resets_readiness(self):
        pose = create_mock_pose()

        # Hold for 3 frames
        for _ in range(3):
            self.checker.check(pose, self.valid_metrics)
        self.assertEqual(self.checker.consecutive_ready_frames, 3)

        # Bad frame (missing pose)
        self.checker.check(None, None)
        self.assertEqual(self.checker.consecutive_ready_frames, 0)
        self.assertFalse(self.checker.is_confirmed_ready)

    def test_noise_profile_tracks_jitter(self):
        pose = create_mock_pose()
        noisy_metrics = SquatObservationMetrics(
            left_elbow=156.0,
            right_elbow=152.0,
            torso=8.0,
        )

        profile = self.checker.profile_noise(pose, noisy_metrics)

        self.assertIsInstance(profile, NoiseProfile)
        self.assertGreater(profile.sample_count, 0)
        self.assertGreaterEqual(profile.estimated_noise_deg, 0.0)

    def test_auto_calibration_adjusts_for_noisy_capture(self):
        pose = create_mock_pose()

        for idx in range(12):
            metrics = SquatObservationMetrics(
                left_elbow=155.0 + ((idx % 4) - 1.5),
                right_elbow=154.0 + ((idx % 3) - 1.0),
                torso=5.0 + ((idx % 5) - 2.0),
            )
            self.checker.profile_noise(pose, metrics)

        result = self.checker.auto_calibrate(pose, SquatObservationMetrics(left_elbow=155.0, right_elbow=154.0, torso=7.0))

        self.assertIsInstance(result, AutoCalibrationResult)
        self.assertGreater(result.recommended_ready_frames, 0)
        self.assertGreater(result.recommended_elbow_x_tolerance, 0.0)
        self.assertGreater(result.recommended_elbow_y_tolerance, 0.0)
        self.assertGreaterEqual(result.confidence, 0.0)

    def test_profile_noise_handles_fluctuating_landmark_visibility(self):
        """Verify profile_noise does not crash when landmarks drop in and out between frames."""
        pose = create_mock_pose()

        # Frame 1: 3 metrics present
        m1 = SquatObservationMetrics(left_elbow=150.0, right_elbow=150.0, torso=10.0)
        p1 = self.checker.profile_noise(pose, m1)
        self.assertEqual(p1.sample_count, 1)

        # Frame 2: right_elbow drops to None (2 metrics) - previously raised ValueError broadcast mismatch (2,) (3,)
        m2 = SquatObservationMetrics(left_elbow=152.0, right_elbow=None, torso=11.0)
        p2 = self.checker.profile_noise(pose, m2)
        self.assertGreaterEqual(p2.sample_count, 1)
        self.assertGreater(p2.mean_abs_deviation_deg, 0.0)

        # Frame 3: only right_elbow present (1 metric)
        m3 = SquatObservationMetrics(left_elbow=None, right_elbow=149.0, torso=None)
        p3 = self.checker.profile_noise(pose, m3)
        self.assertGreaterEqual(p3.sample_count, 2)

        # Frame 4: all metrics restored
        m4 = SquatObservationMetrics(left_elbow=151.0, right_elbow=150.0, torso=10.5)
        p4 = self.checker.profile_noise(pose, m4)
        self.assertGreaterEqual(p4.sample_count, 3)


if __name__ == "__main__":
    unittest.main()
