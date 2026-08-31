"""Unit and integration test suite for the Adaptive Reference Body and Setup Alignment prototype.

Tests all 12 required scenarios:
1. User with normal body proportions
2. User farther from camera (smaller scale)
3. User closer to camera (larger scale)
4. Correct starting posture (high alignment score >= 85%)
5. Elbow displaced from reference (degraded arm score + directional hint)
6. Torso displaced from reference (degraded posture score)
7. Shoulder tilt deviation
8. Missing / low-confidence landmarks
9. Alignment improving over several frames (Red -> Yellow -> Green)
10. Alignment worsening again (Green -> Yellow -> Red)
11. Stable READY confirmation
12. Baseline remains fixed after capture
"""

import unittest
from typing import Optional

from src.geometry.metrics import SquatObservationMetrics
from src.pose.landmarks import Landmark, PoseResult
from src.session.models import SessionState
from src.session.session_manager import SessionManager
from src.setup.alignment_scorer import AlignmentScorer, AlignmentScores, AlignmentTolerances
from src.setup.reference_body import (
    AdaptiveReferencePose,
    BodyProportions,
    BodyProportionsEstimator,
    generate_reference_pose,
)
from src.setup.setup_checker import ExerciseBaseline, SetupChecker, SetupCondition, SetupFeedback, SetupTargetLayout
from src.visualization.visualizer import PoseVisualizer


def make_scaled_pose(
    cx: float = 0.50,
    cy: float = 0.45,
    sh_w: float = 0.24,
    torso_l: float = 0.40,
    ua_l: float = 0.27,
    fa_l: float = 0.23,
    torso_tilt_offset: float = 0.0,
    shoulder_tilt_offset: float = 0.0,
    left_elbow_offset: float = 0.0,
    visibility: float = 0.95,
) -> PoseResult:
    """Helper to generate synthetic PoseResult with specified scale, position, and postural offsets."""
    mid_sh_y = cy - (0.5 * torso_l)
    mid_hip_y = cy + (0.5 * torso_l)

    # Shoulders
    l_sh_x = cx + (0.5 * sh_w)
    r_sh_x = cx - (0.5 * sh_w)
    l_sh_y = mid_sh_y + (0.5 * shoulder_tilt_offset)
    r_sh_y = mid_sh_y - (0.5 * shoulder_tilt_offset)

    # Hips
    l_hip_x = cx + (0.35 * sh_w) + torso_tilt_offset
    r_hip_x = cx - (0.35 * sh_w) + torso_tilt_offset
    l_hip_y = mid_hip_y
    r_hip_y = mid_hip_y

    # Elbows & Wrists
    l_el_x = l_sh_x + left_elbow_offset
    l_el_y = l_sh_y + ua_l
    r_el_x = r_sh_x - (ua_l * 0.06)
    r_el_y = r_sh_y + ua_l

    l_wr_x = l_el_x
    l_wr_y = l_el_y + fa_l
    r_wr_x = r_el_x
    r_wr_y = r_el_y + fa_l

    nose_x = cx
    nose_y = max(0.04, mid_sh_y - (sh_w * 0.5))

    landmarks = [
        Landmark(id=0, name="nose", x=nose_x, y=nose_y, z=0.0, visibility=visibility),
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


class TestAdaptiveSetupPrototype(unittest.TestCase):
    """Test all 12 core scenarios for the adaptive reference body prototype."""

    def setUp(self):
        self.checker = SetupChecker(
            layout=SetupTargetLayout(required_ready_frames=3),
            min_visibility=0.5,
        )
        self.metrics_aligned = SquatObservationMetrics(
            left_elbow=155.0,
            right_elbow=155.0,
            left_upper_arm=5.0,
            right_upper_arm=5.0,
            torso=4.0,
        )

    # 1. User with normal body proportions
    def test_01_normal_body_proportions(self):
        estimator = BodyProportionsEstimator(window_size=5)
        pose = make_scaled_pose(sh_w=0.24, torso_l=0.40, ua_l=0.27, fa_l=0.23)
        for _ in range(5):
            props = estimator.update(pose)

        self.assertTrue(estimator.is_stable)
        self.assertAlmostEqual(props.shoulder_width, 0.24, delta=0.02)
        self.assertAlmostEqual(props.torso_length, 0.40, delta=0.02)

        ref_pose = generate_reference_pose(props)
        self.assertIsNotNone(ref_pose)
        self.assertAlmostEqual(ref_pose.left_shoulder[0] - ref_pose.right_shoulder[0], 0.24, delta=0.02)

    # 2. User farther from camera (smaller scale)
    def test_02_user_farther_from_camera(self):
        estimator = BodyProportionsEstimator(window_size=5)
        pose_far = make_scaled_pose(sh_w=0.14, torso_l=0.25, ua_l=0.16, fa_l=0.14)
        for _ in range(5):
            props = estimator.update(pose_far)

        self.assertTrue(props.shoulder_width < 0.18)
        self.assertTrue(props.torso_length < 0.30)
        ref_pose = generate_reference_pose(props)
        # Guide shrinks appropriately
        self.assertAlmostEqual(ref_pose.left_shoulder[0] - ref_pose.right_shoulder[0], 0.14, delta=0.02)

    # 3. User closer to camera (larger scale)
    def test_03_user_closer_to_camera(self):
        estimator = BodyProportionsEstimator(window_size=5)
        pose_close = make_scaled_pose(sh_w=0.34, torso_l=0.55, ua_l=0.36, fa_l=0.30)
        for _ in range(5):
            props = estimator.update(pose_close)

        self.assertTrue(props.shoulder_width > 0.30)
        self.assertTrue(props.torso_length > 0.48)
        ref_pose = generate_reference_pose(props)
        # Guide expands appropriately
        self.assertAlmostEqual(ref_pose.left_shoulder[0] - ref_pose.right_shoulder[0], 0.34, delta=0.03)

    # 4. Correct starting posture (high alignment score >= 85%)
    def test_04_correct_starting_posture_high_score(self):
        pose = make_scaled_pose()
        # Warm up estimator
        for _ in range(4):
            self.checker.check(pose, self.metrics_aligned)
        feedback = self.checker.check(pose, self.metrics_aligned)

        self.assertIsNotNone(feedback.scores)
        self.assertGreaterEqual(feedback.scores.overall, 0.85)
        self.assertTrue(feedback.scores.is_ready)
        self.assertEqual(feedback.condition, SetupCondition.ALIGNED)

    # 5. Elbow displaced from reference (degraded arm score + directional hint)
    def test_05_elbow_displaced_from_reference(self):
        # Left elbow moved outward by 0.18 (significant displacement)
        pose_bad_elbow = make_scaled_pose(left_elbow_offset=0.18)
        for _ in range(4):
            self.checker.check(pose_bad_elbow, self.metrics_aligned)
        feedback = self.checker.check(pose_bad_elbow, self.metrics_aligned)

        self.assertIsNotNone(feedback.scores)
        self.assertLess(feedback.scores.left_elbow_score, 0.70)
        self.assertLess(feedback.scores.arm_position, 0.80)
        self.assertFalse(feedback.is_aligned)
        self.assertIsNotNone(feedback.priority_arrow)
        self.assertIn("left", feedback.message.lower())

    # 6. Torso displaced from reference (degraded posture score)
    def test_06_torso_displaced_from_reference(self):
        pose = make_scaled_pose()
        metrics_tilted = SquatObservationMetrics(
            left_elbow=155.0,
            right_elbow=155.0,
            torso=28.0,  # Excessive torso tilt
        )
        for _ in range(4):
            self.checker.check(pose, metrics_tilted)
        feedback = self.checker.check(pose, metrics_tilted)

        self.assertIsNotNone(feedback.scores)
        self.assertLess(feedback.scores.torso_score, 0.65)
        self.assertFalse(feedback.is_aligned)
        self.assertIn("torso", feedback.message.lower())

    # 7. Shoulder tilt deviation
    def test_07_shoulder_tilt_deviation(self):
        # 0.10 vertical difference between left and right shoulders (~25 deg tilt)
        pose_tilted_sh = make_scaled_pose(shoulder_tilt_offset=0.10)
        for _ in range(4):
            self.checker.check(pose_tilted_sh, self.metrics_aligned)
        feedback = self.checker.check(pose_tilted_sh, self.metrics_aligned)

        self.assertIsNotNone(feedback.scores)
        self.assertLess(feedback.scores.shoulders_score, 0.70)

    # 8. Missing / low-confidence landmarks
    def test_08_missing_low_confidence_landmarks(self):
        # Obscured pose with low confidence
        pose_obscured = make_scaled_pose(visibility=0.20)
        feedback = self.checker.check(pose_obscured, self.metrics_aligned)

        self.assertFalse(feedback.is_aligned)
        self.assertTrue(feedback.is_hard_invalid)
        self.assertEqual(feedback.condition, SetupCondition.MISSING_LANDMARKS)

    # 9. Alignment improving over several frames (Red -> Yellow -> Green)
    def test_09_alignment_improving_progression(self):
        vis = PoseVisualizer()
        # Step A: Bad elbow offset (0.20) -> Score < 0.60 (Red)
        pose_a = make_scaled_pose(left_elbow_offset=0.20)
        for _ in range(3):
            fb_a = self.checker.check(pose_a, self.metrics_aligned)
        score_a = fb_a.scores.overall
        color_a = vis.get_alignment_color(score_a)
        self.assertLess(score_a, 0.65)
        self.assertGreater(color_a[2], 180)  # High Red channel

        # Step B: Moderate elbow offset (0.08) -> Score 0.65-0.80 (Yellow)
        pose_b = make_scaled_pose(left_elbow_offset=0.08)
        fb_b = self.checker.check(pose_b, self.metrics_aligned)
        score_b = fb_b.scores.overall
        color_b = vis.get_alignment_color(score_b)
        self.assertGreater(score_b, score_a)
        self.assertGreater(color_b[1], 150)  # High Green + Red (Yellow)

        # Step C: Perfectly aligned -> Score >= 0.85 (Green)
        pose_c = make_scaled_pose(left_elbow_offset=0.0)
        fb_c = self.checker.check(pose_c, self.metrics_aligned)
        score_c = fb_c.scores.overall
        color_c = vis.get_alignment_color(score_c)
        self.assertGreaterEqual(score_c, 0.85)
        self.assertGreater(color_c[1], 200)  # Vibrant Green

    # 10. Alignment worsening again (Green -> Yellow -> Red)
    def test_10_alignment_worsening_again(self):
        # Reach green
        pose_good = make_scaled_pose()
        for _ in range(4):
            fb_good = self.checker.check(pose_good, self.metrics_aligned)
        self.assertTrue(fb_good.is_aligned)

        # User walks sideways out of position
        pose_bad = make_scaled_pose(left_elbow_offset=0.22)
        fb_bad = self.checker.check(pose_bad, self.metrics_aligned)
        self.assertFalse(fb_bad.is_aligned)
        self.assertLess(fb_bad.scores.overall, 0.70)

    # 11. Stable READY confirmation
    def test_11_stable_ready_confirmation(self):
        self.checker.reset()
        pose_good = make_scaled_pose()

        # Frame 1 & 2: Holding position, progress increasing
        fb1 = self.checker.check(pose_good, self.metrics_aligned)
        self.assertFalse(self.checker.is_confirmed_ready)
        self.assertAlmostEqual(self.checker.ready_progress, 1/3, places=2)

        fb2 = self.checker.check(pose_good, self.metrics_aligned)
        self.assertFalse(self.checker.is_confirmed_ready)
        self.assertAlmostEqual(self.checker.ready_progress, 2/3, places=2)

        # Frame 3: Confirmed ready!
        fb3 = self.checker.check(pose_good, self.metrics_aligned)
        self.assertTrue(self.checker.is_confirmed_ready)
        self.assertAlmostEqual(self.checker.ready_progress, 1.0, places=2)
        self.assertIn("READY", fb3.message)

    # 12. Baseline remains fixed after capture
    def test_12_baseline_remains_fixed_after_capture(self):
        pose = make_scaled_pose(sh_w=0.26, torso_l=0.42)
        for _ in range(4):
            self.checker.check(pose, self.metrics_aligned)

        baseline = self.checker.capture_baseline(pose, self.metrics_aligned)
        self.assertIsNotNone(baseline.reference_pose)
        self.assertIsNotNone(baseline.proportions)
        fixed_sh_w = baseline.proportions.shoulder_width

        # Subsequent noisy frame during ACTIVE mode does not alter captured baseline
        pose_noisy = make_scaled_pose(sh_w=0.15)
        self.checker.check_active(pose_noisy, self.metrics_aligned, baseline=baseline)

        self.assertAlmostEqual(baseline.proportions.shoulder_width, fixed_sh_w)


class TestSessionAdaptiveIntegration(unittest.TestCase):
    """Test full session manager integration with the adaptive setup checker."""

    def test_session_lifecycle_with_adaptive_setup(self):
        setup_checker = SetupChecker(
            layout=SetupTargetLayout(required_ready_frames=2),
            min_visibility=0.5,
        )
        manager = SessionManager(setup_checker=setup_checker, require_side_calibration=False)
        pose = make_scaled_pose()
        metrics = SquatObservationMetrics(left_elbow=155.0, right_elbow=155.0, torso=4.0)

        # 1. SETUP -> Holds position for 2 frames
        manager.update(pose, metrics, timestamp_sec=0.1)
        manager.update(pose, metrics, timestamp_sec=0.2)
        self.assertEqual(manager.state, SessionState.READY)
        self.assertIsNotNone(manager.session.baseline)
        self.assertIsNotNone(manager.session.baseline.reference_pose)

        # 2. READY -> Start active set
        manager.start_active_set(timestamp_sec=1.0)
        self.assertEqual(manager.state, SessionState.ACTIVE)

        # 3. Active set validation remains functional
        active_fb = manager.setup_checker.check_active(pose, metrics, baseline=manager.session.baseline)
        self.assertFalse(active_fb.is_hard_invalid)


if __name__ == "__main__":
    unittest.main()
