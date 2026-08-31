"""Unit and integration test suite proving the Two-Layer Reference Architecture.

Tests:
Layer 1 — User-Adaptive Placement:
1. User moves left -> adaptive placement translates left.
2. User moves right -> adaptive placement translates right.
3. User moves closer -> adaptive scale and dimensions increase.
4. User moves farther -> adaptive scale and dimensions decrease.
5. Small body-proportion differences -> reference adapts dimensions.

Layer 2 — Invariant Ideal Exercise Posture:
6. User shrugs shoulders -> ideal reference shoulders remain level (0 deg tilt).
7. User flares elbows outward -> ideal reference elbows remain by sides.
8. User slouches / tilts torso -> ideal reference torso remains upright (0 deg tilt).
9. User raises wrists / bends forearms -> ideal reference forearms remain hanging down.

Alignment & Feedback:
10. Correct posture -> high Setup Alignment (>= 85%, Green).
11. Incorrect posture -> alignment drops (Yellow / Red).
12. Correcting posture -> alignment score improves smoothly.
13. Red -> Yellow -> Green color gradient interpolation behaves smoothly.
14. Severe single-component error cannot be hidden by other high component scores.

Readiness:
15. Major posture failure strictly blocks READY.
16. Natural small movement with compliant posture reaches READY.
17. Debounced hold confirmation completes across required frames.
18. Hold interruption resets counter.
19. Full SessionManager lifecycle integration.
"""

import unittest
from typing import Optional

from src.geometry.metrics import SquatObservationMetrics
from src.pose.landmarks import Landmark, PoseResult
from src.session.models import SessionState
from src.session.session_manager import SessionManager
from src.setup.alignment_scorer import (
    AlignmentScorer,
    AlignmentScores,
    AlignmentTolerances,
    CheckpointStatus,
    SetupCheckpoint,
)
from src.setup.reference_body import (
    AdaptiveReferencePose,
    BodyProportionsEstimator,
    UserPlacementFrame,
    generate_reference_pose,
)
from src.setup.setup_checker import (
    ExerciseBaseline,
    SetupChecker,
    SetupCondition,
    SetupFeedback,
    SetupTargetLayout,
)
from src.visualization.visualizer import PoseVisualizer


def make_two_layer_pose(
    cx: float = 0.50,
    cy: float = 0.45,
    sh_w: float = 0.24,
    hip_w: float = 0.16,
    torso_l: float = 0.40,
    ua_l: float = 0.27,
    fa_l: float = 0.23,
    torso_tilt_offset: float = 0.0,
    shoulder_tilt_offset: float = 0.0,
    left_elbow_offset_x: float = 0.0,
    left_elbow_offset_y: float = 0.0,
    left_wrist_offset_x: float = 0.0,
    left_wrist_offset_y: float = 0.0,
    visibility: float = 0.95,
) -> PoseResult:
    """Helper to generate synthetic PoseResult with specified translation, scale, and posture offsets."""
    mid_sh_y = cy - (0.5 * torso_l)
    mid_hip_y = cy + (0.5 * torso_l)

    # Shoulders
    l_sh_x = cx + (0.5 * sh_w)
    r_sh_x = cx - (0.5 * sh_w)
    l_sh_y = mid_sh_y + (0.5 * shoulder_tilt_offset)
    r_sh_y = mid_sh_y - (0.5 * shoulder_tilt_offset)

    # Hips
    l_hip_x = cx + (0.5 * hip_w) + torso_tilt_offset
    r_hip_x = cx - (0.5 * hip_w) + torso_tilt_offset
    l_hip_y = mid_hip_y
    r_hip_y = mid_hip_y

    # Elbows
    l_el_x = l_sh_x + (ua_l * 0.06) + left_elbow_offset_x
    l_el_y = l_sh_y + (ua_l * 0.998) + left_elbow_offset_y
    r_el_x = r_sh_x - (ua_l * 0.06)
    r_el_y = r_sh_y + (ua_l * 0.998)

    # Wrists
    l_wr_x = l_el_x + (fa_l * 0.03) + left_wrist_offset_x
    l_wr_y = l_el_y + (fa_l * 0.995) + left_wrist_offset_y
    r_wr_x = r_el_x - (fa_l * 0.03)
    r_wr_y = r_el_y + (fa_l * 0.995)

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


class TestTwoLayerSetupArchitecture(unittest.TestCase):
    """Test suite proving Layer 1 Adaptive Placement vs Layer 2 Invariant Ideal Pose."""

    def setUp(self):
        self.checker = SetupChecker(
            layout=SetupTargetLayout(required_ready_frames=3),
            min_visibility=0.5,
        )
        self.valid_metrics = SquatObservationMetrics(
            left_elbow=150.0,
            right_elbow=150.0,
            left_upper_arm=5.0,
            right_upper_arm=5.0,
            torso=4.0,
        )

    # 1. User moves left -> adaptive placement translates left
    def test_01_user_moves_left_adaptive_placement_follows(self):
        estimator = BodyProportionsEstimator(window_size=3)
        pose_center = make_two_layer_pose(cx=0.50)
        for _ in range(3):
            estimator.update(pose_center)
        self.assertAlmostEqual(estimator.current_proportions.center_x, 0.50, places=2)

        # User moves left to cx=0.38
        pose_left = make_two_layer_pose(cx=0.38)
        for _ in range(3):
            props = estimator.update(pose_left)
        self.assertAlmostEqual(props.center_x, 0.38, places=2)

        # Transformed ideal reference translates left
        ref = generate_reference_pose(props)
        self.assertAlmostEqual(ref.mid_shoulder[0], 0.38, places=2)
        self.assertAlmostEqual(ref.head[0], 0.38, places=2)

    # 2. User moves right -> adaptive placement translates right
    def test_02_user_moves_right_adaptive_placement_follows(self):
        estimator = BodyProportionsEstimator(window_size=3)
        pose_right = make_two_layer_pose(cx=0.64)
        for _ in range(3):
            props = estimator.update(pose_right)
        self.assertAlmostEqual(props.center_x, 0.64, places=2)

        ref = generate_reference_pose(props)
        self.assertAlmostEqual(ref.mid_shoulder[0], 0.64, places=2)

    # 3. User moves closer -> adaptive scale and dimensions increase
    def test_03_user_moves_closer_scale_increases(self):
        estimator = BodyProportionsEstimator(window_size=3)
        pose_close = make_two_layer_pose(sh_w=0.32, torso_l=0.50, ua_l=0.34, fa_l=0.29)
        for _ in range(3):
            props = estimator.update(pose_close)

        self.assertAlmostEqual(props.shoulder_width, 0.32, places=2)
        self.assertAlmostEqual(props.torso_length, 0.50, places=2)

        ref = generate_reference_pose(props)
        # Shoulders widen to match user scale
        sh_dist = abs(ref.left_shoulder[0] - ref.right_shoulder[0])
        self.assertAlmostEqual(sh_dist, 0.32, places=2)

    # 4. User moves farther -> adaptive scale and dimensions decrease
    def test_04_user_moves_farther_scale_decreases(self):
        estimator = BodyProportionsEstimator(window_size=3)
        pose_far = make_two_layer_pose(sh_w=0.16, torso_l=0.28, ua_l=0.18, fa_l=0.15)
        for _ in range(3):
            props = estimator.update(pose_far)

        self.assertAlmostEqual(props.shoulder_width, 0.16, places=2)
        ref = generate_reference_pose(props)
        sh_dist = abs(ref.left_shoulder[0] - ref.right_shoulder[0])
        self.assertAlmostEqual(sh_dist, 0.16, places=2)

    # 5. Small body-proportion differences -> reference adapts
    def test_05_proportions_difference_adapts(self):
        props_tall = UserPlacementFrame(
            shoulder_width=0.26,
            torso_length=0.45,
            upper_arm_length=0.30,
            forearm_length=0.26,
            hip_width=0.18,
            head_height=0.13,
            center_x=0.50,
            center_y=0.45,
        )
        ref_tall = generate_reference_pose(props_tall)
        torso_height = abs(ref_tall.mid_shoulder[1] - ref_tall.left_hip[1])
        self.assertAlmostEqual(torso_height, 0.45, places=2)

    # 6. User shrugs shoulders -> ideal reference shoulders remain level (0 deg tilt)
    def test_06_user_shrug_does_not_warp_ideal_shoulders(self):
        # User tilts / shrugs left shoulder up by 0.08 (~18 deg)
        pose_shrug = make_two_layer_pose(shoulder_tilt_offset=0.08)
        fb = self.checker.check(pose_shrug, self.valid_metrics)

        # Ideal reference shoulders must remain perfectly horizontal (0 height diff)
        ref = fb.reference_pose
        self.assertIsNotNone(ref)
        self.assertAlmostEqual(ref.left_shoulder[1], ref.right_shoulder[1], places=3)
        # Alignment drops and flags shoulders checkpoint
        self.assertEqual(fb.current_checkpoint, SetupCheckpoint.SHOULDERS)
        self.assertIn("level your shoulders", fb.message.lower())

    # 7. User flares elbows outward -> ideal reference elbows remain by sides
    def test_07_user_elbow_flare_does_not_warp_ideal_elbows(self):
        # User flares left elbow far outward
        pose_flare = make_two_layer_pose(left_elbow_offset_x=0.18)
        fb = self.checker.check(pose_flare, self.valid_metrics)

        # Ideal reference left elbow remains positioned naturally by side
        ref = fb.reference_pose
        self.assertIsNotNone(ref)
        expected_ideal_x = ref.left_shoulder[0] + (ref.proportions.upper_arm_length * 0.06)
        self.assertAlmostEqual(ref.left_elbow[0], expected_ideal_x, places=2)
        # Flags elbows checkpoint with directional hint
        self.assertEqual(fb.current_checkpoint, SetupCheckpoint.ELBOWS)
        self.assertIsNotNone(fb.priority_arrow)

    # 8. User slouches / tilts torso -> ideal reference torso remains upright (0 deg tilt)
    def test_08_user_slouch_does_not_warp_ideal_torso(self):
        pose = make_two_layer_pose()
        metrics_lean = SquatObservationMetrics(
            left_elbow=150.0,
            right_elbow=150.0,
            torso=24.0,  # exceeds 18 deg
        )
        fb = self.checker.check(pose, metrics_lean)

        # Ideal reference hips and shoulders are vertically aligned
        ref = fb.reference_pose
        self.assertIsNotNone(ref)
        mid_sh_x = (ref.left_shoulder[0] + ref.right_shoulder[0]) / 2.0
        mid_hip_x = (ref.left_hip[0] + ref.right_hip[0]) / 2.0
        self.assertAlmostEqual(mid_sh_x, mid_hip_x, places=3)
        # Flags torso checkpoint
        self.assertEqual(fb.current_checkpoint, SetupCheckpoint.TORSO_POSTURE)

    # 9. User raises wrists / bends forearms -> ideal reference forearms remain hanging down
    def test_09_user_raised_wrists_does_not_warp_ideal_forearms(self):
        pose_raised = make_two_layer_pose(left_wrist_offset_y=-0.25, left_wrist_offset_x=0.12)
        fb = self.checker.check(pose_raised, self.valid_metrics)

        # Ideal reference wrist remains below elbow
        ref = fb.reference_pose
        self.assertIsNotNone(ref)
        self.assertGreater(ref.left_wrist[1], ref.left_elbow[1])
        # Flags wrists checkpoint
        self.assertEqual(fb.current_checkpoint, SetupCheckpoint.WRISTS_FOREARMS)

    # 10. Correct posture -> high Setup Alignment (>= 85%, Green)
    def test_10_correct_posture_high_alignment(self):
        pose = make_two_layer_pose()
        fb = self.checker.check(pose, self.valid_metrics)

        self.assertGreaterEqual(fb.scores.overall, 0.85)
        self.assertTrue(fb.all_checkpoints_passed)
        self.assertTrue(fb.is_aligned)

    # 11. Incorrect posture -> alignment drops
    def test_11_incorrect_posture_alignment_drops(self):
        pose_bad = make_two_layer_pose(left_elbow_offset_x=0.20)
        fb = self.checker.check(pose_bad, self.valid_metrics)

        self.assertLess(fb.scores.overall, 0.60)
        self.assertFalse(fb.is_aligned)

    # 12. Correcting posture -> alignment score improves smoothly
    def test_12_correcting_posture_smooth_improvement(self):
        pose_bad = make_two_layer_pose(left_elbow_offset_x=0.20)
        fb_bad = self.checker.check(pose_bad, self.valid_metrics)

        pose_mild = make_two_layer_pose(left_elbow_offset_x=0.07)
        fb_mild = self.checker.check(pose_mild, self.valid_metrics)

        pose_good = make_two_layer_pose(left_elbow_offset_x=0.0)
        fb_good = self.checker.check(pose_good, self.valid_metrics)

        self.assertLess(fb_bad.scores.overall, fb_mild.scores.overall)
        self.assertLess(fb_mild.scores.overall, fb_good.scores.overall)
        self.assertGreaterEqual(fb_good.scores.overall, 0.85)

    # 13. Red -> Yellow -> Green color gradient behaves smoothly
    def test_13_color_gradient_smoothness(self):
        col_red = PoseVisualizer.get_alignment_color(0.30)
        col_yellow = PoseVisualizer.get_alignment_color(0.70)
        col_green = PoseVisualizer.get_alignment_color(0.95)

        # Red has high R, low G
        self.assertGreater(col_red[2], col_red[1])
        # Green has high G, low R
        self.assertGreater(col_green[1], col_green[2])
        # Yellow has balanced R and G
        self.assertGreater(col_yellow[1], 100)
        self.assertGreater(col_yellow[2], 100)

    # 14. Severe single-component error cannot be hidden by other high scores
    def test_14_severe_single_component_error_prevents_ready(self):
        pose = make_two_layer_pose()
        metrics_bad_torso = SquatObservationMetrics(
            left_elbow=150.0,
            right_elbow=150.0,
            torso=28.0,  # severe lean
        )
        fb = self.checker.check(pose, metrics_bad_torso)

        self.assertFalse(fb.all_checkpoints_passed)
        self.assertFalse(fb.is_aligned)
        self.assertLessEqual(fb.scores.overall, 0.78)

    # 15. Major posture failure strictly blocks READY
    def test_15_major_failure_blocks_ready(self):
        pose = make_two_layer_pose(left_elbow_offset_x=0.22)
        for _ in range(5):
            self.checker.check(pose, self.valid_metrics)
        self.assertFalse(self.checker.is_confirmed_ready)

    # 16. Natural small movement does not prevent READY forever
    def test_16_natural_compliant_movement_reaches_ready(self):
        # Small natural variation (torso 6 deg, upper arm 7 deg)
        pose = make_two_layer_pose()
        metrics_natural = SquatObservationMetrics(
            left_elbow=145.0,
            right_elbow=148.0,
            left_upper_arm=7.0,
            right_upper_arm=6.0,
            torso=6.0,
        )
        for _ in range(3):
            self.checker.check(pose, metrics_natural)
        self.assertTrue(self.checker.is_confirmed_ready)

    # 17. Hold confirmation completes across required frames
    def test_17_hold_confirmation_debouncing(self):
        self.checker.reset()
        pose = make_two_layer_pose()

        # Frame 1 (1/3)
        self.checker.check(pose, self.valid_metrics)
        self.assertFalse(self.checker.is_confirmed_ready)
        self.assertAlmostEqual(self.checker.ready_progress, 1/3, places=2)

        # Frame 2 (2/3)
        self.checker.check(pose, self.valid_metrics)
        self.assertFalse(self.checker.is_confirmed_ready)
        self.assertAlmostEqual(self.checker.ready_progress, 2/3, places=2)

        # Frame 3 (3/3 -> READY)
        fb3 = self.checker.check(pose, self.valid_metrics)
        self.assertTrue(self.checker.is_confirmed_ready)
        self.assertIn("READY", fb3.message)

    # 18. Hold interruption resets counter
    def test_18_hold_interruption_resets_counter(self):
        pose = make_two_layer_pose()
        self.checker.check(pose, self.valid_metrics)
        self.checker.check(pose, self.valid_metrics)
        self.assertEqual(self.checker.consecutive_ready_frames, 2)

        # Interrupt with bad elbow
        pose_bad = make_two_layer_pose(left_elbow_offset_x=0.20)
        self.checker.check(pose_bad, self.valid_metrics)
        self.assertEqual(self.checker.consecutive_ready_frames, 0)

    # 19. Full SessionManager lifecycle integration
    def test_19_session_manager_lifecycle(self):
        manager = SessionManager(setup_checker=self.checker, require_side_calibration=False)
        pose = make_two_layer_pose()

        # Hold for 3 frames
        for t in [0.1, 0.2, 0.3]:
            manager.update(pose, self.valid_metrics, timestamp_sec=t)

        self.assertEqual(manager.state, SessionState.READY)
        self.assertIsNotNone(manager.session.baseline)

        # Start active workout
        manager.start_active_set(timestamp_sec=1.0)
        self.assertEqual(manager.state, SessionState.ACTIVE)


if __name__ == "__main__":
    unittest.main()
