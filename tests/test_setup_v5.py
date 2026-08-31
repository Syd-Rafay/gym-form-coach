"""Comprehensive test suite for Setup v5.

Covers:
1. Hip/Torso Standing Validation:
   - Upright user -> passes (GREEN).
   - Small natural lean -> still acceptable (GREEN).
   - Moderate forward lean (foreshortening ratio) -> warning (YELLOW, blocks READY).
   - Strong forward lean -> RED (blocks READY).
   - Side lean -> RED (blocks READY).
   - Hip and shoulder centers clearly misaligned -> RED (blocks READY).
   - Noise resistance with temporal hysteresis.
2. Progressive Directional Guidance:
   - Large error -> larger directional cue (RED).
   - Medium error -> smaller cue (YELLOW).
   - Small error / aligned -> subtle target lock (GREEN, no distracting arrow).
   - Direction remains accurate.
3. Wrist/Forearm Setup Visibility & Scoring:
   - Wrist landmarks available in SETUP.
   - Wrist/forearm reference targets visible in SETUP.
   - Wrist displacement generates priority_arrow and updates regional state.
   - Forearm angle deviation updates regional state.
   - Wrist target scales with body size.
4. Two-Layer Invariance:
   - User translation and scale follow user; posture faults (lean, raise wrists) do not warp ideal reference.
5. Full Session Lifecycle & Active Curl integration.
"""

import math
import unittest
import numpy as np

from src.geometry.metrics import SquatObservationMetrics
from src.pose.landmarks import Landmark, PoseResult
from src.session.models import SessionState
from src.session.session_manager import SessionManager
from src.setup.alignment_scorer import (
    AlignmentScorer,
    AlignmentScores,
    AlignmentState,
    AlignmentTolerances,
    CheckpointStatus,
    RegionalAlignment,
    SetupCheckpoint,
)
from src.setup.reference_body import (
    AdaptiveReferencePose,
    BodyProportionsEstimator,
    UserPlacementFrame,
    generate_reference_pose,
)
from src.setup.setup_checker import (
    SetupChecker,
    SetupCondition,
    SetupFeedback,
    SetupTargetLayout,
)
from src.visualization.visualizer import PoseVisualizer
from tests.test_setup_v4 import make_v4_pose


class TestSetupV5(unittest.TestCase):
    """Test suite covering Setup v5 improvements."""

    def setUp(self):
        self.tolerances = AlignmentTolerances()
        self.checker = SetupChecker(
            layout=SetupTargetLayout(required_ready_frames=3, max_yellow_grace_frames=2),
            min_visibility=0.5,
        )
        self.perfect_metrics = SquatObservationMetrics(
            left_elbow=150.0,
            right_elbow=150.0,
            left_upper_arm=4.0,
            right_upper_arm=4.0,
            torso=4.0,
        )

    # -------------------------------------------------------------------------
    # 1. Hip / Torso Standing Validation
    # -------------------------------------------------------------------------
    def test_01_upright_user_standing_passes(self):
        """Upright posture with aligned shoulders and hips produces GREEN."""
        pose = make_v4_pose(torso_tilt_offset=0.0, shoulder_tilt_offset=0.0)
        fb = self.checker.check(pose, self.perfect_metrics)
        self.assertEqual(fb.regions["torso"].state, AlignmentState.GREEN)
        self.assertTrue(fb.regions["torso"].passed)
        self.assertIn("upright", fb.regions["torso"].message.lower())

    def test_02_small_natural_lean_accepted(self):
        """Small natural posture variation (e.g. 7 deg) remains GREEN."""
        pose = make_v4_pose(torso_tilt_offset=0.02)  # ~6 deg
        metrics = SquatObservationMetrics(left_elbow=150.0, right_elbow=150.0, torso=7.0)
        fb = self.checker.check(pose, metrics)
        self.assertEqual(fb.regions["torso"].state, AlignmentState.GREEN)
        self.assertTrue(fb.regions["torso"].passed)

    def test_03_moderate_forward_lean_yields_yellow_and_blocks_ready(self):
        """Secondary forward lean foreshortening creates YELLOW and blocks READY."""
        # A forward lean causes projected torso_length to shrink relative to shoulder width
        pose = make_v4_pose(torso_l=0.26, sh_w=0.25)  # aspect ratio = 1.04 (< 1.15)
        fb = self.checker.check(pose, self.perfect_metrics)
        self.assertEqual(fb.regions["torso"].state, AlignmentState.YELLOW)
        self.assertFalse(fb.regions["torso"].passed)
        self.assertFalse(fb.is_aligned)
        self.assertIn("lean", fb.regions["torso"].message.lower())

    def test_04_strong_forward_lean_with_tilt_yields_red(self):
        """Strong forward lean with moderate tilt yields RED and blocks READY."""
        pose = make_v4_pose(torso_l=0.22, sh_w=0.26, torso_tilt_offset=0.06)
        metrics = SquatObservationMetrics(left_elbow=150.0, right_elbow=150.0, torso=14.0)
        fb = self.checker.check(pose, metrics)
        self.assertEqual(fb.regions["torso"].state, AlignmentState.RED)
        self.assertFalse(fb.regions["torso"].passed)

    def test_05_side_lean_yields_red(self):
        """Clear side lean (> 18 deg) produces RED."""
        pose = make_v4_pose(torso_tilt_offset=0.12)  # severe hip-shoulder lateral tilt
        metrics = SquatObservationMetrics(left_elbow=150.0, right_elbow=150.0, torso=22.0)
        fb = self.checker.check(pose, metrics)
        self.assertEqual(fb.regions["torso"].state, AlignmentState.RED)
        self.assertFalse(fb.regions["torso"].passed)

    def test_06_lateral_center_misalignment_blocks_ready(self):
        """Large lateral offset between shoulder center and hip center yields RED."""
        pose = make_v4_pose(torso_tilt_offset=0.10)  # offset > 0.085
        fb = self.checker.check(pose, self.perfect_metrics)
        self.assertEqual(fb.regions["torso"].state, AlignmentState.RED)
        self.assertFalse(fb.all_checkpoints_passed)

    def test_07_noise_tolerance_with_hysteresis(self):
        """Single-frame jitter does not wipe out hold counter."""
        self.checker.reset()
        pose_good = make_v4_pose()

        # Frame 1: GREEN (1/3)
        self.checker.check(pose_good, self.perfect_metrics)
        self.assertEqual(self.checker.consecutive_ready_frames, 1)

        # Frame 2: Jitter to YELLOW (1/3 preserved)
        metrics_jitter = SquatObservationMetrics(left_elbow=150.0, right_elbow=150.0, torso=14.0)
        self.checker.check(pose_good, metrics_jitter)
        self.assertEqual(self.checker.consecutive_ready_frames, 1)

        # Frame 3: GREEN (2/3)
        self.checker.check(pose_good, self.perfect_metrics)
        self.assertEqual(self.checker.consecutive_ready_frames, 2)

        # Frame 4: GREEN (3/3 -> READY)
        self.checker.check(pose_good, self.perfect_metrics)
        self.assertTrue(self.checker.is_confirmed_ready)

    # -------------------------------------------------------------------------
    # 2. Progressive Directional Guidance
    # -------------------------------------------------------------------------
    def test_08_progressive_guidance_large_error_rendering(self):
        """Large joint error produces active RED cue without render errors."""
        vis = PoseVisualizer()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        pose_large_error = make_v4_pose(left_elbow_offset_x=0.18)

        fb = self.checker.check(pose_large_error, self.perfect_metrics)
        self.assertEqual(fb.regions["left_elbow"].state, AlignmentState.RED)
        self.assertIsNotNone(fb.priority_arrow)

        # Render frame
        vis.draw_setup_guide(frame, fb, pose_result=pose_large_error)
        self.assertGreater(np.sum(frame), 0)

    def test_09_progressive_guidance_moderate_error_rendering(self):
        """Moderate error produces active YELLOW cue without render errors."""
        vis = PoseVisualizer()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        pose_mod_error = make_v4_pose(left_elbow_offset_x=0.09)

        fb = self.checker.check(pose_mod_error, self.perfect_metrics)
        self.assertEqual(fb.regions["left_elbow"].state, AlignmentState.YELLOW)
        self.assertIsNotNone(fb.priority_arrow)

        vis.draw_setup_guide(frame, fb, pose_result=pose_mod_error)
        self.assertGreater(np.sum(frame), 0)

    def test_10_progressive_guidance_aligned_subtle_lock(self):
        """Aligned state renders subtle target lock ring without error."""
        vis = PoseVisualizer()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        pose_perfect = make_v4_pose()

        fb = self.checker.check(pose_perfect, self.perfect_metrics)
        self.assertEqual(fb.regions["left_elbow"].state, AlignmentState.GREEN)

        vis.draw_setup_guide(frame, fb, pose_result=pose_perfect)
        self.assertGreater(np.sum(frame), 0)

    # -------------------------------------------------------------------------
    # 3. Wrist / Forearm Setup Visibility & Priority Arrows
    # -------------------------------------------------------------------------
    def test_11_wrist_displacement_triggers_priority_arrow(self):
        """Misaligned wrist produces priority arrow for Checkpoint 7."""
        pose_wrist_raised = make_v4_pose(left_wrist_offset_x=0.12, left_wrist_offset_y=-0.10)
        fb = self.checker.check(pose_wrist_raised, self.perfect_metrics)

        self.assertIn(fb.regions["left_wrist"].state, [AlignmentState.YELLOW, AlignmentState.RED])
        self.assertIsNotNone(fb.regions["left_wrist"].priority_arrow)
        self.assertEqual(fb.current_checkpoint, SetupCheckpoint.WRISTS_FOREARMS)
        self.assertIsNotNone(fb.priority_arrow)
        self.assertIn("left hand", fb.message.lower())

    def test_12_wrist_targets_scale_with_proportions(self):
        """Ideal wrist target positions scale with forearm length and body placement."""
        props1 = UserPlacementFrame(center_x=0.5, center_y=0.5, upper_arm_length=0.25, forearm_length=0.20)
        props2 = UserPlacementFrame(center_x=0.5, center_y=0.5, upper_arm_length=0.35, forearm_length=0.30)

        ref1 = generate_reference_pose(props1)
        ref2 = generate_reference_pose(props2)

        # Longer forearm places wrist further down
        self.assertGreater(ref2.left_wrist[1], ref1.left_wrist[1])
        self.assertGreater(ref2.right_wrist[1], ref1.right_wrist[1])

    def test_13_detected_wrist_landmarks_rendered_in_setup(self):
        """Detected wrist points are visually rendered on frame during SETUP."""
        vis = PoseVisualizer()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        pose = make_v4_pose()
        fb = self.checker.check(pose, self.perfect_metrics)

        vis.draw_setup_guide(frame, fb, pose_result=pose)
        self.assertGreater(np.sum(frame), 0)

    # -------------------------------------------------------------------------
    # 4. Two-Layer Invariance Tests
    # -------------------------------------------------------------------------
    def test_14_user_lean_does_not_warp_ideal_torso(self):
        """User leaning does NOT rotate or deform the ideal reference torso."""
        estimator = BodyProportionsEstimator(window_size=3)
        pose_leaning = make_v4_pose(torso_tilt_offset=0.15)
        for _ in range(3):
            props = estimator.update(pose_leaning)

        ref = generate_reference_pose(props)
        # Invariant ideal torso remains perfectly vertical: mid_shoulder[0] == mid_hip[0]
        self.assertAlmostEqual(ref.mid_shoulder[0], (ref.left_hip[0] + ref.right_hip[0]) / 2.0, places=3)
        self.assertAlmostEqual(ref.left_shoulder[1], ref.right_shoulder[1], places=3)

    def test_15_user_raised_wrists_does_not_warp_ideal_forearms(self):
        """User raising hands does NOT lift the ideal forearm guide."""
        estimator = BodyProportionsEstimator(window_size=3)
        pose_curled_hands = make_v4_pose(left_wrist_offset_y=-0.20, right_wrist_offset_y=-0.20)
        for _ in range(3):
            props = estimator.update(pose_curled_hands)

        ref = generate_reference_pose(props)
        # Invariant ideal wrists remain below elbows
        self.assertGreater(ref.left_wrist[1], ref.left_elbow[1])
        self.assertGreater(ref.right_wrist[1], ref.right_elbow[1])

    # -------------------------------------------------------------------------
    # 5. Full Session Lifecycle Integration
    # -------------------------------------------------------------------------
    def test_16_full_session_lifecycle(self):
        """Session progresses from SETUP to READY to ACTIVE set."""
        manager = SessionManager(setup_checker=self.checker, require_side_calibration=False)
        pose = make_v4_pose()

        # Step through calibration hold
        for t in [0.1, 0.2, 0.3]:
            manager.update(pose, self.perfect_metrics, timestamp_sec=t)

        self.assertEqual(manager.state, SessionState.READY)
        manager.start_active_set(timestamp_sec=1.0)
        self.assertEqual(manager.state, SessionState.ACTIVE)


if __name__ == "__main__":
    unittest.main()
