"""Comprehensive unit and integration test suite for Adaptive Setup v2.

Tests:
1. Checkpoint 1: PERSON_DETECTED (low visibility / missing landmarks)
2. Checkpoint 2: FRAMING (out of frame / boundary exit)
3. Checkpoint 3: BODY_ORIENTATION (2D front-facing validation & sideways rejection)
4. Checkpoint 4: TORSO_POSTURE (excessive forward/backward lean > 15 deg)
5. Checkpoint 5: SHOULDERS (shoulder tilt > 10 deg)
6. Checkpoint 6: ELBOWS (elbow displaced from starting side region)
7. Checkpoint 7: WRISTS_FOREARMS (hanging forearm trajectory & wrist alignment)
8. Checkpoint 8: STARTING_POSITION (full starting extension >= 140 deg & upper arm stability)
9. All 8 checkpoints satisfied simultaneously
10. Sequential checkpoint advancement (active step index tracks earliest failure)
11. Single failed checkpoint blocks advancement and prevents READY
12. Strict readiness gate: All 8 checkpoints required simultaneously
13. Debounced hold progress increments and reaches READY on completion
14. Hold interruption: Any single failure immediately resets hold progress
15. Reference pose locking: Body proportions freeze and do not drift with user movement
16. Active posture check: Valid posture produces no advisory warning
17. Active posture check: Minor deviation produces advisory warning without invalidating set
18. Active posture check: Severe deviation triggers hard invalidation
19. Full SessionManager lifecycle with Adaptive Setup v2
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
    BodyProportions,
    BodyProportionsEstimator,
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


def make_test_pose(
    cx: float = 0.50,
    cy: float = 0.45,
    sh_w: float = 0.24,
    hip_w: float = 0.16,
    torso_l: float = 0.40,
    ua_l: float = 0.27,
    fa_l: float = 0.23,
    torso_tilt_offset: float = 0.0,
    shoulder_tilt_offset: float = 0.0,
    left_elbow_offset: float = 0.0,
    right_elbow_offset: float = 0.0,
    left_wrist_offset_x: float = 0.0,
    left_wrist_offset_y: float = 0.0,
    visibility: float = 0.95,
) -> PoseResult:
    """Helper to generate standardized synthetic PoseResult."""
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

    # Elbows (natural resting position slightly down and out)
    l_el_x = l_sh_x + (ua_l * 0.06) + left_elbow_offset
    l_el_y = l_sh_y + (ua_l * 0.998)
    r_el_x = r_sh_x - (ua_l * 0.06) + right_elbow_offset
    r_el_y = r_sh_y + (ua_l * 0.998)

    # Wrists (hanging naturally below elbows)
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


class TestAdaptiveSetupV2(unittest.TestCase):
    """Test all 8 sequential checkpoints, strict readiness gate, and active posture monitoring."""

    def setUp(self):
        self.checker = SetupChecker(
            layout=SetupTargetLayout(required_ready_frames=3),
            min_visibility=0.5,
        )
        self.valid_metrics = SquatObservationMetrics(
            left_elbow=155.0,
            right_elbow=155.0,
            left_upper_arm=5.0,
            right_upper_arm=5.0,
            torso=4.0,
        )

    # 1. Checkpoint 1: PERSON_DETECTED (low visibility / missing landmarks)
    def test_cp1_person_detected_failure(self):
        pose_low_vis = make_test_pose(visibility=0.20)
        feedback = self.checker.check(pose_low_vis, self.valid_metrics)

        self.assertEqual(feedback.current_checkpoint, SetupCheckpoint.PERSON_DETECTED)
        self.assertEqual(feedback.active_step_index, 1)
        self.assertFalse(feedback.is_aligned)
        self.assertTrue(feedback.is_hard_invalid)
        self.assertIn("upper body is visible", feedback.message.lower())

    # 2. Checkpoint 2: FRAMING (out of frame / boundary exit)
    def test_cp2_framing_failure(self):
        # User standing too far to the left of camera sensor (x=0.02)
        pose_out_frame = make_test_pose(cx=0.08, sh_w=0.24)
        feedback = self.checker.check(pose_out_frame, self.valid_metrics)

        self.assertEqual(feedback.current_checkpoint, SetupCheckpoint.FRAMING)
        self.assertEqual(feedback.active_step_index, 2)
        self.assertFalse(feedback.is_aligned)
        self.assertIn("center yourself", feedback.message.lower())

    # 3. Checkpoint 3: BODY_ORIENTATION (Sideways turn rejection)
    def test_cp3_orientation_failure_turned_sideways(self):
        # When a user turns sideways (90 deg), 2D shoulder width and hip width collapse
        pose_sideways = make_test_pose(sh_w=0.04, hip_w=0.03)
        feedback = self.checker.check(pose_sideways, self.valid_metrics)

        self.assertEqual(feedback.current_checkpoint, SetupCheckpoint.BODY_ORIENTATION)
        self.assertEqual(feedback.active_step_index, 3)
        self.assertFalse(feedback.is_aligned)
        self.assertIn("face the camera", feedback.message.lower())

    # 4. Checkpoint 3: BODY_ORIENTATION (Front-facing passing)
    def test_cp3_orientation_passing(self):
        pose_front = make_test_pose(sh_w=0.24, hip_w=0.16)
        feedback = self.checker.check(pose_front, self.valid_metrics)

        # Should pass Step 3 and be at Step 8 or Ready
        self.assertTrue(feedback.checkpoint_statuses[2].passed)
        self.assertGreaterEqual(feedback.active_step_index, 3)

    # 5. Checkpoint 4: TORSO_POSTURE (Excessive lean > 15 deg)
    def test_cp4_torso_posture_failure(self):
        pose = make_test_pose()
        metrics_lean = SquatObservationMetrics(
            left_elbow=155.0,
            right_elbow=155.0,
            torso=22.0,  # exceeds max 15.0 deg
        )
        feedback = self.checker.check(pose, metrics_lean)

        self.assertEqual(feedback.current_checkpoint, SetupCheckpoint.TORSO_POSTURE)
        self.assertEqual(feedback.active_step_index, 4)
        self.assertFalse(feedback.is_aligned)
        self.assertIn("straighten your torso", feedback.message.lower())

    # 6. Checkpoint 5: SHOULDERS (Shoulder tilt > 10 deg)
    def test_cp5_shoulders_tilt_failure(self):
        # 0.08 vertical difference between shoulders (~18 deg tilt)
        pose_sh_tilt = make_test_pose(shoulder_tilt_offset=0.08)
        feedback = self.checker.check(pose_sh_tilt, self.valid_metrics)

        self.assertEqual(feedback.current_checkpoint, SetupCheckpoint.SHOULDERS)
        self.assertEqual(feedback.active_step_index, 5)
        self.assertFalse(feedback.is_aligned)
        self.assertIn("level your shoulders", feedback.message.lower())

    # 7. Checkpoint 6: ELBOWS (Displaced elbow)
    def test_cp6_elbows_placement_failure(self):
        # Left elbow shifted far outward by 0.16
        pose_bad_elbow = make_test_pose(left_elbow_offset=0.16)
        feedback = self.checker.check(pose_bad_elbow, self.valid_metrics)

        self.assertEqual(feedback.current_checkpoint, SetupCheckpoint.ELBOWS)
        self.assertEqual(feedback.active_step_index, 6)
        self.assertFalse(feedback.is_aligned)
        self.assertIn("left elbow", feedback.message.lower())
        self.assertIsNotNone(feedback.priority_arrow)

    # 8. Checkpoint 7: WRISTS_FOREARMS (Forearm not hanging naturally)
    def test_cp7_wrists_forearms_failure(self):
        # Left hand raised up and out (wrist higher than elbow)
        pose_bad_wrist = make_test_pose(left_wrist_offset_y=-0.30, left_wrist_offset_x=0.15)
        feedback = self.checker.check(pose_bad_wrist, self.valid_metrics)

        self.assertEqual(feedback.current_checkpoint, SetupCheckpoint.WRISTS_FOREARMS)
        self.assertEqual(feedback.active_step_index, 7)
        self.assertFalse(feedback.is_aligned)
        self.assertIn("hand", feedback.message.lower())

    # 9. Checkpoint 8: STARTING_POSITION (Arms not fully extended < 140 deg)
    def test_cp8_starting_position_failure(self):
        pose = make_test_pose()
        metrics_bent = SquatObservationMetrics(
            left_elbow=100.0,  # below 140 deg starting extension
            right_elbow=155.0,
            torso=4.0,
        )
        feedback = self.checker.check(pose, metrics_bent)

        self.assertEqual(feedback.current_checkpoint, SetupCheckpoint.STARTING_POSITION)
        self.assertEqual(feedback.active_step_index, 8)
        self.assertFalse(feedback.is_aligned)
        self.assertIn("extend both arms", feedback.message.lower())

    # 10. All 8 Checkpoints Satisfied Simultaneously
    def test_all_8_checkpoints_satisfied(self):
        pose = make_test_pose()
        feedback = self.checker.check(pose, self.valid_metrics)

        self.assertTrue(feedback.all_checkpoints_passed)
        self.assertTrue(feedback.is_aligned)
        for cp in feedback.checkpoint_statuses:
            self.assertTrue(cp.passed)
        self.assertEqual(feedback.current_checkpoint, SetupCheckpoint.HOLD_STEADY)

    # 11. Single failed checkpoint blocks READY
    def test_single_failure_blocks_ready(self):
        # All 7 checkpoints pass, but Checkpoint 4 (Torso) fails
        pose = make_test_pose()
        metrics_lean = SquatObservationMetrics(
            left_elbow=155.0,
            right_elbow=155.0,
            torso=19.0,
        )
        feedback = self.checker.check(pose, metrics_lean)

        self.assertFalse(feedback.all_checkpoints_passed)
        self.assertFalse(feedback.is_aligned)
        self.assertFalse(self.checker.is_confirmed_ready)

    # 12. Debounced Hold Progress & Confirmation
    def test_debounced_hold_progress_and_confirmation(self):
        self.checker.reset()
        pose = make_test_pose()

        # Frame 1: Holding (1/3)
        fb1 = self.checker.check(pose, self.valid_metrics)
        self.assertFalse(self.checker.is_confirmed_ready)
        self.assertAlmostEqual(self.checker.ready_progress, 1/3, places=2)

        # Frame 2: Holding (2/3)
        fb2 = self.checker.check(pose, self.valid_metrics)
        self.assertFalse(self.checker.is_confirmed_ready)
        self.assertAlmostEqual(self.checker.ready_progress, 2/3, places=2)

        # Frame 3: Confirmed READY!
        fb3 = self.checker.check(pose, self.valid_metrics)
        self.assertTrue(self.checker.is_confirmed_ready)
        self.assertAlmostEqual(self.checker.ready_progress, 1.0, places=2)
        self.assertIn("READY", fb3.message)

    # 13. Hold Interruption Resets Progress Immediately
    def test_hold_interruption_resets_progress(self):
        pose = make_test_pose()
        # Hold 2 frames
        self.checker.check(pose, self.valid_metrics)
        self.checker.check(pose, self.valid_metrics)
        self.assertEqual(self.checker.consecutive_ready_frames, 2)

        # Interruption on frame 3 (user moves elbow)
        pose_bad = make_test_pose(left_elbow_offset=0.18)
        self.checker.check(pose_bad, self.valid_metrics)
        self.assertEqual(self.checker.consecutive_ready_frames, 0)
        self.assertFalse(self.checker.is_confirmed_ready)

    # 14. Reference Pose Locking: Proportions freeze and do not drift with movement
    def test_reference_pose_locking(self):
        estimator = BodyProportionsEstimator(window_size=5)
        pose = make_test_pose(sh_w=0.24, torso_l=0.40)

        # Collect 5 stable frames
        for _ in range(5):
            props = estimator.update(pose)
        self.assertTrue(estimator.can_lock)
        estimator.lock()
        self.assertTrue(estimator.is_locked)
        fixed_sh_w = estimator.current_proportions.shoulder_width

        # Subsequent bad frame with distorted proportions does NOT alter locked proportions
        pose_distorted = make_test_pose(sh_w=0.08, torso_l=0.15)
        updated_props = estimator.update(pose_distorted)
        self.assertAlmostEqual(updated_props.shoulder_width, fixed_sh_w)

    # 15. Active Posture Check: Valid Posture
    def test_active_posture_valid(self):
        pose = make_test_pose()
        active_fb = self.checker.check_active(pose, self.valid_metrics)

        self.assertTrue(active_fb.is_aligned)
        self.assertFalse(active_fb.is_hard_invalid)
        self.assertEqual(active_fb.message, "ACTIVE")

    # 16. Active Posture Check: Minor Deviation produces Soft Advisory Warning
    def test_active_posture_minor_deviation_advisory(self):
        pose = make_test_pose()
        metrics_mild_lean = SquatObservationMetrics(
            left_elbow=155.0,
            right_elbow=155.0,
            torso=21.0,  # between 18 and 32 deg
        )
        active_fb = self.checker.check_active(pose, metrics_mild_lean)

        # Soft advisory: is_aligned is True, is_hard_invalid is False, advisory message shown
        self.assertTrue(active_fb.is_aligned)
        self.assertFalse(active_fb.is_hard_invalid)
        self.assertIn("keep torso upright", active_fb.message.lower())

    # 17. Active Posture Check: Severe Deviation triggers Hard Invalidation
    def test_active_posture_severe_deviation_hard_invalid(self):
        pose = make_test_pose()
        metrics_severe_lean = SquatObservationMetrics(
            left_elbow=155.0,
            right_elbow=155.0,
            torso=38.0,  # exceeds 32 deg
        )
        active_fb = self.checker.check_active(pose, metrics_severe_lean)

        self.assertFalse(active_fb.is_aligned)
        self.assertTrue(active_fb.is_hard_invalid)
        self.assertIn("excessive lean", active_fb.message.lower())

    def test_active_posture_custom_tolerances(self):
        """Custom active posture thresholds in AlignmentTolerances are respected."""
        custom_tol = AlignmentTolerances(
            active_soft_advisory_torso_deg=10.0,
            active_hard_invalid_torso_deg=20.0,
        )
        custom_checker = SetupChecker(tolerances=custom_tol)
        pose = make_test_pose()

        # Torso angle = 15.0 deg -> Soft advisory on custom (10.0 < 15.0 < 20.0), but would be ALIGNED on default
        fb_mild = custom_checker.check_active(pose, SquatObservationMetrics(torso=15.0))
        self.assertTrue(fb_mild.is_aligned)
        self.assertFalse(fb_mild.is_hard_invalid)
        self.assertIn("keep torso upright", fb_mild.message.lower())

        # Torso angle = 22.0 deg -> Hard invalid on custom (> 20.0), but would be soft advisory on default
        fb_severe = custom_checker.check_active(pose, SquatObservationMetrics(torso=22.0))
        self.assertFalse(fb_severe.is_aligned)
        self.assertTrue(fb_severe.is_hard_invalid)
        self.assertIn("excessive lean", fb_severe.message.lower())


class TestSessionAdaptiveV2Integration(unittest.TestCase):
    """Test full session manager lifecycle with Adaptive Setup v2."""

    def test_session_lifecycle_v2(self):
        setup_checker = SetupChecker(
            layout=SetupTargetLayout(required_ready_frames=2),
            min_visibility=0.5,
        )
        manager = SessionManager(setup_checker=setup_checker, require_side_calibration=False)
        pose = make_test_pose()
        metrics = SquatObservationMetrics(
            left_elbow=155.0,
            right_elbow=155.0,
            left_upper_arm=5.0,
            right_upper_arm=5.0,
            torso=4.0,
        )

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
        self.assertTrue(active_fb.is_aligned)
        self.assertFalse(active_fb.is_hard_invalid)


if __name__ == "__main__":
    unittest.main()
