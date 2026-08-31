"""Comprehensive unit and integration test suite for Setup v4.

Tests:
1. Regional Alignment 3-State Tests (RED, YELLOW, GREEN):
   - Torso: upright (GREEN), slight lean (YELLOW), large lean (RED).
   - Shoulders: level (GREEN), moderate tilt (YELLOW), large tilt (RED).
   - Elbows: side target (GREEN), moderate offset (YELLOW), large flare (RED).
   - Wrists / Forearms: hanging naturally (GREEN), moderate angle (YELLOW), raised/bent (RED).
   - Starting Extension: fully extended (GREEN), slight bend (YELLOW), bent (RED).
2. Independence of Placement & Posture:
   - User moves left/right/closer/farther -> Layer 1 adapts placement; Layer 2 ideal posture remains invariant.
   - User posture faults (shrug, flare, slouch) do NOT deform ideal guide.
3. Strict Constraint Readiness Gating:
   - High overall score but one required region RED -> blocks READY.
   - High overall score but one required region YELLOW -> blocks READY.
   - All required regions GREEN simultaneously -> eligible for READY.
4. Temporal Hysteresis during Hold:
   - Brief 1-2 frames of YELLOW -> hold counter is preserved without immediate wipeout.
   - Sustained YELLOW (> 2 frames) -> hold counter resets.
   - Any RED -> hold counter resets immediately.
5. Earlier checkpoint failure returns focus to that step.
6. Full SessionManager lifecycle integration.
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
    ExerciseBaseline,
    SetupChecker,
    SetupCondition,
    SetupFeedback,
    SetupTargetLayout,
)
from src.visualization.visualizer import PoseVisualizer


def make_v4_pose(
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
    right_elbow_offset_x: float = 0.0,
    right_elbow_offset_y: float = 0.0,
    left_wrist_offset_x: float = 0.0,
    left_wrist_offset_y: float = 0.0,
    right_wrist_offset_x: float = 0.0,
    right_wrist_offset_y: float = 0.0,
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

    # Elbows
    l_el_x = l_sh_x + (ua_l * 0.06) + left_elbow_offset_x
    l_el_y = l_sh_y + (ua_l * 0.998) + left_elbow_offset_y
    r_el_x = r_sh_x - (ua_l * 0.06) + right_elbow_offset_x
    r_el_y = r_sh_y + (ua_l * 0.998) + right_elbow_offset_y

    # Wrists
    l_wr_x = l_el_x + (fa_l * 0.03) + left_wrist_offset_x
    l_wr_y = l_el_y + (fa_l * 0.995) + left_wrist_offset_y
    r_wr_x = r_el_x - (fa_l * 0.03) + right_wrist_offset_x
    r_wr_y = r_el_y + (fa_l * 0.995) + right_wrist_offset_y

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


class TestSetupV4RegionalAlignment(unittest.TestCase):
    """Test suite for Setup v4 regional alignment states, strict constraint gating, and hysteresis."""

    def setUp(self):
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

    # 1. Torso Regional 3-State Tests
    def test_torso_regional_states(self):
        pose = make_v4_pose()

        # GREEN: torso <= 12 deg
        fb_green = self.checker.check(pose, SquatObservationMetrics(left_elbow=150.0, right_elbow=150.0, torso=6.0))
        self.assertEqual(fb_green.regions["torso"].state, AlignmentState.GREEN)
        self.assertTrue(fb_green.regions["torso"].passed)

        # YELLOW: torso 12 - 18 deg
        fb_yellow = self.checker.check(pose, SquatObservationMetrics(left_elbow=150.0, right_elbow=150.0, torso=15.0))
        self.assertEqual(fb_yellow.regions["torso"].state, AlignmentState.YELLOW)
        self.assertFalse(fb_yellow.regions["torso"].passed)

        # RED: torso > 18 deg
        fb_red = self.checker.check(pose, SquatObservationMetrics(left_elbow=150.0, right_elbow=150.0, torso=24.0))
        self.assertEqual(fb_red.regions["torso"].state, AlignmentState.RED)
        self.assertFalse(fb_red.regions["torso"].passed)

    # 2. Shoulders Regional 3-State Tests
    def test_shoulders_regional_states(self):
        # GREEN: level shoulders
        pose_green = make_v4_pose(shoulder_tilt_offset=0.01)
        fb_green = self.checker.check(pose_green, self.perfect_metrics)
        self.assertEqual(fb_green.regions["shoulders"].state, AlignmentState.GREEN)

        # YELLOW: moderate tilt
        pose_yellow = make_v4_pose(shoulder_tilt_offset=0.045)
        fb_yellow = self.checker.check(pose_yellow, self.perfect_metrics)
        self.assertEqual(fb_yellow.regions["shoulders"].state, AlignmentState.YELLOW)

        # RED: large tilt
        pose_red = make_v4_pose(shoulder_tilt_offset=0.08)
        fb_red = self.checker.check(pose_red, self.perfect_metrics)
        self.assertEqual(fb_red.regions["shoulders"].state, AlignmentState.RED)

    # 3. Elbows Regional 3-State Tests
    def test_elbows_regional_states(self):
        # GREEN: side target
        pose_green = make_v4_pose(left_elbow_offset_x=0.0)
        fb_green = self.checker.check(pose_green, self.perfect_metrics)
        self.assertEqual(fb_green.regions["left_elbow"].state, AlignmentState.GREEN)

        # YELLOW: moderate offset (0.09)
        pose_yellow = make_v4_pose(left_elbow_offset_x=0.09)
        fb_yellow = self.checker.check(pose_yellow, self.perfect_metrics)
        self.assertEqual(fb_yellow.regions["left_elbow"].state, AlignmentState.YELLOW)

        # RED: large flare (0.16)
        pose_red = make_v4_pose(left_elbow_offset_x=0.16)
        fb_red = self.checker.check(pose_red, self.perfect_metrics)
        self.assertEqual(fb_red.regions["left_elbow"].state, AlignmentState.RED)

    # 4. Wrists / Forearms Regional 3-State Tests
    def test_wrists_regional_states(self):
        # GREEN: hanging naturally
        pose_green = make_v4_pose(left_wrist_offset_x=0.0)
        fb_green = self.checker.check(pose_green, self.perfect_metrics)
        self.assertEqual(fb_green.regions["left_wrist"].state, AlignmentState.GREEN)

        # YELLOW: moderate angle
        pose_yellow = make_v4_pose(left_wrist_offset_x=0.08)
        fb_yellow = self.checker.check(pose_yellow, self.perfect_metrics)
        self.assertEqual(fb_yellow.regions["left_wrist"].state, AlignmentState.YELLOW)

        # RED: raised hand / wrist above elbow
        pose_red = make_v4_pose(left_wrist_offset_y=-0.25, left_wrist_offset_x=0.15)
        fb_red = self.checker.check(pose_red, self.perfect_metrics)
        self.assertEqual(fb_red.regions["left_wrist"].state, AlignmentState.RED)

    # 5. Starting Extension Regional 3-State Tests
    def test_extension_regional_states(self):
        pose = make_v4_pose()

        # GREEN: elbow >= 140 deg
        fb_green = self.checker.check(pose, SquatObservationMetrics(left_elbow=145.0, right_elbow=145.0, torso=4.0))
        self.assertEqual(fb_green.regions["extension"].state, AlignmentState.GREEN)

        # YELLOW: elbow 128 - 140 deg
        fb_yellow = self.checker.check(pose, SquatObservationMetrics(left_elbow=134.0, right_elbow=145.0, torso=4.0))
        self.assertEqual(fb_yellow.regions["extension"].state, AlignmentState.YELLOW)

        # RED: elbow < 128 deg
        fb_red = self.checker.check(pose, SquatObservationMetrics(left_elbow=115.0, right_elbow=145.0, torso=4.0))
        self.assertEqual(fb_red.regions["extension"].state, AlignmentState.RED)

    # 6. Independence of Placement and Posture
    def test_placement_independence(self):
        estimator = BodyProportionsEstimator(window_size=3)
        pose_left = make_v4_pose(cx=0.35)
        for _ in range(3):
            props = estimator.update(pose_left)

        self.assertAlmostEqual(props.center_x, 0.35, places=2)
        ref = generate_reference_pose(props)
        self.assertAlmostEqual(ref.mid_shoulder[0], 0.35, places=2)
        # Shoulders remain level in ideal reference
        self.assertAlmostEqual(ref.left_shoulder[1], ref.right_shoulder[1], places=3)

    # 7. Strict Constraint Gate: One RED region blocks READY
    def test_single_red_region_blocks_ready(self):
        # All regions perfect except right elbow is RED
        pose_bad_elbow = make_v4_pose(right_elbow_offset_x=-0.16)
        fb = self.checker.check(pose_bad_elbow, self.perfect_metrics)

        self.assertEqual(fb.regions["right_elbow"].state, AlignmentState.RED)
        self.assertFalse(fb.all_checkpoints_passed)
        self.assertFalse(fb.is_aligned)
        self.assertFalse(self.checker.is_confirmed_ready)

    # 8. Strict Constraint Gate: One YELLOW region blocks READY
    def test_single_yellow_region_blocks_ready(self):
        # All regions perfect except torso is YELLOW (15 deg lean)
        pose = make_v4_pose()
        metrics_mild_lean = SquatObservationMetrics(left_elbow=150.0, right_elbow=150.0, torso=15.0)
        fb = self.checker.check(pose, metrics_mild_lean)

        self.assertEqual(fb.regions["torso"].state, AlignmentState.YELLOW)
        self.assertFalse(fb.all_checkpoints_passed)
        self.assertFalse(fb.is_aligned)
        self.assertFalse(self.checker.is_confirmed_ready)

    # 9. All Regions GREEN simultaneously -> READY
    def test_all_green_reaches_ready(self):
        self.checker.reset()
        pose = make_v4_pose()

        for _ in range(3):
            fb = self.checker.check(pose, self.perfect_metrics)

        self.assertTrue(self.checker.is_confirmed_ready)
        self.assertTrue(fb.all_checkpoints_passed)
        self.assertTrue(fb.is_aligned)
        self.assertIn("READY", fb.message)

    # 10. Temporal Hysteresis: Brief YELLOW (1-2 frames) preserves hold
    def test_brief_yellow_preserves_hold(self):
        self.checker.reset()
        pose = make_v4_pose()

        # Frame 1: GREEN (1/3)
        self.checker.check(pose, self.perfect_metrics)
        self.assertEqual(self.checker.consecutive_ready_frames, 1)

        # Frame 2: Brief YELLOW (e.g. torso noise at 14 deg) -> hold preserved at 1
        metrics_jitter = SquatObservationMetrics(left_elbow=150.0, right_elbow=150.0, torso=14.0)
        self.checker.check(pose, metrics_jitter)
        self.assertEqual(self.checker.consecutive_ready_frames, 1)  # Preserved, not wiped to 0

        # Frame 3: Back to GREEN -> increments to 2
        self.checker.check(pose, self.perfect_metrics)
        self.assertEqual(self.checker.consecutive_ready_frames, 2)

        # Frame 4: GREEN -> completes hold (3/3 -> READY)
        self.checker.check(pose, self.perfect_metrics)
        self.assertTrue(self.checker.is_confirmed_ready)

    # 11. Temporal Hysteresis: Sustained YELLOW (> 2 frames) resets hold
    def test_sustained_yellow_resets_hold(self):
        self.checker.reset()
        pose = make_v4_pose()

        # Frame 1: GREEN (1/3)
        self.checker.check(pose, self.perfect_metrics)
        self.assertEqual(self.checker.consecutive_ready_frames, 1)

        # Frames 2, 3, 4: Sustained YELLOW (3 consecutive frames > max_yellow_grace_frames 2)
        metrics_yellow = SquatObservationMetrics(left_elbow=150.0, right_elbow=150.0, torso=15.0)
        self.checker.check(pose, metrics_yellow)
        self.checker.check(pose, metrics_yellow)
        self.checker.check(pose, metrics_yellow)

        # Reset to 0
        self.assertEqual(self.checker.consecutive_ready_frames, 0)
        self.assertFalse(self.checker.is_confirmed_ready)

    # 12. RED resets hold immediately
    def test_red_resets_hold_immediately(self):
        self.checker.reset()
        pose = make_v4_pose()

        # Frame 1 & 2: GREEN (2/3)
        self.checker.check(pose, self.perfect_metrics)
        self.checker.check(pose, self.perfect_metrics)
        self.assertEqual(self.checker.consecutive_ready_frames, 2)

        # Frame 3: RED on left elbow
        pose_red = make_v4_pose(left_elbow_offset_x=0.18)
        self.checker.check(pose_red, self.perfect_metrics)

        # Immediate reset
        self.assertEqual(self.checker.consecutive_ready_frames, 0)
        self.assertFalse(self.checker.is_confirmed_ready)

    # 13. Earlier checkpoint failure returns focus
    def test_earlier_failure_returns_focus(self):
        pose = make_v4_pose()
        # Torso fails (Step 4)
        metrics_lean = SquatObservationMetrics(left_elbow=150.0, right_elbow=150.0, torso=24.0)
        fb = self.checker.check(pose, metrics_lean)

        self.assertEqual(fb.current_checkpoint, SetupCheckpoint.TORSO_POSTURE)
        self.assertEqual(fb.active_step_index, 4)
        self.assertIn("torso", fb.message.lower())

    # 14. Full SessionManager lifecycle
    def test_session_lifecycle_v4(self):
        manager = SessionManager(setup_checker=self.checker, require_side_calibration=False)
        pose = make_v4_pose()

        for t in [0.1, 0.2, 0.3]:
            manager.update(pose, self.perfect_metrics, timestamp_sec=t)

        self.assertEqual(manager.state, SessionState.READY)
        manager.start_active_set(timestamp_sec=1.0)
        self.assertEqual(manager.state, SessionState.ACTIVE)


if __name__ == "__main__":
    unittest.main()
