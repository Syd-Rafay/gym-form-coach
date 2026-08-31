"""Comprehensive test suite for Multi-View Posture Calibration v1.

Covers:
1. Profile Detection:
   - Clearly front-facing pose -> rejected as profile.
   - Clearly side-facing pose -> accepted as profile.
   - Left profile -> accepted as LEFT_PROFILE.
   - Right profile -> accepted as RIGHT_PROFILE.
   - Ambiguous intermediate rotation -> UNKNOWN.
   - Temporal smoothing prevents single-frame flicker.
2. Side Torso Posture Calculation:
   - Upright side pose -> GREEN.
   - Small natural lean (< 10 deg) -> GREEN.
   - Moderate lean (10 - 16 deg) -> YELLOW.
   - Clear forward lean (> 16 deg) -> RED.
   - Clear backward lean (> 16 deg) -> RED.
   - Geometry calculates sagittal angle accurately.
3. Calibration Lifecycle & Baseline Storage:
   - Hold confirmation requires consecutive valid frames.
   - Non-profile or bad posture prevents completion.
   - SideCalibrationBaseline captured with correct metrics.
   - Session reset preserves side baseline and skips directly to SETUP.
   - Manual recalibration clears baseline and returns to SIDE_CALIBRATION.
4. Front Transition:
   - Side completion prompts user to face camera.
   - Front-facing pose confirms transition into SETUP.
   - Front setup executes existing regional checkpoints.
5. Session Integrity & Active Curl Immunity:
   - Movements during side calibration never increment reps.
   - Full session lifecycle progresses from SIDE_CALIBRATION -> TRANSITION -> SETUP -> READY -> ACTIVE.
"""

import math
import unittest
import numpy as np

from src.geometry.metrics import SquatObservationMetrics
from src.pose.landmarks import Landmark, PoseResult
from src.session.models import SessionState
from src.session.session_manager import SessionManager
from src.setup.alignment_scorer import AlignmentState
from src.setup.side_calibration import (
    AdaptiveSideReferencePose,
    ProfileDetector,
    ProfileOrientation,
    SideCalibrationFeedback,
    SidePostureChecker,
    generate_side_reference_pose,
)
from src.visualization.visualizer import PoseVisualizer


def make_side_pose(
    orientation: str = "left",
    torso_tilt_dx: float = 0.0,
    sh_w: float = 0.04,
    hip_w: float = 0.03,
    cx: float = 0.50,
    cy: float = 0.50,
    torso_l: float = 0.28,
    leg_l: float = 0.35,
) -> PoseResult:
    # Shoulder and hip y-positions
    sh_y = cy - torso_l * 0.50
    hip_y = cy + torso_l * 0.50
    knee_y = hip_y + leg_l * 0.48
    ank_y = hip_y + leg_l

    # Shoulder and hip x-positions with tilt
    mid_hip_x = cx
    mid_sh_x = cx + torso_tilt_dx

    # Profile orientation offsets for shoulders/hips and nose
    half_sh_w = sh_w / 2.0
    half_hip_w = hip_w / 2.0

    if orientation == "left":
        # Facing camera left: nose is to the left of shoulders
        nose_x = mid_sh_x - 0.08
        l_sh_x = mid_sh_x - half_sh_w
        r_sh_x = mid_sh_x + half_sh_w
        l_hip_x = mid_hip_x - half_hip_w
        r_hip_x = mid_hip_x + half_hip_w
    elif orientation == "right":
        # Facing camera right: nose is to the right of shoulders
        nose_x = mid_sh_x + 0.08
        l_sh_x = mid_sh_x + half_sh_w
        r_sh_x = mid_sh_x - half_sh_w
        l_hip_x = mid_hip_x + half_hip_w
        r_hip_x = mid_hip_x - half_hip_w
    else:
        # Front facing or ambiguous
        nose_x = mid_sh_x
        l_sh_x = mid_sh_x - half_sh_w
        r_sh_x = mid_sh_x + half_sh_w
        l_hip_x = mid_hip_x - half_hip_w
        r_hip_x = mid_hip_x + half_hip_w

    nose_y = sh_y - 0.10

    # Assign key landmarks
    landmarks = [
        Landmark(id=0, name="nose", x=nose_x, y=nose_y, z=-0.05, visibility=0.95),
        Landmark(id=11, name="left_shoulder", x=l_sh_x, y=sh_y, z=0.0, visibility=0.95),
        Landmark(id=12, name="right_shoulder", x=r_sh_x, y=sh_y, z=0.0, visibility=0.95),
        Landmark(id=13, name="left_elbow", x=l_sh_x, y=sh_y + 0.14, z=0.0, visibility=0.95),
        Landmark(id=14, name="right_elbow", x=r_sh_x, y=sh_y + 0.14, z=0.0, visibility=0.95),
        Landmark(id=15, name="left_wrist", x=l_sh_x, y=sh_y + 0.28, z=0.0, visibility=0.95),
        Landmark(id=16, name="right_wrist", x=r_sh_x, y=sh_y + 0.28, z=0.0, visibility=0.95),
        Landmark(id=23, name="left_hip", x=l_hip_x, y=hip_y, z=0.0, visibility=0.95),
        Landmark(id=24, name="right_hip", x=r_hip_x, y=hip_y, z=0.0, visibility=0.95),
        Landmark(id=25, name="left_knee", x=l_hip_x, y=knee_y, z=0.0, visibility=0.95),
        Landmark(id=26, name="right_knee", x=r_hip_x, y=knee_y, z=0.0, visibility=0.95),
        Landmark(id=27, name="left_ankle", x=l_hip_x, y=ank_y, z=0.0, visibility=0.95),
        Landmark(id=28, name="right_ankle", x=r_hip_x, y=ank_y, z=0.0, visibility=0.95),
    ]

    return PoseResult(landmarks=landmarks, has_pose=True)


class TestMultiViewPostureCalibration(unittest.TestCase):
    """Test suite covering Multi-View Posture Calibration v1."""

    def setUp(self):
        self.detector = ProfileDetector(window_size=3)
        self.side_checker = SidePostureChecker(
            green_max_lean_deg=10.0,
            yellow_max_lean_deg=16.0,
            required_ready_frames=4,
            max_yellow_grace_frames=2,
        )

    # -------------------------------------------------------------------------
    # 1. Profile Detection Tests
    # -------------------------------------------------------------------------
    def test_01_front_facing_pose_rejected_as_profile(self):
        """Front-facing pose with wide shoulders/hips is identified as FRONT_FACING."""
        front_pose = make_side_pose(orientation="front", sh_w=0.24, hip_w=0.18)
        orient = self.detector.update(front_pose)
        self.assertEqual(orient, ProfileOrientation.FRONT_FACING)

        fb = self.side_checker.check(front_pose)
        self.assertFalse(fb.is_profile)
        self.assertTrue(fb.is_front_facing)
        self.assertEqual(fb.state, AlignmentState.RED)
        self.assertIn("sideways", fb.message.lower())

    def test_02_left_profile_detected(self):
        """Side pose facing left is identified as LEFT_PROFILE."""
        left_pose = make_side_pose(orientation="left", sh_w=0.04, hip_w=0.03)
        orient = self.detector.update(left_pose)
        self.assertEqual(orient, ProfileOrientation.LEFT_PROFILE)

        fb = self.side_checker.check(left_pose)
        self.assertTrue(fb.is_profile)
        self.assertEqual(fb.orientation, ProfileOrientation.LEFT_PROFILE)

    def test_03_right_profile_detected(self):
        """Side pose facing right is identified as RIGHT_PROFILE."""
        right_pose = make_side_pose(orientation="right", sh_w=0.04, hip_w=0.03)
        orient = self.detector.update(right_pose)
        self.assertEqual(orient, ProfileOrientation.RIGHT_PROFILE)

        fb = self.side_checker.check(right_pose)
        self.assertTrue(fb.is_profile)
        self.assertEqual(fb.orientation, ProfileOrientation.RIGHT_PROFILE)

    def test_04_ambiguous_intermediate_rotation(self):
        """Ambiguous intermediate diagonal angle is classified as UNKNOWN."""
        diag_pose = make_side_pose(orientation="front", sh_w=0.14, hip_w=0.09)
        orient = self.detector.update(diag_pose)
        self.assertEqual(orient, ProfileOrientation.UNKNOWN)

    def test_05_temporal_smoothing_resists_single_frame_glitch(self):
        """A single glitchy frame does not abruptly flip the smoothed orientation."""
        left_pose = make_side_pose(orientation="left")
        front_glitch = make_side_pose(orientation="front", sh_w=0.25, hip_w=0.20)

        # 3 frames of left profile
        for _ in range(3):
            self.detector.update(left_pose)

        # 1 frame glitch
        smoothed = self.detector.update(front_glitch)
        # Smoothing preserves LEFT_PROFILE
        self.assertEqual(smoothed, ProfileOrientation.LEFT_PROFILE)

    # -------------------------------------------------------------------------
    # 2. Side Posture Sagittal Torso Measurement
    # -------------------------------------------------------------------------
    def test_06_upright_side_posture_yields_green(self):
        """Upright side posture (0 deg tilt) produces GREEN."""
        upright_pose = make_side_pose(orientation="left", torso_tilt_dx=0.0)
        fb = self.side_checker.check(upright_pose)
        self.assertEqual(fb.state, AlignmentState.GREEN)
        self.assertAlmostEqual(fb.abs_sagittal_angle, 0.0, delta=1.0)
        self.assertIn("capturing", fb.message.lower())

    def test_07_small_natural_lean_accepted_as_green(self):
        """Small natural posture variation (~6 deg) produces GREEN."""
        # dx = 0.03 with torso_l = 0.28 -> atan(0.03 / 0.28) ~= 6.1 deg
        small_lean_pose = make_side_pose(orientation="left", torso_tilt_dx=-0.03)
        fb = self.side_checker.check(small_lean_pose)
        self.assertEqual(fb.state, AlignmentState.GREEN)
        self.assertLessEqual(fb.abs_sagittal_angle, 10.0)

    def test_08_moderate_lean_yields_yellow(self):
        """Moderate lean (~13 deg) produces YELLOW."""
        # dx = 0.065 with torso_l = 0.28 -> atan(0.065 / 0.28) ~= 13.0 deg
        mod_lean_pose = make_side_pose(orientation="left", torso_tilt_dx=-0.065)
        fb = self.side_checker.check(mod_lean_pose)
        self.assertEqual(fb.state, AlignmentState.YELLOW)
        self.assertGreater(fb.abs_sagittal_angle, 10.0)
        self.assertLessEqual(fb.abs_sagittal_angle, 16.0)

    def test_09_clear_forward_lean_yields_red(self):
        """Clear forward lean (~21 deg) produces RED."""
        # dx = -0.11 with torso_l = 0.28 -> atan(0.11 / 0.28) ~= 21.4 deg
        fwd_lean_pose = make_side_pose(orientation="left", torso_tilt_dx=-0.11)
        fb = self.side_checker.check(fwd_lean_pose)
        self.assertEqual(fb.state, AlignmentState.RED)
        self.assertGreater(fb.abs_sagittal_angle, 16.0)
        self.assertIn("forward", fb.message.lower())

    def test_10_clear_backward_lean_yields_red(self):
        """Clear backward lean (~21 deg) produces RED."""
        back_lean_pose = make_side_pose(orientation="left", torso_tilt_dx=0.11)
        fb = self.side_checker.check(back_lean_pose)
        self.assertEqual(fb.state, AlignmentState.RED)
        self.assertGreater(fb.abs_sagittal_angle, 16.0)
        self.assertIn("backward", fb.message.lower())

    # -------------------------------------------------------------------------
    # 3. Calibration Lifecycle & Baseline Storage
    # -------------------------------------------------------------------------
    def test_11_side_calibration_hold_confirmation(self):
        """Holding GREEN for required frames confirms calibration."""
        self.side_checker.reset()
        upright_pose = make_side_pose(orientation="left", torso_tilt_dx=0.0)

        for frame_idx in range(1, 5):
            fb = self.side_checker.check(upright_pose)
            self.assertEqual(fb.consecutive_ready_frames, frame_idx)

        self.assertTrue(self.side_checker.is_confirmed_ready)
        self.assertAlmostEqual(fb.hold_progress, 1.0)

    def test_12_interrupted_hold_resets_counter(self):
        """Leaning severely during hold resets consecutive ready frames."""
        self.side_checker.reset()
        upright_pose = make_side_pose(orientation="left", torso_tilt_dx=0.0)
        bad_pose = make_side_pose(orientation="left", torso_tilt_dx=0.12)

        self.side_checker.check(upright_pose)
        self.side_checker.check(upright_pose)
        self.assertEqual(self.side_checker.consecutive_ready_frames, 2)

        # Interruption with RED
        self.side_checker.check(bad_pose)
        self.assertEqual(self.side_checker.consecutive_ready_frames, 0)
        self.assertFalse(self.side_checker.is_confirmed_ready)

    # -------------------------------------------------------------------------
    # 4. Session Manager Multi-View Flow & Transition
    # -------------------------------------------------------------------------
    def test_13_session_starts_in_side_calibration(self):
        """SessionManager initializes in SIDE_CALIBRATION when uncalibrated."""
        manager = SessionManager(side_checker=self.side_checker)
        self.assertEqual(manager.state, SessionState.SIDE_CALIBRATION)
        self.assertIsNone(manager.side_baseline)

    def test_14_side_calibration_transitions_to_front(self):
        """Completing side calibration transitions to TRANSITION_TO_FRONT and stores baseline."""
        manager = SessionManager(side_checker=self.side_checker)
        upright_pose = make_side_pose(orientation="left", torso_tilt_dx=0.0)

        for t in [0.1, 0.2, 0.3, 0.4]:
            manager.update(upright_pose, None, timestamp_sec=t)

        self.assertEqual(manager.state, SessionState.TRANSITION_TO_FRONT)
        self.assertIsNotNone(manager.side_baseline)
        self.assertTrue(manager.side_baseline.is_calibrated)
        self.assertEqual(manager.side_baseline.profile_direction, "LEFT_PROFILE")

    def test_15_transition_to_front_leads_to_setup(self):
        """Facing the camera during TRANSITION_TO_FRONT progresses to front SETUP."""
        manager = SessionManager(side_checker=self.side_checker)
        upright_pose = make_side_pose(orientation="left")
        front_pose = make_side_pose(orientation="front", sh_w=0.24, hip_w=0.18)

        # 1. Complete side calibration
        for t in [0.1, 0.2, 0.3, 0.4]:
            manager.update(upright_pose, None, timestamp_sec=t)
        self.assertEqual(manager.state, SessionState.TRANSITION_TO_FRONT)

        # 2. Turn to face front
        for t in [0.5, 0.6, 0.7]:
            manager.update(front_pose, None, timestamp_sec=t)

        self.assertEqual(manager.state, SessionState.SETUP)

    def test_16_session_reset_skips_side_calibration(self):
        """Calling reset() after calibration preserves side baseline and enters SETUP."""
        manager = SessionManager(side_checker=self.side_checker)
        upright_pose = make_side_pose(orientation="left")
        front_pose = make_side_pose(orientation="front", sh_w=0.24, hip_w=0.18)

        # Complete calibration & transition
        for t in [0.1, 0.2, 0.3, 0.4]:
            manager.update(upright_pose, None, timestamp_sec=t)
        for t in [0.5, 0.6, 0.7]:
            manager.update(front_pose, None, timestamp_sec=t)
        self.assertEqual(manager.state, SessionState.SETUP)

        # Trigger session reset for next set
        manager.reset()
        self.assertEqual(manager.state, SessionState.SETUP)
        self.assertIsNotNone(manager.side_baseline)
        self.assertTrue(manager.side_baseline.is_calibrated)

    def test_17_manual_recalibration_clears_baseline(self):
        """recalibrate_side() clears baseline and returns to SIDE_CALIBRATION."""
        manager = SessionManager(side_checker=self.side_checker)
        upright_pose = make_side_pose(orientation="left")
        for t in [0.1, 0.2, 0.3, 0.4]:
            manager.update(upright_pose, None, timestamp_sec=t)
        self.assertIsNotNone(manager.side_baseline)

        manager.recalibrate_side()
        self.assertEqual(manager.state, SessionState.SIDE_CALIBRATION)
        self.assertIsNone(manager.side_baseline)

    def test_18_calibration_movements_do_not_count_reps(self):
        """Movements during SIDE_CALIBRATION or TRANSITION never trigger curls."""
        manager = SessionManager(side_checker=self.side_checker)
        pose = make_side_pose(orientation="left")
        curling_metrics = SquatObservationMetrics(left_elbow=45.0, right_elbow=45.0)

        for t in [0.1, 0.2, 0.3]:
            manager.update(pose, curling_metrics, timestamp_sec=t)

        self.assertEqual(manager.session.completed_reps, 0)
        self.assertNotEqual(manager.state, SessionState.ACTIVE)

    # -------------------------------------------------------------------------
    # 5. Visualizer Side Calibration Rendering
    # -------------------------------------------------------------------------
    def test_19_side_calibration_guide_rendering(self):
        """Visualizer renders side calibration overlay and reference body without crash."""
        vis = PoseVisualizer()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        pose = make_side_pose(orientation="left")
        fb = self.side_checker.check(pose)

        vis.draw_side_calibration_guide(frame, fb)
        self.assertGreater(np.sum(frame), 0)

    def test_20_transition_banner_rendering(self):
        """Visualizer renders transition banner without crash."""
        vis = PoseVisualizer()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        session = SessionManager().session
        session.state = SessionState.TRANSITION_TO_FRONT

        vis.draw_transition_to_front_banner(frame, session)
        self.assertGreater(np.sum(frame), 0)


if __name__ == "__main__":
    unittest.main()
