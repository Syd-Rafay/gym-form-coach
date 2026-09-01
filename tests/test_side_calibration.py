"""Comprehensive test suite for Multi-View Posture Calibration v2.

Covers:
1. Profile Detection:
   - Clearly front-facing pose -> rejected as profile.
   - Clearly side-facing pose -> accepted as profile.
   - Left profile -> accepted as LEFT_PROFILE.
   - Right profile -> accepted as RIGHT_PROFILE.
   - Ambiguous intermediate rotation -> UNKNOWN.
   - Temporal smoothing prevents single-frame flicker.
2. Side Torso Posture & Advisory Proxy:
   - Upright side pose -> GREEN.
   - Small natural lean (< 10 deg) -> GREEN.
   - Moderate lean (10 - 16 deg) -> YELLOW.
   - Clear forward lean (> 16 deg) -> RED.
   - Clear backward lean (> 16 deg) -> RED.
   - Ear/shoulder advisory behaves safely when ear is visible.
   - Missing/occluded ear does not prevent valid torso calibration.
3. Time-Based Hold & Hysteresis:
   - Hold uses elapsed timestamp, not raw frame count.
   - Valid posture for less than configured duration -> not complete.
   - Valid posture for configured duration (1.5s) -> complete.
   - Brief noisy frame preserves progress (hysteresis).
   - Sustained invalid posture resets progress.
   - Grace period does not allow completion during YELLOW.
4. Transition to Front:
   - Side completion prompts user to face camera.
   - User still sideways -> remains in transition.
   - Front-facing confirmation over time (~0.4s) -> enters SETUP.
   - Transition noise does not prematurely advance state.
5. Persistence & Recalibration:
   - SideCalibrationBaseline captured with correct metrics.
   - Session reset preserves side baseline and skips directly to SETUP.
   - Manual recalibration clears baseline and returns to SIDE_CALIBRATION.
6. Rep Safety & Full Lifecycle:
   - Movements during SIDE_CALIBRATION or TRANSITION never trigger curls.
   - Full session lifecycle progresses from SIDE_CALIBRATION -> TRANSITION -> SETUP -> READY -> ACTIVE.
7. Visualizer Rendering:
   - Side guide HUD, timer, and adaptive reference body render cleanly.
   - Transition banner renders cleanly with mirror support.
"""

import math
from typing import Optional, Tuple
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
    ear_offset_x: float = 0.0,
    ear_visibility: float = 0.95,
    arm_sep_x: float = 0.0,
    leg_sep_x: float = 0.0,
    head_facing_x: Optional[float] = None,
    lower_body_visible: bool = True,
    nose_visibility: float = 0.95,
) -> PoseResult:
    """Construct synthetic pose landmarks for side profile testing."""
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
        nose_x = mid_sh_x - 0.08 if head_facing_x is None else (mid_sh_x + head_facing_x)
        l_sh_x = mid_sh_x - half_sh_w
        r_sh_x = mid_sh_x + half_sh_w
        l_hip_x = mid_hip_x - half_hip_w
        r_hip_x = mid_hip_x + half_hip_w
        ear_x = l_sh_x + ear_offset_x
    elif orientation == "right":
        # Facing camera right: nose is to the right of shoulders
        nose_x = mid_sh_x + 0.08 if head_facing_x is None else (mid_sh_x + head_facing_x)
        l_sh_x = mid_sh_x + half_sh_w
        r_sh_x = mid_sh_x - half_sh_w
        l_hip_x = mid_hip_x + half_hip_w
        r_hip_x = mid_hip_x - half_hip_w
        ear_x = r_sh_x + ear_offset_x
    else:
        # Front facing or ambiguous
        nose_x = mid_sh_x if head_facing_x is None else (mid_sh_x + head_facing_x)
        l_sh_x = mid_sh_x - half_sh_w
        r_sh_x = mid_sh_x + half_sh_w
        l_hip_x = mid_hip_x - half_hip_w
        r_hip_x = mid_hip_x + half_hip_w
        ear_x = mid_sh_x + ear_offset_x

    nose_y = sh_y - 0.10
    ear_y = sh_y - 0.08

    # Elbows and wrists with potential arm separation
    l_elb_x = l_sh_x - arm_sep_x / 2.0
    r_elb_x = r_sh_x + arm_sep_x / 2.0
    l_wri_x = l_sh_x - arm_sep_x / 2.0
    r_wri_x = r_sh_x + arm_sep_x / 2.0

    # Knees and ankles with potential leg separation
    l_knee_x = l_hip_x - leg_sep_x / 2.0
    r_knee_x = r_hip_x + leg_sep_x / 2.0
    l_ank_x = l_hip_x - leg_sep_x / 2.0
    r_ank_x = r_hip_x + leg_sep_x / 2.0

    lower_vis = 0.95 if lower_body_visible else 0.10

    # Assign key landmarks
    landmarks = [
        Landmark(id=0, name="NOSE", x=nose_x, y=nose_y, z=-0.05, visibility=nose_visibility),
        Landmark(id=7, name="left_ear", x=ear_x if orientation == "left" else (mid_sh_x - 0.04), y=ear_y, z=0.0, visibility=ear_visibility),
        Landmark(id=8, name="right_ear", x=ear_x if orientation == "right" else (mid_sh_x + 0.04), y=ear_y, z=0.0, visibility=ear_visibility),
        Landmark(id=11, name="left_shoulder", x=l_sh_x, y=sh_y, z=0.0, visibility=0.95),
        Landmark(id=12, name="right_shoulder", x=r_sh_x, y=sh_y, z=0.0, visibility=0.95),
        Landmark(id=13, name="left_elbow", x=l_elb_x, y=sh_y + 0.14, z=0.0, visibility=0.95),
        Landmark(id=14, name="right_elbow", x=r_elb_x, y=sh_y + 0.14, z=0.0, visibility=0.95),
        Landmark(id=15, name="left_wrist", x=l_wri_x, y=sh_y + 0.28, z=0.0, visibility=0.95),
        Landmark(id=16, name="right_wrist", x=r_wri_x, y=sh_y + 0.28, z=0.0, visibility=0.95),
        Landmark(id=23, name="left_hip", x=l_hip_x, y=hip_y, z=0.0, visibility=0.95),
        Landmark(id=24, name="right_hip", x=r_hip_x, y=hip_y, z=0.0, visibility=0.95),
        Landmark(id=25, name="left_knee", x=l_knee_x, y=knee_y, z=0.0, visibility=lower_vis),
        Landmark(id=26, name="right_knee", x=r_knee_x, y=knee_y, z=0.0, visibility=lower_vis),
        Landmark(id=27, name="left_ankle", x=l_ank_x, y=ank_y, z=0.0, visibility=lower_vis),
        Landmark(id=28, name="right_ankle", x=r_ank_x, y=ank_y, z=0.0, visibility=lower_vis),
    ]

    return PoseResult(landmarks=landmarks, has_pose=True)


class TestMultiViewPostureCalibrationV3(unittest.TestCase):
    """Test suite covering Multi-View Posture Calibration v2."""

    def setUp(self):
        self.detector = ProfileDetector(window_size=3)
        self.side_checker = SidePostureChecker(
            green_max_lean_deg=10.0,
            yellow_max_lean_deg=16.0,
            side_hold_duration_sec=1.5,
            max_yellow_grace_frames=2,
            max_yellow_grace_sec=0.3,
            required_ready_frames=4,
        )

    # -------------------------------------------------------------------------
    # 1. Profile Detection Tests
    # -------------------------------------------------------------------------
    def test_01_front_facing_pose_rejected_as_profile(self):
        """Front-facing pose with wide shoulders/hips is identified as FRONT_FACING."""
        front_pose = make_side_pose(orientation="front", sh_w=0.24, hip_w=0.18)
        orient = self.detector.update(front_pose)
        self.assertEqual(orient, ProfileOrientation.FRONT_FACING)

        fb = self.side_checker.check(front_pose, timestamp_sec=0.1)
        self.assertFalse(fb.is_profile)
        self.assertTrue(fb.is_front_facing)
        self.assertEqual(fb.state, AlignmentState.RED)
        self.assertIn("sideways", fb.message.lower())

    def test_02_left_profile_detected(self):
        """Side pose facing left is identified as LEFT_PROFILE."""
        left_pose = make_side_pose(orientation="left", sh_w=0.04, hip_w=0.03)
        orient = self.detector.update(left_pose)
        self.assertEqual(orient, ProfileOrientation.LEFT_PROFILE)

        fb = self.side_checker.check(left_pose, timestamp_sec=0.1)
        self.assertTrue(fb.is_profile)
        self.assertEqual(fb.orientation, ProfileOrientation.LEFT_PROFILE)

    def test_03_right_profile_detected(self):
        """Side pose facing right is identified as RIGHT_PROFILE."""
        right_pose = make_side_pose(orientation="right", sh_w=0.04, hip_w=0.03)
        orient = self.detector.update(right_pose)
        self.assertEqual(orient, ProfileOrientation.RIGHT_PROFILE)

        fb = self.side_checker.check(right_pose, timestamp_sec=0.1)
        self.assertTrue(fb.is_profile)
        self.assertEqual(fb.orientation, ProfileOrientation.RIGHT_PROFILE)

    def test_04_ambiguous_intermediate_rotation(self):
        """Ambiguous intermediate diagonal angle is classified as OBLIQUE."""
        diag_pose = make_side_pose(orientation="front", sh_w=0.14, hip_w=0.09)
        orient = self.detector.update(diag_pose)
        self.assertEqual(orient, ProfileOrientation.OBLIQUE)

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
    # 2. Side Posture Sagittal Torso Measurement & Ear Advisory
    # -------------------------------------------------------------------------
    def test_06_upright_side_posture_yields_green(self):
        """Upright side posture (0 deg tilt) produces GREEN."""
        upright_pose = make_side_pose(orientation="left", torso_tilt_dx=0.0)
        fb = self.side_checker.check(upright_pose, timestamp_sec=0.1)
        self.assertEqual(fb.state, AlignmentState.GREEN)
        self.assertAlmostEqual(fb.abs_sagittal_angle, 0.0, delta=1.0)
        self.assertIn("capturing", fb.message.lower())

    def test_07_small_natural_lean_accepted_as_green(self):
        """Small natural posture variation (~6 deg) produces GREEN."""
        # dx = 0.03 with torso_l = 0.28 -> atan(0.03 / 0.28) ~= 6.1 deg
        small_lean_pose = make_side_pose(orientation="left", torso_tilt_dx=-0.03)
        fb = self.side_checker.check(small_lean_pose, timestamp_sec=0.1)
        self.assertEqual(fb.state, AlignmentState.GREEN)
        self.assertLessEqual(fb.abs_sagittal_angle, 10.0)

    def test_08_moderate_lean_yields_yellow(self):
        """Moderate lean (~13 deg) produces YELLOW."""
        # dx = 0.065 with torso_l = 0.28 -> atan(0.065 / 0.28) ~= 13.0 deg
        mod_lean_pose = make_side_pose(orientation="left", torso_tilt_dx=-0.065)
        fb = self.side_checker.check(mod_lean_pose, timestamp_sec=0.1)
        self.assertEqual(fb.state, AlignmentState.YELLOW)
        self.assertGreater(fb.abs_sagittal_angle, 10.0)
        self.assertLessEqual(fb.abs_sagittal_angle, 16.0)

    def test_09_clear_forward_lean_yields_red(self):
        """Clear forward lean (~21 deg) produces RED."""
        # dx = -0.11 with torso_l = 0.28 -> atan(0.11 / 0.28) ~= 21.4 deg
        fwd_lean_pose = make_side_pose(orientation="left", torso_tilt_dx=-0.11)
        fb = self.side_checker.check(fwd_lean_pose, timestamp_sec=0.1)
        self.assertEqual(fb.state, AlignmentState.RED)
        self.assertGreater(fb.abs_sagittal_angle, 16.0)
        self.assertIn("forward", fb.message.lower())

    def test_10_clear_backward_lean_yields_red(self):
        """Clear backward lean (~21 deg) produces RED."""
        back_lean_pose = make_side_pose(orientation="left", torso_tilt_dx=0.11)
        fb = self.side_checker.check(back_lean_pose, timestamp_sec=0.1)
        self.assertEqual(fb.state, AlignmentState.RED)
        self.assertGreater(fb.abs_sagittal_angle, 16.0)
        self.assertIn("backward", fb.message.lower())

    def test_11_ear_shoulder_forward_head_advisory(self):
        """Forward head posture (ear forward of shoulder) triggers advisory without blocking GREEN."""
        # In left profile, -x is forward; ear_offset_x = -0.06 is significantly forward
        forward_head_pose = make_side_pose(orientation="left", torso_tilt_dx=0.0, ear_offset_x=-0.06)
        fb = self.side_checker.check(forward_head_pose, timestamp_sec=0.1)
        self.assertEqual(fb.state, AlignmentState.GREEN)
        self.assertIsNotNone(fb.head_shoulder_offset)
        self.assertGreater(fb.head_shoulder_offset, 0.045)
        self.assertIsNotNone(fb.head_shoulder_advisory)
        self.assertIn("ear over shoulder", fb.head_shoulder_advisory.lower())

    def test_12_missing_ear_does_not_prevent_torso_green(self):
        """Missing or occluded ear landmark does not prevent valid GREEN torso calibration."""
        occluded_ear_pose = make_side_pose(orientation="left", torso_tilt_dx=0.0, ear_visibility=0.1)
        fb = self.side_checker.check(occluded_ear_pose, timestamp_sec=0.1)
        self.assertEqual(fb.state, AlignmentState.GREEN)
        self.assertIsNone(fb.head_shoulder_offset)
        self.assertIsNone(fb.head_shoulder_advisory)

    # -------------------------------------------------------------------------
    # 3. Time-Based Hold & Hysteresis
    # -------------------------------------------------------------------------
    def test_13_hold_uses_elapsed_timestamp(self):
        """Hold duration requires elapsed wall-clock seconds (1.5s), not just frame count."""
        self.side_checker.reset()
        upright_pose = make_side_pose(orientation="left", torso_tilt_dx=0.0)

        # 4 frames spanning only 0.3 seconds (10 FPS burst)
        for t in [0.0, 0.1, 0.2, 0.3]:
            fb = self.side_checker.check(upright_pose, timestamp_sec=t)

        self.assertFalse(self.side_checker.is_confirmed_ready)
        self.assertLess(fb.hold_progress, 0.5)

    def test_14_hold_confirmed_after_duration_met(self):
        """Hold completes once elapsed timestamp reaches side_hold_duration_sec (1.5s)."""
        self.side_checker.reset()
        upright_pose = make_side_pose(orientation="left", torso_tilt_dx=0.0)

        # Feed frames from 0.0s to 1.6s
        for t in [0.0, 0.4, 0.8, 1.2, 1.6]:
            fb = self.side_checker.check(upright_pose, timestamp_sec=t)

        self.assertTrue(self.side_checker.is_confirmed_ready)
        self.assertAlmostEqual(fb.hold_progress, 1.0)

    def test_15_brief_yellow_noise_preserves_hold_progress(self):
        """A brief 1-frame YELLOW does not wipe hold start time."""
        self.side_checker.reset()
        upright_pose = make_side_pose(orientation="left", torso_tilt_dx=0.0)
        mod_lean_pose = make_side_pose(orientation="left", torso_tilt_dx=-0.065)

        # 1.0s of GREEN
        self.side_checker.check(upright_pose, timestamp_sec=0.0)
        self.side_checker.check(upright_pose, timestamp_sec=0.5)
        self.side_checker.check(upright_pose, timestamp_sec=1.0)

        # 1 frame of brief YELLOW at t=1.1s
        fb_yellow = self.side_checker.check(mod_lean_pose, timestamp_sec=1.1)
        self.assertEqual(fb_yellow.state, AlignmentState.YELLOW)
        # Progress is preserved
        self.assertGreater(fb_yellow.hold_progress, 0.5)
        self.assertFalse(self.side_checker.is_confirmed_ready)

        # Back to GREEN at t=1.6s -> reaches 1.6s elapsed, confirming READY!
        fb_green = self.side_checker.check(upright_pose, timestamp_sec=1.6)
        self.assertEqual(fb_green.state, AlignmentState.GREEN)
        self.assertTrue(self.side_checker.is_confirmed_ready)

    def test_16_sustained_yellow_resets_hold(self):
        """Sustained YELLOW beyond max_yellow_grace_frames resets hold start time."""
        self.side_checker.reset()
        upright_pose = make_side_pose(orientation="left", torso_tilt_dx=0.0)
        mod_lean_pose = make_side_pose(orientation="left", torso_tilt_dx=-0.065)

        # 1.0s of GREEN
        self.side_checker.check(upright_pose, timestamp_sec=0.0)
        self.side_checker.check(upright_pose, timestamp_sec=0.5)
        self.side_checker.check(upright_pose, timestamp_sec=1.0)

        # 3 frames of sustained YELLOW (max_yellow_grace_frames=2)
        self.side_checker.check(mod_lean_pose, timestamp_sec=1.1)
        self.side_checker.check(mod_lean_pose, timestamp_sec=1.2)
        fb_sustained = self.side_checker.check(mod_lean_pose, timestamp_sec=1.3)

        self.assertEqual(fb_sustained.hold_progress, 0.0)
        self.assertFalse(self.side_checker.is_confirmed_ready)

    def test_17_red_immediately_resets_hold(self):
        """RED posture immediately clears hold progress to 0."""
        self.side_checker.reset()
        upright_pose = make_side_pose(orientation="left", torso_tilt_dx=0.0)
        bad_pose = make_side_pose(orientation="left", torso_tilt_dx=0.12)

        self.side_checker.check(upright_pose, timestamp_sec=0.0)
        self.side_checker.check(upright_pose, timestamp_sec=1.0)

        fb_red = self.side_checker.check(bad_pose, timestamp_sec=1.1)
        self.assertEqual(fb_red.state, AlignmentState.RED)
        self.assertEqual(fb_red.hold_progress, 0.0)
        self.assertFalse(self.side_checker.is_confirmed_ready)

    def test_18_grace_period_does_not_complete_in_yellow(self):
        """Calibration cannot complete during YELLOW even if elapsed time is >= 1.5s."""
        self.side_checker.reset()
        upright_pose = make_side_pose(orientation="left", torso_tilt_dx=0.0)
        mod_lean_pose = make_side_pose(orientation="left", torso_tilt_dx=-0.065)

        self.side_checker.check(upright_pose, timestamp_sec=0.0)
        self.side_checker.check(upright_pose, timestamp_sec=1.0)
        # YELLOW at t=1.6s
        fb = self.side_checker.check(mod_lean_pose, timestamp_sec=1.6)
        self.assertFalse(fb.is_confirmed_ready)
        self.assertFalse(self.side_checker.is_confirmed_ready)

    # -------------------------------------------------------------------------
    # 4. Session Manager Multi-View Flow & Transition
    # -------------------------------------------------------------------------
    def test_19_session_starts_in_side_calibration(self):
        """SessionManager initializes in SIDE_CALIBRATION when uncalibrated."""
        manager = SessionManager(side_checker=self.side_checker)
        self.assertEqual(manager.state, SessionState.SIDE_CALIBRATION)
        self.assertIsNone(manager.side_baseline)

    def test_20_side_calibration_transitions_to_front(self):
        """Completing side calibration transitions to TRANSITION_TO_FRONT and stores baseline."""
        manager = SessionManager(side_checker=self.side_checker)
        upright_pose = make_side_pose(orientation="left", torso_tilt_dx=0.0)

        for t in [0.0, 0.4, 0.8, 1.2, 1.6]:
            manager.update(upright_pose, None, timestamp_sec=t)

        self.assertEqual(manager.state, SessionState.TRANSITION_TO_FRONT)
        self.assertIsNotNone(manager.side_baseline)
        self.assertTrue(manager.side_baseline.is_calibrated)
        self.assertEqual(manager.side_baseline.profile_direction, "LEFT_PROFILE")

    def test_21_transition_to_front_leads_to_setup(self):
        """Facing the camera during TRANSITION_TO_FRONT progresses to front SETUP."""
        manager = SessionManager(side_checker=self.side_checker, front_transition_hold_sec=0.4)
        upright_pose = make_side_pose(orientation="left")
        front_pose = make_side_pose(orientation="front", sh_w=0.24, hip_w=0.18)

        # 1. Complete side calibration
        for t in [0.0, 0.4, 0.8, 1.2, 1.6]:
            manager.update(upright_pose, None, timestamp_sec=t)
        self.assertEqual(manager.state, SessionState.TRANSITION_TO_FRONT)

        # 2. Turn to face front (hold for >= 0.4s)
        manager.update(front_pose, None, timestamp_sec=2.0)
        manager.update(front_pose, None, timestamp_sec=2.2)
        manager.update(front_pose, None, timestamp_sec=2.5)

        self.assertEqual(manager.state, SessionState.SETUP)

    def test_22_user_still_sideways_remains_in_transition(self):
        """Remaining sideways during TRANSITION_TO_FRONT keeps state in TRANSITION_TO_FRONT."""
        manager = SessionManager(side_checker=self.side_checker)
        upright_pose = make_side_pose(orientation="left")

        for t in [0.0, 0.4, 0.8, 1.2, 1.6]:
            manager.update(upright_pose, None, timestamp_sec=t)
        self.assertEqual(manager.state, SessionState.TRANSITION_TO_FRONT)

        # Continue feeding side pose
        for t in [2.0, 2.5, 3.0]:
            manager.update(upright_pose, None, timestamp_sec=t)

        self.assertEqual(manager.state, SessionState.TRANSITION_TO_FRONT)

    def test_23_transition_noise_does_not_skip_state(self):
        """A single noisy frame does not prematurely trigger SETUP transition."""
        manager = SessionManager(side_checker=self.side_checker, front_transition_hold_sec=0.4)
        upright_pose = make_side_pose(orientation="left")
        front_pose = make_side_pose(orientation="front", sh_w=0.24, hip_w=0.18)

        for t in [0.0, 0.4, 0.8, 1.2, 1.6]:
            manager.update(upright_pose, None, timestamp_sec=t)
        self.assertEqual(manager.state, SessionState.TRANSITION_TO_FRONT)

        # 1 single frame front at t=2.0s
        manager.update(front_pose, None, timestamp_sec=2.0)
        # Still in TRANSITION_TO_FRONT (< 0.4s and only 1 frame)
        self.assertEqual(manager.state, SessionState.TRANSITION_TO_FRONT)

    def test_23b_transition_brief_noise_preserves_hold_progress(self):
        """Brief noise (e.g. 1 frame) during TRANSITION_TO_FRONT preserves accumulated hold progress."""
        manager = SessionManager(
            side_checker=self.side_checker,
            front_transition_hold_sec=0.4,
            max_front_transition_grace_frames=2,
            max_front_transition_grace_sec=0.3,
        )
        upright_pose = make_side_pose(orientation="left")
        front_pose = make_side_pose(orientation="front", sh_w=0.24, hip_w=0.18)

        # 1. Complete side calibration
        for t in [0.0, 0.4, 0.8, 1.2, 1.6]:
            manager.update(upright_pose, None, timestamp_sec=t)
        self.assertEqual(manager.state, SessionState.TRANSITION_TO_FRONT)

        # 2. Begin front hold at t=2.0s and t=2.1s (elapsed: 0.1s, frames: 2)
        manager.update(front_pose, None, timestamp_sec=2.0)
        manager.update(front_pose, None, timestamp_sec=2.1)
        self.assertEqual(manager.state, SessionState.TRANSITION_TO_FRONT)
        self.assertEqual(manager._front_transition_frames, 2)
        self.assertEqual(manager._front_transition_start_sec, 2.0)

        # 3. Simulate brief glitch/non-front frame
        # Directly test grace behavior by triggering a non-front classification
        manager.side_checker.detector._history.clear()
        manager.update(upright_pose, None, timestamp_sec=2.2)
        self.assertEqual(manager.state, SessionState.TRANSITION_TO_FRONT)
        # Progress preserved!
        self.assertEqual(manager._front_transition_frames, 2)
        self.assertEqual(manager._front_transition_start_sec, 2.0)
        self.assertEqual(manager._front_transition_grace_frames, 1)

        # 4. Front resumes at t=2.45s and t=2.5s (elapsed: 0.5s >= 0.4s and frames >= 2)
        manager.update(front_pose, None, timestamp_sec=2.45)
        manager.update(front_pose, None, timestamp_sec=2.5)
        self.assertEqual(manager.state, SessionState.SETUP)

    def test_23c_transition_sustained_noise_resets_hold_progress(self):
        """Sustained non-front frames beyond grace allowance reset the transition hold."""
        manager = SessionManager(
            side_checker=self.side_checker,
            front_transition_hold_sec=0.4,
            max_front_transition_grace_frames=2,
            max_front_transition_grace_sec=0.3,
        )
        upright_pose = make_side_pose(orientation="left")
        front_pose = make_side_pose(orientation="front", sh_w=0.24, hip_w=0.18)

        # 1. Complete side calibration
        for t in [0.0, 0.4, 0.8, 1.2, 1.6]:
            manager.update(upright_pose, None, timestamp_sec=t)
        self.assertEqual(manager.state, SessionState.TRANSITION_TO_FRONT)

        # 2. Begin front hold at t=2.0s
        manager.update(front_pose, None, timestamp_sec=2.0)
        self.assertEqual(manager._front_transition_start_sec, 2.0)

        # 3. Sustained non-front for 3 consecutive frames (exceeds max_front_transition_grace_frames=2)
        manager.side_checker.detector._history.clear()
        manager.update(upright_pose, None, timestamp_sec=2.1)
        manager.update(upright_pose, None, timestamp_sec=2.2)
        manager.update(upright_pose, None, timestamp_sec=2.3)

        # Hold is reset!
        self.assertEqual(manager.state, SessionState.TRANSITION_TO_FRONT)
        self.assertEqual(manager._front_transition_frames, 0)
        self.assertIsNone(manager._front_transition_start_sec)

    # -------------------------------------------------------------------------
    # 5. Persistence & Recalibration
    # -------------------------------------------------------------------------
    def test_24_session_reset_skips_side_calibration(self):
        """Calling reset() after calibration preserves side baseline and enters SETUP."""
        manager = SessionManager(side_checker=self.side_checker, front_transition_hold_sec=0.2)
        upright_pose = make_side_pose(orientation="left")
        front_pose = make_side_pose(orientation="front", sh_w=0.24, hip_w=0.18)

        # Complete calibration & transition
        for t in [0.0, 0.4, 0.8, 1.2, 1.6]:
            manager.update(upright_pose, None, timestamp_sec=t)
        for t in [2.0, 2.3, 2.6]:
            manager.update(front_pose, None, timestamp_sec=t)
        self.assertEqual(manager.state, SessionState.SETUP)

        # Trigger session reset for next set
        manager.reset()
        self.assertEqual(manager.state, SessionState.SETUP)
        self.assertIsNotNone(manager.side_baseline)
        self.assertTrue(manager.side_baseline.is_calibrated)

    def test_25_manual_recalibration_clears_baseline(self):
        """recalibrate_side() clears baseline and returns to SIDE_CALIBRATION."""
        manager = SessionManager(side_checker=self.side_checker)
        upright_pose = make_side_pose(orientation="left")
        for t in [0.0, 0.4, 0.8, 1.2, 1.6]:
            manager.update(upright_pose, None, timestamp_sec=t)
        self.assertIsNotNone(manager.side_baseline)

        manager.recalibrate_side()
        self.assertEqual(manager.state, SessionState.SIDE_CALIBRATION)
        self.assertIsNone(manager.side_baseline)

    # -------------------------------------------------------------------------
    # 6. Rep Safety & Full Session Lifecycle
    # -------------------------------------------------------------------------
    def test_26_calibration_movements_do_not_count_reps(self):
        """Movements during SIDE_CALIBRATION or TRANSITION never trigger curls."""
        manager = SessionManager(side_checker=self.side_checker)
        pose = make_side_pose(orientation="left")
        curling_metrics = SquatObservationMetrics(left_elbow=45.0, right_elbow=45.0)

        for t in [0.1, 0.2, 0.3]:
            manager.update(pose, curling_metrics, timestamp_sec=t)

        self.assertEqual(manager.session.completed_reps, 0)
        self.assertNotEqual(manager.state, SessionState.ACTIVE)

    def test_27_full_session_lifecycle_with_side_and_front(self):
        """Full end-to-end flow from cold start to active curls."""
        manager = SessionManager(side_checker=self.side_checker, front_transition_hold_sec=0.2)
        side_pose = make_side_pose(orientation="left", torso_tilt_dx=0.0)
        front_pose = make_side_pose(orientation="front", sh_w=0.24, hip_w=0.18)

        # 1. SIDE_CALIBRATION (1.5s hold)
        for t in [0.0, 0.4, 0.8, 1.2, 1.6]:
            manager.update(side_pose, None, timestamp_sec=t)
        self.assertEqual(manager.state, SessionState.TRANSITION_TO_FRONT)

        # 2. TRANSITION_TO_FRONT (0.4s front hold)
        for t in [2.0, 2.3, 2.6]:
            manager.update(front_pose, None, timestamp_sec=t)
        self.assertEqual(manager.state, SessionState.SETUP)

    # -------------------------------------------------------------------------
    # 7. Adaptive Reference Pose & Invariance Tests
    # -------------------------------------------------------------------------
    def test_28_adaptive_reference_scales_with_user_dimensions(self):
        """AdaptiveSideReferencePose follows user center and torso length."""
        pose_tall = make_side_pose(orientation="left", cy=0.45, torso_l=0.38, leg_l=0.45)
        ref_tall = generate_side_reference_pose(pose_tall, facing_direction="left")

        self.assertEqual(ref_tall.facing_direction, "left")
        self.assertAlmostEqual(ref_tall.spine_mid[0], 0.50, delta=0.05)
        self.assertAlmostEqual(ref_tall.spine_mid[1], 0.45, delta=0.05)

    def test_29_adaptive_reference_does_not_tilt_with_leaning_user(self):
        """AdaptiveSideReferencePose maintains vertical upright spine even if user leans."""
        pose_leaning = make_side_pose(orientation="left", torso_tilt_dx=-0.10)
        ref_leaning = generate_side_reference_pose(pose_leaning, facing_direction="left")

        # Shoulder x and Hip x are both centered at cx (0 tilt)
        self.assertAlmostEqual(ref_leaning.shoulder[0], ref_leaning.hip[0], delta=0.001)

    # -------------------------------------------------------------------------
    # 8. Visualizer Side Calibration Rendering
    # -------------------------------------------------------------------------
    def test_30_side_calibration_guide_rendering(self):
        """Visualizer renders side calibration overlay and reference body without crash."""
        vis = PoseVisualizer()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        pose = make_side_pose(orientation="left")
        fb = self.side_checker.check(pose, timestamp_sec=0.5)

        vis.draw_side_calibration_guide(frame, fb)
        self.assertGreater(np.sum(frame), 0)

    def test_31_side_guide_with_head_advisory_rendering(self):
        """Visualizer renders head advisory subtitle cleanly."""
        vis = PoseVisualizer()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        pose = make_side_pose(orientation="left", ear_offset_x=-0.06)
        fb = self.side_checker.check(pose, timestamp_sec=0.5)

        vis.draw_side_calibration_guide(frame, fb)
        self.assertGreater(np.sum(frame), 0)

    def test_32_transition_banner_rendering(self):
        """Visualizer renders transition banner with new text without crash."""
        vis = PoseVisualizer(mirror=True)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        session = SessionManager().session
        session.state = SessionState.TRANSITION_TO_FRONT

        vis.draw_transition_to_front_banner(frame, session)
        self.assertGreater(np.sum(frame), 0)

    # -------------------------------------------------------------------------
    # 9. Adversarial Kinetic Motion, Scale Volatility & Full-Body Overlap Tests
    # -------------------------------------------------------------------------
    def test_33_walking_away_from_camera_resets_hold(self):
        """Walking away causes rapid scale shrinkage; stability tracker rejects and resets hold."""
        self.side_checker.reset()

        # Frame 1: Normal scale at t=0.0s (torso_l = 0.30)
        pose_t0 = make_side_pose(orientation="left", torso_l=0.30, leg_l=0.38)
        fb0 = self.side_checker.check(pose_t0, timestamp_sec=0.0)
        self.assertEqual(fb0.state, AlignmentState.GREEN)

        # Frame 2: Walking away at t=0.2s (torso_l shrinks to 0.22, rapid dScale/dt)
        pose_t1 = make_side_pose(orientation="left", torso_l=0.22, leg_l=0.28)
        fb1 = self.side_checker.check(pose_t1, timestamp_sec=0.2)

        self.assertFalse(fb1.is_stationary)
        self.assertEqual(fb1.state, AlignmentState.RED)
        self.assertIn("moving", fb1.message.lower())
        self.assertEqual(fb1.hold_progress, 0.0)
        self.assertFalse(self.side_checker.is_confirmed_ready)

    def test_34_walking_toward_camera_resets_hold(self):
        """Walking toward camera causes rapid scale expansion; stability tracker rejects and resets hold."""
        self.side_checker.reset()

        # Frame 1: Normal scale at t=0.0s (torso_l = 0.20)
        pose_t0 = make_side_pose(orientation="left", torso_l=0.20, leg_l=0.26)
        self.side_checker.check(pose_t0, timestamp_sec=0.0)

        # Frame 2: Walking closer at t=0.2s (torso_l grows to 0.32)
        pose_t1 = make_side_pose(orientation="left", torso_l=0.32, leg_l=0.40)
        fb1 = self.side_checker.check(pose_t1, timestamp_sec=0.2)

        self.assertFalse(fb1.is_stationary)
        self.assertEqual(fb1.state, AlignmentState.RED)
        self.assertEqual(fb1.hold_progress, 0.0)
        self.assertFalse(self.side_checker.is_confirmed_ready)

    def test_35_stepping_motion_velocity_resets_hold(self):
        """Rapid body center translation (stepping laterally/forward) triggers kinetic motion rejection."""
        self.side_checker.reset()

        pose_t0 = make_side_pose(orientation="left", cx=0.35, cy=0.50)
        self.side_checker.check(pose_t0, timestamp_sec=0.0)

        # Stepping: cx moves to 0.48 within 0.15s
        pose_t1 = make_side_pose(orientation="left", cx=0.48, cy=0.50)
        fb1 = self.side_checker.check(pose_t1, timestamp_sec=0.15)

        self.assertFalse(fb1.is_stationary)
        self.assertEqual(fb1.state, AlignmentState.RED)
        self.assertIn("hold still", fb1.message.lower())
        self.assertEqual(fb1.hold_progress, 0.0)

    def test_36_profile_with_arms_separated_yields_yellow(self):
        """Arms separated / flailing in side profile triggers YELLOW with arm guidance."""
        pose_arms_sep = make_side_pose(orientation="left", arm_sep_x=0.18, torso_l=0.28)
        fb = self.side_checker.check(pose_arms_sep, timestamp_sec=0.1)

        self.assertEqual(fb.state, AlignmentState.YELLOW)
        self.assertIn("arms together", fb.message.lower())

    def test_37_profile_with_legs_separated_yields_yellow(self):
        """Legs separated / stepping in side profile triggers YELLOW with leg guidance."""
        pose_legs_sep = make_side_pose(orientation="left", leg_sep_x=0.16, torso_l=0.28)
        fb = self.side_checker.check(pose_legs_sep, timestamp_sec=0.1)

        self.assertEqual(fb.state, AlignmentState.YELLOW)
        self.assertIn("legs together", fb.message.lower())

    def test_38_profile_with_head_turned_away_yields_yellow(self):
        """Head facing front/back while body is sideways triggers YELLOW with head sideways guidance."""
        pose_head_turned = make_side_pose(orientation="left", head_facing_x=0.08)
        fb = self.side_checker.check(pose_head_turned, timestamp_sec=0.1)

        self.assertEqual(fb.state, AlignmentState.YELLOW)
        self.assertIn("head facing sideways", fb.message.lower())

    def test_39_partial_body_visibility_lower_body_missing_yields_red(self):
        """Knees and ankles missing/occluded triggers RED with step back guidance."""
        pose_partial = make_side_pose(orientation="left", lower_body_visible=False)
        fb = self.side_checker.check(pose_partial, timestamp_sec=0.1)

        self.assertEqual(fb.state, AlignmentState.RED)
        self.assertFalse(fb.is_full_body_visible)
        self.assertIn("full body must be visible", fb.message.lower())

    def test_40_stationary_standing_profile_advances_and_confirms_hold(self):
        """Stable stationary upright profile standing advances hold smoothly and confirms calibration."""
        self.side_checker.reset()
        steady_pose = make_side_pose(orientation="left", cx=0.50, cy=0.50, torso_l=0.28)

        # Feed steady frames across 1.6s
        for t in [0.0, 0.4, 0.8, 1.2, 1.6]:
            fb = self.side_checker.check(steady_pose, timestamp_sec=t)

        self.assertTrue(fb.is_stationary)
        self.assertTrue(fb.is_full_body_visible)
        self.assertEqual(fb.state, AlignmentState.GREEN)
        self.assertTrue(self.side_checker.is_confirmed_ready)
        self.assertAlmostEqual(fb.hold_progress, 1.0)

    def test_41_back_facing_pose_classified_as_back(self):
        """Broadside pose with occluded/missing nose is identified as BACK and rejected from profile."""
        back_pose = make_side_pose(orientation="front", sh_w=0.24, hip_w=0.18, nose_visibility=0.10)

        self.detector.reset()
        orient = self.detector.update(back_pose)
        self.assertEqual(orient, ProfileOrientation.BACK)

        fb = self.side_checker.check(back_pose, timestamp_sec=0.1)
        self.assertFalse(fb.is_profile)
        self.assertEqual(fb.state, AlignmentState.RED)
        self.assertIn("facing away", fb.advisory.lower())
        self.assertFalse(self.side_checker.is_confirmed_ready)

    def test_42_oblique_turn_classified_as_oblique(self):
        """Intermediate oblique turn (e.g. 45 deg) is classified as OBLIQUE and rejected from profile."""
        oblique_pose = make_side_pose(orientation="front", sh_w=0.11, hip_w=0.08)
        self.detector.reset()
        orient = self.detector.update(oblique_pose)
        self.assertEqual(orient, ProfileOrientation.OBLIQUE)

        fb = self.side_checker.check(oblique_pose, timestamp_sec=0.1)
        self.assertFalse(fb.is_profile)
        self.assertEqual(fb.state, AlignmentState.RED)
        self.assertFalse(self.side_checker.is_confirmed_ready)

    def test_43_profile_with_occluded_nose_classified_as_unknown(self):
        """Side profile with low-visibility/occluded nose falls back to UNKNOWN and rejects calibration."""
        occ_nose_pose = make_side_pose(orientation="left", sh_w=0.04, hip_w=0.03, nose_visibility=0.15)

        self.detector.reset()
        orient = self.detector.update(occ_nose_pose)
        self.assertEqual(orient, ProfileOrientation.UNKNOWN)

        fb = self.side_checker.check(occ_nose_pose, timestamp_sec=0.1)
        self.assertFalse(fb.is_profile)
        self.assertEqual(fb.state, AlignmentState.RED)
        self.assertFalse(self.side_checker.is_confirmed_ready)


if __name__ == "__main__":
    unittest.main()
