"""Adversarial regression test suite for robust repetition counting and session lifecycle.

Tests real-world failure modes including:
- Lateral arm sweeps (non-vertical wrist travel)
- Shoulder swings and upper-arm flailing
- Dropout hysteresis and recovery
- In-progress rep discarding upon invalidation
- Prolonged loss timeout reset to SETUP
- Dual-arm independent validation
- Explicit RepCountingMode behaviors
"""

import unittest
from typing import List, Optional, Tuple

from src.exercise.config import ExerciseConfig
from src.exercise.curl_state_machine import CurlState, CurlStateMachine, CurlThresholds, WaveRepDetector
from src.exercise.curl_tracker import BicepCurlTracker
from src.geometry.metrics import SquatObservationMetrics
from src.pose.landmarks import Landmark, PoseResult
from src.session.models import RepCountingMode, SessionState, WorkoutSession
from src.session.session_manager import SessionManager
from src.setup.setup_checker import ExerciseBaseline, SetupChecker, SetupCondition, SetupFeedback, SetupTargetLayout


def make_pose(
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
    """Create standardized PoseResult in raw camera coordinates."""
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


class TestAdversarialSessionValidation(unittest.TestCase):
    """Test continuous active position validation, invalid debouncing, recovery, and timeout."""

    def setUp(self):
        self.layout = SetupTargetLayout(required_ready_frames=2)
        self.setup_checker = SetupChecker(layout=self.layout, min_visibility=0.5)
        self.manager = SessionManager(
            setup_checker=self.setup_checker,
            invalid_frames_threshold=3,
            recovery_frames_required=3,
            max_invalid_frames=10,
            require_side_calibration=False,
        )
        self.valid_pose = make_pose()
        self.valid_metrics = SquatObservationMetrics(
            left_elbow=155.0,
            right_elbow=155.0,
            left_upper_arm=5.0,
            right_upper_arm=5.0,
            left_wrist_pos=(0.62, 0.75),
            right_wrist_pos=(0.38, 0.75),
            torso=5.0,
        )

    def _advance_to_active(self):
        """Helper to advance manager through SETUP -> READY -> ACTIVE."""
        # Hold setup for required frames
        for _ in range(2):
            self.manager.update(self.valid_pose, self.valid_metrics)
        self.assertEqual(self.manager.state, SessionState.READY)
        self.assertIsNotNone(self.manager.session.baseline)

        # Force start active set
        self.manager.start_active_set(timestamp_sec=1.0)
        self.assertEqual(self.manager.state, SessionState.ACTIVE)

    def test_valid_active_position_remains_active(self):
        self._advance_to_active()
        for i in range(10):
            session = self.manager.update(self.valid_pose, self.valid_metrics, timestamp_sec=1.0 + i * 0.1)
            self.assertEqual(session.state, SessionState.ACTIVE)

    def test_one_invalid_frame_does_not_pause(self):
        self._advance_to_active()
        # 1 frame dropout
        session = self.manager.update(None, None, timestamp_sec=2.0)
        self.assertEqual(session.state, SessionState.ACTIVE)

        # Next frame valid
        session2 = self.manager.update(self.valid_pose, self.valid_metrics, timestamp_sec=2.1)
        self.assertEqual(session2.state, SessionState.ACTIVE)

    def test_consecutive_invalid_frames_transition_to_temporarily_invalid(self):
        self._advance_to_active()
        # 3 consecutive invalid frames (invalid_frames_threshold=3)
        self.manager.update(None, None, timestamp_sec=2.0)
        self.manager.update(None, None, timestamp_sec=2.1)
        session = self.manager.update(None, None, timestamp_sec=2.2)
        self.assertEqual(session.state, SessionState.TEMPORARILY_INVALID)

    def test_user_returns_transitions_to_recovery(self):
        self._advance_to_active()
        # Drop out for 3 frames -> TEMPORARILY_INVALID
        for i in range(3):
            self.manager.update(None, None, timestamp_sec=2.0 + i * 0.1)
        self.assertEqual(self.manager.state, SessionState.TEMPORARILY_INVALID)

        # User returns with valid pose -> RECOVERY
        session = self.manager.update(self.valid_pose, self.valid_metrics, timestamp_sec=2.4)
        self.assertEqual(session.state, SessionState.RECOVERY)

    def test_valid_recovery_held_long_enough_transitions_to_active(self):
        self._advance_to_active()
        for i in range(3):
            self.manager.update(None, None, timestamp_sec=2.0 + i * 0.1)
        self.assertEqual(self.manager.state, SessionState.TEMPORARILY_INVALID)

        # Recovery frame 1
        self.manager.update(self.valid_pose, self.valid_metrics, timestamp_sec=2.4)
        self.assertEqual(self.manager.state, SessionState.RECOVERY)

        # Recovery frames 2 & 3 (recovery_frames_required=3)
        self.manager.update(self.valid_pose, self.valid_metrics, timestamp_sec=2.5)
        session = self.manager.update(self.valid_pose, self.valid_metrics, timestamp_sec=2.6)
        self.assertEqual(session.state, SessionState.ACTIVE)

    def test_prolonged_invalidity_resets_to_setup(self):
        self._advance_to_active()
        # 3 frames to TEMPORARILY_INVALID
        for i in range(3):
            self.manager.update(None, None, timestamp_sec=2.0 + i * 0.1)
        self.assertEqual(self.manager.state, SessionState.TEMPORARILY_INVALID)

        # Stay invalid for 10 frames (max_invalid_frames=10)
        for i in range(10):
            session = self.manager.update(None, None, timestamp_sec=3.0 + i * 0.1)

        self.assertEqual(session.state, SessionState.SETUP)

    def test_in_progress_rep_discarded_on_pause(self):
        self._advance_to_active()

        # Feed 1 frame of starting extension (155 deg) to confirm baseline extension in ACTIVE
        self.manager.update(self.valid_pose, self.valid_metrics, timestamp_sec=1.5)

        # Start curling (elbow 100 deg -> CURLING state)
        curling_metrics = SquatObservationMetrics(
            left_elbow=100.0,
            right_elbow=155.0,
            left_upper_arm=5.0,
            right_upper_arm=5.0,
            left_wrist_pos=(0.62, 0.55),
            right_wrist_pos=(0.38, 0.75),
            torso=5.0,
        )
        self.manager.update(self.valid_pose, curling_metrics, timestamp_sec=2.0)
        self.assertEqual(self.manager.tracker.left_state, CurlState.CURLING)

        # User steps away for 3 frames -> TEMPORARILY_INVALID
        for i in range(3):
            self.manager.update(None, None, timestamp_sec=2.1 + i * 0.1)
        self.assertEqual(self.manager.state, SessionState.TEMPORARILY_INVALID)

        # State machine should have discarded in-progress curl
        self.assertEqual(self.manager.tracker.left_state, CurlState.EXTENDED)
        self.assertEqual(self.manager.session.left_reps, 0)


class TestAdversarialMovementGate(unittest.TestCase):
    """Test multi-signal curl movement validity gate on synthetic motion sequences."""

    def setUp(self):
        self.thresholds = CurlThresholds(
            max_upper_arm_deviation_deg=25.0,
            min_wrist_vertical_travel=0.08,
            enable_movement_gate=True,
            min_rep_duration_sec=0.0,  # Disable timing gate; these tests verify movement gate logic, not timing
        )
        self.machine = CurlStateMachine(thresholds=self.thresholds, side="left")

    def test_clean_curl_counted(self):
        # 1. Start extension
        self.machine.update(160.0, timestamp_sec=0.0, upper_arm_angle=5.0, wrist_pos=(0.62, 0.75), baseline_upper_arm_angle=5.0)

        # 2. Curl up
        for angle, wy in [(120.0, 0.65), (90.0, 0.55), (60.0, 0.45), (42.0, 0.35)]:
            self.machine.update(angle, timestamp_sec=0.1, upper_arm_angle=7.0, wrist_pos=(0.62, wy), baseline_upper_arm_angle=5.0)

        # 3. Peak contraction hold
        for _ in range(2):
            self.machine.update(42.0, timestamp_sec=0.2, upper_arm_angle=7.0, wrist_pos=(0.62, 0.35), baseline_upper_arm_angle=5.0)

        # 4. Uncurl down
        for angle, wy in [(70.0, 0.45), (100.0, 0.55), (130.0, 0.65), (160.0, 0.75)]:
            _, reps, done = self.machine.update(angle, timestamp_sec=0.3, upper_arm_angle=6.0, wrist_pos=(0.62, wy), baseline_upper_arm_angle=5.0)

        self.assertEqual(self.machine.rep_count, 1)
        self.assertTrue(done)
        self.assertEqual(self.machine.last_rep_result.quality_status, "VALID")

    def test_excessive_upper_arm_swing_rejected(self):
        # Starts at extension
        self.machine.update(160.0, timestamp_sec=0.0, upper_arm_angle=5.0, wrist_pos=(0.62, 0.75), baseline_upper_arm_angle=5.0)

        # Bends elbow, but upper arm swings out to 45 deg (deviation = 40 deg > max 25 deg)
        for angle, wy in [(120.0, 0.65), (90.0, 0.55), (60.0, 0.45), (42.0, 0.35)]:
            self.machine.update(angle, timestamp_sec=0.1, upper_arm_angle=45.0, wrist_pos=(0.62, wy), baseline_upper_arm_angle=5.0)

        for _ in range(2):
            self.machine.update(42.0, timestamp_sec=0.2, upper_arm_angle=45.0, wrist_pos=(0.62, 0.35), baseline_upper_arm_angle=5.0)

        for angle, wy in [(70.0, 0.45), (100.0, 0.55), (130.0, 0.65), (160.0, 0.75)]:
            _, reps, done = self.machine.update(angle, timestamp_sec=0.3, upper_arm_angle=45.0, wrist_pos=(0.62, wy), baseline_upper_arm_angle=5.0)

        # Completed curl with upper-arm swing is COUNTED + BAD
        self.assertEqual(self.machine.rep_count, 1)
        self.assertTrue(done)
        self.assertIsNotNone(self.machine.last_rep_result)
        self.assertTrue(self.machine.last_rep_result.counted)
        self.assertEqual(self.machine.last_rep_result.quality, "BAD")
        self.assertTrue(any("EXCESSIVE_UPPER_ARM_SWING" in f for f in self.machine.last_rep_result.quality_faults))

    def test_lateral_wrist_sweep_rejected(self):
        # Starts at extension
        self.machine.update(160.0, timestamp_sec=0.0, upper_arm_angle=5.0, wrist_pos=(0.62, 0.75), baseline_upper_arm_angle=5.0)

        # Elbow bends, but wrist moves horizontally (y stays 0.75 -> 0.74, travel = 0.01 < min 0.08)
        for angle, wx in [(120.0, 0.70), (90.0, 0.80), (60.0, 0.88), (42.0, 0.95)]:
            self.machine.update(angle, timestamp_sec=0.1, upper_arm_angle=5.0, wrist_pos=(wx, 0.74), baseline_upper_arm_angle=5.0)

        for _ in range(2):
            self.machine.update(42.0, timestamp_sec=0.2, upper_arm_angle=5.0, wrist_pos=(0.95, 0.74), baseline_upper_arm_angle=5.0)

        for angle, wx in [(70.0, 0.88), (100.0, 0.80), (130.0, 0.70), (160.0, 0.62)]:
            _, reps, done = self.machine.update(angle, timestamp_sec=0.3, upper_arm_angle=5.0, wrist_pos=(wx, 0.75), baseline_upper_arm_angle=5.0)

        # Rep MUST be rejected
        self.assertEqual(self.machine.rep_count, 0)
        self.assertFalse(done)
        self.assertEqual(self.machine.last_rep_result.quality_status, "REJECTED")
        self.assertTrue(any("INSUFFICIENT_WRIST_VERTICAL_TRAVEL" in f for f in self.machine.last_rep_result.detected_faults))

    def test_cross_body_reach_rejected(self):
        """Diagonal reach across body with vertical rise is rejected due to lateral displacement."""
        # 1. Start extension
        self.machine.update(160.0, timestamp_sec=0.0, upper_arm_angle=5.0, wrist_pos=(0.62, 0.75), baseline_upper_arm_angle=5.0)

        # 2. Reach diagonally across body: wrist_y: 0.75 -> 0.38 (valid vertical), wrist_x: 0.62 -> 0.38 (invalid lateral)
        for angle, wx, wy in [(120.0, 0.56, 0.65), (90.0, 0.50, 0.55), (60.0, 0.44, 0.45), (42.0, 0.38, 0.38)]:
            self.machine.update(angle, timestamp_sec=0.1, upper_arm_angle=6.0, wrist_pos=(wx, wy), baseline_upper_arm_angle=5.0)

        # 3. Peak contraction hold
        for _ in range(2):
            self.machine.update(42.0, timestamp_sec=0.2, upper_arm_angle=6.0, wrist_pos=(0.38, 0.38), baseline_upper_arm_angle=5.0)

        # 4. Return diagonal reach to resting extension
        for angle, wx, wy in [(70.0, 0.44, 0.45), (100.0, 0.50, 0.55), (130.0, 0.56, 0.65), (160.0, 0.62, 0.75)]:
            _, reps, done = self.machine.update(angle, timestamp_sec=0.3, upper_arm_angle=5.0, wrist_pos=(wx, wy), baseline_upper_arm_angle=5.0)

        # Rep MUST be rejected
        self.assertEqual(self.machine.rep_count, 0)
        self.assertFalse(done)
        self.assertIsNotNone(self.machine.last_rep_result)
        self.assertEqual(self.machine.last_rep_result.quality_status, "REJECTED")
        self.assertTrue(
            any("EXCESSIVE_LATERAL_WRIST_DISPLACEMENT" in f for f in self.machine.last_rep_result.detected_faults)
        )

    def test_cross_body_reach_3d_rejected(self):
        """Cross-body movement tracked with 3D world coordinates is rejected."""
        # 1. Start extension with 3D wrist at resting X=+0.30m
        self.machine.update(
            160.0,
            timestamp_sec=0.0,
            upper_arm_angle=5.0,
            wrist_pos=(0.62, 0.75),
            wrist_3d=(0.30, -0.40, 0.05),
            baseline_upper_arm_angle=5.0,
        )

        # 2. Reach diagonally across body: 3D wrist X moves to -0.15m (displacement = 0.45m > 0.18m)
        for angle, wx3d, wy in [(120.0, 0.20, 0.65), (90.0, 0.05, 0.55), (60.0, -0.05, 0.45), (42.0, -0.15, 0.38)]:
            self.machine.update(
                angle,
                timestamp_sec=0.1,
                upper_arm_angle=6.0,
                wrist_pos=(0.62, wy),
                wrist_3d=(wx3d, 0.0, 0.15),
                baseline_upper_arm_angle=5.0,
            )

        # 3. Peak hold
        for _ in range(2):
            self.machine.update(
                42.0,
                timestamp_sec=0.2,
                upper_arm_angle=6.0,
                wrist_pos=(0.62, 0.38),
                wrist_3d=(-0.15, 0.0, 0.15),
                baseline_upper_arm_angle=5.0,
            )

        # 4. Return to rest
        for angle, wx3d, wy in [(70.0, -0.05, 0.45), (100.0, 0.05, 0.55), (130.0, 0.20, 0.65), (160.0, 0.30, 0.75)]:
            _, reps, done = self.machine.update(
                angle,
                timestamp_sec=0.3,
                upper_arm_angle=5.0,
                wrist_pos=(0.62, wy),
                wrist_3d=(wx3d, -0.40, 0.05),
                baseline_upper_arm_angle=5.0,
            )

        self.assertEqual(self.machine.rep_count, 0)
        self.assertFalse(done)
        self.assertEqual(self.machine.last_rep_result.quality_status, "REJECTED")
        self.assertTrue(
            any("EXCESSIVE_LATERAL_WRIST_DISPLACEMENT" in f and "3D" in f for f in self.machine.last_rep_result.detected_faults)
        )

    def test_natural_elbow_flare_not_rejected(self):
        """Natural curl with slight outward elbow flare (lateral shift <= 0.05) is accepted."""
        # 1. Start extension
        self.machine.update(160.0, timestamp_sec=0.0, upper_arm_angle=5.0, wrist_pos=(0.62, 0.75), baseline_upper_arm_angle=5.0)

        # 2. Curl with mild outward flare (wx: 0.62 -> 0.66, dx = 0.04 < 0.12)
        for angle, wy, wx in [(120.0, 0.65, 0.63), (90.0, 0.55, 0.65), (60.0, 0.45, 0.66), (42.0, 0.35, 0.66)]:
            self.machine.update(angle, timestamp_sec=0.1, upper_arm_angle=6.0, wrist_pos=(wx, wy), baseline_upper_arm_angle=5.0)

        # 3. Peak hold
        for _ in range(2):
            self.machine.update(42.0, timestamp_sec=0.2, upper_arm_angle=6.0, wrist_pos=(0.66, 0.35), baseline_upper_arm_angle=5.0)

        # 4. Uncurl down
        for angle, wy, wx in [(70.0, 0.45, 0.65), (100.0, 0.55, 0.64), (130.0, 0.65, 0.63), (160.0, 0.75, 0.62)]:
            _, reps, done = self.machine.update(angle, timestamp_sec=0.3, upper_arm_angle=5.0, wrist_pos=(wx, wy), baseline_upper_arm_angle=5.0)

        self.assertEqual(self.machine.rep_count, 1)
        self.assertTrue(done)
        self.assertEqual(self.machine.last_rep_result.quality_status, "VALID")

    def test_dual_arm_independence(self):
        tracker = BicepCurlTracker(thresholds=self.thresholds, smoothing_alpha=1.0)

        # Initialize extension
        tracker.update(
            left_elbow_raw=160.0,
            right_elbow_raw=160.0,
            left_upper_arm_angle=5.0,
            right_upper_arm_angle=5.0,
            left_wrist_pos=(0.62, 0.75),
            right_wrist_pos=(0.38, 0.75),
            baseline_left_upper_arm=5.0,
            baseline_right_upper_arm=5.0,
        )

        # Left arm performs clean curl; Right arm performs horizontal wrist sweep without vertical rise
        for angle, wy in [(120.0, 0.65), (90.0, 0.55), (60.0, 0.45), (42.0, 0.35)]:
            tracker.update(
                left_elbow_raw=angle,
                right_elbow_raw=angle,
                left_upper_arm_angle=6.0,
                right_upper_arm_angle=5.0,
                left_wrist_pos=(0.62, wy),
                right_wrist_pos=(0.38, 0.74),  # Right arm invalid horizontal sweep
                baseline_left_upper_arm=5.0,
                baseline_right_upper_arm=5.0,
            )

        for _ in range(2):
            tracker.update(
                left_elbow_raw=42.0,
                right_elbow_raw=42.0,
                left_upper_arm_angle=6.0,
                right_upper_arm_angle=5.0,
                left_wrist_pos=(0.62, 0.35),
                right_wrist_pos=(0.38, 0.74),
                baseline_left_upper_arm=5.0,
                baseline_right_upper_arm=5.0,
            )

        for angle, wy in [(70.0, 0.45), (100.0, 0.55), (130.0, 0.65), (160.0, 0.75)]:
            res = tracker.update(
                left_elbow_raw=angle,
                right_elbow_raw=angle,
                left_upper_arm_angle=6.0,
                right_upper_arm_angle=5.0,
                left_wrist_pos=(0.62, wy),
                right_wrist_pos=(0.38, 0.74),
                baseline_left_upper_arm=5.0,
                baseline_right_upper_arm=5.0,
            )

        # Left arm counted 1; Right arm rejected 0
        self.assertEqual(tracker.left_reps, 1)
        self.assertEqual(tracker.right_reps, 0)
        self.assertEqual(res.left_quality_status, "VALID")
        self.assertEqual(res.right_quality_status, "REJECTED")

    def test_rep_counting_modes(self):
        session = WorkoutSession(
            exercise=ExerciseConfig(),
            left_reps=5,
            right_reps=3,
        )

        session.counting_mode = RepCountingMode.MAX_EITHER
        self.assertEqual(session.completed_reps, 5)

        session.counting_mode = RepCountingMode.SUM_TOTAL
        self.assertEqual(session.completed_reps, 8)

        session.counting_mode = RepCountingMode.LEFT_ONLY
        self.assertEqual(session.completed_reps, 5)

        session.counting_mode = RepCountingMode.RIGHT_ONLY
        self.assertEqual(session.completed_reps, 3)

        session.counting_mode = RepCountingMode.SIMULTANEOUS_PAIRS
        self.assertEqual(session.completed_reps, 3)

    def test_cross_body_rejected_2d_shoulder_relative(self):
        """Cross-body curl reaching across body (wx sweeps past shoulder line) is rejected in 2D."""
        # 1. Start extension (Right arm: shoulder at x=0.38, wrist at rest x=0.38, y=0.75)
        self.machine.update(
            160.0,
            timestamp_sec=0.0,
            upper_arm_angle=5.0,
            wrist_pos=(0.38, 0.75),
            shoulder_pos=(0.38, 0.25),
            baseline_upper_arm_angle=5.0,
        )

        # 2. Curl while sweeping hand across chest to left shoulder (wx reaches 0.60; rel_x drift = 0.22 > 0.12)
        for angle, wy, wx in [(120.0, 0.65, 0.44), (90.0, 0.55, 0.52), (60.0, 0.45, 0.58), (42.0, 0.35, 0.60)]:
            self.machine.update(
                angle,
                timestamp_sec=0.1,
                upper_arm_angle=6.0,
                wrist_pos=(wx, wy),
                shoulder_pos=(0.38, 0.25),
                baseline_upper_arm_angle=5.0,
            )

        # 3. Peak hold
        for _ in range(2):
            self.machine.update(
                42.0,
                timestamp_sec=0.2,
                upper_arm_angle=6.0,
                wrist_pos=(0.60, 0.35),
                shoulder_pos=(0.38, 0.25),
                baseline_upper_arm_angle=5.0,
            )

        # 4. Uncurl down back to rest
        for angle, wy, wx in [(70.0, 0.45, 0.58), (100.0, 0.55, 0.50), (130.0, 0.65, 0.42), (160.0, 0.75, 0.38)]:
            _, reps, done = self.machine.update(
                angle,
                timestamp_sec=0.3,
                upper_arm_angle=5.0,
                wrist_pos=(wx, wy),
                shoulder_pos=(0.38, 0.25),
                baseline_upper_arm_angle=5.0,
            )

        self.assertEqual(self.machine.rep_count, 0)
        self.assertFalse(done)
        self.assertEqual(self.machine.last_rep_result.quality_status, "REJECTED")
        self.assertTrue(
            any("EXCESSIVE_LATERAL_WRIST_DISPLACEMENT" in f for f in self.machine.last_rep_result.detected_faults)
        )

    def test_cross_body_rejected_3d_shoulder_relative(self):
        """Cross-body curl in 3D world space relative to shoulder is rejected."""
        # 1. Start extension (Right shoulder at 3D X = 0.20, wrist at 3D X = 0.20)
        self.machine.update(
            160.0,
            timestamp_sec=0.0,
            upper_arm_angle=5.0,
            wrist_pos=(0.38, 0.75),
            shoulder_pos=(0.38, 0.25),
            wrist_3d=(0.20, -0.40, 0.05),
            shoulder_3d_x=0.20,
            baseline_upper_arm_angle=5.0,
        )

        # 2. Curl reaching across body to X = -0.15m (drift = 0.35m > 0.18m)
        for angle, wx3d, wy in [(120.0, 0.10, 0.65), (90.0, 0.00, 0.55), (60.0, -0.10, 0.45), (42.0, -0.15, 0.38)]:
            self.machine.update(
                angle,
                timestamp_sec=0.1,
                upper_arm_angle=6.0,
                wrist_pos=(0.38, wy),
                shoulder_pos=(0.38, 0.25),
                wrist_3d=(wx3d, 0.0, 0.15),
                shoulder_3d_x=0.20,
                baseline_upper_arm_angle=5.0,
            )

        # 3. Peak hold
        for _ in range(2):
            self.machine.update(
                42.0,
                timestamp_sec=0.2,
                upper_arm_angle=6.0,
                wrist_pos=(0.38, 0.38),
                shoulder_pos=(0.38, 0.25),
                wrist_3d=(-0.15, 0.0, 0.15),
                shoulder_3d_x=0.20,
                baseline_upper_arm_angle=5.0,
            )

        # 4. Return to rest
        for angle, wx3d, wy in [(70.0, -0.10, 0.45), (100.0, 0.00, 0.55), (130.0, 0.10, 0.65), (160.0, 0.20, 0.75)]:
            _, reps, done = self.machine.update(
                angle,
                timestamp_sec=0.3,
                upper_arm_angle=5.0,
                wrist_pos=(0.38, wy),
                shoulder_pos=(0.38, 0.25),
                wrist_3d=(wx3d, -0.40, 0.05),
                shoulder_3d_x=0.20,
                baseline_upper_arm_angle=5.0,
            )

        self.assertEqual(self.machine.rep_count, 0)
        self.assertFalse(done)
        self.assertEqual(self.machine.last_rep_result.quality_status, "REJECTED")
        self.assertTrue(
            any("EXCESSIVE_LATERAL_WRIST_DISPLACEMENT" in f and "3D" in f for f in self.machine.last_rep_result.detected_faults)
        )

    def test_missing_shoulder_data_fallback_safe(self):
        """Missing shoulder data mid-rep degrades gracefully to pre-fix absolute delta without crashing or failing valid rep."""
        # 1. Start extension with shoulder present
        self.machine.update(
            160.0,
            timestamp_sec=0.0,
            upper_arm_angle=5.0,
            wrist_pos=(0.62, 0.75),
            shoulder_pos=(0.62, 0.25),
            baseline_upper_arm_angle=5.0,
        )

        # 2. Curl upwards, but shoulder is occluded mid-rep (shoulder_pos=None)
        for angle, wy in [(120.0, 0.65), (90.0, 0.55), (60.0, 0.45), (42.0, 0.35)]:
            self.machine.update(
                angle,
                timestamp_sec=0.1,
                upper_arm_angle=5.0,
                wrist_pos=(0.62, wy),
                shoulder_pos=None,  # Occluded shoulder!
                baseline_upper_arm_angle=5.0,
            )

        # 3. Peak hold (shoulder returns)
        for _ in range(2):
            self.machine.update(
                42.0,
                timestamp_sec=0.2,
                upper_arm_angle=5.0,
                wrist_pos=(0.62, 0.35),
                shoulder_pos=(0.62, 0.25),
                baseline_upper_arm_angle=5.0,
            )

        # 4. Uncurl down (shoulder None again)
        for angle, wy in [(70.0, 0.45), (100.0, 0.55), (130.0, 0.65), (160.0, 0.75)]:
            _, reps, done = self.machine.update(
                angle,
                timestamp_sec=0.3,
                upper_arm_angle=5.0,
                wrist_pos=(0.62, wy),
                shoulder_pos=None,
                baseline_upper_arm_angle=5.0,
            )

        # Rep must successfully complete valid because wrist stayed vertically aligned throughout
        self.assertEqual(self.machine.rep_count, 1)
        self.assertTrue(done)
        self.assertEqual(self.machine.last_rep_result.quality_status, "VALID")

    def test_natural_elbow_flare_with_shoulder_tracking(self):
        """Natural curl with slight outward elbow flare and continuous shoulder tracking is accepted."""
        # 1. Start extension
        self.machine.update(
            160.0,
            timestamp_sec=0.0,
            upper_arm_angle=5.0,
            wrist_pos=(0.62, 0.75),
            shoulder_pos=(0.62, 0.25),
            baseline_upper_arm_angle=5.0,
        )

        # 2. Curl with mild outward flare (wx: 0.62 -> 0.66, dx = 0.04 < 0.12)
        for angle, wy, wx in [(120.0, 0.65, 0.63), (90.0, 0.55, 0.65), (60.0, 0.45, 0.66), (42.0, 0.35, 0.66)]:
            self.machine.update(
                angle,
                timestamp_sec=0.1,
                upper_arm_angle=6.0,
                wrist_pos=(wx, wy),
                shoulder_pos=(0.62, 0.25),
                baseline_upper_arm_angle=5.0,
            )

        # 3. Peak hold
        for _ in range(2):
            self.machine.update(
                42.0,
                timestamp_sec=0.2,
                upper_arm_angle=6.0,
                wrist_pos=(0.66, 0.35),
                shoulder_pos=(0.62, 0.25),
                baseline_upper_arm_angle=5.0,
            )

        # 4. Uncurl down
        for angle, wy, wx in [(70.0, 0.45, 0.65), (100.0, 0.55, 0.64), (130.0, 0.65, 0.63), (160.0, 0.75, 0.62)]:
            _, reps, done = self.machine.update(
                angle,
                timestamp_sec=0.3,
                upper_arm_angle=5.0,
                wrist_pos=(wx, wy),
                shoulder_pos=(0.62, 0.25),
                baseline_upper_arm_angle=5.0,
            )

        self.assertEqual(self.machine.rep_count, 1)
        self.assertTrue(done)
        self.assertEqual(self.machine.last_rep_result.quality_status, "VALID")

    def test_moving_arm_to_side_rejected(self):
        """Moving arm outward/abducting to the side (elbow/wrist flare) is rejected."""
        # 1. Start extension (shoulder at 0.62, elbow at 0.62, wrist at 0.62)
        self.machine.update(
            160.0,
            timestamp_sec=0.0,
            upper_arm_angle=5.0,
            wrist_pos=(0.62, 0.75),
            shoulder_pos=(0.62, 0.25),
            elbow_pos=(0.62, 0.52),
            baseline_upper_arm_angle=5.0,
        )

        # 2. Arm flares outward to the side (elbow moves to 0.78, wrist to 0.85, upper arm angle to 40 deg)
        for angle, wy, wx, ex in [(120.0, 0.65, 0.70, 0.68), (90.0, 0.55, 0.78, 0.74), (60.0, 0.45, 0.82, 0.77), (42.0, 0.35, 0.85, 0.78)]:
            self.machine.update(
                angle,
                timestamp_sec=0.1,
                upper_arm_angle=40.0,
                wrist_pos=(wx, wy),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(ex, 0.52),
                baseline_upper_arm_angle=5.0,
            )

        # 3. Peak hold
        for _ in range(2):
            self.machine.update(
                42.0,
                timestamp_sec=0.2,
                upper_arm_angle=40.0,
                wrist_pos=(0.85, 0.35),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(0.78, 0.52),
                baseline_upper_arm_angle=5.0,
            )

        # 4. Lower down
        for angle, wy, wx, ex in [(70.0, 0.45, 0.82, 0.77), (100.0, 0.55, 0.78, 0.74), (130.0, 0.65, 0.70, 0.68), (160.0, 0.75, 0.62, 0.62)]:
            _, reps, done = self.machine.update(
                angle,
                timestamp_sec=0.3,
                upper_arm_angle=5.0,
                wrist_pos=(wx, wy),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(ex, 0.52),
                baseline_upper_arm_angle=5.0,
            )

        self.assertEqual(self.machine.rep_count, 0)
        self.assertFalse(done)
        self.assertEqual(self.machine.last_rep_result.quality_status, "REJECTED")
        faults_str = " ".join(self.machine.last_rep_result.detected_faults)
        self.assertTrue("EXCESSIVE_UPPER_ARM_SWING" in faults_str or "EXCESSIVE_ELBOW_DRIFT" in faults_str or "EXCESSIVE_LATERAL_WRIST_DISPLACEMENT" in faults_str)

    def test_moving_arm_to_side_without_baseline_still_rejected(self):
        """Moving arm to the side is rejected even when baseline_upper_arm_angle is None."""
        # 1. Start extension
        self.machine.update(
            160.0,
            timestamp_sec=0.0,
            upper_arm_angle=5.0,
            wrist_pos=(0.62, 0.75),
            shoulder_pos=(0.62, 0.25),
            elbow_pos=(0.62, 0.52),
            baseline_upper_arm_angle=None,  # No baseline provided
        )

        # 2. Lift arm outward to 55 deg (wild non-curl hoist)
        for angle, wy in [(120.0, 0.65), (90.0, 0.55), (60.0, 0.45), (42.0, 0.35)]:
            self.machine.update(
                angle,
                timestamp_sec=0.1,
                upper_arm_angle=55.0,
                wrist_pos=(0.62, wy),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(0.62, 0.52),
                baseline_upper_arm_angle=None,
            )

        # 3. Peak hold
        for _ in range(2):
            self.machine.update(
                42.0,
                timestamp_sec=0.2,
                upper_arm_angle=55.0,
                wrist_pos=(0.62, 0.35),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(0.62, 0.52),
                baseline_upper_arm_angle=None,
            )

        # 4. Lower down
        for angle, wy in [(70.0, 0.45), (100.0, 0.55), (130.0, 0.65), (160.0, 0.75)]:
            _, reps, done = self.machine.update(
                angle,
                timestamp_sec=0.3,
                upper_arm_angle=55.0,
                wrist_pos=(0.62, wy),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(0.62, 0.52),
                baseline_upper_arm_angle=None,
            )

        self.assertEqual(self.machine.rep_count, 0)
        self.assertFalse(done)
        self.assertEqual(self.machine.last_rep_result.quality_status, "REJECTED")
        self.assertTrue(any("EXCESSIVE_UPPER_ARM_SWING" in f for f in self.machine.last_rep_result.detected_faults))

    def test_shoulder_touch_rejected(self):
        """Directly tapping or touching the shoulder landmark (wrist dist < 0.07) is rejected."""
        # 1. Start extension
        self.machine.update(
            160.0,
            timestamp_sec=0.0,
            upper_arm_angle=5.0,
            wrist_pos=(0.62, 0.75),
            shoulder_pos=(0.62, 0.25),
            elbow_pos=(0.62, 0.52),
            baseline_upper_arm_angle=5.0,
        )

        # 2. Hand travels straight to shoulder landmark (wx=0.62, wy=0.27 -> dist = 0.02 < 0.07)
        for angle, wy in [(120.0, 0.60), (90.0, 0.45), (60.0, 0.35), (42.0, 0.27)]:
            self.machine.update(
                angle,
                timestamp_sec=0.1,
                upper_arm_angle=5.0,
                wrist_pos=(0.62, wy),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(0.62, 0.52),
                baseline_upper_arm_angle=5.0,
            )

        # 3. Peak hold right on shoulder
        for _ in range(2):
            self.machine.update(
                42.0,
                timestamp_sec=0.2,
                upper_arm_angle=5.0,
                wrist_pos=(0.62, 0.27),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(0.62, 0.52),
                baseline_upper_arm_angle=5.0,
            )

        # 4. Lower down
        for angle, wy in [(70.0, 0.35), (100.0, 0.45), (130.0, 0.60), (160.0, 0.75)]:
            _, reps, done = self.machine.update(
                angle,
                timestamp_sec=0.3,
                upper_arm_angle=5.0,
                wrist_pos=(0.62, wy),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(0.62, 0.52),
                baseline_upper_arm_angle=5.0,
            )

        self.assertEqual(self.machine.rep_count, 0)
        self.assertFalse(done)
        self.assertEqual(self.machine.last_rep_result.quality_status, "REJECTED")
        self.assertTrue(any("WRIST_TOO_CLOSE_TO_SHOULDER" in f for f in self.machine.last_rep_result.detected_faults))

    def test_elbow_drift_lifting_rejected(self):
        """Lifting the elbow forward/upward by > 0.09 during curl is rejected due to excessive elbow drift."""
        # 1. Start extension
        self.machine.update(
            160.0,
            timestamp_sec=0.0,
            upper_arm_angle=5.0,
            wrist_pos=(0.62, 0.75),
            shoulder_pos=(0.62, 0.25),
            elbow_pos=(0.62, 0.52),
            baseline_upper_arm_angle=5.0,
        )

        # 2. Curl while lifting elbow up (ey moves from 0.52 to 0.40 -> drift = 0.12 > 0.09)
        for angle, wy, ey in [(120.0, 0.65, 0.50), (90.0, 0.55, 0.46), (60.0, 0.45, 0.42), (42.0, 0.35, 0.40)]:
            self.machine.update(
                angle,
                timestamp_sec=0.1,
                upper_arm_angle=10.0,
                wrist_pos=(0.62, wy),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(0.62, ey),
                baseline_upper_arm_angle=5.0,
            )

        # 3. Peak hold
        for _ in range(2):
            self.machine.update(
                42.0,
                timestamp_sec=0.2,
                upper_arm_angle=10.0,
                wrist_pos=(0.62, 0.35),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(0.62, 0.40),
                baseline_upper_arm_angle=5.0,
            )

        # 4. Lower down
        for angle, wy, ey in [(70.0, 0.45, 0.42), (100.0, 0.55, 0.46), (130.0, 0.65, 0.50), (160.0, 0.75, 0.52)]:
            _, reps, done = self.machine.update(
                angle,
                timestamp_sec=0.3,
                upper_arm_angle=5.0,
                wrist_pos=(0.62, wy),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(0.62, ey),
                baseline_upper_arm_angle=5.0,
            )

        # Completed curl with elbow drift is COUNTED + BAD
        self.assertEqual(self.machine.rep_count, 1)
        self.assertTrue(done)
        self.assertIsNotNone(self.machine.last_rep_result)
        self.assertTrue(self.machine.last_rep_result.counted)
        self.assertEqual(self.machine.last_rep_result.quality, "BAD")
        self.assertTrue(any("EXCESSIVE_ELBOW_DRIFT" in f for f in self.machine.last_rep_result.quality_faults))


class TestWaveRepDetector(unittest.TestCase):
    """Regression coverage for wave-detector reset and re-arming behavior."""

    def test_no_infinite_refire_on_held_contraction(self):
        """A completed rep must not re-fire while the arm remains contracted."""
        detector = WaveRepDetector(
            peak_angle_threshold=85.0,
            rest_angle_threshold=120.0,
            min_drop_deg=15.0,
            confirm_rise_deg=10.0,
            noise_buffer=2,
            min_rep_duration_sec=0.2,
        )

        timestamps = [i * 0.033 for i in range(100)]
        angles = (
            [150.0] * 10
            + [120.0, 100.0, 80.0, 65.0, 60.0, 65.0, 80.0, 100.0, 120.0]
            + [72.0] * 81
        )

        fired_count = sum(
            detector.update(angle, timestamp)
            for timestamp, angle in zip(timestamps, angles)
        )

        self.assertEqual(fired_count, 1)
        self.assertEqual(detector.rep_count, 1)


if __name__ == "__main__":
    unittest.main()
