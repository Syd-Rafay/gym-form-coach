"""Unit and integration tests for SessionManager and WorkoutSession lifecycle."""

import unittest

from src.exercise.config import CurlGripVariation, ExerciseConfig
from src.exercise.curl_state_machine import CurlThresholds
from src.exercise.curl_tracker import BicepCurlTracker
from src.geometry.metrics import SquatObservationMetrics
from src.session.models import SessionState, WorkoutSession
from src.session.session_manager import SessionManager
from src.pose.landmarks import PoseResult
from src.setup.setup_checker import SetupChecker, SetupTargetLayout
from tests.test_setup_checker import create_mock_pose


class TestSessionManager(unittest.TestCase):
    """Test full session state transitions, rep accumulation, and target completion."""

    def setUp(self):
        self.config = ExerciseConfig(
            selected_variation=CurlGripVariation.NEUTRAL,
            target_reps=2,
            thresholds=CurlThresholds(
                extension_angle=140.0,
                curling_angle=125.0,
                contraction_angle=50.0,
                uncurling_angle=65.0,
                min_rep_frames=2,
                min_contraction_frames=1,
                min_rep_duration_sec=0.0,  # Disable timing gate; these tests verify session lifecycle, not timing
            ),
        )
        self.setup_checker = SetupChecker(
            layout=SetupTargetLayout(required_ready_frames=3),
            min_visibility=0.5,
        )
        self.tracker = BicepCurlTracker(
            thresholds=self.config.thresholds,
            smoothing_alpha=1.0,  # Unsmoothed for deterministic tests
        )
        self.mgr = SessionManager(
            config=self.config,
            setup_checker=self.setup_checker,
            tracker=self.tracker,
            require_side_calibration=False,
        )
        self.aligned_pose = create_mock_pose()
        self.extended_metrics = SquatObservationMetrics(
            left_elbow=155.0, right_elbow=155.0, torso=5.0
        )

    def test_initial_state_is_setup(self):
        self.assertEqual(self.mgr.state, SessionState.SETUP)
        self.assertEqual(self.mgr.session.target_reps, 2)
        self.assertEqual(self.mgr.session.completed_reps, 0)

    def test_setup_to_ready_transition(self):
        # Frame 1 & 2: Still in SETUP
        self.mgr.update(self.aligned_pose, self.extended_metrics, timestamp_sec=0.1)
        self.mgr.update(self.aligned_pose, self.extended_metrics, timestamp_sec=0.2)
        self.assertEqual(self.mgr.state, SessionState.SETUP)

        # Frame 3: Confirmed ready -> transitions to READY
        self.mgr.update(self.aligned_pose, self.extended_metrics, timestamp_sec=0.3)
        self.assertEqual(self.mgr.state, SessionState.READY)

    def test_setup_movement_does_not_count_reps(self):
        """Moving arm while in SETUP mode must NEVER register reps."""
        curling_metrics = SquatObservationMetrics(
            left_elbow=40.0, right_elbow=40.0, torso=5.0
        )
        for t in [0.1, 0.2, 0.3, 0.4]:
            self.mgr.update(self.aligned_pose, curling_metrics, timestamp_sec=t)

        self.assertEqual(self.mgr.session.completed_reps, 0)
        self.assertEqual(self.mgr.state, SessionState.SETUP)

    def test_ready_to_active_transition(self):
        # 1. Establish READY state
        for t in [0.1, 0.2, 0.3]:
            self.mgr.update(self.aligned_pose, self.extended_metrics, timestamp_sec=t)
        self.assertEqual(self.mgr.state, SessionState.READY)

        # 2. User begins curling movement (< 125 deg)
        flex_metrics = SquatObservationMetrics(
            left_elbow=115.0, right_elbow=155.0, torso=5.0
        )
        self.mgr.update(self.aligned_pose, flex_metrics, timestamp_sec=0.4)
        self.assertEqual(self.mgr.state, SessionState.ACTIVE)

    def test_active_reps_and_target_completion(self):
        """One simultaneous bilateral curl counts as one completed rep pair."""
        # 1. Directly start active set
        self.mgr.set_target_reps(1)
        self.mgr.start_active_set(timestamp_sec=1.0)
        self.assertEqual(self.mgr.state, SessionState.ACTIVE)

        # 2. Execute Rep 1 (Both Arms: 155 -> 115 -> 40 -> 80 -> 150)
        rep1_angles = [155.0, 115.0, 40.0, 80.0, 150.0]
        for idx, a in enumerate(rep1_angles):
            m = SquatObservationMetrics(left_elbow=a, right_elbow=a)
            self.mgr.update(self.aligned_pose, m, timestamp_sec=1.0 + (idx * 0.1))

        self.assertEqual(self.mgr.session.left_reps, 1)
        self.assertEqual(self.mgr.session.right_reps, 1)
        self.assertEqual(self.mgr.session.completed_reps, 1)
        self.assertEqual(self.mgr.session.remaining_reps, 0)
        self.assertTrue(self.mgr.session.is_completed)
        self.assertEqual(self.mgr.state, SessionState.COMPLETE)
        self.assertEqual(len(self.mgr.session.reps), 2)  # 1 left + 1 right

    def test_session_reset(self):
        self.mgr.start_active_set(timestamp_sec=1.0)
        # Execute 1 simultaneous bilateral rep pair.
        for idx, a in enumerate([155.0, 115.0, 40.0, 80.0, 150.0]):
            m = SquatObservationMetrics(left_elbow=a, right_elbow=a)
            self.mgr.update(self.aligned_pose, m, timestamp_sec=1.5 + idx * 0.1)
        self.assertEqual(self.mgr.session.completed_reps, 1)

        # Reset
        self.mgr.reset()
        self.assertEqual(self.mgr.state, SessionState.SETUP)
        self.assertEqual(self.mgr.session.completed_reps, 0)
        self.assertEqual(len(self.mgr.session.reps), 0)

    def test_variation_and_target_reps_configuration(self):
        self.mgr.select_variation(CurlGripVariation.PRONATED)
        self.assertEqual(self.mgr.config.selected_variation, CurlGripVariation.PRONATED)

        self.mgr.set_target_reps(15)
        self.assertEqual(self.mgr.session.target_reps, 15)

        with self.assertRaises(ValueError):
            self.mgr.set_target_reps(0)

    def test_default_counting_mode_is_simultaneous_pairs(self):
        """Verify simultaneous bilateral curls count as pairs by default."""
        from src.session.models import RepCountingMode
        self.assertEqual(self.mgr.session.counting_mode, RepCountingMode.SIMULTANEOUS_PAIRS)
        self.mgr.session.left_reps = 3
        self.mgr.session.right_reps = 1
        self.assertEqual(self.mgr.session.completed_reps, 1)

        # Override to MAX_EITHER
        self.mgr.set_counting_mode(RepCountingMode.MAX_EITHER)
        self.assertEqual(self.mgr.session.completed_reps, 3)

    def test_soft_start_with_valid_posture_transitions_to_ready(self):
        """soft_start() with valid posture goes directly to READY, resets counters and rep records."""
        # 1. Complete an active set
        self.mgr.start_active_set(timestamp_sec=1.0)
        for a in [155.0, 115.0, 40.0, 80.0, 150.0]:
            m = SquatObservationMetrics(left_elbow=a, right_elbow=a)
            self.mgr.update(self.aligned_pose, m, timestamp_sec=1.5)
        for a in [115.0, 40.0, 80.0, 150.0]:
            m = SquatObservationMetrics(left_elbow=a, right_elbow=a)
            self.mgr.update(self.aligned_pose, m, timestamp_sec=2.5)

        self.assertEqual(self.mgr.state, SessionState.COMPLETE)
        self.assertEqual(self.mgr.session.completed_reps, 2)
        self.assertGreater(len(self.mgr.session.reps), 0)

        # 2. Trigger soft_start with aligned pose
        self.mgr.soft_start(self.aligned_pose, self.extended_metrics, timestamp_sec=3.0)

        self.assertEqual(self.mgr.state, SessionState.READY)
        self.assertEqual(self.mgr.session.completed_reps, 0)
        self.assertEqual(self.mgr.session.left_reps, 0)
        self.assertEqual(self.mgr.session.right_reps, 0)
        self.assertEqual(len(self.mgr.session.reps), 0)
        self.assertEqual(self.mgr.session.elapsed_time, 0.0)
        self.assertIsNotNone(self.mgr.session.baseline)
        # Ensure setup_checker readiness counter is cleanly reset (no drift across sets)
        self.assertEqual(self.mgr.setup_checker.consecutive_ready_frames, 0)

    def test_soft_start_with_invalid_posture_falls_back_to_setup(self):
        """soft_start() with degraded / invalid posture falls back to SETUP."""
        self.mgr.start_active_set(timestamp_sec=1.0)
        self.mgr.session.state = SessionState.COMPLETE

        # Trigger soft_start with None pose (missing landmarks / dropout)
        self.mgr.soft_start(None, None, timestamp_sec=2.0)

        self.assertEqual(self.mgr.state, SessionState.SETUP)
        self.assertEqual(self.mgr.session.completed_reps, 0)
        self.assertEqual(self.mgr.setup_checker.consecutive_ready_frames, 0)

    def test_soft_start_preserves_side_baseline(self):
        """soft_start() preserves existing side_baseline across multiple sets."""
        from src.session.models import SideCalibrationBaseline
        baseline = SideCalibrationBaseline(
            sagittal_torso_angle=4.2,
            profile_direction="left",
            is_calibrated=True,
            timestamp_sec=1.0,
        )
        self.mgr.side_baseline = baseline
        self.mgr.session.side_baseline = baseline
        self.mgr.session.state = SessionState.COMPLETE

        # Trigger soft_start
        self.mgr.soft_start(self.aligned_pose, self.extended_metrics, timestamp_sec=5.0)

        self.assertEqual(self.mgr.state, SessionState.READY)
        self.assertEqual(self.mgr.side_baseline, baseline)
        self.assertEqual(self.mgr.session.side_baseline, baseline)

    def test_auto_advance_from_side_calibration_to_setup(self):
        """After side calibration completes, turning to face front auto-advances to SETUP without keypress."""
        from tests.test_side_calibration import make_side_pose
        manager = SessionManager(front_transition_hold_sec=0.2)
        side_pose = make_side_pose(orientation="left", torso_tilt_dx=0.0)
        front_pose = make_side_pose(orientation="front", sh_w=0.24, hip_w=0.18)

        # 1. SIDE_CALIBRATION
        for t in [0.0, 0.4, 0.8, 1.2, 1.6]:
            manager.update(side_pose, None, timestamp_sec=t)
        self.assertEqual(manager.state, SessionState.TRANSITION_TO_FRONT)

        # 2. Turn to face camera (TRANSITION_TO_FRONT -> SETUP)
        for t in [2.0, 2.3, 2.6]:
            manager.update(front_pose, None, timestamp_sec=t)
        self.assertEqual(manager.state, SessionState.SETUP)


class TestSquatSessionLifecycle(unittest.TestCase):
    """Integration tests for SquatTracker wired into SessionManager."""

    def setUp(self):
        from src.exercise.config import PhaseBoundaryAngles, build_squat_config
        from src.exercise.squat_state_machine import SquatDepthValidityRule, SquatThresholds
        from src.exercise.squat_tracker import SquatTracker

        self.thresholds = SquatThresholds(
            phase_boundary_angles=PhaseBoundaryAngles(
                rest=160.0,
                entering_movement=140.0,
                peak=85.0,
                leaving_peak=100.0,
            ),
            min_rep_frames=2,
            min_contraction_frames=1,
            min_rep_duration_sec=0.0,
            validity_rule=SquatDepthValidityRule(),
        )
        self.config = build_squat_config(target_reps=3)
        self.config.thresholds = self.thresholds
        self.setup_checker = SetupChecker(
            layout=SetupTargetLayout(required_ready_frames=1),
            min_visibility=0.5,
        )
        self.tracker = SquatTracker(
            config=self.config,
            thresholds=self.thresholds,
            smoothing_alpha=1.0,  # Deterministic test mode
        )
        self.mgr = SessionManager(
            config=self.config,
            setup_checker=self.setup_checker,
            tracker=self.tracker,
            require_side_calibration=False,
        )

    def _make_squat_pose(self, hip_y: float = 0.40, knee_y: float = 0.65, ankle_y: float = 0.90) -> PoseResult:
        from src.pose.landmarks import Landmark
        landmarks = [
            Landmark(id=11, name="LEFT_SHOULDER", x=0.40, y=0.20, z=0.0, visibility=0.9),
            Landmark(id=12, name="RIGHT_SHOULDER", x=0.60, y=0.20, z=0.0, visibility=0.9),
            Landmark(id=13, name="LEFT_ELBOW", x=0.38, y=0.35, z=0.0, visibility=0.9),
            Landmark(id=14, name="RIGHT_ELBOW", x=0.62, y=0.35, z=0.0, visibility=0.9),
            Landmark(id=15, name="LEFT_WRIST", x=0.38, y=0.50, z=0.0, visibility=0.9),
            Landmark(id=16, name="RIGHT_WRIST", x=0.62, y=0.50, z=0.0, visibility=0.9),
            Landmark(id=23, name="LEFT_HIP", x=0.45, y=hip_y, z=0.0, visibility=0.9),
            Landmark(id=24, name="RIGHT_HIP", x=0.55, y=hip_y, z=0.0, visibility=0.9),
            Landmark(id=25, name="LEFT_KNEE", x=0.45, y=knee_y, z=0.0, visibility=0.9),
            Landmark(id=26, name="RIGHT_KNEE", x=0.55, y=knee_y, z=0.0, visibility=0.9),
            Landmark(id=27, name="LEFT_ANKLE", x=0.45, y=ankle_y, z=0.0, visibility=0.9),
            Landmark(id=28, name="RIGHT_ANKLE", x=0.55, y=ankle_y, z=0.0, visibility=0.9),
        ]
        return PoseResult(has_pose=True, landmarks=landmarks)

    def test_session_manager_initializes_squat_tracker(self):
        from src.exercise.squat_tracker import SquatTracker
        mgr = SessionManager(
            config=self.config,
            setup_checker=self.setup_checker,
            tracker=None,
            require_side_calibration=False,
        )
        self.assertIsInstance(mgr.tracker, SquatTracker)
        self.assertIs(mgr.tracker.config, self.config)
        self.assertIs(mgr.tracker.thresholds, self.thresholds)

    def test_session_manager_squat_ready_auto_transition(self):
        self.mgr.session.state = SessionState.READY
        pose = self._make_squat_pose()
        # Entering movement threshold is 140.0; knee angle 135.0 triggers descent movement
        descending_metrics = SquatObservationMetrics(left_knee=135.0, right_knee=135.0, torso=5.0)
        self.mgr.update(pose, descending_metrics, timestamp_sec=1.0)
        self.assertEqual(self.mgr.state, SessionState.ACTIVE)

    def test_session_manager_squat_asymmetric_knee_does_not_prematurely_transition_ready(self):
        from src.exercise.squat_state_machine import SquatState
        self.mgr.session.state = SessionState.READY
        pose = self._make_squat_pose()

        # Frame 1: Standing in READY (165 deg)
        standing_metrics = SquatObservationMetrics(left_knee=165.0, right_knee=165.0, torso=5.0)
        self.mgr.update(pose, standing_metrics, timestamp_sec=0.5)
        self.assertEqual(self.mgr.state, SessionState.READY)
        self.assertEqual(self.mgr.tracker.state, SquatState.STANDING)

        # Frame 2: Asymmetric knees: Left 130.0 (<140), Right 155.0 (>140), Mean = 142.5 (>140)
        asymmetric_metrics = SquatObservationMetrics(left_knee=130.0, right_knee=155.0, torso=5.0)
        self.mgr.update(pose, asymmetric_metrics, timestamp_sec=1.0)
        # Should NOT prematurely transition to ACTIVE while mean angle is above threshold
        self.assertEqual(self.mgr.state, SessionState.READY)
        self.assertEqual(self.mgr.tracker.state, SquatState.STANDING)

        # Frame 3: Both knees descend such that mean is below 140 (Left 125.0, Right 135.0, Mean 130.0)
        descending_metrics = SquatObservationMetrics(left_knee=125.0, right_knee=135.0, torso=5.0)
        self.mgr.update(pose, descending_metrics, timestamp_sec=1.1)
        # Consistent transition to ACTIVE when reduced mean angle crosses entering_movement threshold
        self.assertEqual(self.mgr.state, SessionState.ACTIVE)

    def test_session_manager_tracks_bilateral_squat_reps(self):
        from src.exercise.squat_state_machine import SquatState
        self.mgr.start_active_set(timestamp_sec=0.0)
        self.assertEqual(self.mgr.state, SessionState.ACTIVE)
        self.assertEqual(self.mgr.session.completed_reps, 0)
        self.assertEqual(self.mgr.session.left_reps, 0)
        self.assertEqual(self.mgr.session.right_reps, 0)

        # Full clean squat repetition trajectory
        frames = [
            (170.0, 0.0, 0.40, 0.65, 0.90, 170.0, 5.0),
            (165.0, 0.2, 0.42, 0.66, 0.90, 165.0, 5.0),
            (130.0, 0.4, 0.50, 0.68, 0.90, 130.0, 6.0),
            (100.0, 0.6, 0.60, 0.69, 0.90, 100.0, 6.0),
            (80.0, 0.8, 0.65, 0.70, 0.90, 80.0, 7.0),
            (80.0, 1.0, 0.65, 0.70, 0.90, 80.0, 7.0),
            (105.0, 1.2, 0.55, 0.68, 0.90, 105.0, 6.0),
            (135.0, 1.4, 0.48, 0.66, 0.90, 135.0, 5.5),
            (165.0, 1.6, 0.40, 0.65, 0.90, 165.0, 5.0),
        ]

        for k_angle, t, hip_y, knee_y, ankle_y, h_angle, torso in frames:
            pose = self._make_squat_pose(hip_y, knee_y, ankle_y)
            metrics = SquatObservationMetrics(
                left_knee=k_angle,
                right_knee=k_angle,
                left_hip=h_angle,
                right_hip=h_angle,
                torso=torso,
            )
            self.mgr.update(pose, metrics, timestamp_sec=t)

        self.assertEqual(self.mgr.tracker.state, SquatState.STANDING)
        self.assertEqual(self.mgr.session.completed_reps, 1)
        self.assertEqual(len(self.mgr.session.reps), 1)
        self.assertEqual(self.mgr.session.left_reps, 0)
        self.assertEqual(self.mgr.session.right_reps, 0)

        rep = self.mgr.session.reps[0]
        self.assertEqual(rep.rep_number, 1)
        self.assertEqual(rep.arm, "bilateral")
        self.assertEqual(rep.quality_status, "VALID")
        self.assertTrue(rep.counted)

        feedback = self.mgr.session.latest_post_rep_feedback
        self.assertIsNotNone(feedback)
        self.assertEqual(feedback.rep_number, 1)
        self.assertEqual(feedback.arm, "bilateral")
        self.assertEqual(feedback.quality, "GOOD")

    def test_session_manager_squat_invalid_frame_discards_rep(self):
        from src.exercise.squat_state_machine import SquatState
        self.mgr.start_active_set(timestamp_sec=0.0)
        pose_stand = self._make_squat_pose(hip_y=0.40)
        metrics_stand = SquatObservationMetrics(left_knee=170.0, right_knee=170.0, torso=5.0)
        self.mgr.update(pose_stand, metrics_stand, timestamp_sec=0.1)

        pose_desc = self._make_squat_pose(hip_y=0.50)
        metrics_desc = SquatObservationMetrics(left_knee=130.0, right_knee=130.0, torso=5.0)
        self.mgr.update(pose_desc, metrics_desc, timestamp_sec=0.2)
        self.assertEqual(self.mgr.tracker.state, SquatState.DESCENDING)

        # Trigger hard invalid frames to reach invalid_frames_threshold
        for t in range(1, self.mgr.invalid_frames_threshold + 2):
            self.mgr.update(None, None, timestamp_sec=1.0 + t * 0.1)

        self.assertEqual(self.mgr.state, SessionState.TEMPORARILY_INVALID)
        # Verify rep in progress was discarded back to STANDING
        self.assertEqual(self.mgr.tracker.state, SquatState.STANDING)


if __name__ == "__main__":
    unittest.main()
