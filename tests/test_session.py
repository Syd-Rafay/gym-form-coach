"""Unit and integration tests for SessionManager and WorkoutSession lifecycle."""

import unittest

from src.exercise.config import CurlGripVariation, ExerciseConfig
from src.exercise.curl_state_machine import CurlThresholds
from src.exercise.curl_tracker import BicepCurlTracker
from src.geometry.metrics import SquatObservationMetrics
from src.session.models import SessionState, WorkoutSession
from src.session.session_manager import SessionManager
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
        """Complete 2 full reps bilateral and verify transition to COMPLETE."""
        # 1. Directly start active set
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
        self.assertEqual(self.mgr.session.remaining_reps, 1)
        self.assertEqual(self.mgr.state, SessionState.ACTIVE)

        # 3. Execute Rep 2 (Both Arms: 115 -> 40 -> 80 -> 150)
        rep2_angles = [115.0, 40.0, 80.0, 150.0]
        for idx, a in enumerate(rep2_angles):
            m = SquatObservationMetrics(left_elbow=a, right_elbow=a)
            self.mgr.update(self.aligned_pose, m, timestamp_sec=2.0 + (idx * 0.1))

        # Reached target (2 reps) -> COMPLETE!
        self.assertEqual(self.mgr.session.left_reps, 2)
        self.assertEqual(self.mgr.session.right_reps, 2)
        self.assertEqual(self.mgr.session.completed_reps, 2)
        self.assertEqual(self.mgr.session.remaining_reps, 0)
        self.assertTrue(self.mgr.session.is_completed)
        self.assertEqual(self.mgr.state, SessionState.COMPLETE)
        self.assertEqual(len(self.mgr.session.reps), 4)  # 2 left + 2 right

    def test_session_reset(self):
        self.mgr.start_active_set(timestamp_sec=1.0)
        # Execute 1 rep bilateral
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
        """Verify SessionManager defaults to SIMULTANEOUS_PAIRS."""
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


if __name__ == "__main__":
    unittest.main()

