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


if __name__ == "__main__":
    unittest.main()
