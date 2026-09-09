"""Unit tests for the dual-arm BicepCurlTracker."""

import unittest

from src.exercise.curl_state_machine import CurlState, CurlThresholds
from src.exercise.curl_tracker import BicepCurlTracker, CurlTrackingResult


class TestBicepCurlTracker(unittest.TestCase):
    """Test dual-arm coordination, independent reps, and smoothed angle tracking."""

    def test_independent_dual_arm_curls(self):
        tracker = BicepCurlTracker(
            thresholds=CurlThresholds(
                extension_angle=140.0,
                curling_angle=125.0,
                contraction_angle=50.0,
                uncurling_angle=65.0,
                min_rep_frames=2,
                min_contraction_frames=2,
            ),
            smoothing_alpha=1.0,  # Unsmoothed for deterministic threshold checks
        )

        # 1. Initial confirmed extension baseline
        res0 = tracker.update(155.0, 155.0)
        self.assertIsInstance(res0, CurlTrackingResult)
        self.assertEqual(res0.left_state, CurlState.EXTENDED)
        self.assertEqual(res0.right_state, CurlState.EXTENDED)
        self.assertEqual(tracker.left_reps, 0)
        self.assertEqual(tracker.right_reps, 0)

        # 2. Left arm curls, Right arm stays resting
        tracker.update(115.0, 155.0)
        self.assertEqual(tracker.left_state, CurlState.CURLING)
        self.assertEqual(tracker.right_state, CurlState.EXTENDED)

        tracker.update(40.0, 155.0)   # Frame 1 in contraction
        tracker.update(40.0, 155.0)   # Frame 2 in contraction -> reaches CONTRACTED
        self.assertEqual(tracker.left_state, CurlState.CONTRACTED)
        self.assertEqual(tracker.right_state, CurlState.EXTENDED)

        tracker.update(80.0, 155.0)
        self.assertEqual(tracker.left_state, CurlState.UNCURLING)
        self.assertEqual(tracker.right_state, CurlState.EXTENDED)

        res_complete_left = tracker.update(150.0, 155.0)
        self.assertEqual(tracker.left_reps, 1)
        self.assertEqual(tracker.right_reps, 0)
        self.assertTrue(res_complete_left.left_rep_completed)
        self.assertFalse(res_complete_left.right_rep_completed)

        # 3. Right arm performs a partial curl, Left arm performs 2nd curl
        tracker.update(110.0, 100.0)  # Both curling
        self.assertEqual(tracker.left_state, CurlState.CURLING)
        self.assertEqual(tracker.right_state, CurlState.CURLING)

        tracker.update(42.0, 85.0)    # Left in peak (frame 1), Right fails peak
        tracker.update(40.0, 85.0)    # Left in peak (frame 2)
        self.assertEqual(tracker.left_state, CurlState.CONTRACTED)
        self.assertEqual(tracker.right_state, CurlState.CURLING)

        tracker.update(85.0, 110.0)
        tracker.update(150.0, 150.0)  # Both return to extension
        self.assertEqual(tracker.left_reps, 2)  # Left finished 2nd rep
        self.assertEqual(tracker.right_reps, 0) # Right partial did not count!

    def test_alternating_independent_curls(self):
        """Scenario 14: Left and Right arms curling alternately without crosstalk."""
        tracker = BicepCurlTracker(
            thresholds=CurlThresholds(
                extension_angle=140.0,
                curling_angle=125.0,
                contraction_angle=50.0,
                uncurling_angle=65.0,
                min_rep_frames=3,
                min_contraction_frames=2,
            ),
            smoothing_alpha=1.0,
        )

        # Initial baseline
        tracker.update(155.0, 155.0)

        # 1. Left curls, Right rests
        for l_a in [115.0, 40.0, 40.0, 80.0, 150.0]:
            tracker.update(l_a, 155.0)
        self.assertEqual(tracker.left_reps, 1)
        self.assertEqual(tracker.right_reps, 0)

        # 2. Right curls, Left rests
        for r_a in [115.0, 40.0, 40.0, 80.0, 150.0]:
            tracker.update(155.0, r_a)
        self.assertEqual(tracker.left_reps, 1)
        self.assertEqual(tracker.right_reps, 1)

    def test_smoothing_integration(self):
        tracker = BicepCurlTracker(smoothing_alpha=0.5)
        res = tracker.update(100.0, 100.0)
        self.assertEqual(res.left_smoothed_angle, 100.0)

        res2 = tracker.update(50.0, 50.0)
        self.assertAlmostEqual(res2.left_smoothed_angle, 75.0, places=3)

    def test_reset(self):
        tracker = BicepCurlTracker(
            thresholds=CurlThresholds(min_rep_frames=1, min_contraction_frames=1),
            smoothing_alpha=1.0,
        )
        # Execute 1 full curl
        for a in [155.0, 110.0, 40.0, 80.0, 150.0]:
            tracker.update(a, a)
        self.assertEqual(tracker.left_reps, 1)
        self.assertEqual(tracker.right_reps, 1)

        tracker.reset()
        self.assertEqual(tracker.left_reps, 0)
        self.assertEqual(tracker.right_reps, 0)
        self.assertEqual(tracker.left_state, CurlState.EXTENDED)


    def test_detector_vs_smoothed_rep_counting_disagreement(self):
        """Verify detector path catches a fast sharp peak that the smoothed path misses."""
        from src.exercise.curl_state_machine import CurlStateMachine

        thresholds = CurlThresholds(
            extension_angle=140.0,
            curling_angle=125.0,
            contraction_angle=50.0,
            uncurling_angle=65.0,
            min_contraction_frames=1,
            min_rep_frames=2,
        )

        # Tracker using default smoothing (alpha=0.65, median_window=3)
        tracker = BicepCurlTracker(thresholds=thresholds, smoothing_alpha=0.65, median_window=3)
        # Standalone state machine receiving smoothed angles directly
        sm_smoothed_only = CurlStateMachine(thresholds=thresholds)

        # Fast curl trajectory with sharp 1-frame contraction peak at 42.0 deg
        angles = [155.0, 155.0, 155.0, 120.0, 80.0, 42.0, 75.0, 120.0, 150.0, 155.0]

        for i, a in enumerate(angles):
            t_sec = i * 0.1
            res = tracker.update(a, a, timestamp_sec=t_sec)
            sm_smoothed_only.update(res.left_smoothed_angle, timestamp_sec=t_sec)

        # The smoothed path never dropped below 50 deg (smoothed minimum ~77.9 deg)
        # so the smoothed-only state machine missed the rep:
        self.assertEqual(sm_smoothed_only.rep_count, 0)
        self.assertNotEqual(sm_smoothed_only.state, CurlState.EXTENDED)

        # The detector path captured the contraction peak (minimum ~46.2 deg <= 50 deg)
        # and correctly completed and counted the rep:
        self.assertEqual(tracker.left_reps, 1)
        self.assertEqual(tracker.right_reps, 1)
        self.assertEqual(tracker.left_state, CurlState.EXTENDED)


if __name__ == "__main__":
    unittest.main()
