"""Unit tests for the dual-arm BicepCurlTracker."""

import unittest

from src.exercise.curl_state_machine import CurlState, CurlThresholds
from src.exercise.curl_tracker import BicepCurlTracker, CurlTrackingResult


class TestBicepCurlTracker(unittest.TestCase):
    """Test dual-arm coordination, independent reps, and smoothed angle tracking."""

    def test_independent_dual_arm_curls(self):
        tracker = BicepCurlTracker(
            thresholds=CurlThresholds(
                extension_angle=145.0,
                curling_angle=130.0,
                contraction_angle=50.0,
                uncurling_angle=65.0,
            ),
            smoothing_alpha=1.0,  # Unsmoothed for deterministic threshold checks
        )

        # Initial state
        res0 = tracker.update(160.0, 160.0)
        self.assertIsInstance(res0, CurlTrackingResult)
        self.assertEqual(res0.left_state, CurlState.EXTENDED)
        self.assertEqual(res0.right_state, CurlState.EXTENDED)
        self.assertEqual(tracker.left_reps, 0)
        self.assertEqual(tracker.right_reps, 0)

        # Left arm curls, Right arm stays resting
        tracker.update(120.0, 160.0)
        self.assertEqual(tracker.left_state, CurlState.CURLING)
        self.assertEqual(tracker.right_state, CurlState.EXTENDED)

        tracker.update(40.0, 160.0)
        self.assertEqual(tracker.left_state, CurlState.CONTRACTED)
        self.assertEqual(tracker.right_state, CurlState.EXTENDED)

        tracker.update(80.0, 160.0)
        self.assertEqual(tracker.left_state, CurlState.UNCURLING)
        self.assertEqual(tracker.right_state, CurlState.EXTENDED)

        res_complete_left = tracker.update(155.0, 160.0)
        self.assertEqual(tracker.left_reps, 1)
        self.assertEqual(tracker.right_reps, 0)
        self.assertTrue(res_complete_left.left_rep_completed)
        self.assertFalse(res_complete_left.right_rep_completed)

        # Right arm performs a partial curl, Left arm starts 2nd curl
        tracker.update(110.0, 100.0)  # Both curling
        self.assertEqual(tracker.left_state, CurlState.CURLING)
        self.assertEqual(tracker.right_state, CurlState.CURLING)

        tracker.update(45.0, 85.0)   # Left reaches peak, Right fails peak
        self.assertEqual(tracker.left_state, CurlState.CONTRACTED)
        self.assertEqual(tracker.right_state, CurlState.CURLING)

        tracker.update(150.0, 150.0) # Both return to extension
        self.assertEqual(tracker.left_reps, 2)  # Left finished 2nd rep
        self.assertEqual(tracker.right_reps, 0) # Right partial did not count!

    def test_smoothing_integration(self):
        tracker = BicepCurlTracker(smoothing_alpha=0.5)
        res = tracker.update(100.0, 100.0)
        self.assertEqual(res.left_smoothed_angle, 100.0)

        res2 = tracker.update(50.0, 50.0)
        self.assertAlmostEqual(res2.left_smoothed_angle, 75.0, places=3)

    def test_reset(self):
        tracker = BicepCurlTracker(smoothing_alpha=1.0)
        tracker.update(40.0, 40.0)
        tracker.update(150.0, 150.0)
        self.assertEqual(tracker.left_reps, 1)
        self.assertEqual(tracker.right_reps, 1)

        tracker.reset()
        self.assertEqual(tracker.left_reps, 0)
        self.assertEqual(tracker.right_reps, 0)
        self.assertEqual(tracker.left_state, CurlState.EXTENDED)


if __name__ == "__main__":
    unittest.main()
