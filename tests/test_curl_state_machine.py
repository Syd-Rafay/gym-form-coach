"""Unit tests for the single-arm Bicep Curl State Machine."""

import unittest

from src.exercise.curl_state_machine import (
    CurlState,
    CurlStateMachine,
    CurlThresholds,
)


class TestCurlStateMachine(unittest.TestCase):
    """Test state transitions, repetition counting, hysteresis, and edge cases."""

    def setUp(self):
        self.thresholds = CurlThresholds(
            extension_angle=145.0,
            curling_angle=130.0,
            contraction_angle=50.0,
            uncurling_angle=65.0,
        )
        self.sm = CurlStateMachine(thresholds=self.thresholds)

    def test_invalid_threshold_hierarchy(self):
        with self.assertRaises(ValueError):
            # contraction >= uncurling
            CurlThresholds(
                contraction_angle=70.0,
                uncurling_angle=65.0,
                curling_angle=130.0,
                extension_angle=145.0,
            )

    def test_1_no_movement(self):
        """Stationary arm in extension should stay in EXTENDED with 0 reps."""
        for _ in range(20):
            state, reps, rep_done = self.sm.update(160.0)
            self.assertEqual(state, CurlState.EXTENDED)
            self.assertEqual(reps, 0)
            self.assertFalse(rep_done)

    def test_2_single_complete_curl(self):
        """Full movement cycle should progress through all states and increment reps exactly once."""
        # 1. Starting Extended
        state, reps, _ = self.sm.update(160.0)
        self.assertEqual(state, CurlState.EXTENDED)
        self.assertEqual(reps, 0)

        # 2. Start Curling (< 130.0)
        state, reps, _ = self.sm.update(120.0)
        self.assertEqual(state, CurlState.CURLING)
        self.assertEqual(reps, 0)

        # 3. Peak Contraction (<= 50.0)
        state, reps, _ = self.sm.update(40.0)
        self.assertEqual(state, CurlState.CONTRACTED)
        self.assertEqual(reps, 0)

        # 4. Start Uncurling (> 65.0)
        state, reps, _ = self.sm.update(85.0)
        self.assertEqual(state, CurlState.UNCURLING)
        self.assertEqual(reps, 0)

        # 5. Return to Extension (>= 145.0) -> Rep Count Increments!
        state, reps, rep_done = self.sm.update(155.0)
        self.assertEqual(state, CurlState.EXTENDED)
        self.assertEqual(reps, 1)
        self.assertTrue(rep_done)

    def test_3_multiple_complete_curls(self):
        """Execute 3 full consecutive curls and verify count is exactly 3."""
        curl_sequence = [
            # Curl 1
            160.0, 120.0, 90.0, 45.0, 70.0, 110.0, 150.0,
            # Curl 2
            125.0, 80.0, 40.0, 75.0, 120.0, 160.0,
            # Curl 3
            115.0, 50.0, 80.0, 155.0,
        ]

        for angle in curl_sequence:
            self.sm.update(angle)

        self.assertEqual(self.sm.rep_count, 3)
        self.assertEqual(self.sm.state, CurlState.EXTENDED)

    def test_4_partial_curl_no_count(self):
        """A partial curl that returns without reaching peak contraction should NOT count."""
        # Extended -> Curling
        self.sm.update(160.0)
        self.sm.update(120.0)
        self.assertEqual(self.sm.state, CurlState.CURLING)

        # Reaches only 75 deg (fails to reach <= 50 deg), then returns to extension
        self.sm.update(75.0)
        self.assertEqual(self.sm.state, CurlState.CURLING)

        state, reps, rep_done = self.sm.update(150.0)
        self.assertEqual(state, CurlState.EXTENDED)
        self.assertEqual(reps, 0)
        self.assertFalse(rep_done)

    def test_5_boundary_noise_hysteresis(self):
        """Oscillating around the curling threshold should not create false transitions or reps."""
        self.sm.update(160.0)

        # Jitter around curling threshold 130.0 (131.0 <-> 129.0)
        for _ in range(10):
            self.sm.update(129.0)
            self.assertEqual(self.sm.state, CurlState.CURLING)
            self.sm.update(131.0)
            # Stays in CURLING because extension threshold is 145.0 (hysteresis)
            self.assertEqual(self.sm.state, CurlState.CURLING)

        self.assertEqual(self.sm.rep_count, 0)

    def test_6_fast_motion_single_frame_jumps(self):
        """Sudden frame jumps should still transition validly."""
        # Jump from extended directly to contraction
        state, reps, _ = self.sm.update(35.0)
        self.assertEqual(state, CurlState.CONTRACTED)
        self.assertEqual(reps, 0)

        # Jump from contraction directly to extension
        state, reps, rep_done = self.sm.update(165.0)
        self.assertEqual(state, CurlState.EXTENDED)
        self.assertEqual(reps, 1)
        self.assertTrue(rep_done)

    def test_7_missing_none_angle_values(self):
        """Missing or None angles should preserve current state without false counts."""
        self.sm.update(160.0)
        self.sm.update(120.0)
        self.assertEqual(self.sm.state, CurlState.CURLING)

        # 5 frames of None
        for _ in range(5):
            state, reps, rep_done = self.sm.update(None)
            self.assertEqual(state, CurlState.CURLING)
            self.assertEqual(reps, 0)
            self.assertFalse(rep_done)

        # Resume curl
        self.sm.update(45.0)
        self.assertEqual(self.sm.state, CurlState.CONTRACTED)

        self.sm.update(None)
        self.assertEqual(self.sm.state, CurlState.CONTRACTED)

        self.sm.update(155.0)
        self.assertEqual(self.sm.state, CurlState.EXTENDED)
        self.assertEqual(self.sm.rep_count, 1)


if __name__ == "__main__":
    unittest.main()
