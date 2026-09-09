"""Unit tests for the single-arm Bicep Curl State Machine.

Includes specific regression tests for resting position false-positives
and comprehensive realistic temporal movement scenarios.
"""

import unittest

from src.exercise.curl_state_machine import (
    CurlState,
    CurlStateMachine,
    CurlThresholds,
)


class TestCurlStateMachine(unittest.TestCase):
    """Comprehensive tests for BicepCurlStateMachine under realistic temporal conditions."""

    def setUp(self):
        self.thresholds = CurlThresholds(
            extension_angle=140.0,
            curling_angle=125.0,
            contraction_angle=50.0,
            uncurling_angle=65.0,
            min_rep_frames=4,
            min_contraction_frames=2,
            max_missing_frames=15,
        )
        self.sm = CurlStateMachine(thresholds=self.thresholds)

    def test_invalid_threshold_hierarchy_and_timing(self):
        with self.assertRaises(ValueError):
            # contraction >= uncurling
            CurlThresholds(
                contraction_angle=70.0,
                uncurling_angle=65.0,
                curling_angle=125.0,
                extension_angle=140.0,
            )
        with self.assertRaises(ValueError):
            CurlThresholds(min_rep_frames=0)
        with self.assertRaises(ValueError):
            CurlThresholds(min_contraction_frames=0)
        with self.assertRaises(ValueError):
            CurlThresholds(max_missing_frames=0)

    # -------------------------------------------------------------------------
    # SPECIFIC REGRESSION TESTS: PREVENTING FALSE POSITIVES ON RETURN TO REST
    # -------------------------------------------------------------------------

    def test_regression_01_normal_rest_produces_zero_reps(self):
        """Arm held steadily at rest produces 0 reps."""
        for _ in range(30):
            state, reps, rep_done = self.sm.update(155.0)
            self.assertEqual(state, CurlState.EXTENDED)
            self.assertEqual(reps, 0)
            self.assertFalse(rep_done)

    def test_regression_02_casual_arm_movement_while_extended(self):
        """Casual arm shifts near resting position (155 -> 130 -> 150) must NOT count a rep."""
        angles = [155.0, 150.0, 142.0, 135.0, 130.0, 135.0, 145.0, 155.0]
        for a in angles:
            state, reps, rep_done = self.sm.update(a)
            self.assertEqual(reps, 0)
            self.assertFalse(rep_done)
        self.assertEqual(self.sm.state, CurlState.EXTENDED)

    def test_regression_03_arm_starting_bent_then_lowered_to_rest(self):
        """Arm starting in bent position (e.g. 45 deg) and simply lowered to rest must NOT award a rep."""
        # App starts with hand on chest / bent arm
        self.sm.update(45.0)
        self.assertEqual(self.sm.rep_count, 0)

        # Lower arm to resting position (150 deg)
        for a in [55.0, 70.0, 90.0, 110.0, 130.0, 150.0]:
            self.sm.update(a)

        self.assertEqual(self.sm.rep_count, 0)
        self.assertEqual(self.sm.state, CurlState.EXTENDED)

    def test_regression_04_partial_movement_return_to_rest_produces_zero_reps(self):
        """Partial curl (155 -> 75 -> 155) without reaching contraction must NOT count a rep."""
        for a in [155.0, 130.0, 100.0, 75.0, 75.0, 95.0, 120.0, 145.0, 155.0]:
            self.sm.update(a)
        self.assertEqual(self.sm.rep_count, 0)
        self.assertEqual(self.sm.state, CurlState.EXTENDED)

    def test_regression_05_genuine_curl_followed_by_resting_movement_no_extra_rep(self):
        """A genuine curl counts exactly 1 rep; subsequent resting arm movements do NOT add an extra rep."""
        # 1. Complete genuine curl
        curl_sequence = [
            155.0, 150.0,         # Extended
            120.0, 90.0, 65.0,    # Curling
            42.0, 40.0, 42.0,     # Peak Contraction (>= 2 frames)
            70.0, 100.0, 125.0,   # Uncurling
            145.0, 155.0,         # Extended -> Rep 1 completed!
        ]
        for a in curl_sequence:
            self.sm.update(a)
        self.assertEqual(self.sm.rep_count, 1)

        # 2. Subsequent casual resting movements (shifts between 135 and 155)
        resting_shifts = [150.0, 140.0, 132.0, 138.0, 148.0, 155.0, 150.0, 155.0]
        for a in resting_shifts:
            state, reps, rep_done = self.sm.update(a)
            self.assertFalse(rep_done)
            self.assertEqual(reps, 1)  # Still exactly 1 rep!

    # -------------------------------------------------------------------------
    # COMPREHENSIVE TEMPORAL MOVEMENT SCENARIOS
    # -------------------------------------------------------------------------

    def test_scenario_01_normal_slow_curl(self):
        """Slow curl spanning 30+ frames should progress through all states and count 1 rep."""
        # 1. Extended (10 frames)
        for _ in range(10):
            self.sm.update(160.0)
        self.assertEqual(self.sm.state, CurlState.EXTENDED)

        # 2. Slow upward curl (10 frames: 140 -> 55)
        for angle in [140.0, 132.0, 120.0, 110.0, 100.0, 90.0, 80.0, 70.0, 60.0, 55.0]:
            self.sm.update(angle)
        self.assertEqual(self.sm.state, CurlState.CURLING)

        # 3. Peak contraction (5 frames: 45 -> 40 -> 45)
        for angle in [48.0, 42.0, 40.0, 42.0, 48.0]:
            self.sm.update(angle)
        self.assertEqual(self.sm.state, CurlState.CONTRACTED)

        # 4. Slow uncurling (8 frames: 68 -> 135)
        for angle in [68.0, 75.0, 90.0, 105.0, 120.0, 130.0, 138.0]:
            self.sm.update(angle)
        self.assertEqual(self.sm.state, CurlState.UNCURLING)

        # 5. Full extension reached
        state, reps, rep_done = self.sm.update(150.0)
        self.assertEqual(state, CurlState.EXTENDED)
        self.assertEqual(reps, 1)
        self.assertTrue(rep_done)

    def test_scenario_02_normal_speed_curl(self):
        """Normal speed curl spanning ~12 frames should count exactly 1 rep."""
        angles = [
            155.0, 150.0,  # Extended
            115.0, 85.0,   # Curling
            42.0, 40.0,    # Contracted (2 frames)
            75.0, 110.0,   # Uncurling
            145.0, 155.0,  # Extended (rep finished)
        ]
        for a in angles:
            self.sm.update(a)
        self.assertEqual(self.sm.rep_count, 1)
        self.assertEqual(self.sm.state, CurlState.EXTENDED)

    def test_scenario_03_fast_curl(self):
        """Fast but valid curl spanning 5-6 frames should successfully register 1 rep."""
        fast_sequence = [155.0, 110.0, 40.0, 40.0, 75.0, 115.0, 150.0]
        for a in fast_sequence:
            self.sm.update(a)
        self.assertEqual(self.sm.rep_count, 1)

    def test_scenario_04_very_fast_noisy_glitch_rejection(self):
        """A 1-frame spurious drop to 35 deg followed by 160 deg should NOT register a rep."""
        self.sm.update(155.0)
        # Frame 2: Glitch spike to 35 deg (1 frame only, fails min_contraction_frames=2)
        self.sm.update(35.0)
        # Frame 3: Immediate return to 155 deg
        state, reps, rep_done = self.sm.update(155.0)
        self.assertEqual(state, CurlState.EXTENDED)
        self.assertEqual(reps, 0)
        self.assertFalse(rep_done)

    def test_scenario_06_pause_during_curl(self):
        """Holding mid-curl at 90 deg for 20 frames should stay in CURLING, then finish smoothly."""
        self.sm.update(155.0)
        self.sm.update(115.0)
        self.assertEqual(self.sm.state, CurlState.CURLING)

        # Pause isometric hold at 90 deg
        for _ in range(20):
            self.sm.update(90.0)
            self.assertEqual(self.sm.state, CurlState.CURLING)

        # Complete the rep
        for a in [45.0, 40.0, 75.0, 110.0, 150.0]:
            self.sm.update(a)
        self.assertEqual(self.sm.rep_count, 1)

    def test_scenario_07_pause_at_contraction(self):
        """Holding peak contraction (40 deg) for 20 frames should remain in CONTRACTED with 0 reps until done."""
        for a in [155.0, 115.0, 45.0, 40.0]:
            self.sm.update(a)
        self.assertEqual(self.sm.state, CurlState.CONTRACTED)

        # Pause at top
        for _ in range(20):
            self.sm.update(40.0)
            self.assertEqual(self.sm.state, CurlState.CONTRACTED)
            self.assertEqual(self.sm.rep_count, 0)

        # Lower arm to extension
        self.sm.update(80.0)
        self.assertEqual(self.sm.state, CurlState.UNCURLING)
        self.sm.update(150.0)
        self.assertEqual(self.sm.state, CurlState.EXTENDED)
        self.assertEqual(self.sm.rep_count, 1)

    def test_scenario_08_pause_before_extension(self):
        """Holding arm at 100 deg during uncurling should hold state in UNCURLING."""
        for a in [155.0, 115.0, 40.0, 40.0, 80.0]:
            self.sm.update(a)
        self.assertEqual(self.sm.state, CurlState.UNCURLING)

        for _ in range(15):
            self.sm.update(100.0)
            self.assertEqual(self.sm.state, CurlState.UNCURLING)

        self.sm.update(150.0)
        self.assertEqual(self.sm.state, CurlState.EXTENDED)
        self.assertEqual(self.sm.rep_count, 1)

    def test_scenario_09_threshold_oscillation_and_jitter(self):
        """Jittering across boundary thresholds should not cause state flapping or false reps."""
        self.sm.update(155.0)

        # Jitter around curling threshold 125.0 (126 <-> 124)
        for _ in range(10):
            self.sm.update(124.0)
            self.assertEqual(self.sm.state, CurlState.CURLING)
            self.sm.update(126.0)
            # Hysteresis keeps state in CURLING until extension threshold (140.0) is hit
            self.assertEqual(self.sm.state, CurlState.CURLING)

        self.assertEqual(self.sm.rep_count, 0)

    def test_velocity_aware_peak_release_requires_positive_motion(self):
        """A jitter spike near the uncurling boundary must not flip CONTRACTED to UNCURLING without actual release velocity."""
        self.sm.update(155.0, timestamp_sec=0.0)
        self.sm.update(120.0, timestamp_sec=0.1)
        self.sm.update(45.0, timestamp_sec=0.2)
        self.sm.update(40.0, timestamp_sec=0.3)
        self.assertEqual(self.sm.state, CurlState.CONTRACTED)

        # Small angle increase with near-zero movement should not trigger a premature release.
        self.sm.update(52.0, timestamp_sec=0.4)
        self.assertEqual(self.sm.state, CurlState.CONTRACTED)

        # Once motion reverses with sustained positive velocity, the state can release.
        self.sm.update(72.0, timestamp_sec=0.5)
        self.sm.update(90.0, timestamp_sec=0.6)
        self.assertEqual(self.sm.state, CurlState.UNCURLING)

    def test_scenario_10_missing_angle_short_dropout(self):
        """Intermittent missing frames (e.g. 3 frames of None) should not drop rep tracking."""
        self.sm.update(155.0)
        self.sm.update(115.0)
        self.assertEqual(self.sm.state, CurlState.CURLING)

        # 3 missing frames
        for _ in range(3):
            state, reps, _ = self.sm.update(None)
            self.assertEqual(state, CurlState.CURLING)

        # Continue movement
        self.sm.update(45.0)
        self.sm.update(40.0)
        self.assertEqual(self.sm.state, CurlState.CONTRACTED)

        # 2 more missing frames
        self.sm.update(None)
        self.sm.update(None)

        self.sm.update(80.0)
        self.sm.update(150.0)
        self.assertEqual(self.sm.rep_count, 1)
        self.assertEqual(self.sm.state, CurlState.EXTENDED)

    def test_scenario_11_long_tracking_loss_reset(self):
        """Losing tracking for > max_missing_frames (15 frames) resets state machine to EXTENDED without false rep."""
        self.sm.update(155.0)
        self.sm.update(115.0)
        self.sm.update(40.0)
        self.sm.update(40.0)
        self.assertEqual(self.sm.state, CurlState.CONTRACTED)

        # 16 frames of None (> max_missing_frames=15)
        for _ in range(16):
            self.sm.update(None)

        # State should have cleanly reset to EXTENDED without incrementing rep count
        self.assertEqual(self.sm.state, CurlState.EXTENDED)
        self.assertEqual(self.sm.rep_count, 0)

        # When user extends arm, it should NOT award a stale rep
        self.sm.update(155.0)
        self.assertEqual(self.sm.rep_count, 0)

    def test_scenario_12_accidental_movement_without_curl(self):
        """Minor arm shifts from 155 deg to 130 deg to 155 deg should never leave EXTENDED."""
        for a in [155.0, 145.0, 135.0, 130.0, 140.0, 155.0]:
            self.sm.update(a)
            self.assertEqual(self.sm.state, CurlState.EXTENDED)
        self.assertEqual(self.sm.rep_count, 0)

    def test_scenario_13_multiple_consecutive_curls(self):
        """Executing 3 distinct full curls in succession yields exactly 3 reps."""
        curl_sequence = [
            # Curl 1
            155.0, 115.0, 80.0, 45.0, 40.0, 70.0, 110.0, 150.0,
            # Curl 2
            120.0, 80.0, 40.0, 40.0, 75.0, 120.0, 155.0,
            # Curl 3
            110.0, 70.0, 45.0, 42.0, 80.0, 120.0, 150.0,
        ]
        for a in curl_sequence:
            self.sm.update(a)

        self.assertEqual(self.sm.rep_count, 3)
        self.assertEqual(self.sm.state, CurlState.EXTENDED)


if __name__ == "__main__":
    unittest.main()
