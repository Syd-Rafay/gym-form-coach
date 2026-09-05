"""Unit tests for the Wave-Based Rep Detector (WaveRepDetector) and wave mode in CurlStateMachine."""

import unittest
import numpy as np

from src.exercise.curl_state_machine import (
    CurlStateMachine,
    CurlThresholds,
    WaveRepDetector,
    _WavePhase,
)


class TestWaveRepDetector(unittest.TestCase):
    """Direct tests for the peak/valley WaveRepDetector."""

    def setUp(self):
        self.detector = WaveRepDetector(
            min_drop_deg=30.0,
            peak_angle_threshold=80.0,
            confirm_rise_deg=15.0,
            min_rep_duration_sec=0.50,
            rest_angle_threshold=120.0,
            noise_buffer=2,
        )

    def test_clean_single_curl(self):
        """A clean curl from 150 down to 20 and back to 150 over 1.6s must count 1 rep."""
        angles = list(np.linspace(150, 20, 25)) + list(np.linspace(20, 150, 25))
        timestamps = np.linspace(0.0, 1.6, len(angles))

        rep_fired_count = 0
        for ang, ts in zip(angles, timestamps):
            if self.detector.update(ang, float(ts)):
                rep_fired_count += 1

        self.assertEqual(rep_fired_count, 1)
        self.assertEqual(self.detector.rep_count, 1)
        self.assertAlmostEqual(self.detector.last_rep_min_angle, 20.0, places=1)
        self.assertGreaterEqual(self.detector.last_rep_end_time - self.detector.last_rep_start_time, 0.50)

    def test_glitch_small_dip_rejected(self):
        """A small landmark fluctuation (150 -> 125 -> 150) must not register a rep."""
        angles = list(np.linspace(150, 125, 10)) + list(np.linspace(125, 150, 10))
        timestamps = np.linspace(0.0, 0.6, len(angles))

        reps = sum(1 for ang, ts in zip(angles, timestamps) if self.detector.update(ang, float(ts)))
        self.assertEqual(reps, 0)
        self.assertEqual(self.detector.rep_count, 0)

    def test_partial_curl_rejected(self):
        """A partial bend that does not reach below peak_angle_threshold (80°) must not count."""
        angles = list(np.linspace(150, 95, 20)) + list(np.linspace(95, 150, 20))
        timestamps = np.linspace(0.0, 1.2, len(angles))

        reps = sum(1 for ang, ts in zip(angles, timestamps) if self.detector.update(ang, float(ts)))
        self.assertEqual(reps, 0)
        self.assertEqual(self.detector.rep_count, 0)

    def test_fast_curl_rejected_by_duration(self):
        """A rapid angle spike (e.g. tracking glitch) finishing under 0.50s must be rejected."""
        angles = list(np.linspace(150, 20, 6)) + list(np.linspace(20, 150, 6))
        timestamps = np.linspace(0.0, 0.25, len(angles))  # 0.25s total < 0.50s min

        reps = sum(1 for ang, ts in zip(angles, timestamps) if self.detector.update(ang, float(ts)))
        self.assertEqual(reps, 0)
        self.assertEqual(self.detector.rep_count, 0)

    def test_consecutive_reps(self):
        """Two genuine curls in sequence must register exactly 2 reps."""
        rep1_angles = list(np.linspace(150, 25, 20)) + list(np.linspace(25, 145, 20))
        rep1_ts = np.linspace(0.0, 1.2, len(rep1_angles))

        # Rest pause between reps
        rest_angles = [145.0] * 10
        rest_ts = np.linspace(1.25, 1.6, len(rest_angles))

        rep2_angles = list(np.linspace(145, 15, 20)) + list(np.linspace(15, 150, 20))
        rep2_ts = np.linspace(1.65, 2.85, len(rep2_angles))

        all_angles = rep1_angles + rest_angles + rep2_angles
        all_ts = list(rep1_ts) + list(rest_ts) + list(rep2_ts)

        reps = sum(1 for ang, ts in zip(all_angles, all_ts) if self.detector.update(ang, float(ts)))
        self.assertEqual(reps, 2)
        self.assertEqual(self.detector.rep_count, 2)

    def test_tracking_loss_graceful_handling(self):
        """None frames (lost tracking) should not raise errors and can resume if tracking returns."""
        self.detector.update(150.0, 0.0)
        self.detector.update(None, 0.033)
        self.detector.update(140.0, 0.066)
        self.assertEqual(self.detector.rep_count, 0)

    def test_reset(self):
        """reset() clears all stats and cumulative rep count."""
        angles = list(np.linspace(150, 20, 20)) + list(np.linspace(20, 150, 20))
        timestamps = np.linspace(0.0, 1.2, len(angles))
        for ang, ts in zip(angles, timestamps):
            self.detector.update(ang, float(ts))
        self.assertEqual(self.detector.rep_count, 1)

        self.detector.reset()
        self.assertEqual(self.detector.rep_count, 0)
        self.assertEqual(self.detector.phase, _WavePhase.RESTING)
        self.assertEqual(self.detector.last_rep_min_angle, 180.0)

    def test_discard_in_progress(self):
        """discard_in_progress() drops current wave without resetting completed rep_count."""
        # Complete one rep
        angles = list(np.linspace(150, 20, 20)) + list(np.linspace(20, 150, 20))
        timestamps = np.linspace(0.0, 1.2, len(angles))
        for ang, ts in zip(angles, timestamps):
            self.detector.update(ang, float(ts))
        self.assertEqual(self.detector.rep_count, 1)

        # Start second rep partway
        for ang, ts in zip(np.linspace(150, 40, 10), np.linspace(1.3, 1.7, 10)):
            self.detector.update(ang, float(ts))
        self.assertEqual(self.detector.phase, _WavePhase.CURLING)

        # Discard in progress
        self.detector.discard_in_progress()
        self.assertEqual(self.detector.rep_count, 1)
        self.assertEqual(self.detector.phase, _WavePhase.RESTING)


class TestCurlStateMachineWaveMode(unittest.TestCase):
    """Integration tests for CurlStateMachine when use_wave_detector=True."""

    def test_wave_detector_mode_counts_rep(self):
        """When use_wave_detector=True, reps are counted by wave detector and RepResult is populated."""
        thresholds = CurlThresholds(use_wave_detector=True, min_rep_duration_sec=0.50)
        sm = CurlStateMachine(thresholds=thresholds, side="left")

        angles = list(np.linspace(150, 20, 25)) + list(np.linspace(20, 150, 25))
        timestamps = np.linspace(0.0, 1.6, len(angles))

        rep_events = []
        for ang, ts in zip(angles, timestamps):
            st, count, completed = sm.update(
                angle=ang,
                timestamp_sec=float(ts),
                upper_arm_angle=5.0,
                baseline_upper_arm_angle=5.0,
            )
            if completed:
                rep_events.append((count, sm.last_rep_result))

        self.assertEqual(len(rep_events), 1)
        self.assertEqual(sm.rep_count, 1)
        last_rep = sm.last_rep_result
        self.assertIsNotNone(last_rep)
        self.assertTrue(last_rep.counted)
        self.assertEqual(last_rep.quality, "GOOD")
        self.assertAlmostEqual(last_rep.minimum_angle, 20.0, places=1)

    def test_wave_detector_flexible_extension_angle(self):
        """Arm resting at 130° (below rigid 140° gate) can still start and complete a rep in wave mode."""
        thresholds = CurlThresholds(
            use_wave_detector=True,
            extension_angle=140.0,  # rigid gate is 140
            wave_rest_angle=120.0,   # wave rest threshold is 120
            min_rep_duration_sec=0.50,
        )
        sm = CurlStateMachine(thresholds=thresholds, side="right")

        # Arm rests at 132° (never reaches 140°), curls to 25°, returns to 132°
        angles = [132.0] * 5 + list(np.linspace(132, 25, 20)) + list(np.linspace(25, 132, 20))
        timestamps = np.linspace(0.0, 1.8, len(angles))

        reps_counted = 0
        for ang, ts in zip(angles, timestamps):
            _, count, completed = sm.update(angle=ang, timestamp_sec=float(ts))
            if completed:
                reps_counted += 1

        self.assertEqual(reps_counted, 1)
        self.assertEqual(sm.rep_count, 1)


if __name__ == "__main__":
    unittest.main()
