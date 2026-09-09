"""Unit and regression tests for timestamp-driven cadence and phase-aware rep analytics."""

import unittest
import numpy as np

from src.exercise.curl_state_machine import CurlState, CurlStateMachine, CurlThresholds
from src.exercise.curl_tracker import BicepCurlTracker
from src.exercise.rep_result import RepResult
from src.exercise.tempo import (
    TempoStatus,
    TempoTarget,
    evaluate_phase_cadence,
    evaluate_rep_tempo,
)


class TestTempoCadence(unittest.TestCase):
    """Test pure tempo evaluation functions and advisory generation."""

    def setUp(self):
        self.target = TempoTarget(
            concentric_sec=1.5,
            peak_hold_sec=0.5,
            eccentric_sec=2.0,
            tolerance_sec=0.5,
        )

    def test_evaluate_phase_cadence(self):
        # Concentric tests (target: 1.5s, tolerance: 0.5s -> window: [1.0s, 2.0s])
        status, cue = evaluate_phase_cadence("CURLING", 0.3, self.target)
        self.assertEqual(status, TempoStatus.TOO_FAST)
        self.assertIn("Fast lift", cue)

        status, cue = evaluate_phase_cadence("CURLING", 1.4, self.target)
        self.assertEqual(status, TempoStatus.ON_PACE)
        self.assertIn("Good pace", cue)

        status, cue = evaluate_phase_cadence("CURLING", 2.3, self.target)
        self.assertEqual(status, TempoStatus.TOO_SLOW)
        self.assertIn("Power through", cue)

        # Eccentric tests (target: 2.0s, tolerance: 0.5s -> window: [1.5s, 2.5s])
        status, cue = evaluate_phase_cadence("UNCURLING", 0.5, self.target)
        self.assertEqual(status, TempoStatus.TOO_FAST)
        self.assertIn("Slow down", cue)

        status, cue = evaluate_phase_cadence("UNCURLING", 1.9, self.target)
        self.assertEqual(status, TempoStatus.ON_PACE)
        self.assertIn("Controlled descent", cue)

    def test_evaluate_rep_tempo_on_pace(self):
        status, advisories = evaluate_rep_tempo(
            concentric_duration=1.5,
            peak_duration=0.5,
            eccentric_duration=2.0,
            target=self.target,
        )
        self.assertEqual(status, TempoStatus.ON_PACE)
        self.assertEqual(len(advisories), 0)

    def test_evaluate_rep_tempo_fast_eccentric(self):
        status, advisories = evaluate_rep_tempo(
            concentric_duration=1.4,
            peak_duration=0.5,
            eccentric_duration=0.8,  # Too fast eccentric (< 1.5s)
            target=self.target,
        )
        self.assertEqual(status, TempoStatus.TOO_FAST)
        self.assertTrue(any("FAST_ECCENTRIC" in a for a in advisories))

    def test_evaluate_rep_tempo_slow_concentric(self):
        status, advisories = evaluate_rep_tempo(
            concentric_duration=2.4,  # Too slow concentric (> 2.0s)
            peak_duration=0.5,
            eccentric_duration=2.0,
            target=self.target,
        )
        self.assertEqual(status, TempoStatus.TOO_SLOW)
        self.assertTrue(any("SLOW_CONCENTRIC" in a for a in advisories))

    def test_rep_result_serialization(self):
        rep = RepResult(
            rep_number=1,
            arm="left",
            start_time=10.0,
            end_time=14.0,
            duration=4.0,
            start_angle=160.0,
            minimum_angle=40.0,
            final_angle=155.0,
            range_of_motion=120.0,
            full_rom_achieved=True,
            concentric_duration=1.5,
            peak_duration=0.5,
            eccentric_duration=2.0,
            tempo_status="ON_PACE",
            tempo_advisories=["CONTROLLED"],
        )
        d = rep.to_dict()
        self.assertEqual(d["concentric_duration"], 1.5)
        self.assertEqual(d["peak_duration"], 0.5)
        self.assertEqual(d["eccentric_duration"], 2.0)
        self.assertEqual(d["tempo_status"], "ON_PACE")
        self.assertEqual(d["tempo_advisories"], ["CONTROLLED"])


class TestTempoStateMachineIntegration(unittest.TestCase):
    """Test state machine wall-clock timing, FPS-independence, and non-rejecting tempo."""

    def _simulate_curl(
        self,
        sm: CurlStateMachine,
        fps: float,
        concentric_sec: float,
        peak_sec: float,
        eccentric_sec: float,
    ) -> bool:
        """Simulate a physiologically valid curl at a specified FPS and phase durations."""
        dt = 1.0 / fps
        t = 0.0

        # Initial baseline confirmation (extended at 160 deg)
        wrist_pos = (0.50, 0.70)
        shoulder_pos = (0.50, 0.25)
        elbow_pos = (0.50, 0.45)
        sm.update(
            angle=160.0,
            timestamp_sec=t,
            upper_arm_angle=5.0,
            wrist_pos=wrist_pos,
            shoulder_pos=shoulder_pos,
            elbow_pos=elbow_pos,
        )

        rep_completed = False

        # Phase 1: Concentric (from curling_angle - 1 down to contraction_angle)
        n_conc = max(2, int(concentric_sec * fps))
        angles_conc = np.linspace(sm.thresholds.curling_angle - 1.0, sm.thresholds.contraction_angle, n_conc)
        for a in angles_conc:
            t += dt
            w_y = 0.70 - (160.0 - a) / 120.0 * 0.35
            state, reps, done = sm.update(
                angle=float(a),
                timestamp_sec=t,
                upper_arm_angle=5.0,
                wrist_pos=(0.50, w_y),
                shoulder_pos=shoulder_pos,
                elbow_pos=elbow_pos,
            )
            if done:
                rep_completed = True

        # Phase 2: Peak hold (at contraction_angle)
        n_peak = max(2, int(peak_sec * fps))
        for _ in range(n_peak):
            t += dt
            state, reps, done = sm.update(
                angle=float(sm.thresholds.contraction_angle),
                timestamp_sec=t,
                upper_arm_angle=5.0,
                wrist_pos=(0.50, 0.35),
                shoulder_pos=shoulder_pos,
                elbow_pos=elbow_pos,
            )
            if done:
                rep_completed = True

        # Phase 3: Eccentric (from uncurling_angle + 1 up to extension_angle)
        n_ecc = max(2, int(eccentric_sec * fps))
        angles_ecc = np.linspace(sm.thresholds.uncurling_angle + 1.0, sm.thresholds.extension_angle, n_ecc)
        for a in angles_ecc:
            t += dt
            w_y = 0.35 + (a - 40.0) / 120.0 * 0.35
            state, reps, done = sm.update(
                angle=float(a),
                timestamp_sec=t,
                upper_arm_angle=5.0,
                wrist_pos=(0.50, w_y),
                shoulder_pos=shoulder_pos,
                elbow_pos=elbow_pos,
            )
            if done:
                rep_completed = True

        return rep_completed

    def test_simulated_fps_independence_15_30_60_fps(self):
        """Verify that identical 4.0s physical reps produce identical results across 15, 30, and 60 FPS."""
        target = TempoTarget(concentric_sec=1.5, peak_hold_sec=0.5, eccentric_sec=2.0, tolerance_sec=0.6)
        thresholds = CurlThresholds(
            extension_angle=150.0,
            curling_angle=130.0,
            contraction_angle=45.0,
            uncurling_angle=60.0,
            min_rep_duration_sec=0.5,
            min_contraction_hold_sec=0.05,
            tempo_target=target,
        )

        for fps in [15.0, 30.0, 60.0]:
            with self.subTest(fps=fps):
                sm = CurlStateMachine(thresholds=thresholds, side="left")
                done = self._simulate_curl(
                    sm=sm,
                    fps=fps,
                    concentric_sec=1.5,
                    peak_sec=0.5,
                    eccentric_sec=2.0,
                )
                self.assertTrue(done, f"Rep failed to complete at {fps} FPS")
                self.assertEqual(sm.rep_count, 1)

                res = sm.last_rep_result
                self.assertIsNotNone(res)
                self.assertEqual(res.quality_status, "VALID")
                self.assertEqual(res.tempo_status, "ON_PACE")
                self.assertEqual(len(res.tempo_advisories), 0)

                # Durations should match physical time within one frame interval tolerance
                frame_tol = 2.0 / fps + 0.05
                self.assertAlmostEqual(res.concentric_duration, 1.5, delta=frame_tol)
                self.assertAlmostEqual(res.peak_duration, 0.5, delta=frame_tol)
                self.assertAlmostEqual(res.eccentric_duration, 2.0, delta=frame_tol)

    def test_tempo_does_not_reject_fast_rep(self):
        """CRITICAL: Fast cadence must generate TOO_FAST advisory but NEVER reject an otherwise valid rep."""
        target = TempoTarget(concentric_sec=1.5, peak_hold_sec=0.5, eccentric_sec=2.0, tolerance_sec=0.3)
        thresholds = CurlThresholds(
            extension_angle=150.0,
            curling_angle=130.0,
            contraction_angle=45.0,
            uncurling_angle=60.0,
            min_rep_duration_sec=0.1,
            min_contraction_hold_sec=0.02,
            tempo_target=target,
        )
        sm = CurlStateMachine(thresholds=thresholds, side="right")

        # Fast curl: 0.4s concentric, 0.1s peak, 0.4s eccentric (0.9s total vs 4.0s target)
        done = self._simulate_curl(
            sm=sm,
            fps=30.0,
            concentric_sec=0.4,
            peak_sec=0.1,
            eccentric_sec=0.4,
        )
        self.assertTrue(done)
        self.assertEqual(sm.rep_count, 1, "Rep count MUST increment for fast rep with valid form")

        res = sm.last_rep_result
        self.assertIsNotNone(res)
        self.assertEqual(res.quality_status, "VALID", "Rep quality status MUST remain VALID")
        self.assertEqual(res.tempo_status, "TOO_FAST")
        self.assertTrue(any("FAST_CONCENTRIC" in a for a in res.tempo_advisories))
        self.assertTrue(any("FAST_ECCENTRIC" in a for a in res.tempo_advisories))

    def test_tempo_does_not_reject_slow_rep(self):
        """Slow cadence must generate TOO_SLOW advisory but NEVER reject an otherwise valid rep."""
        target = TempoTarget(concentric_sec=1.5, peak_hold_sec=0.5, eccentric_sec=2.0, tolerance_sec=0.3)
        thresholds = CurlThresholds(
            extension_angle=150.0,
            curling_angle=130.0,
            contraction_angle=45.0,
            uncurling_angle=60.0,
            tempo_target=target,
        )
        sm = CurlStateMachine(thresholds=thresholds, side="left")

        # Slow curl: 2.5s concentric (> 1.8s max), 0.5s peak, 3.0s eccentric (> 2.3s max)
        done = self._simulate_curl(
            sm=sm,
            fps=30.0,
            concentric_sec=2.5,
            peak_sec=0.5,
            eccentric_sec=3.0,
        )
        self.assertTrue(done)
        self.assertEqual(sm.rep_count, 1)

        res = sm.last_rep_result
        self.assertIsNotNone(res)
        self.assertEqual(res.quality_status, "VALID")
        self.assertEqual(res.tempo_status, "TOO_SLOW")
        self.assertTrue(any("SLOW_CONCENTRIC" in a for a in res.tempo_advisories))
        self.assertTrue(any("SLOW_ECCENTRIC" in a for a in res.tempo_advisories))

    def test_curl_tracker_tempo_integration(self):
        """Verify BicepCurlTracker populates tempo fields in CurlTrackingResult."""
        target = TempoTarget(concentric_sec=1.5, peak_hold_sec=0.5, eccentric_sec=2.0)
        tracker = BicepCurlTracker(smoothing_alpha=1.0, tempo_target=target)

        # Frame 1: baseline extended
        res = tracker.update(
            left_elbow_raw=160.0,
            right_elbow_raw=160.0,
            timestamp_sec=1.0,
            left_upper_arm_angle=5.0,
            right_upper_arm_angle=5.0,
            left_wrist_pos=(0.4, 0.7),
            right_wrist_pos=(0.6, 0.7),
            baseline_left_upper_arm=5.0,
            baseline_right_upper_arm=5.0,
        )
        self.assertEqual(res.left_tempo_status, "ON_PACE")
        self.assertEqual(res.right_tempo_status, "ON_PACE")
    def test_eccentric_pause_near_extension_timing_distortion(self):
        """Verify eccentric phase duration reporting when user pauses near full extension.

        Earlier investigation hypothesized that asymmetric smoothing (fast on concentric,
        normal on eccentric) could meaningfully distort measured eccentric duration when
        pausing or slowing down near full extension.

        This test simulates a rep with a 1.0s pause at 135 deg (near 140 deg extension threshold).
        It compares the reported eccentric_duration against ground truth physical lowering time
        and confirms the discrepancy is bounded by discrete frame quantization (<= 0.05s / 50ms),
        which is well within the 0.70s tempo tolerance and does not distort user feedback.
        """
        # Production smoothing alpha is 0.65
        tracker = BicepCurlTracker(smoothing_alpha=0.65)
        fps = 30.0
        dt = 1.0 / fps

        frames = []
        t = 0.0

        # 1. Baseline extension at 160 deg for 0.5s (15 frames)
        for _ in range(15):
            frames.append((160.0, t))
            t += dt

        # 2. Concentric: 160 -> 40 deg over 1.0s (30 frames)
        for i in range(30):
            ang = 160.0 - (i / 29.0) * (160.0 - 40.0)
            frames.append((ang, t))
            t += dt

        # 3. Peak hold: 40 deg for 0.5s (15 frames)
        for _ in range(15):
            frames.append((40.0, t))
            t += dt

        # 4. Eccentric lowering:
        # 4a. Lower from 40 -> 135 deg over 1.0s (30 frames)
        # Leaving contraction zone (50 deg) occurs at step i=3 (t ~ 2.10s)
        for i in range(30):
            ang = 40.0 + (i / 29.0) * (135.0 - 40.0)
            frames.append((ang, t))
            t += dt

        # 4b. Pause near extension at 135 deg for 1.0s (30 frames)
        for _ in range(30):
            frames.append((135.0, t))
            t += dt

        # 4c. Final extension from 135 -> 160 deg over 0.5s (15 frames)
        # Crossing extension_angle (140 deg) occurs at step i=3 (t ~ 4.10s)
        for i in range(15):
            ang = 135.0 + (i / 14.0) * (160.0 - 135.0)
            frames.append((ang, t))
            t += dt

        # Ground truth lowering duration between crossing contraction (50 deg)
        # and extension (140 deg) is approx 2.00s (1.0s lower + 1.0s pause + 0.1s finish - 0.1s start)
        ground_truth_eccentric_sec = 2.00

        rep_result = None
        for raw_angle, ts in frames:
            res = tracker.update(
                left_elbow_raw=raw_angle,
                right_elbow_raw=None,
                timestamp_sec=ts,
                left_upper_arm_angle=5.0,
                left_wrist_pos=(0.62, 0.75 if raw_angle > 100 else 0.35),
                baseline_left_upper_arm=5.0,
            )
            if res.left_rep_completed and rep_result is None:
                rep_result = res.latest_left_rep

        self.assertIsNotNone(rep_result, "Repetition should be recognized and completed")
        reported_eccentric = rep_result.eccentric_duration

        # Calculate timing distortion gap
        discrepancy = abs(reported_eccentric - ground_truth_eccentric_sec)

        # Allowable tolerance: 50 ms (bounded by discrete 30 FPS video frame interval of 33.3 ms)
        # Well below the TempoTarget tolerance_sec of 0.70s (700 ms)
        MAX_ACCEPTABLE_DISTORTION_SEC = 0.05
        self.assertLessEqual(
            discrepancy,
            MAX_ACCEPTABLE_DISTORTION_SEC,
            f"Timing distortion too large: reported {reported_eccentric:.3f}s vs truth {ground_truth_eccentric_sec:.3f}s (delta: {discrepancy*1000:.1f}ms)",
        )


if __name__ == "__main__":
    unittest.main()
