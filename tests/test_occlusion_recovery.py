"""Unit tests for batch-mode occlusion recovery of ABORTED_RETURNED_TO_REST reps.

Tests the recovery rule that promotes an aborted rep to recovered_occlusion
when:
  1. Batch mode is active (enforce_validity_rejection=False)
  2. A tracking gap occurred during the rep
  3. The minimum angle reached before/during the gap was within the recovery margin
     of the peak threshold (arm was plausibly near peak, threshold <= 100.0°)
  4. The arm is extending (positive velocity ema > 0) at reacquisition

Also includes negative tests:
  - Never-entered-curling cycles (angles >= 125°) must NOT recover
  - Live-mode guard prevents recovery entirely
  - Gap with angle too far from peak (> 100.0°) stays ABORTED_RETURNED_TO_REST
  - Non-gap abort stays ABORTED_RETURNED_TO_REST
"""

import unittest

from src.exercise.curl_state_machine import (
    CurlState,
    CurlStateMachine,
    CurlThresholds,
)


def _make_machine(
    *,
    enforce_validity_rejection: bool,
    side: str = "left",
    occlusion_recovery_margin_deg: float = 50.0,
) -> CurlStateMachine:
    """Create a CurlStateMachine with configurable recovery margin."""
    thresholds = CurlThresholds(
        extension_angle=140.0,
        curling_angle=125.0,
        contraction_angle=50.0,    # peak threshold
        uncurling_angle=65.0,
        min_rep_frames=4,
        min_contraction_frames=2,
        max_missing_frames=15,
        enforce_validity_rejection=enforce_validity_rejection,
        occlusion_recovery_margin_deg=occlusion_recovery_margin_deg,
    )
    return CurlStateMachine(thresholds=thresholds, side=side)


class TestOcclusionRecoveryBatchMode(unittest.TestCase):
    """Verify the recovery rule promotes occluded reps in batch mode."""

    def test_recovery_when_gap_near_peak_and_extending(self):
        """A rep that had a gap when the arm reached near peak (e.g. 95°, within
        peak=50 + margin=50 = 100° boundary) and reacquired while extending,
        should be promoted to recovered_occlusion (modeled after left-arm rep 12).
        """
        sm = _make_machine(enforce_validity_rejection=False)

        # 1. Establish baseline at rest
        for i in range(5):
            sm.update(155.0, timestamp_sec=0.1 * i)
        self.assertTrue(sm._has_confirmed_extension)

        t = 0.5
        # 2. Ramp down through curling threshold (125°) to 95° (plausibly near peak)
        curling_ramp = [145.0, 135.0, 125.0, 118.0, 108.0, 95.0]
        for a in curling_ramp:
            sm.update(a, timestamp_sec=t)
            t += 1.0 / 30.0
        self.assertEqual(sm._state, CurlState.CURLING)
        self.assertAlmostEqual(sm._min_angle_in_rep, 95.0)

        # 3. Tracking gap occurs (arm moves behind body at peak)
        for _ in range(8):
            sm.update(None, timestamp_sec=t)
            t += 1.0 / 30.0
        self.assertTrue(sm._had_gap_in_current_rep)

        # 4. Reacquire with arm already extending mid-descent toward rest
        reacquire_angles = [105.0, 115.0, 125.0, 135.0, 142.0, 145.0]
        completed = False
        for a in reacquire_angles:
            state, count, completed = sm.update(a, timestamp_sec=t)
            t += 1.0 / 30.0
            if completed:
                break

        # The rep should have fired as recovered_occlusion
        self.assertTrue(completed, "Recovery should have emitted a rep")
        self.assertIsNotNone(sm._last_rep_result)
        rep = sm._last_rep_result
        self.assertEqual(rep.discard_reason, "recovered_occlusion")
        self.assertEqual(rep.quality_status, "HEURISTIC_REJECT")
        self.assertTrue(rep.counted, "Recovered reps must be counted=True")
        self.assertEqual(rep.arm, "left")

    def test_no_recovery_when_angle_too_far_from_peak(self):
        """If the minimum angle is NOT within the recovery margin of the peak
        (e.g. min angle = 112°, well above 50 + 50 = 100°), the rep stays
        ABORTED_RETURNED_TO_REST (modeled after right-arm aborts).
        """
        sm = _make_machine(enforce_validity_rejection=False)

        # Establish baseline
        for i in range(5):
            sm.update(155.0, timestamp_sec=0.1 * i)

        t = 0.5
        # Ramp down just past curling threshold (125°) to 112° (far from peak)
        shallow_ramp = [145.0, 135.0, 125.0, 120.0, 115.0, 112.0]
        for a in shallow_ramp:
            sm.update(a, timestamp_sec=t)
            t += 1.0 / 30.0
        self.assertEqual(sm._state, CurlState.CURLING)

        # Insert gap
        for _ in range(8):
            sm.update(None, timestamp_sec=t)
            t += 1.0 / 30.0

        # Reacquire extending back toward rest
        reacquire_angles = [120.0, 130.0, 142.0, 145.0]
        completed = False
        for a in reacquire_angles:
            state, count, completed = sm.update(a, timestamp_sec=t)
            t += 1.0 / 30.0
            if completed:
                break

        self.assertTrue(completed, "Should still emit a discarded row in batch mode")
        rep = sm._last_rep_result
        self.assertEqual(rep.discard_reason, "ABORTED_RETURNED_TO_REST")
        self.assertEqual(rep.quality_status, "DISCARDED")
        self.assertFalse(rep.counted, "Non-recovered aborted reps must NOT be counted")


class TestOcclusionRecoveryLiveModeGuard(unittest.TestCase):
    """Confirm recovery logic does NOT fire in live mode."""

    def test_live_mode_no_recovery(self):
        """In live mode (enforce_validity_rejection=True), even if the gap/angle
        conditions are met, the rep should be silently discarded (no row emitted).
        """
        sm = _make_machine(enforce_validity_rejection=True)

        for i in range(5):
            sm.update(155.0, timestamp_sec=0.1 * i)

        t = 0.5
        curling_ramp = [145.0, 135.0, 125.0, 118.0, 108.0, 95.0]
        for a in curling_ramp:
            sm.update(a, timestamp_sec=t)
            t += 1.0 / 30.0

        for _ in range(8):
            sm.update(None, timestamp_sec=t)
            t += 1.0 / 30.0

        reacquire_angles = [105.0, 115.0, 125.0, 135.0, 142.0, 145.0]
        any_completed = False
        for a in reacquire_angles:
            state, count, completed = sm.update(a, timestamp_sec=t)
            t += 1.0 / 30.0
            if completed:
                any_completed = True
                break

        # In live mode, no rep should be emitted at all for aborts
        self.assertFalse(any_completed, "Live mode must not emit recovered reps")
        self.assertEqual(sm._rep_count, 0, "Live mode must not increment rep_count for aborted reps")


class TestNeverEnteredCurlingDoesNotRecover(unittest.TestCase):
    """Cycles that never entered the curling threshold should NOT be recovered."""

    def test_never_entered_curling_cycle_no_recovery(self):
        """A cycle that stays entirely above the entering_movement threshold
        (angles 127° to 133°, matching the 5 never-entered-curling cycles in spine_shoulder.mov)
        never transitions out of EXTENDED and must never be recovered.
        """
        sm = _make_machine(enforce_validity_rejection=False)

        # Baseline extension
        for i in range(5):
            sm.update(155.0, timestamp_sec=0.1 * i)
        self.assertEqual(sm._state, CurlState.EXTENDED)

        t = 0.5
        # Movement dips only to 127.4° (above 125.0° curling threshold)
        non_curling_angles = [150.0, 142.0, 135.0, 130.0, 127.4, 128.5]
        for a in non_curling_angles:
            state, count, completed = sm.update(a, timestamp_sec=t)
            t += 1.0 / 30.0
            self.assertFalse(completed)
            self.assertEqual(state, CurlState.EXTENDED, "Must remain in EXTENDED state")

        # Gap occurs during non-curling movement
        for _ in range(10):
            state, count, completed = sm.update(None, timestamp_sec=t)
            t += 1.0 / 30.0
            self.assertFalse(completed)

        # Reacquire at rest
        return_angles = [140.0, 145.0, 150.0, 155.0]
        for a in return_angles:
            state, count, completed = sm.update(a, timestamp_sec=t)
            t += 1.0 / 30.0
            self.assertFalse(completed, "Non-curling cycle must never emit a rep")

        self.assertEqual(sm._rep_count, 0, "Rep count must remain 0")
        self.assertEqual(sm._state, CurlState.EXTENDED)


class TestRecoveryEdgeCases(unittest.TestCase):
    """Edge cases for the recovery rule."""

    def test_no_gap_no_recovery(self):
        """Without a tracking gap, even if angle was near peak (95°), aborting
        to rest must NOT be promoted to recovered_occlusion.
        """
        sm = _make_machine(enforce_validity_rejection=False)
        for i in range(5):
            sm.update(155.0, timestamp_sec=0.1 * i)

        t = 0.5
        # Ramp down to 95° without any gap
        angles = [145.0, 135.0, 125.0, 115.0, 105.0, 95.0]
        for a in angles:
            sm.update(a, timestamp_sec=t)
            t += 1.0 / 30.0

        # Return directly to rest without gap
        return_angles = [105.0, 115.0, 125.0, 135.0, 142.0, 145.0]
        completed_flag = False
        for a in return_angles:
            state, count, completed = sm.update(a, timestamp_sec=t)
            t += 1.0 / 30.0
            if completed:
                completed_flag = True
                rep = sm._last_rep_result
                self.assertEqual(rep.discard_reason, "ABORTED_RETURNED_TO_REST",
                                 "Without gap, recovery must not fire")
                self.assertFalse(rep.counted)
                break
        self.assertTrue(completed_flag)

    def test_recovery_at_exact_margin_boundary(self):
        """Min angle exactly at peak + margin (50 + 50 = 100.0°) should recover."""
        sm = _make_machine(enforce_validity_rejection=False)
        for i in range(5):
            sm.update(155.0, timestamp_sec=0.1 * i)

        t = 0.5
        ramp = [145.0, 135.0, 125.0, 115.0, 105.0, 100.0]
        for a in ramp:
            sm.update(a, timestamp_sec=t)
            t += 1.0 / 30.0

        for _ in range(8):
            sm.update(None, timestamp_sec=t)
            t += 1.0 / 30.0

        reacquire_angles = [105.0, 115.0, 125.0, 135.0, 142.0, 145.0]
        for a in reacquire_angles:
            state, count, completed = sm.update(a, timestamp_sec=t)
            t += 1.0 / 30.0
            if completed:
                break

        self.assertTrue(completed)
        rep = sm._last_rep_result
        self.assertEqual(rep.discard_reason, "recovered_occlusion",
                         "Angle exactly at margin boundary should recover")
        self.assertTrue(rep.counted)


if __name__ == "__main__":
    unittest.main()
