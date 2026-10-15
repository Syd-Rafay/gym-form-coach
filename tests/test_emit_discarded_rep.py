"""Unit tests for _emit_discarded_rep() — batch-mode discard logging.

Tests the method directly (not through the full pipeline) and confirms
the live-mode guard leaves existing behaviour unchanged.
"""

import unittest

from src.exercise.curl_state_machine import (
    CurlState,
    CurlStateMachine,
    CurlThresholds,
)


def _make_machine(*, enforce_validity_rejection: bool, side: str = "right") -> CurlStateMachine:
    """Create a CurlStateMachine with the given rejection mode."""
    thresholds = CurlThresholds(
        extension_angle=140.0,
        curling_angle=125.0,
        contraction_angle=50.0,
        uncurling_angle=65.0,
        min_rep_frames=4,
        min_contraction_frames=2,
        max_missing_frames=15,
        enforce_validity_rejection=enforce_validity_rejection,
    )
    return CurlStateMachine(thresholds=thresholds, side=side)


def _drive_into_curling(sm: CurlStateMachine) -> None:
    """Feed frames that transition the state machine from EXTENDED → CURLING.

    Starts at rest (~155°), ramps down through the curling threshold (125°),
    ensuring enough frames so the state machine advances.
    """
    # A few frames at rest to establish baseline
    for i in range(5):
        sm.update(155.0, timestamp_sec=0.1 * i)

    # Ramp down through curling threshold
    angles = [145.0, 138.0, 130.0, 122.0, 118.0, 112.0, 108.0, 105.0]
    for i, a in enumerate(angles):
        sm.update(a, timestamp_sec=0.5 + 0.1 * i)

    # Verify we are no longer in EXTENDED — we should be in CURLING or deeper
    assert sm._state != CurlState.EXTENDED, (
        f"Expected state != EXTENDED after ramp-down, got {sm._state}"
    )


class TestEmitDiscardedRepBatchMode(unittest.TestCase):
    """Test _emit_discarded_rep() in batch mode (enforce_validity_rejection=False)."""

    def test_emit_discarded_rep_produces_discarded_result(self):
        """In batch mode, _emit_discarded_rep() should:
        - Return True (a rep was emitted)
        - Increment rep_count
        - Set _last_rep_result with quality='DISCARDED' and the discard_reason
        """
        sm = _make_machine(enforce_validity_rejection=False)
        _drive_into_curling(sm)

        initial_rep_count = sm._rep_count
        result = sm._emit_discarded_rep(
            discard_reason="ABORTED_RETURNED_TO_REST",
            timestamp_sec=5.0,
            final_angle=150.0,
        )

        self.assertTrue(result, "Expected _emit_discarded_rep to return True in batch mode")
        self.assertEqual(sm._rep_count, initial_rep_count + 1)
        self.assertIsNotNone(sm._last_rep_result)

        rep = sm._last_rep_result
        self.assertEqual(rep.quality, "DISCARDED")
        self.assertEqual(rep.quality_status, "DISCARDED")
        self.assertEqual(rep.discard_reason, "ABORTED_RETURNED_TO_REST")
        self.assertEqual(rep.arm, "right")
        self.assertFalse(rep.counted)
        self.assertIn("ABORTED_RETURNED_TO_REST", rep.detected_faults)
        self.assertIn("ABORTED_RETURNED_TO_REST", rep.quality_faults)

    def test_emit_discarded_rep_noop_when_extended(self):
        """Even in batch mode, if state is EXTENDED (no rep in progress), returns False."""
        sm = _make_machine(enforce_validity_rejection=False)
        # Don't drive into curling — stay at EXTENDED
        for i in range(5):
            sm.update(155.0, timestamp_sec=0.1 * i)

        self.assertEqual(sm._state, CurlState.EXTENDED)
        result = sm._emit_discarded_rep(
            discard_reason="ABORTED_RETURNED_TO_REST",
            timestamp_sec=1.0,
            final_angle=155.0,
        )
        self.assertFalse(result, "Should not emit when state is EXTENDED (no rep in progress)")
        self.assertEqual(sm._rep_count, 0, "rep_count should remain 0")

    def test_emit_discarded_rep_populates_timing_fields(self):
        """Verify the emitted RepResult has sensible start/end/duration values."""
        sm = _make_machine(enforce_validity_rejection=False)
        _drive_into_curling(sm)

        sm._emit_discarded_rep(
            discard_reason="TRACKING_LOST_GATE",
            timestamp_sec=3.5,
            final_angle=None,  # Simulate missing angle at tracking loss
        )

        rep = sm._last_rep_result
        self.assertIsNotNone(rep)
        self.assertEqual(rep.discard_reason, "TRACKING_LOST_GATE")
        self.assertGreaterEqual(rep.duration, 0.0)
        self.assertLessEqual(rep.start_time, rep.end_time)
        self.assertEqual(rep.end_time, 3.5)
        self.assertFalse(rep.full_rom_achieved)
        self.assertEqual(rep.tempo_status, "N/A")


class TestEmitDiscardedRepLiveModeGuard(unittest.TestCase):
    """Confirm _emit_discarded_rep() is a no-op in live mode (enforce_validity_rejection=True)."""

    def test_live_mode_returns_false_always(self):
        """In live mode, _emit_discarded_rep() must ALWAYS return False,
        regardless of the current state, preserving the old silent-discard behavior.
        """
        sm = _make_machine(enforce_validity_rejection=True)
        _drive_into_curling(sm)

        # Confirm we're mid-rep
        self.assertNotEqual(sm._state, CurlState.EXTENDED)
        initial_rep_count = sm._rep_count

        result = sm._emit_discarded_rep(
            discard_reason="ABORTED_RETURNED_TO_REST",
            timestamp_sec=5.0,
            final_angle=150.0,
        )

        self.assertFalse(result, "Live mode must return False (no-op)")
        self.assertEqual(sm._rep_count, initial_rep_count,
                         "Live mode must NOT increment rep_count")
        # _last_rep_result should remain None (no phantom rep emitted)
        self.assertIsNone(sm._last_rep_result,
                          "Live mode must NOT set _last_rep_result")

    def test_live_mode_discard_in_progress_still_resets_state(self):
        """In live mode, the old discard_in_progress_rep() path still works:
        it resets state to EXTENDED without emitting a row.
        """
        sm = _make_machine(enforce_validity_rejection=True)
        _drive_into_curling(sm)

        self.assertNotEqual(sm._state, CurlState.EXTENDED)
        initial_rep_count = sm._rep_count

        # This is the old path — just discard, no row
        sm.discard_in_progress_rep()

        self.assertEqual(sm._state, CurlState.EXTENDED,
                         "discard_in_progress_rep must reset to EXTENDED")
        self.assertEqual(sm._rep_count, initial_rep_count,
                         "discard_in_progress_rep must NOT increment rep_count")
        self.assertIsNone(sm._last_rep_result,
                          "No RepResult should be generated")


if __name__ == "__main__":
    unittest.main()
