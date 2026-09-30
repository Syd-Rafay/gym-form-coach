"""Regression tests for cross-body cheat-rep detection vs. genuine curls.

Verifies that:
1. Reaching across the body to touch the opposite shoulder is rejected (counted=False, rep_count=0).
2. A genuine bicep curl without cross-body reach counts correctly (counted=True, rep_count=1).
3. Legitimate movement variations (neutral hammer curl grip with natural medial alignment,
   slight torso rotation) are not falsely rejected.
"""

import unittest
from src.exercise.curl_state_machine import CurlStateMachine, CurlState


class TestCrossBodyCheatDetection(unittest.TestCase):
    def setUp(self) -> None:
        self.sm = CurlStateMachine(side="right")

    def test_cross_body_opposite_shoulder_reach_rejected(self) -> None:
        """Cheating by reaching across the chest to touch the opposite shoulder must NOT count as a rep."""
        # 1. Start in resting extended position
        # Right arm: right shoulder at (0.38, 0.25), left (opposite) shoulder at (0.62, 0.25)
        # Wrist rests at (0.38, 0.75)
        self.sm.update(
            160.0,
            timestamp_sec=0.0,
            upper_arm_angle=5.0,
            wrist_pos=(0.38, 0.75),
            shoulder_pos=(0.38, 0.25),
            contra_shoulder_pos=(0.62, 0.25),
            baseline_upper_arm_angle=5.0,
            body_scale=1.25,
        )

        # 2. Hand travels diagonally across body to touch the left (opposite) shoulder at (0.58, 0.28)
        trajectory = [
            (130.0, 0.42, 0.65),
            (100.0, 0.48, 0.55),
            (70.0, 0.54, 0.42),
            (45.0, 0.58, 0.28),
            (45.0, 0.58, 0.28),  # peak hold at opposite shoulder
            (70.0, 0.54, 0.42),
            (100.0, 0.48, 0.55),
            (130.0, 0.42, 0.65),
            (160.0, 0.38, 0.75),  # return to resting extension
        ]

        done = False
        for t, (angle, wx, wy) in enumerate(trajectory, start=1):
            state, reps, rep_done = self.sm.update(
                angle,
                timestamp_sec=t * 0.2,
                upper_arm_angle=6.0,
                wrist_pos=(wx, wy),
                shoulder_pos=(0.38, 0.25),
                contra_shoulder_pos=(0.62, 0.25),
                baseline_upper_arm_angle=5.0,
                body_scale=1.25,
            )
            if rep_done:
                done = True

        # Rep MUST be rejected and NOT counted
        self.assertEqual(self.sm.rep_count, 0, "Cross-body cheat was incorrectly counted as a rep!")
        self.assertFalse(done, "rep_done should be False for rejected cross-body reach")
        self.assertIsNotNone(self.sm.last_rep_result)
        assert self.sm.last_rep_result is not None
        self.assertFalse(self.sm.last_rep_result.counted, "RepResult.counted must be False")
        self.assertEqual(self.sm.last_rep_result.quality_status, "REJECTED")
        self.assertTrue(
            any("CROSS_BODY" in f or "EXCESSIVE_LATERAL_WRIST_DISPLACEMENT" in f for f in self.sm.last_rep_result.detected_faults),
            f"Expected cross-body rejection fault, got: {self.sm.last_rep_result.detected_faults}",
        )

    def test_genuine_curl_counted(self) -> None:
        """A genuine curl staying in the sagittal plane on the working side must count correctly."""
        self.sm.update(
            160.0,
            timestamp_sec=0.0,
            upper_arm_angle=5.0,
            wrist_pos=(0.38, 0.75),
            shoulder_pos=(0.38, 0.25),
            contra_shoulder_pos=(0.62, 0.25),
            baseline_upper_arm_angle=5.0,
            body_scale=1.25,
        )

        trajectory = [
            (130.0, 0.38, 0.65),
            (100.0, 0.38, 0.55),
            (70.0, 0.38, 0.45),
            (45.0, 0.38, 0.35),
            (45.0, 0.38, 0.35),  # peak hold
            (70.0, 0.38, 0.45),
            (100.0, 0.38, 0.55),
            (130.0, 0.38, 0.65),
            (160.0, 0.38, 0.75),  # full extension
        ]

        done = False
        for t, (angle, wx, wy) in enumerate(trajectory, start=1):
            state, reps, rep_done = self.sm.update(
                angle,
                timestamp_sec=t * 0.2,
                upper_arm_angle=6.0,
                wrist_pos=(wx, wy),
                shoulder_pos=(0.38, 0.25),
                contra_shoulder_pos=(0.62, 0.25),
                baseline_upper_arm_angle=5.0,
                body_scale=1.25,
            )
            if rep_done:
                done = True

        self.assertEqual(self.sm.rep_count, 1, "Genuine curl should have incremented rep count")
        self.assertTrue(done, "rep_done should be True on rep completion")
        self.assertIsNotNone(self.sm.last_rep_result)
        assert self.sm.last_rep_result is not None
        self.assertTrue(self.sm.last_rep_result.counted, "RepResult.counted must be True")
        self.assertEqual(self.sm.last_rep_result.quality_status, "VALID")

    def test_hammer_curl_and_torso_variation_counted(self) -> None:
        """A neutral hammer curl with natural medial alignment and slight torso rotation must NOT be rejected."""
        # Right shoulder at 0.40, left shoulder at 0.64 (10 deg torso rotation)
        # Wrist at rest at 0.40, curling up slightly medial to wx=0.42 (natural hammer path)
        self.sm.update(
            160.0,
            timestamp_sec=0.0,
            upper_arm_angle=5.0,
            wrist_pos=(0.40, 0.75),
            shoulder_pos=(0.40, 0.25),
            contra_shoulder_pos=(0.64, 0.25),
            baseline_upper_arm_angle=5.0,
            body_scale=1.25,
        )

        trajectory = [
            (130.0, 0.41, 0.65),
            (100.0, 0.42, 0.55),
            (70.0, 0.42, 0.45),
            (45.0, 0.42, 0.35),
            (45.0, 0.42, 0.35),  # peak hold
            (70.0, 0.42, 0.45),
            (100.0, 0.42, 0.55),
            (130.0, 0.41, 0.65),
            (160.0, 0.40, 0.75),
        ]

        done = False
        for t, (angle, wx, wy) in enumerate(trajectory, start=1):
            state, reps, rep_done = self.sm.update(
                angle,
                timestamp_sec=t * 0.2,
                upper_arm_angle=6.0,
                wrist_pos=(wx, wy),
                shoulder_pos=(0.40, 0.25),
                contra_shoulder_pos=(0.64, 0.25),
                baseline_upper_arm_angle=5.0,
                body_scale=1.25,
            )
            if rep_done:
                done = True

        self.assertEqual(self.sm.rep_count, 1, "Hammer curl variation should be counted")
        self.assertTrue(done)
        self.assertIsNotNone(self.sm.last_rep_result)
        assert self.sm.last_rep_result is not None
        self.assertTrue(self.sm.last_rep_result.counted)
        self.assertEqual(self.sm.last_rep_result.quality_status, "VALID")


class TestCrossBodyCheatWaveDetector(unittest.TestCase):
    """Regression tests using use_wave_detector=True — the live app's actual default configuration.

    Round 6 root cause: the wave-detector path returned early before calling WristRisesValidityRule,
    so the cross-body checks were dead code in production.  This class proves the fix works under
    the exact configuration that runs during a real session.
    """

    def _make_sm(self) -> CurlStateMachine:
        from src.exercise.curl_state_machine import CurlThresholds
        thresholds = CurlThresholds(use_wave_detector=True, min_rep_duration_sec=0.40)
        return CurlStateMachine(thresholds=thresholds, side="right")

    def test_cross_body_cheat_rejected_wave_detector(self) -> None:
        """Cross-body shoulder-touch is rejected (counted=False, CROSS_BODY fault) under use_wave_detector=True."""
        sm = self._make_sm()

        # Extended rest
        sm.update(
            160.0, timestamp_sec=0.0, upper_arm_angle=5.0,
            wrist_pos=(0.38, 0.75),
            shoulder_pos=(0.38, 0.25), contra_shoulder_pos=(0.62, 0.25),
            baseline_upper_arm_angle=5.0, body_scale=1.25,
        )

        # Diagonal cross-body reach: wrist crosses midline and touches opposite shoulder at (0.58, 0.28)
        trajectory = [
            (130.0, 0.42, 0.65),
            (100.0, 0.48, 0.55),
            (70.0,  0.54, 0.42),
            (45.0,  0.58, 0.28),
            (45.0,  0.58, 0.28),  # peak hold at opposite shoulder
            (70.0,  0.54, 0.42),
            (100.0, 0.48, 0.55),
            (130.0, 0.42, 0.65),
            (160.0, 0.38, 0.75),  # return to rest
        ]

        rep_completed = False
        for step, (ang, wx, wy) in enumerate(trajectory, start=1):
            _, reps, done = sm.update(
                ang, timestamp_sec=step * 0.2, upper_arm_angle=6.0,
                wrist_pos=(wx, wy),
                shoulder_pos=(0.38, 0.25), contra_shoulder_pos=(0.62, 0.25),
                baseline_upper_arm_angle=5.0, body_scale=1.25,
            )
            if done:
                rep_completed = True

        self.assertTrue(rep_completed, "Wave detector should fire a rep_done=True even for rejected reps")
        self.assertEqual(sm.rep_count, 0, "Cross-body cheat must NOT be counted (use_wave_detector=True)")
        self.assertIsNotNone(sm.last_rep_result)
        assert sm.last_rep_result is not None
        self.assertFalse(sm.last_rep_result.counted, "RepResult.counted must be False")
        self.assertEqual(sm.last_rep_result.quality_status, "REJECTED")
        self.assertTrue(
            any("CROSS_BODY" in f or "EXCESSIVE_LATERAL_WRIST_DISPLACEMENT" in f
                for f in sm.last_rep_result.detected_faults),
            f"Expected CROSS_BODY fault, got: {sm.last_rep_result.detected_faults}",
        )

    def test_genuine_curl_counted_wave_detector(self) -> None:
        """A genuine sagittal-plane curl counts correctly under use_wave_detector=True."""
        sm = self._make_sm()

        sm.update(
            160.0, timestamp_sec=0.0, upper_arm_angle=5.0,
            wrist_pos=(0.38, 0.75),
            shoulder_pos=(0.38, 0.25), contra_shoulder_pos=(0.62, 0.25),
            baseline_upper_arm_angle=5.0, body_scale=1.25,
        )

        trajectory = [
            (130.0, 0.38, 0.65),
            (100.0, 0.38, 0.55),
            (70.0,  0.38, 0.45),
            (45.0,  0.38, 0.35),
            (45.0,  0.38, 0.35),  # peak hold
            (70.0,  0.38, 0.45),
            (100.0, 0.38, 0.55),
            (130.0, 0.38, 0.65),
            (160.0, 0.38, 0.75),
        ]

        done = False
        for step, (ang, wx, wy) in enumerate(trajectory, start=1):
            _, _, rep_done = sm.update(
                ang, timestamp_sec=step * 0.2, upper_arm_angle=6.0,
                wrist_pos=(wx, wy),
                shoulder_pos=(0.38, 0.25), contra_shoulder_pos=(0.62, 0.25),
                baseline_upper_arm_angle=5.0, body_scale=1.25,
            )
            if rep_done:
                done = True

        self.assertTrue(done)
        self.assertEqual(sm.rep_count, 1, "Genuine curl must count (use_wave_detector=True)")
        self.assertIsNotNone(sm.last_rep_result)
        assert sm.last_rep_result is not None
        self.assertTrue(sm.last_rep_result.counted)
        self.assertEqual(sm.last_rep_result.quality_status, "VALID")

    def test_hammer_curl_variation_counted_wave_detector(self) -> None:
        """Natural hammer-curl inward convergence with slight torso rotation is NOT rejected (use_wave_detector=True)."""
        sm = self._make_sm()

        sm.update(
            160.0, timestamp_sec=0.0, upper_arm_angle=5.0,
            wrist_pos=(0.40, 0.75),
            shoulder_pos=(0.40, 0.25), contra_shoulder_pos=(0.64, 0.25),
            baseline_upper_arm_angle=5.0, body_scale=1.25,
        )

        trajectory = [
            (130.0, 0.41, 0.65),
            (100.0, 0.42, 0.55),
            (70.0,  0.42, 0.45),
            (45.0,  0.42, 0.35),
            (45.0,  0.42, 0.35),  # peak hold
            (70.0,  0.42, 0.45),
            (100.0, 0.42, 0.55),
            (130.0, 0.41, 0.65),
            (160.0, 0.40, 0.75),
        ]

        done = False
        for step, (ang, wx, wy) in enumerate(trajectory, start=1):
            _, _, rep_done = sm.update(
                ang, timestamp_sec=step * 0.2, upper_arm_angle=6.0,
                wrist_pos=(wx, wy),
                shoulder_pos=(0.40, 0.25), contra_shoulder_pos=(0.64, 0.25),
                baseline_upper_arm_angle=5.0, body_scale=1.25,
            )
            if rep_done:
                done = True

        self.assertTrue(done)
        self.assertEqual(sm.rep_count, 1, "Hammer curl variation must count (use_wave_detector=True)")
        self.assertIsNotNone(sm.last_rep_result)
        assert sm.last_rep_result is not None
        self.assertTrue(sm.last_rep_result.counted)
        self.assertEqual(sm.last_rep_result.quality_status, "VALID")


if __name__ == "__main__":
    unittest.main()
