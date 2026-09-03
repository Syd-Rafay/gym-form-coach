"""Unit tests verifying the separation of rep counting from rep quality evaluation."""

import unittest
from src.exercise.curl_state_machine import (
    CurlState,
    CurlStateMachine,
    CurlThresholds,
)
from src.exercise.tempo import TempoTarget


class TestRepQualitySeparation(unittest.TestCase):
    """Verifies that genuine bicep curls are counted (GOOD or BAD) while non-curls are not counted."""

    def setUp(self) -> None:
        self.target = TempoTarget(
            concentric_sec=1.5,
            peak_hold_sec=0.5,
            eccentric_sec=2.0,
            tolerance_sec=0.5,
        )
        self.thresholds = CurlThresholds(
            min_rep_duration_sec=0.5,
            min_contraction_hold_sec=0.1,
            tempo_target=self.target,
            max_upper_arm_deviation_deg=25.0,
            max_torso_deviation_deg=12.0,
            max_elbow_deviation=0.09,
            max_elbow_deviation_3d=0.14,
            max_wrist_lateral_deviation=0.12,
            min_wrist_vertical_travel=0.08,
            max_cross_body_lateral_deviation=0.20,
            min_wrist_shoulder_dist=0.07,
        )
        self.machine = CurlStateMachine(thresholds=self.thresholds, side="left")

    def test_ideal_curl_counted_good(self) -> None:
        """Ideal curl with stable elbow, stable upper arm, upright torso, and on-pace tempo is COUNTED + GOOD."""
        # 1. Starting at extension
        self.machine.update(
            160.0,
            timestamp_sec=0.0,
            upper_arm_angle=5.0,
            wrist_pos=(0.62, 0.75),
            shoulder_pos=(0.62, 0.25),
            elbow_pos=(0.62, 0.52),
            torso_angle=2.0,
            baseline_upper_arm_angle=5.0,
            baseline_torso_angle=2.0,
        )
        self.assertEqual(self.machine.state, CurlState.EXTENDED)

        # 2. Concentric curl (1.5s: from 0.2s to 1.7s)
        for angle, wy, t_sec in [
            (125.0, 0.68, 0.2),
            (95.0, 0.55, 0.7),
            (65.0, 0.45, 1.2),
            (42.0, 0.35, 1.7),
        ]:
            self.machine.update(
                angle,
                timestamp_sec=t_sec,
                upper_arm_angle=6.0,
                wrist_pos=(0.62, wy),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(0.62, 0.52),
                torso_angle=2.5,
                baseline_upper_arm_angle=5.0,
                baseline_torso_angle=2.0,
            )

        # 3. Peak contraction hold (0.5s: from 1.7s to 2.2s)
        for t_sec in [1.9, 2.2]:
            self.machine.update(
                42.0,
                timestamp_sec=t_sec,
                upper_arm_angle=6.0,
                wrist_pos=(0.62, 0.35),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(0.62, 0.52),
                torso_angle=2.5,
                baseline_upper_arm_angle=5.0,
                baseline_torso_angle=2.0,
            )

        # 4. Eccentric lowering (2.0s: from 2.2s to 4.2s)
        for angle, wy, t_sec in [
            (70.0, 0.45, 2.7),
            (100.0, 0.55, 3.2),
            (130.0, 0.65, 3.7),
            (160.0, 0.75, 4.2),
        ]:
            _, reps, done = self.machine.update(
                angle,
                timestamp_sec=t_sec,
                upper_arm_angle=5.0,
                wrist_pos=(0.62, wy),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(0.62, 0.52),
                torso_angle=2.0,
                baseline_upper_arm_angle=5.0,
                baseline_torso_angle=2.0,
            )

        self.assertTrue(done, "Rep must complete on finishing frame")
        self.assertEqual(self.machine.rep_count, 1, "Rep count must increment to 1")
        rep = self.machine.last_rep_result
        self.assertIsNotNone(rep)
        self.assertTrue(rep.counted, "Rep must be marked counted=True")
        self.assertEqual(rep.quality, "GOOD", "Ideal technique must be marked quality='GOOD'")
        self.assertEqual(rep.quality_faults, [], "Ideal rep should have no quality faults")

    def test_complete_curl_with_elbow_drift_counted_bad(self) -> None:
        """Curl that clearly completes but drifts the elbow forward is COUNTED + BAD."""
        # 1. Start extension
        self.machine.update(
            160.0,
            timestamp_sec=0.0,
            upper_arm_angle=5.0,
            wrist_pos=(0.62, 0.75),
            shoulder_pos=(0.62, 0.25),
            elbow_pos=(0.62, 0.52),
            torso_angle=2.0,
            baseline_upper_arm_angle=5.0,
            baseline_torso_angle=2.0,
        )

        # 2. Curl while drifting elbow upward/forward (ey moves from 0.52 to 0.35 -> dev = 0.17 > 0.09)
        for angle, wy, ey, t_sec in [
            (125.0, 0.68, 0.48, 0.2),
            (95.0, 0.55, 0.42, 0.7),
            (65.0, 0.45, 0.38, 1.2),
            (42.0, 0.35, 0.35, 1.7),
        ]:
            self.machine.update(
                angle,
                timestamp_sec=t_sec,
                upper_arm_angle=6.0,
                wrist_pos=(0.62, wy),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(0.62, ey),
                torso_angle=2.0,
                baseline_upper_arm_angle=5.0,
                baseline_torso_angle=2.0,
            )

        # 3. Peak hold (0.5s: 1.7s to 2.2s)
        for t_sec in [1.9, 2.2]:
            self.machine.update(
                42.0,
                timestamp_sec=t_sec,
                upper_arm_angle=6.0,
                wrist_pos=(0.62, 0.35),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(0.62, 0.35),
                torso_angle=2.0,
                baseline_upper_arm_angle=5.0,
                baseline_torso_angle=2.0,
            )

        # 4. Eccentric lowering (2.0s: 2.2s to 4.2s)
        for angle, wy, ey, t_sec in [
            (70.0, 0.45, 0.38, 2.7),
            (100.0, 0.55, 0.42, 3.2),
            (130.0, 0.65, 0.48, 3.7),
            (160.0, 0.75, 0.52, 4.2),
        ]:
            _, reps, done = self.machine.update(
                angle,
                timestamp_sec=t_sec,
                upper_arm_angle=5.0,
                wrist_pos=(0.62, wy),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(0.62, ey),
                torso_angle=2.0,
                baseline_upper_arm_angle=5.0,
                baseline_torso_angle=2.0,
            )

        self.assertTrue(done, "Completed curl must finish rep")
        self.assertEqual(self.machine.rep_count, 1, "Completed curl with elbow drift MUST still count")
        rep = self.machine.last_rep_result
        self.assertIsNotNone(rep)
        self.assertTrue(rep.counted)
        self.assertEqual(rep.quality, "BAD", "Elbow drift rep must be marked BAD")
        self.assertTrue(any("EXCESSIVE_ELBOW_DRIFT" in f for f in rep.quality_faults))

    def test_complete_curl_with_fast_tempo_counted_bad(self) -> None:
        """A curl performed at a rushed cadence is COUNTED + BAD with tempo advisories."""
        # 1. Start extension
        self.machine.update(
            160.0,
            timestamp_sec=0.0,
            upper_arm_angle=5.0,
            wrist_pos=(0.62, 0.75),
            shoulder_pos=(0.62, 0.25),
            elbow_pos=(0.62, 0.52),
            baseline_upper_arm_angle=5.0,
        )

        # 2. Fast concentric (0.3s instead of 1.5s)
        for angle, wy, t_sec in [(120.0, 0.65, 0.1), (90.0, 0.55, 0.2), (42.0, 0.35, 0.3)]:
            self.machine.update(
                angle,
                timestamp_sec=t_sec,
                upper_arm_angle=5.0,
                wrist_pos=(0.62, wy),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(0.62, 0.52),
                baseline_upper_arm_angle=5.0,
            )

        # 3. Negligible peak hold (0.1s instead of 0.5s)
        self.machine.update(
            42.0,
            timestamp_sec=0.4,
            upper_arm_angle=5.0,
            wrist_pos=(0.62, 0.35),
            shoulder_pos=(0.62, 0.25),
            elbow_pos=(0.62, 0.52),
            baseline_upper_arm_angle=5.0,
        )

        # 4. Fast eccentric (0.3s instead of 2.0s)
        for angle, wy, t_sec in [(80.0, 0.50, 0.5), (120.0, 0.65, 0.6), (160.0, 0.75, 0.7)]:
            _, reps, done = self.machine.update(
                angle,
                timestamp_sec=t_sec,
                upper_arm_angle=5.0,
                wrist_pos=(0.62, wy),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(0.62, 0.52),
                baseline_upper_arm_angle=5.0,
            )

        self.assertTrue(done, "Completed fast curl must finish rep")
        self.assertEqual(self.machine.rep_count, 1, "Fast tempo alone must NOT reject a rep")
        rep = self.machine.last_rep_result
        self.assertIsNotNone(rep)
        self.assertTrue(rep.counted)
        self.assertEqual(rep.quality, "BAD", "Paced-out rep must be marked BAD quality")
        self.assertTrue(any("FAST" in f for f in rep.quality_faults))

    def test_complete_curl_with_torso_compensation_counted_bad(self) -> None:
        """A curl accompanied by excessive torso sway is COUNTED + BAD."""
        # 1. Start extension
        self.machine.update(
            160.0,
            timestamp_sec=0.0,
            upper_arm_angle=5.0,
            wrist_pos=(0.62, 0.75),
            shoulder_pos=(0.62, 0.25),
            elbow_pos=(0.62, 0.52),
            torso_angle=0.0,
            baseline_upper_arm_angle=5.0,
            baseline_torso_angle=0.0,
        )

        # 2. Concentric with significant torso lean (swaying back to 18.0 deg > 12.0 deg max)
        for angle, wy, torso_deg, t_sec in [
            (130.0, 0.68, 6.0, 0.4),
            (95.0, 0.55, 12.0, 0.8),
            (65.0, 0.45, 16.0, 1.2),
            (42.0, 0.35, 18.0, 1.5),
        ]:
            self.machine.update(
                angle,
                timestamp_sec=t_sec,
                upper_arm_angle=5.0,
                wrist_pos=(0.62, wy),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(0.62, 0.52),
                torso_angle=torso_deg,
                baseline_upper_arm_angle=5.0,
                baseline_torso_angle=0.0,
            )

        # 3. Peak hold
        for t_sec in [1.7, 2.0]:
            self.machine.update(
                42.0,
                timestamp_sec=t_sec,
                upper_arm_angle=5.0,
                wrist_pos=(0.62, 0.35),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(0.62, 0.52),
                torso_angle=18.0,
                baseline_upper_arm_angle=5.0,
                baseline_torso_angle=0.0,
            )

        # 4. Lower down and return torso upright
        for angle, wy, torso_deg, t_sec in [
            (70.0, 0.45, 12.0, 2.5),
            (100.0, 0.55, 8.0, 3.0),
            (130.0, 0.65, 4.0, 3.5),
            (160.0, 0.75, 0.0, 4.0),
        ]:
            _, reps, done = self.machine.update(
                angle,
                timestamp_sec=t_sec,
                upper_arm_angle=5.0,
                wrist_pos=(0.62, wy),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(0.62, 0.52),
                torso_angle=torso_deg,
                baseline_upper_arm_angle=5.0,
                baseline_torso_angle=0.0,
            )

        self.assertTrue(done)
        self.assertEqual(self.machine.rep_count, 1, "Torso compensation curl must still be counted")
        rep = self.machine.last_rep_result
        self.assertIsNotNone(rep)
        self.assertTrue(rep.counted)
        self.assertEqual(rep.quality, "BAD")
        self.assertTrue(any("TORSO_COMPENSATION" in f for f in rep.quality_faults))

    def test_cross_body_movement_not_counted(self) -> None:
        """Diagonal reaching across the body to the other side is NOT COUNTED."""
        # 1. Start extension
        self.machine.update(
            160.0,
            timestamp_sec=0.0,
            upper_arm_angle=5.0,
            wrist_pos=(0.62, 0.75),
            shoulder_pos=(0.62, 0.25),
            elbow_pos=(0.62, 0.52),
            baseline_upper_arm_angle=5.0,
        )

        # 2. Reaches diagonally across the torso to the other side (wrist_x moves from 0.62 to 0.38, lat dev = 0.24 > 0.20)
        for angle, wx, wy, t_sec in [
            (120.0, 0.55, 0.65, 0.4),
            (90.0, 0.48, 0.55, 0.8),
            (60.0, 0.42, 0.45, 1.2),
            (42.0, 0.38, 0.35, 1.5),
        ]:
            self.machine.update(
                angle,
                timestamp_sec=t_sec,
                upper_arm_angle=5.0,
                wrist_pos=(wx, wy),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(0.62, 0.52),
                baseline_upper_arm_angle=5.0,
            )

        # 3. Peak hold
        for t_sec in [1.7, 2.0]:
            self.machine.update(
                42.0,
                timestamp_sec=t_sec,
                upper_arm_angle=5.0,
                wrist_pos=(0.38, 0.35),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(0.62, 0.52),
                baseline_upper_arm_angle=5.0,
            )

        # 4. Lower down
        for angle, wx, wy, t_sec in [
            (70.0, 0.42, 0.45, 2.5),
            (100.0, 0.48, 0.55, 3.0),
            (130.0, 0.55, 0.65, 3.5),
            (160.0, 0.62, 0.75, 4.0),
        ]:
            _, reps, done = self.machine.update(
                angle,
                timestamp_sec=t_sec,
                upper_arm_angle=5.0,
                wrist_pos=(wx, wy),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(0.62, 0.52),
                baseline_upper_arm_angle=5.0,
            )

        self.assertFalse(done, "Cross-body reach must NOT complete a rep")
        self.assertEqual(self.machine.rep_count, 0, "Rep count must remain 0 for non-curl")
        rep = self.machine.last_rep_result
        self.assertIsNotNone(rep)
        self.assertFalse(rep.counted, "Rep must be marked counted=False")
        self.assertEqual(rep.quality_status, "REJECTED")
        self.assertTrue(any("CROSS_BODY_REACH" in f for f in rep.detected_faults))

    def test_incomplete_curl_not_counted(self) -> None:
        """Arm starts to curl but returns without reaching contraction; NOT COUNTED."""
        # 1. Start extension
        self.machine.update(
            160.0,
            timestamp_sec=0.0,
            upper_arm_angle=5.0,
            wrist_pos=(0.62, 0.75),
            shoulder_pos=(0.62, 0.25),
            elbow_pos=(0.62, 0.52),
            baseline_upper_arm_angle=5.0,
        )

        # 2. Curl partially to only 85 deg (never reaches contraction angle 50.0 deg)
        for angle, wy, t_sec in [(130.0, 0.68, 0.4), (105.0, 0.60, 0.8), (85.0, 0.52, 1.2)]:
            self.machine.update(
                angle,
                timestamp_sec=t_sec,
                upper_arm_angle=5.0,
                wrist_pos=(0.62, wy),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(0.62, 0.52),
                baseline_upper_arm_angle=5.0,
            )

        # 3. Abandon rep and return straight to extension
        for angle, wy, t_sec in [(110.0, 0.60, 1.6), (135.0, 0.68, 2.0), (160.0, 0.75, 2.4)]:
            _, reps, done = self.machine.update(
                angle,
                timestamp_sec=t_sec,
                upper_arm_angle=5.0,
                wrist_pos=(0.62, wy),
                shoulder_pos=(0.62, 0.25),
                elbow_pos=(0.62, 0.52),
                baseline_upper_arm_angle=5.0,
            )

        self.assertFalse(done, "Incomplete curl must NOT complete a rep")
        self.assertEqual(self.machine.rep_count, 0, "Rep count must remain 0")
        self.assertIsNone(self.machine.last_rep_result, "No rep record should be created for aborted partial curl")


if __name__ == "__main__":
    unittest.main()
