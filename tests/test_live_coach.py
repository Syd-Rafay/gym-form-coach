"""Unit tests for the LiveFormCoach module (Architecture 3)."""

import unittest
from src.geometry.metrics import SquatObservationMetrics
from src.ml.live_coach import LiveFormCoach


class TestLiveFormCoach(unittest.TestCase):
    """Test suite verifying frame-by-frame live coaching detection and visual cues."""

    def setUp(self):
        self.coach = LiveFormCoach()

    def test_clean_rep_has_no_cues(self):
        """Verify textbook movement generates zero warning cues."""
        clean_metrics = SquatObservationMetrics(
            left_elbow=100.0,
            right_elbow=100.0,
            left_upper_arm=6.0,
            right_upper_arm=6.0,
            torso=4.0,
        )
        state = self.coach.evaluate_frame(
            metrics=clean_metrics,
            timestamp_sec=1.0,
            left_arm_state="CURLING",
            right_arm_state="CURLING",
        )
        self.assertEqual(len(state.cues), 0)
        self.assertFalse(state.is_elbow_flaring_left)
        self.assertFalse(state.is_torso_leaning)
        self.assertFalse(state.is_dropping_too_fast)

    def test_elbow_flare_triggers_visual_cue(self):
        """Verify elbow flaring out past threshold triggers warning cue."""
        flare_metrics = SquatObservationMetrics(
            left_elbow=80.0,
            left_upper_arm=28.0,  # Severe elbow flare
            torso=5.0,
        )
        state = self.coach.evaluate_frame(
            metrics=flare_metrics,
            timestamp_sec=1.0,
            left_arm_state="CURLING",
        )
        self.assertTrue(state.is_elbow_flaring_left)
        self.assertEqual(len(state.cues), 1)
        self.assertEqual(state.cues[0].category, "elbow_flare")
        self.assertEqual(state.cues[0].severity, "warning")
        self.assertIn("PINNED", state.cues[0].message)

    def test_torso_lean_triggers_posture_alert(self):
        """Verify backward torso lean triggers posture warning."""
        lean_metrics = SquatObservationMetrics(
            left_elbow=85.0,
            left_upper_arm=8.0,
            torso=22.0,  # Severe back sway
        )
        state = self.coach.evaluate_frame(
            metrics=lean_metrics,
            timestamp_sec=1.0,
            left_arm_state="CURLING",
        )
        self.assertTrue(state.is_torso_leaning)
        self.assertTrue(any(c.category == "torso_lean" for c in state.cues))

    def test_uncontrolled_descent_triggers_speed_warning(self):
        """Verify dropping dumbbell too fast during uncurling triggers cadence alert."""
        # Frame 1: At peak contraction
        m1 = SquatObservationMetrics(left_elbow=50.0, torso=4.0)
        self.coach.evaluate_frame(m1, timestamp_sec=1.0, left_arm_state="UNCURLING")

        # Frame 2-4: Dropping fast
        for i in range(1, 5):
            # Elbow opens from 50 to 125 in 0.12 seconds (>600 deg/s)
            m = SquatObservationMetrics(left_elbow=50.0 + i * 20.0, torso=4.0)
            state = self.coach.evaluate_frame(
                metrics=m,
                timestamp_sec=1.0 + (i * 0.033),
                left_arm_state="UNCURLING",
            )

        self.assertTrue(state.is_dropping_too_fast)
        self.assertTrue(any(c.category == "speed_warning" for c in state.cues))


if __name__ == "__main__":
    unittest.main()
