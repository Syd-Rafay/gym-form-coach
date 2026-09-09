"""Unit tests for the temporal smoothing filter."""

import unittest

from src.exercise.smoothing import AngleSmoothingFilter


class TestAngleSmoothingFilter(unittest.TestCase):
    """Test exponential moving average angle smoothing."""

    def test_invalid_alpha_or_missing_frames(self):
        with self.assertRaises(ValueError):
            AngleSmoothingFilter(alpha=0.0)
        with self.assertRaises(ValueError):
            AngleSmoothingFilter(alpha=1.5)
        with self.assertRaises(ValueError):
            AngleSmoothingFilter(max_missing_frames=0)

    def test_first_value_initialization(self):
        f = AngleSmoothingFilter(alpha=0.5)
        self.assertIsNone(f.current_value)

        val = f.filter(100.0)
        self.assertEqual(val, 100.0)
        self.assertEqual(f.current_value, 100.0)

    def test_smoothing_progression(self):
        f = AngleSmoothingFilter(alpha=0.5, initial_value=100.0)
        # Step change from 100 to 50
        val1 = f.filter(50.0)  # 0.5*50 + 0.5*100 = 75.0
        self.assertAlmostEqual(val1, 75.0, places=4)

        val2 = f.filter(50.0)  # 0.5*50 + 0.5*75 = 62.5
        self.assertAlmostEqual(val2, 62.5, places=4)

    def test_short_dropout_preserves_state(self):
        f = AngleSmoothingFilter(alpha=0.5, initial_value=90.0, max_missing_frames=5)
        # 3 missing frames (< 5)
        for _ in range(3):
            val = f.filter(None)
            self.assertEqual(val, 90.0)
        self.assertEqual(f.missing_count, 3)

    def test_prolonged_dropout_resets_state(self):
        f = AngleSmoothingFilter(alpha=0.5, initial_value=90.0, max_missing_frames=5)
        # 5 missing frames (>= max_missing_frames)
        for _ in range(5):
            val = f.filter(None)
        self.assertIsNone(val)
        self.assertIsNone(f.current_value)

    def test_none_value_handling_initial_empty(self):
        f_empty = AngleSmoothingFilter(alpha=0.5)
        self.assertIsNone(f_empty.filter(None))

    def test_reset(self):
        f = AngleSmoothingFilter(alpha=0.5, initial_value=120.0)
        f.reset()
        self.assertIsNone(f.current_value)

    def test_dual_path_detector_preserves_peak_minima(self):
        f = AngleSmoothingFilter(alpha=0.65, median_window=1)

        smoothed_values = []
        detector_values = []
        for value in [100.0, 95.0, 90.0, 80.0]:
            smoothed, detector = f.filter_pair(value)
            smoothed_values.append(smoothed)
            detector_values.append(detector)

        self.assertLess(detector_values[-1], smoothed_values[-1])
        self.assertLess(abs(detector_values[-1] - 80.0), abs(smoothed_values[-1] - 80.0))


if __name__ == "__main__":
    unittest.main()
