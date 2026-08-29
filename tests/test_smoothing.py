"""Unit tests for the temporal smoothing filter."""

import unittest

from src.exercise.smoothing import AngleSmoothingFilter


class TestAngleSmoothingFilter(unittest.TestCase):
    """Test exponential moving average angle smoothing."""

    def test_invalid_alpha(self):
        with self.assertRaises(ValueError):
            AngleSmoothingFilter(alpha=0.0)
        with self.assertRaises(ValueError):
            AngleSmoothingFilter(alpha=1.5)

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

    def test_none_value_handling(self):
        f = AngleSmoothingFilter(alpha=0.5, initial_value=90.0)
        val = f.filter(None)
        # Should preserve last valid estimate
        self.assertEqual(val, 90.0)

        f_empty = AngleSmoothingFilter(alpha=0.5)
        self.assertIsNone(f_empty.filter(None))

    def test_reset(self):
        f = AngleSmoothingFilter(alpha=0.5, initial_value=120.0)
        f.reset()
        self.assertIsNone(f.current_value)


if __name__ == "__main__":
    unittest.main()
