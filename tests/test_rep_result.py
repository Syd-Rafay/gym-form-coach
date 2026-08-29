"""Unit tests for the RepResult data model."""

import unittest

from src.exercise.rep_result import RepResult


class TestRepResult(unittest.TestCase):
    """Verify metrics calculation and dictionary serialization on RepResult."""

    def test_rep_result_properties(self):
        rep = RepResult(
            rep_number=1,
            arm="left",
            start_time=1.0,
            end_time=3.5,
            duration=2.5,
            start_angle=155.0,
            minimum_angle=42.0,
            final_angle=150.0,
            range_of_motion=113.0,
            full_rom_achieved=True,
            quality_status="VALID",
        )
        self.assertEqual(rep.rep_number, 1)
        self.assertEqual(rep.arm, "left")
        self.assertAlmostEqual(rep.duration, 2.5)
        self.assertTrue(rep.full_rom_achieved)

        d = rep.to_dict()
        self.assertEqual(d["rep_number"], 1)
        self.assertEqual(d["arm"], "left")
        self.assertEqual(d["range_of_motion"], 113.0)
        self.assertEqual(d["quality_status"], "VALID")


if __name__ == "__main__":
    unittest.main()
