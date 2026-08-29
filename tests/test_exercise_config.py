"""Unit tests for ExerciseConfig and CurlGripVariation."""

import unittest

from src.exercise.config import (
    CurlGripVariation,
    ExerciseConfig,
    ExerciseType,
    GripVerificationResult,
    GripVerificationStatus,
)


class TestExerciseConfig(unittest.TestCase):
    """Test exercise configuration, variations, and grip verification hooks."""

    def test_supported_variations(self):
        """Verify all three required curl variations exist."""
        self.assertEqual(CurlGripVariation.SUPINATED.value, "supinated")
        self.assertEqual(CurlGripVariation.NEUTRAL.value, "neutral")
        self.assertEqual(CurlGripVariation.PRONATED.value, "pronated")

    def test_variation_parsing(self):
        """Test case-insensitive and alias parsing."""
        self.assertEqual(CurlGripVariation.from_string("supinated"), CurlGripVariation.SUPINATED)
        self.assertEqual(CurlGripVariation.from_string("Standard"), CurlGripVariation.SUPINATED)
        self.assertEqual(CurlGripVariation.from_string("Hammer"), CurlGripVariation.NEUTRAL)
        self.assertEqual(CurlGripVariation.from_string("neutral"), CurlGripVariation.NEUTRAL)
        self.assertEqual(CurlGripVariation.from_string("Reverse"), CurlGripVariation.PRONATED)
        self.assertEqual(CurlGripVariation.from_string("PRONATED"), CurlGripVariation.PRONATED)

        with self.assertRaises(ValueError):
            CurlGripVariation.from_string("invalid_grip")

    def test_exercise_config_defaults(self):
        config = ExerciseConfig()
        self.assertEqual(config.exercise_type, ExerciseType.BICEP_CURL)
        self.assertEqual(config.selected_variation, CurlGripVariation.SUPINATED)
        self.assertEqual(config.target_reps, 10)
        self.assertIn("Standard", config.variation_display_name)

    def test_set_variation(self):
        config = ExerciseConfig()
        config.set_variation(CurlGripVariation.NEUTRAL)
        self.assertEqual(config.selected_variation, CurlGripVariation.NEUTRAL)
        self.assertIn("Hammer", config.variation_display_name)

    def test_grip_verification_deferred(self):
        """Verify that automatic grip verification explicitly defaults to DEFERRED."""
        ver = GripVerificationResult(requested_variation=CurlGripVariation.NEUTRAL)
        self.assertEqual(ver.status, GripVerificationStatus.DEFERRED)
        self.assertIn("deferred", ver.notes.lower())


if __name__ == "__main__":
    unittest.main()
