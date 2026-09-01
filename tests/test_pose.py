"""Unit tests for the Pose estimation and Landmark modules."""

import unittest
import numpy as np

from src.pose.landmarks import (
    POSE_CONNECTIONS,
    POSE_LANDMARK_NAMES,
    Landmark,
    PoseResult,
)
from src.pose.estimator import PoseEstimator


class TestPoseLandmarks(unittest.TestCase):
    """Test Landmark and PoseResult data structures."""

    def test_landmark_creation(self):
        lm = Landmark(id=11, name="LEFT_SHOULDER", x=0.5, y=0.4, z=-0.1, visibility=0.95)
        self.assertEqual(lm.id, 11)
        self.assertEqual(lm.name, "LEFT_SHOULDER")
        self.assertEqual(lm.x, 0.5)
        self.assertEqual(lm.y, 0.4)
        self.assertEqual(lm.z, -0.1)
        self.assertEqual(lm.visibility, 0.95)

    def test_pose_result_queries(self):
        lm0 = Landmark(id=0, name="NOSE", x=0.5, y=0.2, z=0.0, visibility=0.99)
        lm11 = Landmark(id=11, name="LEFT_SHOULDER", x=0.6, y=0.4, z=0.0, visibility=0.9)
        result = PoseResult(has_pose=True, landmarks=[lm0, lm11])

        self.assertTrue(result.has_pose)
        self.assertEqual(result.get_landmark_by_id(0), lm0)
        self.assertEqual(result.get_landmark_by_name("LEFT_SHOULDER"), lm11)
        self.assertEqual(result.get_landmark_by_name("left_shoulder"), lm11)
        self.assertIsNone(result.get_landmark_by_id(99))
        self.assertIsNone(result.get_landmark_by_name("UNKNOWN"))

    def test_world_landmarks_creation_and_queries(self):
        w_lm0 = Landmark(id=0, name="NOSE", x=0.0, y=-0.5, z=0.1, visibility=0.99)
        w_lm11 = Landmark(id=11, name="LEFT_SHOULDER", x=-0.2, y=-0.2, z=0.05, visibility=0.95)
        
        result = PoseResult(
            has_pose=True,
            landmarks=[],
            world_landmarks=[w_lm0, w_lm11],
        )

        self.assertTrue(result.has_pose)
        self.assertTrue(result.has_world_landmarks)
        self.assertEqual(result.get_world_landmark_by_id(0), w_lm0)
        self.assertEqual(result.get_world_landmark(11), w_lm11)
        self.assertEqual(result.get_world_landmark_by_name("LEFT_SHOULDER"), w_lm11)
        self.assertEqual(result.get_world_landmark_by_name("left_shoulder"), w_lm11)
        self.assertIsNone(result.get_world_landmark_by_id(99))
        self.assertIsNone(result.get_world_landmark_by_name("NONEXISTENT"))

    def test_pose_result_defaults_without_world_landmarks(self):
        lm0 = Landmark(id=0, name="NOSE", x=0.5, y=0.2, z=0.0, visibility=0.99)
        result = PoseResult(has_pose=True, landmarks=[lm0])

        self.assertFalse(result.has_world_landmarks)
        self.assertEqual(result.world_landmarks, [])
        self.assertIsNone(result.get_world_landmark_by_id(0))
        self.assertIsNone(result.get_world_landmark_by_name("NOSE"))

    def test_pose_connections_and_names(self):
        self.assertEqual(len(POSE_LANDMARK_NAMES), 33)
        self.assertIn("NOSE", POSE_LANDMARK_NAMES.values())
        self.assertIn("LEFT_HIP", POSE_LANDMARK_NAMES.values())
        self.assertIn("RIGHT_ANKLE", POSE_LANDMARK_NAMES.values())
        self.assertGreater(len(POSE_CONNECTIONS), 20)


class TestPoseEstimator(unittest.TestCase):
    """Test MediaPipe PoseEstimator integration."""

    def setUp(self):
        self.estimator = PoseEstimator(min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def tearDown(self):
        self.estimator.close()

    def test_empty_or_black_frame(self):
        """Black frame should return a clean PoseResult without crashing."""
        black_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = self.estimator.estimate(black_frame)
        self.assertIsInstance(result, PoseResult)
        # Black frame contains no person
        self.assertFalse(result.has_pose)
        self.assertEqual(len(result.landmarks), 0)
        self.assertEqual(len(result.world_landmarks), 0)
        self.assertFalse(result.has_world_landmarks)

    def test_none_frame(self):
        result = self.estimator.estimate(None)
        self.assertIsInstance(result, PoseResult)
        self.assertFalse(result.has_pose)
        self.assertEqual(len(result.world_landmarks), 0)

    def test_context_manager(self):
        with PoseEstimator() as est:
            dummy = np.zeros((100, 100, 3), dtype=np.uint8)
            res = est.estimate(dummy)
            self.assertFalse(res.has_pose)

    def test_estimator_populates_world_landmarks_mock(self):
        """Verify estimator correctly extracts both 2D and 3D world landmarks when provided."""
        from unittest.mock import MagicMock

        class MockMPLandmark:
            def __init__(self, x, y, z, visibility=0.9):
                self.x = x
                self.y = y
                self.z = z
                self.visibility = visibility

        mock_results = MagicMock()
        mock_results.pose_landmarks.landmark = [
            MockMPLandmark(0.5, 0.5, 0.0, 0.95),
            MockMPLandmark(0.6, 0.6, -0.1, 0.85),
        ]
        mock_results.pose_world_landmarks.landmark = [
            MockMPLandmark(0.01, -0.25, 0.05, 0.95),
            MockMPLandmark(0.15, -0.10, -0.02, 0.85),
        ]

        self.estimator._pose.process = MagicMock(return_value=mock_results)

        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        res = self.estimator.estimate(dummy_frame)

        self.assertTrue(res.has_pose)
        self.assertTrue(res.has_world_landmarks)
        self.assertEqual(len(res.landmarks), 2)
        self.assertEqual(len(res.world_landmarks), 2)

        # Verify 2D landmark
        lm0 = res.get_landmark_by_id(0)
        self.assertIsNotNone(lm0)
        self.assertAlmostEqual(lm0.x, 0.5)
        self.assertAlmostEqual(lm0.y, 0.5)

        # Verify 3D world landmark
        wlm0 = res.get_world_landmark_by_id(0)
        self.assertIsNotNone(wlm0)
        self.assertEqual(wlm0.name, "NOSE")
        self.assertAlmostEqual(wlm0.x, 0.01)
        self.assertAlmostEqual(wlm0.y, -0.25)
        self.assertAlmostEqual(wlm0.z, 0.05)
        self.assertAlmostEqual(wlm0.visibility, 0.95)

    def test_estimator_handles_missing_world_landmarks_mock(self):
        """Verify estimator handles case where MediaPipe outputs None for pose_world_landmarks."""
        from unittest.mock import MagicMock

        class MockMPLandmark:
            def __init__(self, x, y, z, visibility=0.9):
                self.x = x
                self.y = y
                self.z = z
                self.visibility = visibility

        mock_results = MagicMock()
        mock_results.pose_landmarks.landmark = [
            MockMPLandmark(0.5, 0.5, 0.0, 0.95),
        ]
        mock_results.pose_world_landmarks = None

        self.estimator._pose.process = MagicMock(return_value=mock_results)

        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        res = self.estimator.estimate(dummy_frame)

        self.assertTrue(res.has_pose)
        self.assertFalse(res.has_world_landmarks)
        self.assertEqual(len(res.landmarks), 1)
        self.assertEqual(len(res.world_landmarks), 0)
        self.assertIsNone(res.get_world_landmark_by_id(0))


if __name__ == "__main__":
    unittest.main()
