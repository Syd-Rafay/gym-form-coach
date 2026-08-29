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

    def test_none_frame(self):
        result = self.estimator.estimate(None)
        self.assertIsInstance(result, PoseResult)
        self.assertFalse(result.has_pose)

    def test_context_manager(self):
        with PoseEstimator() as est:
            dummy = np.zeros((100, 100, 3), dtype=np.uint8)
            res = est.estimate(dummy)
            self.assertFalse(res.has_pose)


if __name__ == "__main__":
    unittest.main()
