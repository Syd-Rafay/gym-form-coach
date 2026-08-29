"""Unit tests for the SquatObservationMetrics and extraction helpers."""

import unittest

from src.geometry.metrics import SquatObservationMetrics, extract_squat_angles
from src.pose.landmarks import Landmark, PoseResult


class TestMetrics(unittest.TestCase):
    """Test SquatObservationMetrics dataclass and extract_squat_angles function."""

    def test_metrics_dataclass_defaults_and_dict(self):
        m = SquatObservationMetrics()
        self.assertIsNone(m.left_knee)
        self.assertIsNone(m.right_knee)
        self.assertIsNone(m.left_hip)
        self.assertIsNone(m.right_hip)
        self.assertIsNone(m.torso)

        d = m.to_dict()
        self.assertIn("left_knee", d)
        self.assertIn("right_knee", d)
        self.assertIn("left_hip", d)
        self.assertIn("right_hip", d)
        self.assertIn("torso", d)
        self.assertIn("left_elbow", d)
        self.assertIn("right_elbow", d)

    def test_extract_from_none_or_empty_pose(self):
        m_none = extract_squat_angles(None)
        self.assertIsInstance(m_none, SquatObservationMetrics)
        self.assertIsNone(m_none.left_knee)
        self.assertIsNone(m_none.left_elbow)

        m_empty = extract_squat_angles(PoseResult(has_pose=False, landmarks=[]))
        self.assertIsInstance(m_empty, SquatObservationMetrics)
        self.assertIsNone(m_empty.left_knee)
        self.assertIsNone(m_empty.left_elbow)

    def test_extract_full_synthetic_squat_and_curl_pose(self):
        landmarks = [
            Landmark(id=i, name=f"LM_{i}", x=0.0, y=0.0, visibility=1.0)
            for i in range(33)
        ]

        # Left leg & arm setup:
        # Shoulder: (0.5, 0.2)
        # Elbow:    (0.5, 0.4) [90 deg bent elbow with wrist at (0.3, 0.4)]
        # Wrist:    (0.3, 0.4)
        # Hip:      (0.5, 0.5)
        # Knee:     (0.5, 0.7)  -> Bent Knee
        # Ankle:    (0.3, 0.7)  -> 90 deg Knee
        landmarks[11] = Landmark(id=11, name="LEFT_SHOULDER", x=0.5, y=0.2, visibility=0.9)
        landmarks[13] = Landmark(id=13, name="LEFT_ELBOW", x=0.5, y=0.4, visibility=0.9)
        landmarks[15] = Landmark(id=15, name="LEFT_WRIST", x=0.3, y=0.4, visibility=0.9)
        landmarks[23] = Landmark(id=23, name="LEFT_HIP", x=0.5, y=0.5, visibility=0.9)
        landmarks[25] = Landmark(id=25, name="LEFT_KNEE", x=0.5, y=0.7, visibility=0.9)
        landmarks[27] = Landmark(id=27, name="LEFT_ANKLE", x=0.3, y=0.7, visibility=0.9)

        # Right side setup (standing straight, arm straight):
        # Shoulder: (0.6, 0.2)
        # Elbow:    (0.6, 0.35) [180 deg straight elbow with wrist at (0.6, 0.5)]
        # Wrist:    (0.6, 0.5)
        # Hip:      (0.6, 0.5)
        # Knee:     (0.6, 0.7)
        # Ankle:    (0.6, 0.9)  -> 180 deg Knee
        landmarks[12] = Landmark(id=12, name="RIGHT_SHOULDER", x=0.6, y=0.2, visibility=0.9)
        landmarks[14] = Landmark(id=14, name="RIGHT_ELBOW", x=0.6, y=0.35, visibility=0.9)
        landmarks[16] = Landmark(id=16, name="RIGHT_WRIST", x=0.6, y=0.5, visibility=0.9)
        landmarks[24] = Landmark(id=24, name="RIGHT_HIP", x=0.6, y=0.5, visibility=0.9)
        landmarks[26] = Landmark(id=26, name="RIGHT_KNEE", x=0.6, y=0.7, visibility=0.9)
        landmarks[28] = Landmark(id=28, name="RIGHT_ANKLE", x=0.6, y=0.9, visibility=0.9)

        pose = PoseResult(has_pose=True, landmarks=landmarks)
        metrics = extract_squat_angles(pose, min_visibility=0.5)

        self.assertIsNotNone(metrics.left_knee)
        self.assertAlmostEqual(metrics.left_knee, 90.0, places=3)

        self.assertIsNotNone(metrics.right_knee)
        self.assertAlmostEqual(metrics.right_knee, 180.0, places=3)

        self.assertIsNotNone(metrics.left_hip)
        self.assertAlmostEqual(metrics.left_hip, 180.0, places=3)

        self.assertIsNotNone(metrics.torso)
        self.assertAlmostEqual(metrics.torso, 0.0, places=3)

        self.assertIsNotNone(metrics.left_elbow)
        self.assertAlmostEqual(metrics.left_elbow, 90.0, places=3)

        self.assertIsNotNone(metrics.right_elbow)
        self.assertAlmostEqual(metrics.right_elbow, 180.0, places=3)

    def test_low_visibility_filtering(self):
        landmarks = [
            Landmark(id=i, name=f"LM_{i}", x=0.5, y=0.5, visibility=0.2)
            for i in range(33)
        ]
        pose = PoseResult(has_pose=True, landmarks=landmarks)
        metrics = extract_squat_angles(pose, min_visibility=0.5)

        self.assertIsNone(metrics.left_knee)
        self.assertIsNone(metrics.right_knee)
        self.assertIsNone(metrics.left_hip)
        self.assertIsNone(metrics.torso)
        self.assertIsNone(metrics.left_elbow)
        self.assertIsNone(metrics.right_elbow)


if __name__ == "__main__":
    unittest.main()
