"""Integration test for the end-to-end data pipeline."""

import unittest
from unittest.mock import MagicMock, patch
import numpy as np

from src.camera.camera import Camera
from src.pose.estimator import PoseEstimator
from src.pose.landmarks import PoseResult
from src.visualization.visualizer import PoseVisualizer


class TestPipelineIntegration(unittest.TestCase):
    """Test data flow: Camera -> Estimator -> Landmarks -> Visualizer."""

    @patch("src.camera.camera.cv2.VideoCapture")
    def test_pipeline_flow(self, mock_videocapture):
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_cap.read.return_value = (True, dummy_frame)
        mock_videocapture.return_value = mock_cap

        # 1. Camera
        camera = Camera(camera_id=0)
        success, frame = camera.read_frame()
        self.assertTrue(success)
        self.assertIsNotNone(frame)

        # 2. Pose Estimator
        estimator = PoseEstimator()
        pose_result = estimator.estimate(frame)
        self.assertIsInstance(pose_result, PoseResult)

        # 3. Visualizer
        visualizer = PoseVisualizer()
        output_frame = visualizer.render(frame, pose_result)
        self.assertEqual(output_frame.shape, (480, 640, 3))

        # 4. Clean up
        camera.release()
        estimator.close()

    def test_pipeline_with_geometry(self):
        """Verify geometry extraction integrates seamlessly with PoseResult."""
        from src.geometry import get_knee_angle
        from src.pose.landmarks import Landmark

        landmarks = [
            Landmark(id=i, name=f"LM_{i}", x=0.0, y=0.0, visibility=1.0)
            for i in range(33)
        ]
        # Set left leg landmarks (90 degree angle)
        landmarks[23] = Landmark(id=23, name="LEFT_HIP", x=0.5, y=0.4, visibility=0.95)
        landmarks[25] = Landmark(id=25, name="LEFT_KNEE", x=0.5, y=0.7, visibility=0.95)
        landmarks[27] = Landmark(id=27, name="LEFT_ANKLE", x=0.2, y=0.7, visibility=0.95)

        pose_result = PoseResult(has_pose=True, landmarks=landmarks)
        knee_angle = get_knee_angle(pose_result, side="left")

        self.assertIsNotNone(knee_angle)
        self.assertAlmostEqual(knee_angle, 90.0, places=4)


if __name__ == "__main__":
    unittest.main()
