"""Unit tests for the Visualization module."""

import unittest
import numpy as np

from src.pose.landmarks import Landmark, PoseResult
from src.visualization.visualizer import PoseVisualizer


class TestPoseVisualizer(unittest.TestCase):
    """Test visualizer rendering, FPS calculations, and status badges."""

    def setUp(self):
        self.visualizer = PoseVisualizer()

    def test_fps_calculation(self):
        fps1 = self.visualizer.update_fps()
        self.assertGreaterEqual(fps1, 0.0)

    def test_render_with_no_pose(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        no_pose = PoseResult(has_pose=False, landmarks=[])
        rendered = self.visualizer.render(frame, no_pose)

        self.assertEqual(rendered.shape, (480, 640, 3))
        # Verify frame has some drawn text (pixel values changed from pure black)
        self.assertGreater(np.sum(rendered), 0)

    def test_render_with_mock_pose(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Create a set of 33 dummy landmarks with high visibility
        landmarks = [
            Landmark(id=i, name=f"LM_{i}", x=0.5, y=0.5, z=0.0, visibility=0.9)
            for i in range(33)
        ]
        pose = PoseResult(has_pose=True, landmarks=landmarks)

        rendered = self.visualizer.render(frame, pose)
        self.assertEqual(rendered.shape, (480, 640, 3))
        self.assertGreater(np.sum(rendered), 0)

    def test_low_visibility_filtering(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Landmarks with visibility below threshold should not crash and be skipped
        landmarks = [
            Landmark(id=i, name=f"LM_{i}", x=0.5, y=0.5, z=0.0, visibility=0.1)
            for i in range(33)
        ]
        pose = PoseResult(has_pose=True, landmarks=landmarks)
        rendered = self.visualizer.render(frame, pose)
        self.assertEqual(rendered.shape, (480, 640, 3))

    def test_render_with_metrics_and_recording(self):
        from src.geometry.metrics import SquatObservationMetrics

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        no_pose = PoseResult(has_pose=False, landmarks=[])
        metrics = SquatObservationMetrics(
            left_knee=95.0,
            right_knee=92.0,
            left_hip=100.0,
            right_hip=102.0,
            torso=15.0,
        )

        rendered = self.visualizer.render(
            frame, no_pose, metrics=metrics, is_recording=True
        )
        self.assertEqual(rendered.shape, (480, 640, 3))
        self.assertGreater(np.sum(rendered), 0)

    def test_render_with_curl_result(self):
        from src.exercise.curl_state_machine import CurlState
        from src.exercise.curl_tracker import CurlTrackingResult
        from src.geometry.metrics import SquatObservationMetrics

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        no_pose = PoseResult(has_pose=False, landmarks=[])
        metrics = SquatObservationMetrics(left_elbow=45.0, right_elbow=160.0)
        curl_res = CurlTrackingResult(
            left_state=CurlState.CONTRACTED,
            right_state=CurlState.EXTENDED,
            left_reps=3,
            right_reps=2,
            left_raw_angle=45.0,
            right_raw_angle=160.0,
        )

        rendered = self.visualizer.render(
            frame, no_pose, metrics=metrics, curl_result=curl_res, is_recording=False
        )
        self.assertEqual(rendered.shape, (480, 640, 3))
        self.assertGreater(np.sum(rendered), 0)


if __name__ == "__main__":
    unittest.main()
