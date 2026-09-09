"""Unit tests for the Camera module."""

import unittest
from unittest.mock import MagicMock, patch
import numpy as np

from src.camera.camera import Camera


class TestCamera(unittest.TestCase):
    """Test camera initialization, open, read, and release behaviors."""

    def test_camera_initialization(self):
        cam = Camera(camera_id=0, width=640, height=480)
        self.assertEqual(cam.camera_id, 0)
        self.assertEqual(cam.target_width, 640)
        self.assertEqual(cam.target_height, 480)
        self.assertFalse(cam.is_opened())

    @patch("src.camera.camera.cv2.VideoCapture")
    def test_camera_open_success(self, mock_videocapture):
        mock_cap_instance = MagicMock()
        mock_cap_instance.isOpened.return_value = True
        mock_videocapture.return_value = mock_cap_instance

        cam = Camera(camera_id=0, width=1280, height=720)
        self.assertTrue(cam.open())
        self.assertTrue(cam.is_opened())
        mock_videocapture.assert_called_once_with(0)

    @patch("src.camera.camera.cv2.VideoCapture")
    def test_camera_open_failure(self, mock_videocapture):
        mock_cap_instance = MagicMock()
        mock_cap_instance.isOpened.return_value = False
        mock_videocapture.return_value = mock_cap_instance

        cam = Camera(camera_id=99)
        self.assertFalse(cam.open())
        self.assertFalse(cam.is_opened())

    @patch("src.camera.camera.cv2.VideoCapture")
    def test_camera_read_frame_success(self, mock_videocapture):
        mock_cap_instance = MagicMock()
        mock_cap_instance.isOpened.return_value = True
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_cap_instance.read.return_value = (True, dummy_frame)
        mock_videocapture.return_value = mock_cap_instance

        cam = Camera(camera_id=0)
        success, frame = cam.read_frame()
        self.assertTrue(success)
        self.assertIsNotNone(frame)
        self.assertEqual(frame.shape, (480, 640, 3))

    @patch("src.camera.camera.cv2.VideoCapture")
    def test_camera_read_frame_failure(self, mock_videocapture):
        mock_cap_instance = MagicMock()
        mock_cap_instance.isOpened.return_value = True
        mock_cap_instance.read.return_value = (False, None)
        mock_videocapture.return_value = mock_cap_instance

        cam = Camera(camera_id=0)
        success, frame = cam.read_frame()
        self.assertFalse(success)
        self.assertIsNone(frame)

    @patch("src.camera.camera.cv2.VideoCapture")
    def test_camera_release_and_context_manager(self, mock_videocapture):
        mock_cap_instance = MagicMock()
        mock_cap_instance.isOpened.return_value = True
        mock_videocapture.return_value = mock_cap_instance

        with Camera(camera_id=0) as cam:
            self.assertTrue(cam.is_opened())

        mock_cap_instance.release.assert_called_once()
        self.assertFalse(cam.is_opened())

    def test_video_initialization(self):
        cam = Camera(video_path="curls.mp4", width=1280, height=720)
        self.assertEqual(cam.video_path, "curls.mp4")
        self.assertTrue(cam.is_video)
        self.assertEqual(cam.fps, 30.0)

    @patch("src.camera.camera.cv2.VideoCapture")
    def test_video_open_success_and_fps(self, mock_videocapture):
        mock_cap_instance = MagicMock()
        mock_cap_instance.isOpened.return_value = True
        mock_cap_instance.get.return_value = 29.97
        mock_videocapture.return_value = mock_cap_instance

        cam = Camera(video_path="curls.mp4")
        self.assertTrue(cam.open())
        self.assertTrue(cam.is_opened())
        self.assertAlmostEqual(cam.fps, 29.97)
        mock_videocapture.assert_called_once_with("curls.mp4")

    @patch("src.camera.camera.cv2.VideoCapture")
    def test_video_read_frame_with_downscaling(self, mock_videocapture):
        mock_cap_instance = MagicMock()
        mock_cap_instance.isOpened.return_value = True
        # 1920x1080 frame
        large_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        mock_cap_instance.read.return_value = (True, large_frame)
        mock_videocapture.return_value = mock_cap_instance

        cam = Camera(video_path="curls.mp4", width=1280, height=720)
        success, frame = cam.read_frame()
        self.assertTrue(success)
        self.assertIsNotNone(frame)
        # Scaled down to fit within 1280x720: 1920x1080 -> 1280x720
        self.assertEqual(frame.shape, (720, 1280, 3))

    @patch("src.camera.camera.cv2.VideoCapture")
    def test_read_frame_returns_source_timestamp(self, mock_videocapture):
        mock_cap_instance = MagicMock()
        mock_cap_instance.isOpened.return_value = True
        mock_cap_instance.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
        mock_cap_instance.get.return_value = 1234.0
        mock_videocapture.return_value = mock_cap_instance

        cam = Camera(camera_id=0)
        success, frame, timestamp = cam.read_frame(return_timestamp=True)

        self.assertTrue(success)
        self.assertIsNotNone(frame)
        self.assertAlmostEqual(timestamp, 1.234)

    @patch("src.camera.camera.cv2.VideoCapture")
    def test_capture_thread_exposes_latest_packet_timestamp(self, mock_videocapture):
        mock_cap_instance = MagicMock()
        mock_cap_instance.isOpened.return_value = True
        mock_cap_instance.read.side_effect = [
            (True, np.zeros((480, 640, 3), dtype=np.uint8)),
            (False, None),
        ]
        mock_cap_instance.get.return_value = 2000.0
        mock_videocapture.return_value = mock_cap_instance

        cam = Camera(camera_id=0)
        cam.start_capture_thread()
        try:
            packet = cam.get_latest_frame()
            self.assertIsNotNone(packet)
            self.assertAlmostEqual(packet.timestamp_sec, 2.0)
            self.assertEqual(packet.frame.shape, (480, 640, 3))
        finally:
            cam.stop_capture_thread()


if __name__ == "__main__":
    unittest.main()
