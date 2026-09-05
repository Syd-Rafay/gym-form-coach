"""Camera module responsible for webcam acquisition, frame reading, and cleanup.

This module is strictly decoupled from pose estimation or any workout domain logic.
"""

from typing import Optional, Tuple
import cv2
import numpy as np


class Camera:
    """Manages webcam capture or video file playback using OpenCV."""

    def __init__(
        self,
        camera_id: int = 0,
        video_path: Optional[str] = None,
        width: Optional[int] = 1280,
        height: Optional[int] = 720,
        target_fps: Optional[float] = 60.0,
        rotation: Optional[int] = None,
    ) -> None:
        """Initialize the camera or video input settings.

        Args:
            camera_id: Device index for webcam (default 0).
            video_path: Optional file path to a video to read instead of webcam.
            width: Optional target capture width in pixels.
            height: Optional target capture height in pixels.
            target_fps: Optional target frame rate for camera capture (default 60.0).
            rotation: Optional rotation in degrees (0, 90, 180, 270) to apply.
        """
        self.camera_id = camera_id
        self.video_path = video_path
        self.target_width = width
        self.target_height = height
        self.target_fps = target_fps
        self.rotation = rotation
        self._cap: Optional[cv2.VideoCapture] = None
        self._fps: float = 30.0
        self._rotation_code: Optional[int] = None

    @property
    def is_video(self) -> bool:
        """Return True if reading from a video file, False if live webcam."""
        return self.video_path is not None

    @property
    def fps(self) -> float:
        """Return the frame rate of the video source (default 30.0)."""
        return self._fps

    def open(self) -> bool:
        """Open the video capture device or video file.

        Returns:
            bool: True if video source was opened successfully, False otherwise.
        """
        if self._cap is not None and self._cap.isOpened():
            return True

        if self.video_path is not None:
            self._cap = cv2.VideoCapture(self.video_path)
        else:
            self._cap = cv2.VideoCapture(self.camera_id)

        if not self._cap.isOpened():
            return False

        # Detect orientation metadata (e.g. iPhone videos with 180 rotation tag)
        self._rotation_code = None
        meta = 0.0
        if self.video_path is not None and hasattr(cv2, "CAP_PROP_ORIENTATION_META"):
            try:
                meta = float(self._cap.get(cv2.CAP_PROP_ORIENTATION_META))
            except Exception:
                meta = 0.0

        effective_rot = self.rotation if self.rotation is not None else meta
        if effective_rot in (180, 180.0):
            self._rotation_code = cv2.ROTATE_180
        elif effective_rot in (90, 90.0):
            self._rotation_code = cv2.ROTATE_90_CLOCKWISE
        elif effective_rot in (270, 270.0):
            self._rotation_code = cv2.ROTATE_90_COUNTERCLOCKWISE

        if self.video_path is None:
            if self.target_width is not None:
                self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
            if self.target_height is not None:
                self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)
            if self.target_fps is not None:
                self._cap.set(cv2.CAP_PROP_FPS, self.target_fps)

        # Query source FPS safely
        try:
            val = self._cap.get(cv2.CAP_PROP_FPS)
            reported_fps = float(val)
            if reported_fps > 0 and not np.isnan(reported_fps):
                self._fps = reported_fps
            else:
                self._fps = float(self.target_fps) if self.target_fps else 30.0
        except (TypeError, ValueError):
            self._fps = float(self.target_fps) if self.target_fps else 30.0

        return True

    def is_opened(self) -> bool:
        """Check if camera device or video file is currently open and ready."""
        return self._cap is not None and self._cap.isOpened()

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read the next frame from the camera or video file.

        Returns:
            Tuple[bool, Optional[np.ndarray]]: (True, frame) if successful,
            (False, None) if frame read failed or end of file reached.
        """
        if not self.is_opened():
            if not self.open():
                return False, None

        assert self._cap is not None
        success, frame = self._cap.read()
        if not success or frame is None:
            return False, None

        if self._rotation_code is not None:
            frame = cv2.rotate(frame, self._rotation_code)

        # When reading video files, downscale if frame exceeds target resolution while preserving aspect ratio
        if self.video_path is not None and self.target_width is not None and self.target_height is not None:
            h, w = frame.shape[:2]
            if w > self.target_width or h > self.target_height:
                scale = min(self.target_width / w, self.target_height / h)
                new_w = max(1, int(w * scale))
                new_h = max(1, int(h * scale))
                frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

        return True, frame

    def grab_frame(self) -> bool:
        """Advance the video stream by 1 frame without decoding or resizing pixels."""
        if not self.is_opened():
            return False
        assert self._cap is not None
        return bool(self._cap.grab())

    def release(self) -> None:
        """Release the video capture hardware or file and free resources."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "Camera":
        """Context manager entry."""
        if not self.open():
            source_desc = (
                f"video file '{self.video_path}'"
                if self.video_path is not None
                else f"camera device at index {self.camera_id}"
            )
            raise RuntimeError(
                f"Failed to open {source_desc}. "
                "Please verify video file path or camera connection and permissions."
            )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit releasing camera resources."""
        self.release()
