"""Camera module responsible for webcam acquisition, frame reading, and cleanup.

This module is strictly decoupled from pose estimation or any workout domain logic.
"""

from typing import Optional, Tuple
import cv2
import numpy as np


class Camera:
    """Manages webcam capture using OpenCV."""

    def __init__(
        self,
        camera_id: int = 0,
        width: Optional[int] = 1280,
        height: Optional[int] = 720,
    ) -> None:
        """Initialize the camera settings.

        Args:
            camera_id: Device index for webcam (default 0).
            width: Optional target capture width in pixels.
            height: Optional target capture height in pixels.
        """
        self.camera_id = camera_id
        self.target_width = width
        self.target_height = height
        self._cap: Optional[cv2.VideoCapture] = None

    def open(self) -> bool:
        """Open the video capture device.

        Returns:
            bool: True if camera was opened successfully, False otherwise.
        """
        if self._cap is not None and self._cap.isOpened():
            return True

        self._cap = cv2.VideoCapture(self.camera_id)
        if not self._cap.isOpened():
            return False

        if self.target_width is not None:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
        if self.target_height is not None:
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)

        return True

    def is_opened(self) -> bool:
        """Check if camera device is currently open and ready."""
        return self._cap is not None and self._cap.isOpened()

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read the next frame from the camera.

        Returns:
            Tuple[bool, Optional[np.ndarray]]: (True, frame) if successful,
            (False, None) if frame read failed or camera is not open.
        """
        if not self.is_opened():
            if not self.open():
                return False, None

        assert self._cap is not None
        success, frame = self._cap.read()
        if not success or frame is None:
            return False, None

        return True, frame

    def release(self) -> None:
        """Release the video capture hardware and free resources."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "Camera":
        """Context manager entry."""
        if not self.open():
            raise RuntimeError(
                f"Failed to open camera device at index {self.camera_id}. "
                "Please verify camera connection and permissions."
            )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit releasing camera resources."""
        self.release()
