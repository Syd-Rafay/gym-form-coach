"""Camera module responsible for webcam acquisition, frame reading, and cleanup.

This module is strictly decoupled from pose estimation or any workout domain logic.
"""

import threading
import time
import queue
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class FramePacket:
    """A captured frame together with the source timestamp assigned at acquisition time."""

    frame: np.ndarray
    timestamp_sec: float
    frame_index: int = 0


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
        self._capture_thread: Optional[threading.Thread] = None
        self._capture_stop_event = threading.Event()
        self._capture_queue: "queue.Queue[FramePacket]" = queue.Queue(maxsize=120)
        self._latest_packet: Optional[FramePacket] = None
        self._packet_lock = threading.Lock()
        self._frame_index = 0
        self._source_epoch_sec = time.monotonic()
        self._capture_started_monotonic: Optional[float] = None
        self._capture_frames_seen: int = 0
        self._dropped_frames_count: int = 0
        self._last_drop_warn_sec: float = 0.0
        self._capture_fps: float = 0.0

    @property
    def is_video(self) -> bool:
        """Return True if reading from a video file, False if live webcam."""
        return self.video_path is not None

    @property
    def fps(self) -> float:
        """Return the frame rate of the video source (default 30.0)."""
        return self._fps

    @property
    def dropped_frames_count(self) -> int:
        """Return the number of frames dropped from the bounded capture buffer."""
        return self._dropped_frames_count

    @property
    def capture_fps(self) -> float:
        """Return the observed capture rate for the current session."""
        return self._capture_fps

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

    def _normalize_frame(self, frame: np.ndarray) -> np.ndarray:
        """Apply rotation and downscaling for target capture settings."""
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

        return frame

    def _read_timestamp_sec(self, frame_index: int) -> float:
        """Best-effort hardware or source timestamp in seconds for the current frame."""
        if self._cap is None:
            return max(0.0, time.monotonic() - self._source_epoch_sec)

        try:
            pos_msec = float(self._cap.get(cv2.CAP_PROP_POS_MSEC))
        except (AttributeError, TypeError, ValueError):
            pos_msec = -1.0

        if pos_msec > 0.0 and not np.isnan(pos_msec):
            return pos_msec / 1000.0

        if self.is_video and self.fps > 0:
            return max(0.0, (frame_index - 1) / self.fps)
        return max(0.0, time.monotonic() - self._source_epoch_sec)

    def _record_capture_sample(self, capture_time_sec: float) -> None:
        """Update telemetry for observed capture cadence."""
        self._capture_frames_seen += 1
        if self._capture_started_monotonic is None:
            self._capture_started_monotonic = capture_time_sec
            self._capture_fps = 0.0
            return

        elapsed = max(1e-6, capture_time_sec - self._capture_started_monotonic)
        self._capture_fps = self._capture_frames_seen / elapsed

    def _enqueue_packet(self, packet: FramePacket) -> None:
        """Persist the latest packet while bounding backlog growth."""
        try:
            self._capture_queue.put_nowait(packet)
        except queue.Full:
            try:
                self._capture_queue.get_nowait()
            except queue.Empty:
                pass
            self._dropped_frames_count += 1
            now = time.monotonic()
            if now - self._last_drop_warn_sec >= 1.0:
                print(
                    f"[WARN] Camera: capture queue full (dropped {self._dropped_frames_count} frames total). "
                    "Inference pipeline is slower than camera frame acquisition.",
                    flush=True,
                )
                self._last_drop_warn_sec = now
            self._capture_queue.put_nowait(packet)

        with self._packet_lock:
            self._latest_packet = packet

    def read_frame(self, return_timestamp: bool = False) -> Tuple[bool, Optional[np.ndarray]]:
        """Read the next frame from the camera or video file.

        Args:
            return_timestamp: If True, also return the source timestamp in seconds.

        Returns:
            Tuple[bool, Optional[np.ndarray]] or Tuple[bool, Optional[np.ndarray], float]:
            (True, frame) if successful, (False, None) if frame read failed or end of file reached.
        """
        if not self.is_opened():
            if not self.open():
                if return_timestamp:
                    return False, None, 0.0
                return False, None

        assert self._cap is not None
        success, frame = self._cap.read()
        if not success or frame is None:
            if return_timestamp:
                return False, None, 0.0
            return False, None

        frame = self._normalize_frame(frame)
        self._frame_index += 1
        timestamp_sec = self._read_timestamp_sec(self._frame_index)

        if return_timestamp:
            return True, frame, timestamp_sec
        return True, frame

    def start_capture_thread(self) -> None:
        """Start a background thread that keeps the latest frame packet current."""
        if self._capture_thread is not None and self._capture_thread.is_alive():
            return

        if not self.is_opened() and not self.open():
            raise RuntimeError("Unable to open camera source for background capture thread.")

        self._capture_stop_event.clear()
        self._source_epoch_sec = time.monotonic()
        self._frame_index = 0
        self._capture_started_monotonic = None
        self._capture_frames_seen = 0
        self._dropped_frames_count = 0
        self._capture_fps = 0.0
        with self._packet_lock:
            self._latest_packet = None
        while True:
            try:
                self._capture_queue.get_nowait()
            except queue.Empty:
                break
        self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._capture_thread.start()

    def _capture_loop(self) -> None:
        """Continuously read frames, preserving the newest packet for inference workers."""
        if self._cap is None:
            return

        while not self._capture_stop_event.is_set():
            success, frame = self._cap.read()
            if not success or frame is None:
                self._capture_stop_event.set()
                return

            frame = self._normalize_frame(frame)
            self._frame_index += 1
            timestamp_sec = self._read_timestamp_sec(self._frame_index)
            packet = FramePacket(frame=frame, timestamp_sec=timestamp_sec, frame_index=self._frame_index)
            self._record_capture_sample(time.monotonic())
            self._enqueue_packet(packet)

    def get_latest_frame(self, timeout: Optional[float] = 0.5) -> Optional[FramePacket]:
        """Return the newest packet captured by the background thread, if any.

        This call is non-destructive to the sequential inference queue, allowing the
        display loop to render real-time frames without dropping inference frames.
        """
        deadline = time.monotonic() + (timeout if timeout is not None else 0.0)
        while True:
            with self._packet_lock:
                if self._latest_packet is not None:
                    return self._latest_packet
            if timeout is None or time.monotonic() >= deadline:
                break
            time.sleep(0.001)

        with self._packet_lock:
            return self._latest_packet

    def get_queued_frame(self, block: bool = True, timeout: Optional[float] = None) -> Optional[FramePacket]:
        """Retrieve the next sequential FramePacket from the capture queue in FIFO order."""
        try:
            return self._capture_queue.get(block=block, timeout=timeout)
        except queue.Empty:
            return None

    def stop_capture_thread(self) -> None:
        """Stop the background capture thread and release the camera resource."""
        self.release()

    def grab_frame(self) -> bool:
        """Advance the video stream by 1 frame without decoding or resizing pixels."""
        if not self.is_opened():
            return False
        assert self._cap is not None
        return bool(self._cap.grab())

    def release(self) -> None:
        """Release the video capture hardware or file and free resources."""
        self._capture_stop_event.set()
        if self._capture_thread is not None:
            self._capture_thread.join(timeout=1.0)
            self._capture_thread = None
        while True:
            try:
                self._capture_queue.get_nowait()
            except queue.Empty:
                break
        with self._packet_lock:
            self._latest_packet = None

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
