"""Pose estimation module wrapping MediaPipe Pose.

Converts raw frames into decoupled PoseResult objects.
"""

from typing import Optional
import cv2
import mediapipe as mp
import numpy as np

from .landmarks import POSE_LANDMARK_NAMES, Landmark, PoseResult


class PoseEstimator:
    """Estimates human body poses from video frames using MediaPipe Pose."""

    def __init__(
        self,
        static_image_mode: bool = False,
        model_complexity: int = 1,
        smooth_landmarks: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        """Initialize MediaPipe Pose solution.

        Args:
            static_image_mode: Whether to treat the input images as a batch of static images.
            model_complexity: Complexity of the pose landmark model: 0, 1 or 2.
            smooth_landmarks: Whether to filter landmarks across frames.
            min_detection_confidence: Minimum confidence [0.0, 1.0] for detection.
            min_tracking_confidence: Minimum confidence [0.0, 1.0] for tracking.
        """
        self._mp_pose = mp.solutions.pose
        self._pose = self._mp_pose.Pose(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            smooth_landmarks=smooth_landmarks,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def estimate(
        self,
        frame_bgr: np.ndarray,
        timestamp_sec: Optional[float] = None,
        frame_index: Optional[int] = None,
    ) -> PoseResult:
        """Process a BGR frame and return custom PoseResult.

        Args:
            frame_bgr: Input BGR image from OpenCV.
            timestamp_sec: Optional source capture timestamp in seconds.
            frame_index: Optional source capture frame index.

        Returns:
            PoseResult: Custom decoupled pose landmark results.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return PoseResult(has_pose=False, landmarks=[], timestamp_sec=timestamp_sec, frame_index=frame_index)

        # MediaPipe requires RGB format
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False

        results = self._pose.process(frame_rgb)

        if not results.pose_landmarks or not results.pose_landmarks.landmark:
            return PoseResult(has_pose=False, landmarks=[], timestamp_sec=timestamp_sec, frame_index=frame_index)

        landmarks = []
        for idx, mp_lm in enumerate(results.pose_landmarks.landmark):
            name = POSE_LANDMARK_NAMES.get(idx, f"LANDMARK_{idx}")
            landmarks.append(
                Landmark(
                    id=idx,
                    name=name,
                    x=float(mp_lm.x),
                    y=float(mp_lm.y),
                    z=float(mp_lm.z),
                    visibility=float(mp_lm.visibility) if hasattr(mp_lm, "visibility") else 1.0,
                )
            )

        world_landmarks = []
        if getattr(results, "pose_world_landmarks", None) and results.pose_world_landmarks.landmark:
            for idx, mp_wlm in enumerate(results.pose_world_landmarks.landmark):
                name = POSE_LANDMARK_NAMES.get(idx, f"LANDMARK_{idx}")
                world_landmarks.append(
                    Landmark(
                        id=idx,
                        name=name,
                        x=float(mp_wlm.x),
                        y=float(mp_wlm.y),
                        z=float(mp_wlm.z),
                        visibility=float(mp_wlm.visibility) if hasattr(mp_wlm, "visibility") else 1.0,
                    )
                )

        return PoseResult(
            has_pose=True,
            landmarks=landmarks,
            world_landmarks=world_landmarks,
            timestamp_sec=timestamp_sec,
            frame_index=frame_index,
        )

    def close(self) -> None:
        """Release MediaPipe Pose resources."""
        if self._pose is not None:
            self._pose.close()

    def __enter__(self) -> "PoseEstimator":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self.close()
