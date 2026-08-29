"""Visualization module for rendering skeleton, keypoints, FPS, status, and live joint angles.

Strictly decoupled from pose estimation logic and workout domain rules.
"""

import time
from typing import Optional, Tuple
import cv2
import numpy as np

from ..geometry.metrics import SquatObservationMetrics
from ..pose.landmarks import POSE_CONNECTIONS, PoseResult


class PoseVisualizer:
    """Renders pose landmarks, skeleton lines, FPS, status, and diagnostic angle overlays."""

    def __init__(
        self,
        min_visibility: float = 0.5,
        keypoint_radius: int = 4,
        keypoint_color: Tuple[int, int, int] = (0, 255, 255),       # Yellow (BGR)
        connection_color: Tuple[int, int, int] = (255, 180, 0),     # Cyan/Sky Blue (BGR)
        connection_thickness: int = 2,
    ) -> None:
        """Initialize visualizer styling parameters.

        Args:
            min_visibility: Minimum landmark visibility required to draw.
            keypoint_radius: Radius in pixels of drawn landmark circles.
            keypoint_color: BGR tuple for landmark points.
            connection_color: BGR tuple for skeleton limbs/connections.
            connection_thickness: Pixel thickness of connecting lines.
        """
        self.min_visibility = min_visibility
        self.keypoint_radius = keypoint_radius
        self.keypoint_color = keypoint_color
        self.connection_color = connection_color
        self.connection_thickness = connection_thickness

        # FPS calculation state
        self._last_time = time.perf_counter()
        self._fps: float = 0.0
        self._alpha: float = 0.9  # Exponential moving average factor for FPS smoothing

    def update_fps(self) -> float:
        """Calculate smoothed Frames Per Second (FPS).

        Returns:
            float: Current smoothed FPS estimate.
        """
        current_time = time.perf_counter()
        dt = current_time - self._last_time
        self._last_time = current_time

        if dt > 0:
            instant_fps = 1.0 / dt
            if self._fps == 0.0:
                self._fps = instant_fps
            else:
                self._fps = (self._alpha * self._fps) + ((1.0 - self._alpha) * instant_fps)

        return self._fps

    def draw_skeleton(self, frame: np.ndarray, pose_result: PoseResult) -> None:
        """Draw skeletal connections and keypoint circles on the given frame.

        Args:
            frame: OpenCV BGR image (modified in-place).
            pose_result: Detected pose landmarks container.
        """
        if not pose_result.has_pose or not pose_result.landmarks:
            return

        h, w = frame.shape[:2]
        pixel_points: dict[int, Tuple[int, int]] = {}

        # 1. Convert normalized coordinates to pixel space for visible landmarks
        for lm in pose_result.landmarks:
            if lm.visibility >= self.min_visibility:
                px = int(lm.x * w)
                py = int(lm.y * h)
                pixel_points[lm.id] = (px, py)

        # 2. Draw connections between visible pairs
        for start_id, end_id in POSE_CONNECTIONS:
            if start_id in pixel_points and end_id in pixel_points:
                pt1 = pixel_points[start_id]
                pt2 = pixel_points[end_id]
                cv2.line(
                    frame,
                    pt1,
                    pt2,
                    self.connection_color,
                    self.connection_thickness,
                    lineType=cv2.LINE_AA,
                )

        # 3. Draw keypoint circles on top of lines
        for pt in pixel_points.values():
            cv2.circle(
                frame,
                pt,
                self.keypoint_radius,
                self.keypoint_color,
                thickness=-1,
                lineType=cv2.LINE_AA,
            )
            cv2.circle(
                frame,
                pt,
                self.keypoint_radius + 1,
                (0, 0, 0),
                thickness=1,
                lineType=cv2.LINE_AA,
            )

    def draw_overlays(
        self,
        frame: np.ndarray,
        fps: float,
        pose_result: PoseResult,
    ) -> None:
        """Draw FPS counter and detection status on the top-left of the frame.

        Args:
            frame: OpenCV BGR image (modified in-place).
            fps: Current FPS value.
            pose_result: Detected pose result to determine status.
        """
        # Semi-transparent HUD background panel for legibility
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (250, 80), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # FPS Text
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(
            frame,
            fps_text,
            (20, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Status text
        if pose_result.has_pose:
            status_text = "Person detected"
            status_color = (0, 255, 100)  # Bright Green
        else:
            status_text = "No person detected"
            status_color = (0, 165, 255)  # Orange / Amber

        cv2.putText(
            frame,
            status_text,
            (20, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            status_color,
            2,
            cv2.LINE_AA,
        )

    def draw_angle_metrics(
        self,
        frame: np.ndarray,
        metrics: Optional[SquatObservationMetrics],
        curl_result: Optional[Any] = None,
        is_recording: bool = False,
    ) -> None:
        """Draw live joint angle metrics panel, curl states, rep counts, and recording status on the frame.

        Args:
            frame: OpenCV BGR image (modified in-place).
            metrics: Calculated joint angle metrics (or None).
            curl_result: Optional CurlTrackingResult containing states and reps.
            is_recording: Whether CSV recording is currently active.
        """
        h, w = frame.shape[:2]

        # 1. Diagnostic Angle Panel (Top-Right)
        panel_w = 265
        panel_h = 280 if curl_result is not None else 230
        panel_x1 = max(10, w - panel_w - 15)
        panel_y1 = 15
        panel_x2 = panel_x1 + panel_w
        panel_y2 = panel_y1 + panel_h

        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x1, panel_y1), (panel_x2, panel_y2), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        # Panel Header
        cv2.putText(
            frame,
            "JOINT ANGLES & CURLS",
            (panel_x1 + 12, panel_y1 + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 220, 255),  # Yellow/Gold
            2,
            cv2.LINE_AA,
        )

        # Format helper
        def _fmt(val: Optional[float]) -> Tuple[str, Tuple[int, int, int]]:
            if val is not None:
                return f"{val:5.1f} deg", (255, 255, 255)
            return "   N/A   ", (140, 140, 140)

        lk_str, lk_col = _fmt(metrics.left_knee if metrics else None)
        rk_str, rk_col = _fmt(metrics.right_knee if metrics else None)
        lh_str, lh_col = _fmt(metrics.left_hip if metrics else None)
        rh_str, rh_col = _fmt(metrics.right_hip if metrics else None)
        tor_str, tor_col = _fmt(metrics.torso if metrics else None)
        le_str, le_col = _fmt(metrics.left_elbow if metrics else None)
        re_str, re_col = _fmt(metrics.right_elbow if metrics else None)

        rows = [
            ("L Knee:", lk_str, lk_col),
            ("R Knee:", rk_str, rk_col),
            ("L Hip:", lh_str, lh_col),
            ("R Hip:", rh_str, rh_col),
            ("Torso:", tor_str, tor_col),
            ("L Elbow:", le_str, le_col),
            ("R Elbow:", re_str, re_col),
        ]

        y_offset = panel_y1 + 50
        for label, val_text, col in rows:
            cv2.putText(
                frame,
                label,
                (panel_x1 + 12, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                val_text,
                (panel_x1 + 88, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                col,
                1,
                cv2.LINE_AA,
            )
            y_offset += 22

        # 2. Curl States & Repetitions Section
        if curl_result is not None:
            # Separator line
            cv2.line(frame, (panel_x1 + 10, y_offset - 4), (panel_x2 - 10, y_offset - 4), (70, 70, 70), 1)

            # Left/Right State
            l_state = str(curl_result.left_state.value if hasattr(curl_result.left_state, "value") else curl_result.left_state)
            r_state = str(curl_result.right_state.value if hasattr(curl_result.right_state, "value") else curl_result.right_state)

            cv2.putText(
                frame,
                f"L: {l_state[:9]:<9} | R: {r_state[:9]:<9}",
                (panel_x1 + 12, y_offset + 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (180, 230, 255),
                1,
                cv2.LINE_AA,
            )

            # Repetition counters
            rep_text = f"REPS -> L: {curl_result.left_reps}  |  R: {curl_result.right_reps}"
            cv2.putText(
                frame,
                rep_text,
                (panel_x1 + 12, y_offset + 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 120),  # Bright Green
                2,
                cv2.LINE_AA,
            )

        # 3. Recording Status Overlay (Bottom-Right or below HUD)
        rec_panel_x1 = panel_x1
        rec_panel_y1 = panel_y2 + 8
        rec_panel_x2 = panel_x2
        rec_panel_y2 = rec_panel_y1 + 35

        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (rec_panel_x1, rec_panel_y1), (rec_panel_x2, rec_panel_y2), (20, 20, 20), -1)
        cv2.addWeighted(overlay2, 0.65, frame, 0.35, 0, frame)

        if is_recording:
            # Red recording indicator circle
            cv2.circle(frame, (rec_panel_x1 + 20, rec_panel_y1 + 17), 6, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(
                frame,
                "REC ACTIVE [r: stop]",
                (rec_panel_x1 + 35, rec_panel_y1 + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (50, 50, 255),
                1,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                frame,
                "[r] Start CSV Record",
                (rec_panel_x1 + 15, rec_panel_y1 + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (170, 170, 170),
                1,
                cv2.LINE_AA,
            )

    def render(
        self,
        frame: np.ndarray,
        pose_result: PoseResult,
        metrics: Optional[SquatObservationMetrics] = None,
        curl_result: Optional[Any] = None,
        is_recording: bool = False,
    ) -> np.ndarray:
        """Render full visualization pipeline (skeleton, HUD, angle metrics, curl state) onto a frame.

        Args:
            frame: Input OpenCV BGR frame.
            pose_result: Pose detection result.
            metrics: Optional extracted joint angle metrics to display.
            curl_result: Optional CurlTrackingResult to display state and rep counts.
            is_recording: Whether recording is actively enabled.

        Returns:
            np.ndarray: Rendered BGR frame.
        """
        fps = self.update_fps()
        canvas = frame.copy()
        self.draw_skeleton(canvas, pose_result)
        self.draw_overlays(canvas, fps, pose_result)
        self.draw_angle_metrics(canvas, metrics, curl_result=curl_result, is_recording=is_recording)
        return canvas

    @staticmethod
    def show(window_name: str, frame: np.ndarray) -> None:
        """Display frame in OpenCV window."""
        cv2.imshow(window_name, frame)

    @staticmethod
    def destroy_windows() -> None:
        """Destroy all OpenCV windows."""
        cv2.destroyAllWindows()
