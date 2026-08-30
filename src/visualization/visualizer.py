"""Visualization module for rendering setup calibration, exercise session HUD, and diagnostic overlays.

Strictly decoupled from pose estimation logic and workout domain rules.
"""

import time
from typing import Any, Optional, Tuple
import cv2
import numpy as np

from ..geometry.metrics import SquatObservationMetrics
from ..pose.landmarks import POSE_CONNECTIONS, PoseResult
from ..session.models import SessionState, WorkoutSession
from ..setup.setup_checker import SetupCondition, SetupFeedback


class PoseVisualizer:
    """Renders pose landmarks, setup calibration guides, session HUD, and diagnostic overlays."""

    def __init__(
        self,
        min_visibility: float = 0.5,
        keypoint_radius: int = 4,
        keypoint_color: Tuple[int, int, int] = (0, 255, 255),       # Yellow (BGR)
        connection_color: Tuple[int, int, int] = (255, 180, 0),     # Cyan/Sky Blue (BGR)
        connection_thickness: int = 2,
        mirror: bool = True,
    ) -> None:
        """Initialize visualizer styling parameters.

        Args:
            min_visibility: Minimum landmark visibility required to draw.
            keypoint_radius: Radius in pixels of drawn landmark circles.
            keypoint_color: BGR tuple for landmark points.
            connection_color: BGR tuple for skeleton limbs/connections.
            connection_thickness: Pixel thickness of connecting lines.
            mirror: If True, horizontally flips the camera display (selfie/mirror view)
                    and maps landmark drawing coordinates accordingly while preserving
                    underlying anatomical data.
        """
        self.min_visibility = min_visibility
        self.keypoint_radius = keypoint_radius
        self.keypoint_color = keypoint_color
        self.connection_color = connection_color
        self.connection_thickness = connection_thickness
        self.mirror = mirror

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
                px = int((1.0 - lm.x) * w) if self.mirror else int(lm.x * w)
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
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (220, 75), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # FPS Text
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(
            frame,
            fps_text,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Status text
        if pose_result.has_pose:
            status_text = "Person detected"
            status_color = (0, 255, 100)
        else:
            status_text = "No person detected"
            status_color = (0, 165, 255)

        cv2.putText(
            frame,
            status_text,
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            status_color,
            1,
            cv2.LINE_AA,
        )

    def draw_setup_guide(
        self,
        frame: np.ndarray,
        feedback: SetupFeedback,
        session: Optional[WorkoutSession] = None,
    ) -> None:
        """Render the positioning layout guide, target markers, and actionable setup guidance.

        Args:
            frame: OpenCV BGR image (modified in-place).
            feedback: Structured feedback from SetupChecker.
            session: Current WorkoutSession metadata.
        """
        h, w = frame.shape[:2]

        # 1. Draw Target Regions for Left and Right Elbows (transformed to mirror display coords)
        l_tx = int((1.0 - feedback.left_target_pos[0]) * w) if self.mirror else int(feedback.left_target_pos[0] * w)
        l_ty = int(feedback.left_target_pos[1] * h)
        r_tx = int((1.0 - feedback.right_target_pos[0]) * w) if self.mirror else int(feedback.right_target_pos[0] * w)
        r_ty = int(feedback.right_target_pos[1] * h)
        radius = int(0.08 * min(w, h))

        # Helper to draw target marker
        def draw_target(
            center: Tuple[int, int],
            is_aligned: bool,
            label: str,
            current_pt: Optional[Tuple[float, float]],
        ):
            cx, cy = center
            color = (0, 255, 120) if is_aligned else (0, 165, 255)  # Green if aligned, Amber if not

            # Outer dashed/semi-transparent ring
            cv2.circle(frame, (cx, cy), radius, color, 2, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 6, color, -1, cv2.LINE_AA)
            cv2.putText(
                frame,
                label,
                (cx - 35, cy + radius + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

            # Draw directional arrow from current landmark to target if not aligned
            if not is_aligned and current_pt is not None:
                cur_x = int((1.0 - current_pt[0]) * w) if self.mirror else int(current_pt[0] * w)
                cur_y = int(current_pt[1] * h)
                cv2.circle(frame, (cur_x, cur_y), 5, (0, 200, 255), -1, cv2.LINE_AA)
                cv2.arrowedLine(
                    frame,
                    (cur_x, cur_y),
                    (cx, cy),
                    (0, 165, 255),
                    2,
                    tipLength=0.25,
                    line_type=cv2.LINE_AA,
                )

        draw_target((l_tx, l_ty), feedback.left_elbow_aligned, "LEFT ELBOW", feedback.left_current_pos)
        draw_target((r_tx, r_ty), feedback.right_elbow_aligned, "RIGHT ELBOW", feedback.right_current_pos)

        # 2. Top Guidance Banner Panel
        banner_w = int(w * 0.70)
        banner_h = 75
        bx1 = (w - banner_w) // 2
        by1 = 12
        bx2 = bx1 + banner_w
        by2 = by1 + banner_h

        overlay = frame.copy()
        cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        # Title & Variation
        var_text = session.exercise.variation_display_name if session else "Bicep Curl"
        target_text = f"Target: {session.target_reps} Reps" if session else ""
        cv2.putText(
            frame,
            f"SETUP: {var_text.upper()}  ({target_text})",
            (bx1 + 15, by1 + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

        # Main Feedback Guidance Message
        msg_color = (0, 255, 120) if feedback.is_aligned else (0, 215, 255)
        cv2.putText(
            frame,
            feedback.message,
            (bx1 + 15, by1 + 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            msg_color,
            2,
            cv2.LINE_AA,
        )

        # Progress bar for holding position
        bar_x1 = bx1 + 15
        bar_y1 = by1 + 55
        bar_w = banner_w - 30
        bar_h = 8
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x1 + bar_w, bar_y1 + bar_h), (60, 60, 60), -1)
        fill_w = int(bar_w * feedback.ready_progress)
        if fill_w > 0:
            cv2.rectangle(
                frame,
                (bar_x1, bar_y1),
                (bar_x1 + fill_w, bar_y1 + bar_h),
                (0, 255, 120) if feedback.ready_progress >= 1.0 else (0, 215, 255),
                -1,
            )

        # 3. Bottom Controls Info Bar
        controls_text = "[1/2/3] Grip Variation  |  [+/-] Target Reps  |  [SPACE] Force Start  |  [q] Quit"
        cv2.putText(
            frame,
            controls_text,
            (20, h - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

    def draw_ready_banner(self, frame: np.ndarray, session: WorkoutSession) -> None:
        """Render prominent ready notification when calibration hold completes."""
        h, w = frame.shape[:2]
        bw = int(w * 0.75)
        bh = 70
        bx1 = (w - bw) // 2
        by1 = 15
        bx2 = bx1 + bw
        by2 = by1 + bh

        overlay = frame.copy()
        cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (0, 100, 30), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 255, 120), 2)

        cv2.putText(
            frame,
            "READY! BEGIN FIRST CURL",
            (bx1 + 25, by1 + 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        var_text = session.exercise.variation_display_name
        cv2.putText(
            frame,
            f"Selected: {var_text}  |  Target: {session.target_reps} Reps",
            (bx1 + 25, by1 + 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (220, 255, 220),
            1,
            cv2.LINE_AA,
        )

    def draw_active_hud(
        self,
        frame: np.ndarray,
        session: WorkoutSession,
        curl_result: Optional[Any] = None,
        metrics: Optional[SquatObservationMetrics] = None,
        is_recording: bool = False,
    ) -> None:
        """Render live active workout session HUD with rep goals, angles, and states."""
        h, w = frame.shape[:2]

        # Top Session Progress Bar
        panel_w = 400
        panel_h = 105
        px1 = w - panel_w - 15
        py1 = 15
        px2 = px1 + panel_w
        py2 = py1 + panel_h

        overlay = frame.copy()
        cv2.rectangle(overlay, (px1, py1), (px2, py2), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv2.rectangle(frame, (px1, py1), (px2, py2), (80, 80, 80), 1)

        # Header Title
        var_name = session.exercise.variation_display_name
        cv2.putText(
            frame,
            var_name.upper(),
            (px1 + 12, py1 + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        # Rep Progress
        completed = session.completed_reps
        target = session.target_reps
        remaining = session.remaining_reps
        cv2.putText(
            frame,
            f"REPS: {completed} / {target} ({remaining} remaining)",
            (px1 + 12, py1 + 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 120),
            2,
            cv2.LINE_AA,
        )

        # Arm States & Elapsed Time
        l_state = curl_result.left_state.value if curl_result else "IDLE"
        r_state = curl_result.right_state.value if curl_result else "IDLE"
        cv2.putText(
            frame,
            f"L: {session.left_reps} ({l_state}) | R: {session.right_reps} ({r_state})",
            (px1 + 12, py1 + 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

        cv2.putText(
            frame,
            f"Time: {session.elapsed_time:.1f}s",
            (px1 + 12, py1 + 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (170, 170, 170),
            1,
            cv2.LINE_AA,
        )

        # Angles panel below progress bar
        self.draw_angle_metrics(frame, metrics, curl_result=curl_result, is_recording=is_recording)

    def draw_complete_modal(self, frame: np.ndarray, session: WorkoutSession) -> None:
        """Render set complete celebration banner and workout performance summary."""
        h, w = frame.shape[:2]

        mw = int(w * 0.70)
        mh = 190
        mx1 = (w - mw) // 2
        my1 = (h - mh) // 2
        mx2 = mx1 + mw
        my2 = my1 + mh

        overlay = frame.copy()
        cv2.rectangle(overlay, (mx1, my1), (mx2, my2), (15, 30, 20), -1)
        cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
        cv2.rectangle(frame, (mx1, my1), (mx2, my2), (0, 255, 120), 3)

        cv2.putText(
            frame,
            "SET COMPLETE!",
            (mx1 + 30, my1 + 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 120),
            3,
            cv2.LINE_AA,
        )

        var_text = session.exercise.variation_display_name
        cv2.putText(
            frame,
            f"Exercise: {var_text}",
            (mx1 + 30, my1 + 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        cv2.putText(
            frame,
            f"Completed: {session.completed_reps} / {session.target_reps} reps in {session.elapsed_time:.1f}s",
            (mx1 + 30, my1 + 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 200),
            1,
            cv2.LINE_AA,
        )

        cv2.putText(
            frame,
            f"Total Rep Records: Left={session.left_reps}  Right={session.right_reps}",
            (mx1 + 30, my1 + 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

        cv2.putText(
            frame,
            "[s] Start New Set   |   [q] Quit",
            (mx1 + 30, my1 + 172),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    def draw_invalid_banner(self, frame: np.ndarray, session: WorkoutSession) -> None:
        """Render pause notification when tracking is temporarily lost during an active set."""
        h, w = frame.shape[:2]
        bw = int(w * 0.75)
        bh = 75
        bx1 = (w - bw) // 2
        by1 = 15
        bx2 = bx1 + bw
        by2 = by1 + bh

        overlay = frame.copy()
        cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (15, 15, 50), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 140, 255), 2)  # Amber border

        cv2.putText(
            frame,
            "PAUSED - MOVE BACK INTO POSITION",
            (bx1 + 20, by1 + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 165, 255),
            2,
            cv2.LINE_AA,
        )

        msg = session.setup_feedback.message if session.setup_feedback else "Step into camera view to resume"
        cv2.putText(
            frame,
            msg,
            (bx1 + 20, by1 + 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

    def draw_recovery_banner(self, frame: np.ndarray, session: WorkoutSession) -> None:
        """Render recovery confirmation countdown when user returns to valid position."""
        h, w = frame.shape[:2]
        bw = int(w * 0.75)
        bh = 80
        bx1 = (w - bw) // 2
        by1 = 15
        bx2 = bx1 + bw
        by2 = by1 + bh

        overlay = frame.copy()
        cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (20, 35, 30), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 255, 200), 2)

        cv2.putText(
            frame,
            "POSITIONING... HOLD STILL",
            (bx1 + 20, by1 + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 200),
            2,
            cv2.LINE_AA,
        )

        # Recovery Progress Bar
        bar_x1 = bx1 + 20
        bar_y1 = by1 + 45
        bar_w = bw - 40
        bar_h = 10
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x1 + bar_w, bar_y1 + bar_h), (50, 50, 50), -1)
        prog = session.setup_feedback.ready_progress if session.setup_feedback else 0.0
        fill_w = int(bar_w * prog)
        if fill_w > 0:
            cv2.rectangle(
                frame,
                (bar_x1, bar_y1),
                (bar_x1 + fill_w, bar_y1 + bar_h),
                (0, 255, 120),
                -1,
            )

        cv2.putText(
            frame,
            f"Hold steady ({int(prog * 100)}%)",
            (bar_x1, bar_y1 + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

    def draw_angle_metrics(
        self,
        frame: np.ndarray,
        metrics: Optional[SquatObservationMetrics],
        curl_result: Optional[Any] = None,
        is_recording: bool = False,
    ) -> None:
        """Render diagnostic angles and limb stability panel at the bottom right."""
        h, w = frame.shape[:2]

        panel_w = 320
        panel_h = 155
        panel_x1 = w - panel_w - 15
        panel_y1 = h - panel_h - 20
        panel_x2 = panel_x1 + panel_w
        panel_y2 = panel_y1 + panel_h

        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x1, panel_y1), (panel_x2, panel_y2), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        cv2.putText(
            frame,
            "JOINT ANGLES & STABILITY",
            (panel_x1 + 12, panel_y1 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

        def fmt(val: Optional[float]) -> str:
            return f"{val:.1f} deg" if val is not None else "--"

        l_el = curl_result.left_smoothed_angle if curl_result else (metrics.left_elbow if metrics else None)
        r_el = curl_result.right_smoothed_angle if curl_result else (metrics.right_elbow if metrics else None)
        l_dev = curl_result.left_upper_arm_deviation if curl_result else 0.0
        r_dev = curl_result.right_upper_arm_deviation if curl_result else 0.0

        rows = [
            f"L Elbow: {fmt(l_el)} (Dev: {l_dev:.1f}d)",
            f"R Elbow: {fmt(r_el)} (Dev: {r_dev:.1f}d)",
            f"Torso:   {fmt(metrics.torso if metrics else None)}",
        ]

        y_offset = panel_y1 + 42
        for row in rows:
            cv2.putText(
                frame,
                row,
                (panel_x1 + 12, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            y_offset += 20

        # Recording Status line
        rec_text = "REC ACTIVE [r: stop]" if is_recording else "[r] Start CSV Record"
        rec_color = (50, 50, 255) if is_recording else (150, 150, 150)
        cv2.putText(
            frame,
            rec_text,
            (panel_x1 + 12, panel_y1 + 138),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            rec_color,
            1,
            cv2.LINE_AA,
        )

    def render(
        self,
        frame: np.ndarray,
        pose_result: PoseResult,
        session: Optional[WorkoutSession] = None,
        metrics: Optional[SquatObservationMetrics] = None,
        curl_result: Optional[Any] = None,
        is_recording: bool = False,
    ) -> np.ndarray:
        """Render the complete context-aware interface according to active session state.

        Args:
            frame: Input OpenCV BGR frame.
            pose_result: Pose detection result.
            session: WorkoutSession instance (if any).
            metrics: Optional extracted joint angle metrics.
            curl_result: Optional CurlTrackingResult.
            is_recording: Whether CSV recording is active.

        Returns:
            np.ndarray: Rendered BGR frame.
        """
        fps = self.update_fps()
        canvas = cv2.flip(frame, 1) if self.mirror else frame.copy()

        # If no session provided, fallback to legacy debug render
        if session is None:
            self.draw_skeleton(canvas, pose_result)
            self.draw_overlays(canvas, fps, pose_result)
            self.draw_angle_metrics(canvas, metrics, curl_result=curl_result, is_recording=is_recording)
            return canvas

        state = session.state

        # SETUP Stage: Clean setup positioning guide
        if state == SessionState.SETUP:
            self.draw_overlays(canvas, fps, pose_result)
            if session.setup_feedback:
                self.draw_setup_guide(canvas, session.setup_feedback, session)

        # READY Stage: Ready banner + positioning guide
        elif state == SessionState.READY:
            self.draw_overlays(canvas, fps, pose_result)
            self.draw_ready_banner(canvas, session)
            if session.setup_feedback:
                self.draw_setup_guide(canvas, session.setup_feedback, session)

        # ACTIVE Stage: Full skeleton, Active HUD, angles
        elif state == SessionState.ACTIVE:
            self.draw_skeleton(canvas, pose_result)
            self.draw_overlays(canvas, fps, pose_result)
            self.draw_active_hud(canvas, session, curl_result=curl_result, metrics=metrics, is_recording=is_recording)

        # TEMPORARILY_INVALID Stage: Pause warning banner
        elif state == SessionState.TEMPORARILY_INVALID:
            self.draw_skeleton(canvas, pose_result)
            self.draw_overlays(canvas, fps, pose_result)
            self.draw_invalid_banner(canvas, session)
            self.draw_active_hud(canvas, session, curl_result=curl_result, metrics=metrics, is_recording=is_recording)

        # RECOVERY Stage: Recovery hold countdown banner
        elif state == SessionState.RECOVERY:
            self.draw_skeleton(canvas, pose_result)
            self.draw_overlays(canvas, fps, pose_result)
            self.draw_recovery_banner(canvas, session)
            self.draw_active_hud(canvas, session, curl_result=curl_result, metrics=metrics, is_recording=is_recording)

        # COMPLETE Stage: Set complete overlay
        elif state == SessionState.COMPLETE:
            self.draw_skeleton(canvas, pose_result)
            self.draw_overlays(canvas, fps, pose_result)
            self.draw_complete_modal(canvas, session)

        else:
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
