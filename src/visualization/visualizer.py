"""Visualization module for rendering setup calibration, exercise session HUD, and diagnostic overlays.

Strictly decoupled from pose estimation logic and workout domain rules.
"""

import math
import time
from typing import Any, Optional, Tuple
import cv2
import numpy as np

from ..geometry.metrics import SquatObservationMetrics
from ..pose.landmarks import POSE_CONNECTIONS, PoseResult
from ..session.models import PostRepFeedback, SessionState, WorkoutSession
from ..setup.alignment_scorer import AlignmentState
from ..setup.setup_checker import SetupCondition, SetupFeedback
from ..setup.side_calibration import (
    AdaptiveSideReferencePose,
    ProfileOrientation,
    SideCalibrationFeedback,
)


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

    @staticmethod
    def get_alignment_color(score: float) -> Tuple[int, int, int]:
        """Return a smooth BGR color interpolated across Red (poor) -> Yellow (fair) -> Green (good)."""
        score = max(0.0, min(1.0, score))
        if score < 0.60:
            # Red (40, 40, 230) to Orange/Yellow (0, 160, 255)
            t = score / 0.60
            b = int(40 * (1.0 - t) + 0 * t)
            g = int(40 * (1.0 - t) + 160 * t)
            r = int(230 * (1.0 - t) + 255 * t)
        elif score < 0.85:
            # Orange/Yellow (0, 160, 255) to Yellow-Green (0, 230, 200)
            t = (score - 0.60) / 0.25
            b = 0
            g = int(160 * (1.0 - t) + 230 * t)
            r = int(255 * (1.0 - t) + 200 * t)
        else:
            # Yellow-Green (0, 230, 200) to Vibrant Green (0, 255, 120)
            t = (score - 0.85) / 0.15
            b = 0
            g = int(230 * (1.0 - t) + 255 * t)
            r = int(200 * (1.0 - t) + 0 * t)
        return (b, g, r)

    def draw_adaptive_reference_body(
        self,
        frame: np.ndarray,
        reference_pose: Optional[Any],
        scores: Optional[Any],
        highlight_region: str = "none",
    ) -> None:
        """Render the ideal reference pose with each body segment colored by its individual regional alignment state.

        Args:
            frame: OpenCV BGR frame (modified in-place).
            reference_pose: AdaptiveReferencePose joint coordinates.
            scores: Calculated alignment score metrics containing regional results.
            highlight_region: Active checkpoint region to visually emphasize.
        """
        if reference_pose is None:
            return

        h, w = frame.shape[:2]

        def to_disp(pt: Tuple[float, float]) -> Tuple[int, int]:
            disp_x = int((1.0 - pt[0]) * w) if self.mirror else int(pt[0] * w)
            disp_y = int(pt[1] * h)
            return (disp_x, disp_y)

        head_pt = to_disp(reference_pose.head)
        mid_sh_pt = to_disp(reference_pose.mid_shoulder)
        l_sh_pt = to_disp(reference_pose.left_shoulder)
        r_sh_pt = to_disp(reference_pose.right_shoulder)
        l_el_pt = to_disp(reference_pose.left_elbow)
        r_el_pt = to_disp(reference_pose.right_elbow)
        l_wr_pt = to_disp(reference_pose.left_wrist)
        r_wr_pt = to_disp(reference_pose.right_wrist)
        l_hip_pt = to_disp(reference_pose.left_hip)
        r_hip_pt = to_disp(reference_pose.right_hip)

        overlay = frame.copy()

        # Extract per-region alignment colors
        regions = scores.regions if (scores and hasattr(scores, "regions")) else {}

        def get_reg_color(reg_id: str, default_score: float = 1.0) -> Tuple[int, int, int]:
            if reg_id in regions:
                reg = regions[reg_id]
                if getattr(reg.state, "value", reg.state) == "green":
                    return (0, 255, 120)  # Green
                elif getattr(reg.state, "value", reg.state) == "yellow":
                    return (0, 215, 255)  # Amber / Yellow
                else:
                    return (40, 40, 230)  # Red
            return PoseVisualizer.get_alignment_color(default_score)

        torso_col = get_reg_color("torso", scores.torso_score if scores else 1.0)
        sh_col = get_reg_color("shoulders", scores.shoulders_score if scores else 1.0)
        l_ua_col = get_reg_color("left_elbow", scores.left_elbow_score if scores else 1.0)
        r_ua_col = get_reg_color("right_elbow", scores.right_elbow_score if scores else 1.0)
        l_fa_col = get_reg_color("left_wrist", scores.left_wrist_score if scores else 1.0)
        r_fa_col = get_reg_color("right_wrist", scores.right_wrist_score if scores else 1.0)
        quiet_color = (175, 175, 175)

        # Region check flags
        hl = highlight_region.lower()
        hl_torso = "torso" in hl or "orientation" in hl
        hl_shoulders = "shoulder" in hl or "orientation" in hl
        hl_l_el = "left_elbow" in hl or "elbows" in hl or "arms" in hl
        hl_r_el = "right_elbow" in hl or "elbows" in hl or "arms" in hl
        hl_l_wr = "left_wrist" in hl or "wrists" in hl or "arms" in hl
        hl_r_wr = "right_wrist" in hl or "wrists" in hl or "arms" in hl

        # 1. Head & Neck
        head_col = (0, 215, 255) if "body" in hl else quiet_color
        head_radius = max(8, int(0.035 * min(w, h)))
        cv2.circle(overlay, head_pt, head_radius, head_col, 2, cv2.LINE_AA)
        cv2.line(overlay, head_pt, mid_sh_pt, head_col, 2, cv2.LINE_AA)

        # 2. Shoulders
        sh_th = 4 if hl_shoulders else 2
        cv2.line(overlay, mid_sh_pt, l_sh_pt, sh_col, sh_th, cv2.LINE_AA)
        cv2.line(overlay, mid_sh_pt, r_sh_pt, sh_col, sh_th, cv2.LINE_AA)

        # 3. Upper Arms
        l_ua_th = 4 if hl_l_el else 2
        r_ua_th = 4 if hl_r_el else 2
        cv2.line(overlay, l_sh_pt, l_el_pt, l_ua_col, l_ua_th, cv2.LINE_AA)
        cv2.line(overlay, r_sh_pt, r_el_pt, r_ua_col, r_ua_th, cv2.LINE_AA)

        # 4. Forearms
        l_fa_th = 4 if hl_l_wr else 2
        r_fa_th = 4 if hl_r_wr else 2
        cv2.line(overlay, l_el_pt, l_wr_pt, l_fa_col, l_fa_th, cv2.LINE_AA)
        cv2.line(overlay, r_el_pt, r_wr_pt, r_fa_col, r_fa_th, cv2.LINE_AA)

        # 5. Torso & Hips
        torso_th = 4 if hl_torso else 2
        cv2.line(overlay, l_sh_pt, l_hip_pt, torso_col, torso_th, cv2.LINE_AA)
        cv2.line(overlay, r_sh_pt, r_hip_pt, torso_col, torso_th, cv2.LINE_AA)
        cv2.line(overlay, l_hip_pt, r_hip_pt, torso_col, torso_th, cv2.LINE_AA)

        # 6. Knees
        if reference_pose.left_knee and reference_pose.right_knee:
            l_knee_pt = to_disp(reference_pose.left_knee)
            r_knee_pt = to_disp(reference_pose.right_knee)
            cv2.line(overlay, l_hip_pt, l_knee_pt, quiet_color, 2, cv2.LINE_AA)
            cv2.line(overlay, r_hip_pt, r_knee_pt, quiet_color, 2, cv2.LINE_AA)

        # 7. Joint Target Rings (Distinctive double-ring styling for wrists and joints)
        joint_targets = [
            (l_sh_pt, sh_col, hl_shoulders, False),
            (r_sh_pt, sh_col, hl_shoulders, False),
            (l_el_pt, l_ua_col, hl_l_el, False),
            (r_el_pt, r_ua_col, hl_r_el, False),
            (l_wr_pt, l_fa_col, hl_l_wr, True),
            (r_wr_pt, r_fa_col, hl_r_wr, True),
            (l_hip_pt, torso_col, hl_torso, False),
            (r_hip_pt, torso_col, hl_torso, False),
        ]
        for pt, col, is_hl, is_wrist in joint_targets:
            if is_wrist:
                r1 = 6 if is_hl else 4
                r2 = 15 if is_hl else 11
                cv2.circle(overlay, pt, r1, col, -1, cv2.LINE_AA)
                cv2.circle(overlay, pt, r2, col, 2 if is_hl else 1, cv2.LINE_AA)
                # Subtle crosshair ticks for explicit wrist target visualization
                cv2.line(overlay, (pt[0], pt[1] - r2 - 3), (pt[0], pt[1] - r2 + 2), col, 1, cv2.LINE_AA)
                cv2.line(overlay, (pt[0], pt[1] + r2 - 2), (pt[0], pt[1] + r2 + 3), col, 1, cv2.LINE_AA)
            else:
                r1 = 6 if is_hl else 4
                r2 = 14 if is_hl else 9
                cv2.circle(overlay, pt, r1, col, -1, cv2.LINE_AA)
                cv2.circle(overlay, pt, r2, col, 2 if is_hl else 1, cv2.LINE_AA)

        # Alpha blend overlay onto frame
        alpha = 0.50 if highlight_region != "none" else 0.35
        cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)

    def draw_setup_guide(
        self,
        frame: np.ndarray,
        feedback: SetupFeedback,
        session: Optional[WorkoutSession] = None,
        pose_result: Optional[PoseResult] = None,
    ) -> None:
        """Render the adaptive human reference pose, sequential checklist, and progressive actionable guidance.

        Args:
            frame: OpenCV BGR image (modified in-place).
            feedback: Structured feedback from SetupChecker.
            session: Current WorkoutSession metadata.
            pose_result: Current detected pose landmarks.
        """
        h, w = frame.shape[:2]

        # 1. Render Reference Body with Per-Body-Part Regional Colors
        if feedback.reference_pose is not None:
            self.draw_adaptive_reference_body(
                frame,
                feedback.reference_pose,
                feedback.scores,
                highlight_region=feedback.highlight_region,
            )

        # Draw detected user wrist points during setup so actual vs target hand positions are visible
        if pose_result and pose_result.has_pose:
            l_wr_lm = pose_result.get_landmark(15) or pose_result.get_landmark_by_name("LEFT_WRIST")
            r_wr_lm = pose_result.get_landmark(16) or pose_result.get_landmark_by_name("RIGHT_WRIST")
            regions = feedback.scores.regions if (feedback.scores and hasattr(feedback.scores, "regions")) else {}

            if l_wr_lm and l_wr_lm.visibility >= self.min_visibility:
                l_pt = (
                    int((1.0 - l_wr_lm.x) * w) if self.mirror else int(l_wr_lm.x * w),
                    int(l_wr_lm.y * h),
                )
                l_col = (0, 255, 120) if (regions.get("left_wrist") and regions["left_wrist"].passed) else (0, 215, 255)
                cv2.circle(frame, l_pt, 5, l_col, -1, cv2.LINE_AA)

            if r_wr_lm and r_wr_lm.visibility >= self.min_visibility:
                r_pt = (
                    int((1.0 - r_wr_lm.x) * w) if self.mirror else int(r_wr_lm.x * w),
                    int(r_wr_lm.y * h),
                )
                r_col = (0, 255, 120) if (regions.get("right_wrist") and regions["right_wrist"].passed) else (0, 215, 255)
                cv2.circle(frame, r_pt, 5, r_col, -1, cv2.LINE_AA)

        # 2. Draw Progressive Directional Guidance Cue
        if feedback.priority_arrow is not None:
            start_raw, end_raw = feedback.priority_arrow
            cur_x = (1.0 - start_raw[0]) * w if self.mirror else start_raw[0] * w
            cur_y = start_raw[1] * h
            tgt_x = (1.0 - end_raw[0]) * w if self.mirror else end_raw[0] * w
            tgt_y = end_raw[1] * h

            dx = tgt_x - cur_x
            dy = tgt_y - cur_y
            pixel_dist = math.hypot(dx, dy)

            # Determine active regional state
            regions = feedback.scores.regions if (feedback.scores and hasattr(feedback.scores, "regions")) else {}
            active_reg = regions.get(feedback.highlight_region) if feedback.highlight_region in regions else None
            active_state = getattr(active_reg.state, "value", active_reg.state) if active_reg else ("green" if feedback.is_aligned else "yellow")

            cur_pt = (int(cur_x), int(cur_y))
            tgt_pt = (int(tgt_x), int(tgt_y))

            # Progressive behavior based on error magnitude & regional state
            if active_state == "green" or pixel_dist <= 8.0:
                # Small error / aligned -> subtle green target lock ring (no distracting arrow)
                cv2.circle(frame, tgt_pt, 9, (0, 255, 120), 2, cv2.LINE_AA)
                cv2.circle(frame, tgt_pt, 3, (0, 255, 120), -1, cv2.LINE_AA)
                if pixel_dist > 2.0:
                    cv2.circle(frame, cur_pt, 4, (0, 255, 120), -1, cv2.LINE_AA)
            elif active_state == "yellow" or pixel_dist <= 35.0:
                # Moderate error -> smaller amber cue (arrow length 18-40px, thickness 2)
                arrow_len = max(18.0, min(40.0, pixel_dist * 0.75))
                scale = arrow_len / max(0.001, pixel_dist)
                end_px = (int(cur_x + dx * scale), int(cur_y + dy * scale))

                cv2.circle(frame, cur_pt, 4, (0, 215, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, tgt_pt, 8, (0, 215, 255), 1, cv2.LINE_AA)
                cv2.arrowedLine(
                    frame,
                    cur_pt,
                    end_px,
                    (0, 215, 255),
                    2,
                    tipLength=0.30,
                    line_type=cv2.LINE_AA,
                )
            else:
                # Large error -> stronger red/coral cue (arrow length 42-70px, thickness 3)
                arrow_len = max(42.0, min(70.0, pixel_dist * 0.85))
                scale = arrow_len / max(0.001, pixel_dist)
                end_px = (int(cur_x + dx * scale), int(cur_y + dy * scale))

                cv2.circle(frame, cur_pt, 5, (40, 40, 230), -1, cv2.LINE_AA)
                cv2.circle(frame, tgt_pt, 11, (40, 40, 230), 2, cv2.LINE_AA)
                cv2.arrowedLine(
                    frame,
                    cur_pt,
                    end_px,
                    (40, 40, 230),
                    3,
                    tipLength=0.35,
                    line_type=cv2.LINE_AA,
                )

        # 3. Top Guidance Banner Panel
        banner_w = int(w * 0.84)
        banner_h = 104
        bx1 = (w - banner_w) // 2
        by1 = 12
        bx2 = bx1 + banner_w
        by2 = by1 + banner_h

        overlay = frame.copy()
        cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (70, 70, 70), 1)

        # Header Title: Sequential Step Progress
        step_idx = feedback.active_step_index
        total_steps = feedback.total_steps
        step_text = f"SETUP: Step {step_idx} / {total_steps}"
        if feedback.all_checkpoints_passed:
            step_text = "SETUP: All Checkpoints Compliant"

        cv2.putText(
            frame,
            step_text,
            (bx1 + 15, by1 + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        # Setup Alignment Score Badge
        overall_score = feedback.scores.overall if feedback.scores else 0.0
        score_pct = int(overall_score * 100)
        score_col = self.get_alignment_color(overall_score)
        cv2.putText(
            frame,
            f"ALIGNMENT: {score_pct}%",
            (bx2 - 180, by1 + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            score_col,
            2,
            cv2.LINE_AA,
        )

        # Main Feedback Guidance Message
        msg_color = (0, 255, 120) if feedback.is_aligned else (0, 215, 255)
        cv2.putText(
            frame,
            feedback.message,
            (bx1 + 15, by1 + 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            msg_color,
            2,
            cv2.LINE_AA,
        )

        # Sequential Checklist Status Chips (Colored by individual state)
        if feedback.checkpoint_statuses:
            chip_x = bx1 + 15
            chip_y = by1 + 72
            for cp in feedback.checkpoint_statuses:
                cp_state = getattr(cp.state, "value", cp.state) if hasattr(cp, "state") else ("green" if cp.passed else "red")
                if cp_state == "green" or cp.passed:
                    chip_label = f"[{cp.name}]"
                    col = (0, 255, 120)  # Green
                elif cp_state == "yellow":
                    chip_label = f"[{cp.name}]"
                    col = (0, 215, 255)  # Amber
                elif cp.step_number == step_idx:
                    chip_label = f"[{cp.name}]"
                    col = (40, 40, 230)  # Red active
                else:
                    chip_label = f"[{cp.name}]"
                    col = (130, 130, 130)  # Gray pending

                cv2.putText(
                    frame,
                    chip_label,
                    (chip_x, chip_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    col,
                    1,
                    cv2.LINE_AA,
                )
                chip_x += int(len(chip_label) * 8.5) + 10

        # Debounced Hold Countdown Progress Bar
        bar_x1 = bx1 + 15
        bar_y1 = by1 + 86
        bar_w = banner_w - 30
        bar_h = 8
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x1 + bar_w, bar_y1 + bar_h), (50, 50, 50), -1)
        fill_w = int(bar_w * feedback.ready_progress)
        if fill_w > 0:
            bar_col = (0, 255, 120) if feedback.ready_progress >= 1.0 else (0, 215, 255)
            cv2.rectangle(
                frame,
                (bar_x1, bar_y1),
                (bar_x1 + fill_w, bar_y1 + bar_h),
                bar_col,
                -1,
            )

        # 4. Bottom Controls Info Bar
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

        # 4. Bottom Controls Info Bar
        controls_text = "[1/2/3] Grip Variation  |  [+/-] Target Reps  |  [c] Recalibrate Side  |  [SPACE] Start  |  [q] Quit"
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

    def draw_adaptive_side_reference_body(
        self,
        frame: np.ndarray,
        reference_pose: AdaptiveSideReferencePose,
        feedback: SideCalibrationFeedback,
    ) -> None:
        """Render invariant ideal upright full-body side profile reference skeleton."""
        h, w = frame.shape[:2]
        overlay = frame.copy()

        def to_disp(pt: Tuple[float, float]) -> Tuple[int, int]:
            disp_x = int((1.0 - pt[0]) * w) if self.mirror else int(pt[0] * w)
            disp_y = int(pt[1] * h)
            return (disp_x, disp_y)

        state = getattr(feedback.state, "value", feedback.state)
        if state == "green":
            col = (0, 255, 120)
        elif state == "yellow":
            col = (0, 215, 255)
        else:
            col = (40, 40, 230)

        limb_col = (0, 230, 255) if state == "green" else ((0, 200, 240) if state == "yellow" else (70, 70, 200))
        quiet_col = (180, 180, 180)
        far_col = (100, 100, 100)

        head_pt = to_disp(reference_pose.head)
        neck_pt = to_disp(reference_pose.neck)
        sh_pt = to_disp(reference_pose.shoulder)
        elb_pt = to_disp(reference_pose.elbow)
        wri_pt = to_disp(reference_pose.wrist)
        spine_pt = to_disp(reference_pose.spine_mid)
        hip_pt = to_disp(reference_pose.hip)
        knee_pt = to_disp(reference_pose.knee)
        ankle_pt = to_disp(reference_pose.ankle)
        foot_pt = to_disp(reference_pose.foot)

        # 1. Head & Neck Profile
        head_radius = max(9, int(0.038 * min(w, h)))
        cv2.circle(overlay, head_pt, head_radius, col, 2, cv2.LINE_AA)
        cv2.line(overlay, head_pt, neck_pt, col, 2, cv2.LINE_AA)
        cv2.line(overlay, neck_pt, sh_pt, col, 2, cv2.LINE_AA)

        # 2. Upright Sagittal Torso Spine Line (Center Axis)
        cv2.line(overlay, sh_pt, spine_pt, col, 3, cv2.LINE_AA)
        cv2.line(overlay, spine_pt, hip_pt, col, 3, cv2.LINE_AA)

        # 3. Arms Resting Naturally at Side (Near-Side Arm)
        cv2.line(overlay, sh_pt, elb_pt, limb_col, 2, cv2.LINE_AA)
        cv2.line(overlay, elb_pt, wri_pt, limb_col, 2, cv2.LINE_AA)

        # 4. Aligned Legs (Hip -> Knee -> Ankle -> Foot)
        cv2.line(overlay, hip_pt, knee_pt, quiet_col, 2, cv2.LINE_AA)
        cv2.line(overlay, knee_pt, ankle_pt, quiet_col, 2, cv2.LINE_AA)
        cv2.line(overlay, ankle_pt, foot_pt, quiet_col, 2, cv2.LINE_AA)

        # 5. Joint Target Rings
        for pt in [sh_pt, elb_pt, wri_pt, hip_pt, knee_pt, ankle_pt]:
            cv2.circle(overlay, pt, 4, col, -1, cv2.LINE_AA)
            cv2.circle(overlay, pt, 9, col, 1, cv2.LINE_AA)

        cv2.addWeighted(overlay, 0.50, frame, 0.50, 0, frame)

    def draw_side_calibration_guide(
        self,
        frame: np.ndarray,
        feedback: SideCalibrationFeedback,
        session: Optional[WorkoutSession] = None,
    ) -> None:
        """Render side profile guidance banner, stability badge, sagittal inclination readout, and progress bar."""
        h, w = frame.shape[:2]

        if feedback.reference_pose is not None:
            self.draw_adaptive_side_reference_body(frame, feedback.reference_pose, feedback)

        # Top Banner
        banner_w = int(w * 0.86)
        banner_h = 96
        bx1 = (w - banner_w) // 2
        by1 = 12
        bx2 = bx1 + banner_w
        by2 = by1 + banner_h

        overlay = frame.copy()
        cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (70, 70, 70), 1)

        # Header Title & Stability Status
        cv2.putText(
            frame,
            "SIDE POSTURE CALIBRATION",
            (bx1 + 15, by1 + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        stability_text = "STATIONARY" if feedback.is_stationary else "MOTION DETECTED"
        stability_col = (0, 255, 120) if feedback.is_stationary else (40, 40, 230)
        cv2.putText(
            frame,
            f"[{stability_text}]",
            (bx1 + 230, by1 + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            stability_col,
            1,
            cv2.LINE_AA,
        )

        # Sagittal Tilt Readout & Hold Time
        lean_text = f"SAGITTAL TILT: {feedback.abs_sagittal_angle:.1f}\u00b0"
        state = getattr(feedback.state, "value", feedback.state)
        lean_col = (0, 255, 120) if state == "green" else ((0, 215, 255) if state == "yellow" else (40, 40, 230))
        cv2.putText(
            frame,
            lean_text,
            (bx2 - 210, by1 + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            lean_col,
            1,
            cv2.LINE_AA,
        )

        # Main Actionable Instruction
        cv2.putText(
            frame,
            feedback.message,
            (bx1 + 15, by1 + 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            lean_col,
            2,
            cv2.LINE_AA,
        )

        # Advisory Subtitle (including head/shoulder proxy advisory when applicable)
        advisory_text = feedback.advisory
        if feedback.head_shoulder_advisory and feedback.state == AlignmentState.GREEN:
            advisory_text = f"{feedback.advisory}  |  [NOTE: {feedback.head_shoulder_advisory}]"

        cv2.putText(
            frame,
            advisory_text,
            (bx1 + 15, by1 + 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )

        # Hold Progress Bar & Timer
        bar_x1 = bx1 + 15
        bar_y1 = by1 + 78
        bar_w = banner_w - 30
        bar_h = 8
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x1 + bar_w, bar_y1 + bar_h), (50, 50, 50), -1)
        fill_w = int(bar_w * feedback.hold_progress)
        if fill_w > 0:
            bar_col = (0, 255, 120) if feedback.hold_progress >= 1.0 else (0, 215, 255)
            cv2.rectangle(
                frame,
                (bar_x1, bar_y1),
                (bar_x1 + fill_w, bar_y1 + bar_h),
                bar_col,
                -1,
            )

        # Bottom Controls Info Bar
        controls_text = "[c] Recalibrate Side  |  [1/2/3] Grip Variation  |  [q] Quit"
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

    def draw_transition_to_front_banner(self, frame: np.ndarray, session: WorkoutSession) -> None:
        """Render banner prompting user to face the camera after side calibration completes."""
        h, w = frame.shape[:2]
        bw = int(w * 0.80)
        bh = 76
        bx1 = (w - bw) // 2
        by1 = 15
        bx2 = bx1 + bw
        by2 = by1 + bh

        overlay = frame.copy()
        cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (0, 70, 30), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 255, 120), 2)

        cv2.putText(
            frame,
            "SIDE POSTURE CONFIRMED",
            (bx1 + 25, by1 + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 120),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "Side posture confirmed. Now face the camera.",
            (bx1 + 25, by1 + 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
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
        last_evaluation: Optional[Any] = None,
    ) -> None:
        """Render live active workout session HUD with rep goals, angles, and states."""
        h, w = frame.shape[:2]

        # Top Session Progress Bar (expand height if AI score is active)
        panel_w = 400
        panel_h = 148 if last_evaluation is not None else 128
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

        # Movement States
        if session.exercise.is_bilateral:
            b_state = curl_result.state.value if curl_result and hasattr(curl_result, "state") else "IDLE"
            cv2.putText(
                frame,
                f"State: {b_state}",
                (px1 + 12, py1 + 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

            # Live Tempo & Phase Duration
            if curl_result:
                dur = getattr(curl_result, "phase_duration", 0.0)
                tempo_fb = getattr(curl_result, "tempo_feedback", None)
                tempo_st = getattr(curl_result, "tempo_status", "ON_PACE")
                cue = tempo_fb or ("Pace OK" if tempo_st == "ON_PACE" else tempo_st)
                tempo_col = (0, 255, 120) if "Slow" not in cue else (0, 215, 255)
                cv2.putText(
                    frame,
                    f"Tempo: {dur:.1f}s  |  {cue}",
                    (px1 + 12, py1 + 96),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.40,
                    tempo_col,
                    1,
                    cv2.LINE_AA,
                )
        else:
            # Arm States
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

            # Live Tempo & Phase Duration
            if curl_result:
                l_dur = curl_result.left_phase_duration
                r_dur = curl_result.right_phase_duration
                cue = (
                    curl_result.left_tempo_feedback
                    or curl_result.right_tempo_feedback
                    or ("Pace OK" if curl_result.left_tempo_status == "ON_PACE" else curl_result.left_tempo_status)
                )
                tempo_col = (0, 255, 120) if "Slow" not in cue else (0, 215, 255)
                cv2.putText(
                    frame,
                    f"Tempo: L:{l_dur:.1f}s R:{r_dur:.1f}s  |  {cue}",
                    (px1 + 12, py1 + 96),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.40,
                    tempo_col,
                    1,
                    cv2.LINE_AA,
                )

        cv2.putText(
            frame,
            f"Time: {session.elapsed_time:.1f}s",
            (px1 + 12, py1 + 117),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (170, 170, 170),
            1,
            cv2.LINE_AA,
        )

        # AI Form Score from Architecture 1
        if last_evaluation is not None:
            score_val = getattr(last_evaluation, "score", 0.0)
            tier_val = getattr(last_evaluation, "tier", "")
            tier_str = tier_val.value if hasattr(tier_val, "value") else str(tier_val)

            if score_val >= 90.0:
                tier_col = (0, 255, 120)  # Green
            elif score_val >= 75.0:
                tier_col = (120, 255, 180) # Mint
            elif score_val >= 55.0:
                tier_col = (0, 215, 255)  # Amber
            else:
                tier_col = (40, 40, 230)   # Red

            cv2.putText(
                frame,
                f"AI FORM SCORE: {score_val:.0f}/100 [{tier_str}]",
                (px1 + 12, py1 + 138),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                tier_col,
                1,
                cv2.LINE_AA,
            )

        # Angles panel below progress bar
        self.draw_angle_metrics(frame, metrics, curl_result=curl_result, is_recording=is_recording, session=session)

    def draw_complete_modal(self, frame: np.ndarray, session: WorkoutSession) -> None:
        """Render set complete celebration banner and workout performance summary."""
        h, w = frame.shape[:2]

        mw = int(w * 0.70)
        mh = 240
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
            (mx1 + 30, my1 + 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        cv2.putText(
            frame,
            f"Completed: {session.completed_reps} / {session.target_reps} reps in {session.elapsed_time:.1f}s",
            (mx1 + 30, my1 + 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 200),
            1,
            cv2.LINE_AA,
        )

        if session.exercise.is_bilateral:
            cv2.putText(
                frame,
                f"Total Rep Records: {session.completed_reps} Reps",
                (mx1 + 30, my1 + 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                frame,
                f"Total Rep Records: Left={session.left_reps}  Right={session.right_reps}",
                (mx1 + 30, my1 + 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

        # Rep quality breakdown if reps were recorded
        if session.reps:
            counted_reps = [r for r in session.reps if getattr(r, "counted", True)]
            good_count = sum(1 for r in counted_reps if getattr(r, "quality", "GOOD") == "GOOD")
            bad_count = len(counted_reps) - good_count
            q_col = (0, 255, 120) if bad_count == 0 else (0, 215, 255)
            cv2.putText(
                frame,
                f"Form Quality: {good_count} GOOD  |  {bad_count} WITH FLAWS",
                (mx1 + 30, my1 + 155),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                q_col,
                1,
                cv2.LINE_AA,
            )

        # Average tempo breakdown if reps were recorded
        if session.reps:
            valid_reps = [r for r in session.reps if r.quality_status == "VALID"]
            sample_reps = valid_reps or session.reps
            avg_c = sum(r.concentric_duration for r in sample_reps) / len(sample_reps)
            avg_e = sum(r.eccentric_duration for r in sample_reps) / len(sample_reps)
            cv2.putText(
                frame,
                f"Average Tempo: Concentric {avg_c:.1f}s  |  Eccentric {avg_e:.1f}s",
                (mx1 + 30, my1 + 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 230, 255),
                1,
                cv2.LINE_AA,
            )

        cv2.putText(
            frame,
            "[SPACE] Quick New Set   |   [s] Re-Setup   |   [q] Quit",
            (mx1 + 30, my1 + 215),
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
        session: Optional[WorkoutSession] = None,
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

        is_bilateral = False
        if session is not None and hasattr(session, "exercise") and session.exercise:
            is_bilateral = session.exercise.is_bilateral
        elif curl_result is not None and hasattr(curl_result, "knee_valgus_deviation"):
            is_bilateral = True

        if is_bilateral:
            k_angle = curl_result.smoothed_angle if (curl_result and getattr(curl_result, "smoothed_angle", None) is not None) else (metrics.left_knee if metrics else None)
            valgus = getattr(curl_result, "knee_valgus_deviation", 0.0) if curl_result else 0.0
            torso_dev = getattr(curl_result, "torso_deviation", 0.0) if curl_result else 0.0
            rows = [
                f"Knee:    {fmt(k_angle)} (Valgus: {valgus:.1f}d)",
                f"Torso:   {fmt(metrics.torso if metrics else None)} (Dev: {torso_dev:.1f}d)",
            ]
        else:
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

    def draw_live_coach_cues(
        self,
        frame: np.ndarray,
        live_state: Optional[Any],
        pose_result: PoseResult,
    ) -> None:
        """Draw real-time in-rep visual correction arrows, highlights, and speed warnings (Architecture 3)."""
        if live_state is None or not live_state.cues or not pose_result.has_pose:
            return

        h, w = frame.shape[:2]

        # 1. Pixel coordinates lookup for visible landmarks
        lm_px: dict[int, Tuple[int, int]] = {}
        for lm in pose_result.landmarks:
            if lm.visibility >= self.min_visibility:
                px = int((1.0 - lm.x) * w) if self.mirror else int(lm.x * w)
                py = int(lm.y * h)
                lm_px[lm.id] = (px, py)

        # 2. Draw Speed Warning Alert Banner (Top Center)
        if live_state.is_dropping_too_fast:
            banner_text = "SLOW DOWN! (CONTROL THE DESCENT)"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.65
            thickness = 2
            (tw, th), _ = cv2.getTextSize(banner_text, font, font_scale, thickness)

            bx1 = (w - tw) // 2 - 20
            by1 = 20
            bx2 = bx1 + tw + 40
            by2 = by1 + th + 24

            overlay = frame.copy()
            cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (30, 30, 210), -1)
            cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (255, 255, 255), 2)

            cv2.putText(
                frame,
                banner_text,
                (bx1 + 20, by1 + th + 12),
                font,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA,
            )

        # 3. Draw Inward Correction Arrow for Flaring Elbows
        for side, lm_id, hip_id, flaring in [
            ("left", 13, 23, live_state.is_elbow_flaring_left),
            ("right", 14, 24, live_state.is_elbow_flaring_right),
        ]:
            if flaring and lm_id in lm_px:
                el_x, el_y = lm_px[lm_id]
                # Direction pointing toward torso/hip
                if hip_id in lm_px:
                    hip_x, _ = lm_px[hip_id]
                    dir_x = 1.0 if hip_x > el_x else -1.0
                else:
                    dir_x = -1.0 if side == "left" else 1.0

                arrow_len = 45.0
                end_x = int(el_x + dir_x * arrow_len)
                end_y = el_y

                col = (40, 40, 230)  # High-visibility warning color
                cv2.circle(frame, (el_x, el_y), 10, col, 2, cv2.LINE_AA)
                cv2.circle(frame, (el_x, el_y), 4, col, -1, cv2.LINE_AA)
                cv2.arrowedLine(
                    frame,
                    (el_x, el_y),
                    (end_x, end_y),
                    col,
                    3,
                    tipLength=0.35,
                    line_type=cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    "PIN ELBOW",
                    (el_x - 35, el_y - 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    col,
                    1,
                    cv2.LINE_AA,
                )

        # 4. Draw Torso Lean Posture Alert
        if live_state.is_torso_leaning and 11 in lm_px and 12 in lm_px:
            sh_x = (lm_px[11][0] + lm_px[12][0]) // 2
            sh_y = (lm_px[11][1] + lm_px[12][1]) // 2
            col = (0, 215, 255)
            cv2.circle(frame, (sh_x, sh_y), 7, col, -1, cv2.LINE_AA)
            cv2.putText(
                frame,
                "STAND UPRIGHT",
                (sh_x - 55, sh_y - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                col,
                2,
                cv2.LINE_AA,
            )

    def draw_calibration_guide(
        self,
        frame: np.ndarray,
        session: WorkoutSession,
        curl_result: Optional[Any] = None,
        metrics: Optional[SquatObservationMetrics] = None,
    ) -> None:
        """Render practice rep calibration overlay, progress bar, and user instructions."""
        h, w = frame.shape[:2]

        # Top Center Calibration Banner
        bw = int(min(620, w * 0.82))
        bh = 100
        bx1 = (w - bw) // 2
        by1 = 15
        bx2 = bx1 + bw
        by2 = by1 + bh

        overlay = frame.copy()
        cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (25, 20, 15), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 215, 255), 2)  # Gold/Amber border

        cv2.putText(
            frame,
            "PRACTICE REP CALIBRATION",
            (bx1 + 20, by1 + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 215, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.putText(
            frame,
            "Do a few slow reps without weight so we can learn your range.",
            (bx1 + 20, by1 + 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

        valid_count = (
            session.practice_calibration.valid_reps_count
            if session.practice_calibration
            else 0
        )
        target_reps = 3
        prog_str = f"Valid Practice Reps: {valid_count} / {target_reps}   |   [SPACE] Skip to workout"
        prog_col = (0, 255, 120) if valid_count > 0 else (170, 170, 170)
        cv2.putText(
            frame,
            prog_str,
            (bx1 + 20, by1 + 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            prog_col,
            1,
            cv2.LINE_AA,
        )

        # Draw angles metrics
        self.draw_angle_metrics(frame, metrics, curl_result=curl_result, session=session)

    def draw_post_rep_popup(
        self,
        frame: np.ndarray,
        feedback: Optional[PostRepFeedback],
        current_time_sec: float,
    ) -> None:
        """Render post-repetition feedback popup with smooth 3-second fade out."""
        if feedback is None:
            return

        age = max(0.0, current_time_sec - feedback.completion_timestamp_sec)
        fade_duration = feedback.fade_duration_sec or 3.0
        if age >= fade_duration:
            return

        # Alpha fade: solid for 2.0s, linear decay over final 1.0s
        solid_duration = max(0.5, fade_duration - 1.0)
        if age <= solid_duration:
            alpha = 0.90
        else:
            remaining = max(0.0, fade_duration - age)
            alpha = 0.90 * (remaining / (fade_duration - solid_duration))

        if alpha <= 0.01:
            return

        h, w = frame.shape[:2]
        pw = int(min(520, w * 0.75))
        faults_count = len(feedback.quality_faults)
        ph = 80 + (faults_count * 24 if faults_count > 0 else 24)

        px1 = (w - pw) // 2
        py1 = int(h * 0.18)
        px2 = px1 + pw
        py2 = py1 + ph

        is_good = feedback.quality == "GOOD"
        card_bg = (20, 35, 20) if is_good else (20, 20, 45)
        border_col = (0, 255, 120) if is_good else (40, 80, 240)  # Green or Red/Amber

        overlay = frame.copy()
        cv2.rectangle(overlay, (px1, py1), (px2, py2), card_bg, -1)
        cv2.rectangle(overlay, (px1, py1), (px2, py2), border_col, 2)

        prefix = "PRACTICE " if feedback.is_practice else ""
        if is_good:
            title_text = f"★ {prefix}REP #{feedback.rep_number}: GOOD FORM! ★"
            title_col = (0, 255, 120)
        else:
            title_text = f"⚠️ {prefix}REP #{feedback.rep_number} FORM FEEDBACK"
            title_col = (50, 120, 255)

        cv2.putText(
            overlay,
            title_text,
            (px1 + 20, py1 + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            title_col,
            2,
            cv2.LINE_AA,
        )

        if is_good:
            msg = feedback.message or "Controlled tempo & full range of motion."
            cv2.putText(
                overlay,
                msg,
                (px1 + 20, py1 + 56),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (230, 230, 230),
                1,
                cv2.LINE_AA,
            )
        else:
            y_offset = py1 + 54
            fault_labels = {
                "EXCESSIVE_ELBOW_DRIFT": "Keep elbow pinned close to body",
                "EXCESSIVE_UPPER_ARM_SWING": "Avoid swinging upper arm",
                "INCOMPLETE_ROM": "Lift higher into peak squeeze",
                "SHALLOW_ROM": "Lift higher into peak squeeze",
                "LIFT_TOO_FAST": "Slow down during the lifting phase",
                "FAST_CONCENTRIC": "Slow down during the lifting phase",
                "DESCENT_TOO_FAST": "Control lowering (lower slowly)",
                "FAST_ECCENTRIC": "Control lowering (lower slowly)",
                "NO_PEAK_HOLD": "Pause and squeeze at the top",
                "BRIEF_PEAK_HOLD": "Pause and squeeze at the top",
                "TORSO_COMPENSATION": "Stand upright without swaying",
                "LATERAL_WRIST_FLARE": "Keep wrist aligned with elbow",
            }
            display_faults = feedback.quality_faults[:4] if feedback.quality_faults else ["Form fault detected"]
            for fault in display_faults:
                matched_label = None
                for key, label in fault_labels.items():
                    if key in fault:
                        matched_label = label
                        break
                display_msg = f"• {matched_label or fault}"
                cv2.putText(
                    overlay,
                    display_msg,
                    (px1 + 20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    (220, 220, 220),
                    1,
                    cv2.LINE_AA,
                )
                y_offset += 24

        cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)

    def render(
        self,
        frame: np.ndarray,
        pose_result: PoseResult,
        session: Optional[WorkoutSession] = None,
        metrics: Optional[SquatObservationMetrics] = None,
        curl_result: Optional[Any] = None,
        is_recording: bool = False,
        live_coach_state: Optional[Any] = None,
        last_evaluation: Optional[Any] = None,
        timestamp_sec: float = 0.0,
    ) -> np.ndarray:
        """Render the complete context-aware interface according to active session state.

        Args:
            frame: Input OpenCV BGR frame.
            pose_result: Pose detection result.
            session: WorkoutSession instance (if any).
            metrics: Optional extracted joint angle metrics.
            curl_result: Optional CurlTrackingResult.
            is_recording: Whether CSV recording is active.
            live_coach_state: Real-time LiveCoachState containing active visual correction cues.
            last_evaluation: RepEvaluation from ML scoring model.
            timestamp_sec: Current session or video timestamp in seconds.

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
        now_t = timestamp_sec if timestamp_sec > 0.0 else session.elapsed_time

        # SIDE_CALIBRATION Stage: One-time side profile torso calibration
        if state == SessionState.SIDE_CALIBRATION:
            self.draw_overlays(canvas, fps, pose_result)
            if session.side_feedback:
                self.draw_side_calibration_guide(canvas, session.side_feedback, session)

        # TRANSITION_TO_FRONT Stage: Prompt user to face camera
        elif state == SessionState.TRANSITION_TO_FRONT:
            self.draw_overlays(canvas, fps, pose_result)
            self.draw_transition_to_front_banner(canvas, session)

        # SETUP Stage: Clean setup positioning guide
        elif state == SessionState.SETUP:
            self.draw_overlays(canvas, fps, pose_result)
            if session.setup_feedback:
                self.draw_setup_guide(canvas, session.setup_feedback, session, pose_result=pose_result)

        # READY Stage: Ready banner + positioning guide
        elif state == SessionState.READY:
            self.draw_overlays(canvas, fps, pose_result)
            self.draw_ready_banner(canvas, session)
            if session.setup_feedback:
                self.draw_setup_guide(canvas, session.setup_feedback, session, pose_result=pose_result)

        # CALIBRATION Stage: Practice reps guidance and post-rep feedback
        elif state == SessionState.CALIBRATION:
            self.draw_skeleton(canvas, pose_result)
            self.draw_overlays(canvas, fps, pose_result)
            self.draw_calibration_guide(canvas, session, curl_result=curl_result, metrics=metrics)
            if session.latest_post_rep_feedback is not None:
                self.draw_post_rep_popup(canvas, session.latest_post_rep_feedback, now_t)

        # ACTIVE Stage: Full skeleton, Active HUD, angles, and post-rep fading popup
        elif state == SessionState.ACTIVE:
            self.draw_skeleton(canvas, pose_result)
            self.draw_overlays(canvas, fps, pose_result)
            self.draw_active_hud(
                canvas,
                session,
                curl_result=curl_result,
                metrics=metrics,
                is_recording=is_recording,
                last_evaluation=last_evaluation,
            )
            # Per B1: Live per-frame mistake warnings (draw_live_coach_cues) are suppressed.
            # Per B2: Show post-rep feedback popup that fades out over 3 seconds.
            if session.latest_post_rep_feedback is not None:
                self.draw_post_rep_popup(canvas, session.latest_post_rep_feedback, now_t)

        # TEMPORARILY_INVALID Stage: Pause warning banner
        elif state == SessionState.TEMPORARILY_INVALID:
            self.draw_skeleton(canvas, pose_result)
            self.draw_overlays(canvas, fps, pose_result)
            self.draw_invalid_banner(canvas, session)
            self.draw_active_hud(
                canvas,
                session,
                curl_result=curl_result,
                metrics=metrics,
                is_recording=is_recording,
                last_evaluation=last_evaluation,
            )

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
