"""Data structures and extractors for live joint angle observation."""

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from ..pose.landmarks import PoseResult
from .joint_angles import (
    extract_elbow_position,
    extract_shoulder_position,
    extract_wrist_position,
    get_elbow_angle,
    get_hip_angle,
    get_knee_angle,
    get_torso_angle,
    get_upper_arm_angle,
)


@dataclass
class SquatObservationMetrics:
    """Encapsulates observable joint angles and limb signals for movement analysis."""

    left_knee: Optional[float] = None
    right_knee: Optional[float] = None
    left_hip: Optional[float] = None
    right_hip: Optional[float] = None
    torso: Optional[float] = None
    left_torso: Optional[float] = None
    right_torso: Optional[float] = None
    left_elbow: Optional[float] = None
    right_elbow: Optional[float] = None
    left_upper_arm: Optional[float] = None
    right_upper_arm: Optional[float] = None
    left_wrist_pos: Optional[Tuple[float, float]] = None
    right_wrist_pos: Optional[Tuple[float, float]] = None
    left_wrist_3d: Optional[Tuple[float, float, float]] = None
    right_wrist_3d: Optional[Tuple[float, float, float]] = None
    left_shoulder_pos: Optional[Tuple[float, float]] = None
    right_shoulder_pos: Optional[Tuple[float, float]] = None
    left_shoulder_3d_x: Optional[float] = None
    right_shoulder_3d_x: Optional[float] = None
    left_elbow_pos: Optional[Tuple[float, float]] = None
    right_elbow_pos: Optional[Tuple[float, float]] = None
    left_elbow_3d: Optional[Tuple[float, float, float]] = None
    right_elbow_3d: Optional[Tuple[float, float, float]] = None
    body_scale: Optional[float] = None
    # Stage 1 widened raw metrics
    left_upper_arm_dev: Optional[float] = None
    right_upper_arm_dev: Optional[float] = None
    left_wrist_lateral_dev: Optional[float] = None
    right_wrist_lateral_dev: Optional[float] = None
    torso_dev: Optional[float] = None
    shoulder_tilt: Optional[float] = None
    shoulder_height_diff: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to a dictionary representation."""
        return {
            "left_knee": self.left_knee,
            "right_knee": self.right_knee,
            "left_hip": self.left_hip,
            "right_hip": self.right_hip,
            "torso": self.torso,
            "left_torso": self.left_torso,
            "right_torso": self.right_torso,
            "left_elbow": self.left_elbow,
            "right_elbow": self.right_elbow,
            "left_upper_arm": self.left_upper_arm,
            "right_upper_arm": self.right_upper_arm,
            "left_wrist_pos": self.left_wrist_pos,
            "right_wrist_pos": self.right_wrist_pos,
            "left_wrist_3d": self.left_wrist_3d,
            "right_wrist_3d": self.right_wrist_3d,
            "left_shoulder_pos": self.left_shoulder_pos,
            "right_shoulder_pos": self.right_shoulder_pos,
            "left_shoulder_3d_x": self.left_shoulder_3d_x,
            "right_shoulder_3d_x": self.right_shoulder_3d_x,
            "left_elbow_pos": self.left_elbow_pos,
            "right_elbow_pos": self.right_elbow_pos,
            "left_elbow_3d": self.left_elbow_3d,
            "right_elbow_3d": self.right_elbow_3d,
            "body_scale": self.body_scale,
            "left_upper_arm_dev": self.left_upper_arm_dev,
            "right_upper_arm_dev": self.right_upper_arm_dev,
            "left_wrist_lateral_dev": self.left_wrist_lateral_dev,
            "right_wrist_lateral_dev": self.right_wrist_lateral_dev,
            "torso_dev": self.torso_dev,
            "shoulder_tilt": self.shoulder_tilt,
            "shoulder_height_diff": self.shoulder_height_diff,
        }


# Canonical alias decoupling generic observation metrics from historical exercise name
ObservationMetrics = SquatObservationMetrics


def extract_squat_angles(
    pose: Optional[PoseResult],
    min_visibility: float = 0.5,
) -> SquatObservationMetrics:
    """Extract observable knee, hip, torso, elbow, upper-arm, wrist, and shoulder signals from a standardized PoseResult.

    Args:
        pose: Standardized PoseResult container (or None).
        min_visibility: Minimum confidence required for landmarks (default: 0.5).

    Returns:
        SquatObservationMetrics: Extracted angle metrics and spatial positions (None for missing joints).
    """
    if pose is None or not pose.has_pose:
        return SquatObservationMetrics()

    left_knee = get_knee_angle(pose, side="left", min_visibility=min_visibility)
    right_knee = get_knee_angle(pose, side="right", min_visibility=min_visibility)
    left_hip = get_hip_angle(pose, side="left", min_visibility=min_visibility)
    right_hip = get_hip_angle(pose, side="right", min_visibility=min_visibility)
    left_torso = get_torso_angle(pose, side="left", min_visibility=min_visibility)
    right_torso = get_torso_angle(pose, side="right", min_visibility=min_visibility)
    left_elbow = get_elbow_angle(pose, side="left", min_visibility=min_visibility)
    right_elbow = get_elbow_angle(pose, side="right", min_visibility=min_visibility)
    left_upper_arm = get_upper_arm_angle(pose, side="left", min_visibility=min_visibility)
    right_upper_arm = get_upper_arm_angle(pose, side="right", min_visibility=min_visibility)
    left_wrist_pos = extract_wrist_position(pose, side="left", min_visibility=min_visibility)
    right_wrist_pos = extract_wrist_position(pose, side="right", min_visibility=min_visibility)
    left_shoulder_pos = extract_shoulder_position(pose, side="left", min_visibility=min_visibility)
    right_shoulder_pos = extract_shoulder_position(pose, side="right", min_visibility=min_visibility)
    left_elbow_pos = extract_elbow_position(pose, side="left", min_visibility=min_visibility)
    right_elbow_pos = extract_elbow_position(pose, side="right", min_visibility=min_visibility)

    left_wrist_3d = None
    right_wrist_3d = None
    left_shoulder_3d_x = None
    right_shoulder_3d_x = None
    left_elbow_3d = None
    right_elbow_3d = None
    if pose.has_world_landmarks:
        lw_3d = pose.get_world_landmark_by_name("LEFT_WRIST")
        rw_3d = pose.get_world_landmark_by_name("RIGHT_WRIST")
        ls_3d = pose.get_world_landmark_by_name("LEFT_SHOULDER")
        rs_3d = pose.get_world_landmark_by_name("RIGHT_SHOULDER")
        le_3d = pose.get_world_landmark_by_name("LEFT_ELBOW")
        re_3d = pose.get_world_landmark_by_name("RIGHT_ELBOW")
        if lw_3d and lw_3d.visibility >= min_visibility:
            left_wrist_3d = (lw_3d.x, lw_3d.y, lw_3d.z)
        if rw_3d and rw_3d.visibility >= min_visibility:
            right_wrist_3d = (rw_3d.x, rw_3d.y, rw_3d.z)
        if ls_3d and ls_3d.visibility >= min_visibility:
            left_shoulder_3d_x = ls_3d.x
        if rs_3d and rs_3d.visibility >= min_visibility:
            right_shoulder_3d_x = rs_3d.x
        if le_3d and le_3d.visibility >= min_visibility:
            left_elbow_3d = (le_3d.x, le_3d.y, le_3d.z)
        if re_3d and re_3d.visibility >= min_visibility:
            right_elbow_3d = (re_3d.x, re_3d.y, re_3d.z)

    body_scale = None
    try:
        from .body_geometry import extract_body_geometry
        geom = extract_body_geometry(pose, min_visibility=min_visibility)
        if geom.is_valid and geom.shoulder_width > 0.05:
            body_scale = max(0.4, min(2.5, geom.shoulder_width / 0.24))
    except Exception:
        body_scale = None

    # Determine primary torso angle: average if both visible, or fallback to the visible side
    if left_torso is not None and right_torso is not None:
        primary_torso = (left_torso + right_torso) / 2.0
    elif left_torso is not None:
        primary_torso = left_torso
    else:
        primary_torso = right_torso

    # Stage 1: Raw per-frame upper arm angle deviation from vertical (0.0° = vertically aligned hanging arm)
    left_upper_arm_dev = abs(left_upper_arm) if left_upper_arm is not None else None
    right_upper_arm_dev = abs(right_upper_arm) if right_upper_arm is not None else None

    # Stage 1: Raw per-frame wrist lateral offset from corresponding shoulder in normalized coordinates
    left_wrist_lateral_dev = None
    if left_wrist_pos is not None and left_shoulder_pos is not None:
        left_wrist_lateral_dev = abs(left_wrist_pos[0] - left_shoulder_pos[0])

    right_wrist_lateral_dev = None
    if right_wrist_pos is not None and right_shoulder_pos is not None:
        right_wrist_lateral_dev = abs(right_wrist_pos[0] - right_shoulder_pos[0])

    # Stage 1: Raw per-frame torso deviation from vertical (0.0° = perfectly upright torso)
    torso_dev = abs(primary_torso) if primary_torso is not None else None

    # Stage 1: Raw per-frame shoulder tilt in degrees and height difference
    shoulder_tilt = None
    shoulder_height_diff = None
    if left_shoulder_pos is not None and right_shoulder_pos is not None:
        dy = abs(left_shoulder_pos[1] - right_shoulder_pos[1])
        dx = max(0.05, abs(left_shoulder_pos[0] - right_shoulder_pos[0]))
        shoulder_tilt = math.degrees(math.atan2(dy, dx))
        shoulder_height_diff = dy

    return SquatObservationMetrics(
        left_knee=left_knee,
        right_knee=right_knee,
        left_hip=left_hip,
        right_hip=right_hip,
        torso=primary_torso,
        left_torso=left_torso,
        right_torso=right_torso,
        left_elbow=left_elbow,
        right_elbow=right_elbow,
        left_upper_arm=left_upper_arm,
        right_upper_arm=right_upper_arm,
        left_wrist_pos=left_wrist_pos,
        right_wrist_pos=right_wrist_pos,
        left_wrist_3d=left_wrist_3d,
        right_wrist_3d=right_wrist_3d,
        left_shoulder_pos=left_shoulder_pos,
        right_shoulder_pos=right_shoulder_pos,
        left_shoulder_3d_x=left_shoulder_3d_x,
        right_shoulder_3d_x=right_shoulder_3d_x,
        left_elbow_pos=left_elbow_pos,
        right_elbow_pos=right_elbow_pos,
        left_elbow_3d=left_elbow_3d,
        right_elbow_3d=right_elbow_3d,
        body_scale=body_scale,
        left_upper_arm_dev=left_upper_arm_dev,
        right_upper_arm_dev=right_upper_arm_dev,
        left_wrist_lateral_dev=left_wrist_lateral_dev,
        right_wrist_lateral_dev=right_wrist_lateral_dev,
        torso_dev=torso_dev,
        shoulder_tilt=shoulder_tilt,
        shoulder_height_diff=shoulder_height_diff,
    )


extract_observation_metrics = extract_squat_angles

