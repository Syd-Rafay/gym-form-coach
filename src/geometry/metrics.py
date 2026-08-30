"""Data structures and extractors for live joint angle observation."""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from ..pose.landmarks import PoseResult
from .joint_angles import (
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
        }


def extract_squat_angles(
    pose: Optional[PoseResult],
    min_visibility: float = 0.5,
) -> SquatObservationMetrics:
    """Extract observable knee, hip, torso, elbow, upper-arm, and wrist signals from a standardized PoseResult.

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

    # Determine primary torso angle: average if both visible, or fallback to the visible side
    if left_torso is not None and right_torso is not None:
        primary_torso = (left_torso + right_torso) / 2.0
    elif left_torso is not None:
        primary_torso = left_torso
    else:
        primary_torso = right_torso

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
    )

