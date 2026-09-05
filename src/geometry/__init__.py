"""Geometry package for landmark and vector angle calculations."""

from .angle import (
    Point2D,
    Point3D,
    calculate_angle_2d,
    calculate_angle_3d,
    calculate_angle_with_vertical,
)
from .joint_angles import (
    calculate_joint_angle_from_landmarks,
    calculate_joint_angle_from_pose,
    extract_landmark_point,
    get_elbow_angle,
    get_hip_angle,
    get_knee_angle,
    get_torso_angle,
    get_upper_arm_angle,
)
from .body_geometry import (
    DerivedBodyGeometry,
    extract_body_geometry,
)
from .metrics import (
    SquatObservationMetrics,
    extract_squat_angles,
)

__all__ = [
    "Point2D",
    "Point3D",
    "calculate_angle_2d",
    "calculate_angle_3d",
    "calculate_angle_with_vertical",
    "extract_landmark_point",
    "calculate_joint_angle_from_landmarks",
    "calculate_joint_angle_from_pose",
    "get_knee_angle",
    "get_hip_angle",
    "get_elbow_angle",
    "get_torso_angle",
    "get_upper_arm_angle",
    "SquatObservationMetrics",
    "extract_squat_angles",
    "DerivedBodyGeometry",
    "extract_body_geometry",
]
