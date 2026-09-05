"""Joint angle adapters and extraction helpers using standardized landmarks.

Operates exclusively on the internal Landmark and PoseResult structures.
"""

from typing import Optional, Tuple, Union

from ..pose.landmarks import Landmark, PoseResult
from .angle import calculate_angle_2d, calculate_angle_3d, calculate_angle_with_vertical


def extract_landmark_point(
    landmark: Optional[Landmark],
    min_visibility: float = 0.0,
) -> Optional[Tuple[float, float]]:
    """Extract normalized 2D point (x, y) from a Landmark if visibility meets the threshold.

    Args:
        landmark: The Landmark instance, or None.
        min_visibility: Minimum confidence required (default: 0.0).

    Returns:
        Optional[Tuple[float, float]]: (x, y) if valid, else None.
    """
    if landmark is None:
        return None
    if landmark.visibility < min_visibility:
        return None
    return (landmark.x, landmark.y)


def extract_landmark_point_3d(
    landmark: Optional[Landmark],
    min_visibility: float = 0.0,
) -> Optional[Tuple[float, float, float]]:
    """Extract a metric 3D landmark point when it meets the visibility threshold."""
    if landmark is None or landmark.visibility < min_visibility:
        return None
    return (landmark.x, landmark.y, landmark.z)


def calculate_joint_angle_from_landmarks(
    a: Optional[Landmark],
    b: Optional[Landmark],
    c: Optional[Landmark],
    min_visibility: float = 0.5,
) -> Optional[float]:
    """Calculate the interior joint angle at vertex Landmark B formed by BA and BC.

    Args:
        a: First endpoint Landmark.
        b: Joint vertex Landmark where the angle is centered.
        c: Second endpoint Landmark.
        min_visibility: Minimum visibility required for all three landmarks.

    Returns:
        Optional[float]: Joint angle in degrees [0.0, 180.0], or None if any
        landmark is missing, low-visibility, or invalid.
    """
    pt_a = extract_landmark_point(a, min_visibility=min_visibility)
    pt_b = extract_landmark_point(b, min_visibility=min_visibility)
    pt_c = extract_landmark_point(c, min_visibility=min_visibility)

    if pt_a is None or pt_b is None or pt_c is None:
        return None

    return calculate_angle_2d(pt_a, pt_b, pt_c)


def calculate_joint_angle_from_pose(
    pose: Optional[PoseResult],
    a: Union[int, str],
    b: Union[int, str],
    c: Union[int, str],
    min_visibility: float = 0.5,
    prefer_world_landmarks: bool = False,
) -> Optional[float]:
    """Retrieve three landmarks from a PoseResult and compute the joint angle at vertex B.

    Args:
        pose: PoseResult container.
        a: Landmark index (int) or name (str) for first endpoint.
        b: Landmark index (int) or name (str) for vertex joint.
        c: Landmark index (int) or name (str) for second endpoint.
        min_visibility: Minimum visibility required for all three landmarks.
        prefer_world_landmarks: Use metric 3D world landmarks when available;
            otherwise use normalized 2D image landmarks.

    Returns:
        Optional[float]: Joint angle in degrees [0.0, 180.0], or None if not found or invalid.
    """
    if pose is None or not pose.has_pose:
        return None

    def _resolve(target: Union[int, str]) -> Optional[Landmark]:
        if isinstance(target, int):
            return pose.get_landmark_by_id(target)
        return pose.get_landmark_by_name(str(target))

    lm_a = _resolve(a)
    lm_b = _resolve(b)
    lm_c = _resolve(c)

    if prefer_world_landmarks and pose.has_world_landmarks:
        # MediaPipe world landmarks do not consistently expose a visibility score.
        # Use the corresponding image landmarks to validate detection confidence,
        # then use the world coordinates for the actual spatial measurement.
        image_points_are_reliable = all(
            extract_landmark_point(landmark, min_visibility=min_visibility) is not None
            for landmark in (lm_a, lm_b, lm_c)
        )

        def _resolve_world(target: Union[int, str]) -> Optional[Landmark]:
            if isinstance(target, int):
                return pose.get_world_landmark_by_id(target)
            return pose.get_world_landmark_by_name(str(target))

        if image_points_are_reliable:
            world_a = extract_landmark_point_3d(_resolve_world(a))
            world_b = extract_landmark_point_3d(_resolve_world(b))
            world_c = extract_landmark_point_3d(_resolve_world(c))
            world_angle = calculate_angle_3d(world_a, world_b, world_c)
            if world_angle is not None:
                return world_angle

    return calculate_joint_angle_from_landmarks(
        lm_a, lm_b, lm_c, min_visibility=min_visibility
    )


def get_knee_angle(
    pose: Optional[PoseResult],
    side: str = "left",
    min_visibility: float = 0.5,
) -> Optional[float]:
    """Calculate the knee joint angle (Hip -> Knee -> Ankle).

    Args:
        pose: PoseResult container.
        side: "left" or "right" (case-insensitive).
        min_visibility: Minimum visibility required for the landmarks.

    Returns:
        Optional[float]: Knee angle in degrees [0.0, 180.0], or None.
    """
    side_lower = side.strip().lower()
    if side_lower == "left":
        return calculate_joint_angle_from_pose(
            pose, "LEFT_HIP", "LEFT_KNEE", "LEFT_ANKLE", min_visibility=min_visibility
        )
    elif side_lower == "right":
        return calculate_joint_angle_from_pose(
            pose, "RIGHT_HIP", "RIGHT_KNEE", "RIGHT_ANKLE", min_visibility=min_visibility
        )
    return None


def get_hip_angle(
    pose: Optional[PoseResult],
    side: str = "left",
    min_visibility: float = 0.5,
) -> Optional[float]:
    """Calculate the hip joint angle (Shoulder -> Hip -> Knee).

    Args:
        pose: PoseResult container.
        side: "left" or "right" (case-insensitive).
        min_visibility: Minimum visibility required for the landmarks.

    Returns:
        Optional[float]: Hip angle in degrees [0.0, 180.0], or None.
    """
    side_lower = side.strip().lower()
    if side_lower == "left":
        return calculate_joint_angle_from_pose(
            pose, "LEFT_SHOULDER", "LEFT_HIP", "LEFT_KNEE", min_visibility=min_visibility
        )
    elif side_lower == "right":
        return calculate_joint_angle_from_pose(
            pose, "RIGHT_SHOULDER", "RIGHT_HIP", "RIGHT_KNEE", min_visibility=min_visibility
        )
    return None


def get_torso_angle(
    pose: Optional[PoseResult],
    side: str = "left",
    min_visibility: float = 0.5,
) -> Optional[float]:
    """Calculate the torso segment angle relative to the upward vertical vector (0.0, -1.0).

    The vector is measured from Hip (origin) to Shoulder (target).

    Args:
        pose: PoseResult container.
        side: "left" or "right" (case-insensitive).
        min_visibility: Minimum visibility required for the landmarks.

    Returns:
        Optional[float]: Torso inclination angle from vertical in degrees [0.0, 180.0], or None.
    """
    if pose is None or not pose.has_pose:
        return None

    side_lower = side.strip().lower()
    if side_lower == "left":
        hip_name, shoulder_name = "LEFT_HIP", "LEFT_SHOULDER"
    elif side_lower == "right":
        hip_name, shoulder_name = "RIGHT_HIP", "RIGHT_SHOULDER"
    else:
        return None

    hip = pose.get_landmark_by_name(hip_name)
    shoulder = pose.get_landmark_by_name(shoulder_name)

    pt_hip = extract_landmark_point(hip, min_visibility=min_visibility)
    pt_shoulder = extract_landmark_point(shoulder, min_visibility=min_visibility)

    return calculate_angle_with_vertical(pt_hip, pt_shoulder, vertical_direction=(0.0, -1.0))


def get_elbow_angle(
    pose: Optional[PoseResult],
    side: str = "left",
    min_visibility: float = 0.5,
) -> Optional[float]:
    """Calculate the elbow joint angle (Shoulder -> Elbow -> Wrist).

    Metric 3D world landmarks are preferred because elbow flexion is spatial;
    normalized 2D landmarks are used only if world landmarks are unavailable.

    Args:
        pose: PoseResult container.
        side: "left" or "right" (case-insensitive).
        min_visibility: Minimum visibility required for the landmarks.

    Returns:
        Optional[float]: Elbow angle in degrees [0.0, 180.0], or None.
    """
    side_lower = side.strip().lower()
    if side_lower == "left":
        return calculate_joint_angle_from_pose(
            pose, "LEFT_SHOULDER", "LEFT_ELBOW", "LEFT_WRIST", min_visibility=min_visibility,
            prefer_world_landmarks=True,
        )
    elif side_lower == "right":
        return calculate_joint_angle_from_pose(
            pose, "RIGHT_SHOULDER", "RIGHT_ELBOW", "RIGHT_WRIST", min_visibility=min_visibility,
            prefer_world_landmarks=True,
        )
    return None


def get_upper_arm_angle(
    pose: Optional[PoseResult],
    side: str = "left",
    min_visibility: float = 0.5,
) -> Optional[float]:
    """Calculate the upper-arm segment orientation angle relative to the downward vertical vector (0.0, 1.0).

    The vector is measured from Shoulder (origin) to Elbow (target). In image coordinates,
    an upper arm hanging vertically at the torso side forms an angle of approximately 0.0 degrees.

    Args:
        pose: PoseResult container.
        side: "left" or "right" (case-insensitive).
        min_visibility: Minimum visibility required for the landmarks.

    Returns:
        Optional[float]: Upper-arm inclination angle from downward vertical in degrees [0.0, 180.0], or None.
    """
    if pose is None or not pose.has_pose:
        return None

    side_lower = side.strip().lower()
    if side_lower == "left":
        shoulder_name, elbow_name = "LEFT_SHOULDER", "LEFT_ELBOW"
    elif side_lower == "right":
        shoulder_name, elbow_name = "RIGHT_SHOULDER", "RIGHT_ELBOW"
    else:
        return None

    shoulder = pose.get_landmark_by_name(shoulder_name)
    elbow = pose.get_landmark_by_name(elbow_name)

    pt_shoulder = extract_landmark_point(shoulder, min_visibility=min_visibility)
    pt_elbow = extract_landmark_point(elbow, min_visibility=min_visibility)

    return calculate_angle_with_vertical(pt_shoulder, pt_elbow, vertical_direction=(0.0, 1.0))


def extract_wrist_position(
    pose: Optional[PoseResult],
    side: str = "left",
    min_visibility: float = 0.5,
) -> Optional[Tuple[float, float]]:
    """Extract the normalized 2D coordinates (x, y) of the specified wrist.

    Args:
        pose: PoseResult container.
        side: "left" or "right" (case-insensitive).
        min_visibility: Minimum visibility required.

    Returns:
        Optional[Tuple[float, float]]: Normalized (x, y) coordinates, or None.
    """
    if pose is None or not pose.has_pose:
        return None

    side_lower = side.strip().lower()
    wrist_name = "LEFT_WRIST" if side_lower == "left" else "RIGHT_WRIST" if side_lower == "right" else None
    if wrist_name is None:
        return None

    wrist = pose.get_landmark_by_name(wrist_name)
    return extract_landmark_point(wrist, min_visibility=min_visibility)


def extract_shoulder_position(
    pose: Optional[PoseResult],
    side: str = "left",
    min_visibility: float = 0.5,
) -> Optional[Tuple[float, float]]:
    """Extract the normalized 2D coordinates (x, y) of the specified shoulder.

    Args:
        pose: PoseResult container.
        side: "left" or "right" (case-insensitive).
        min_visibility: Minimum visibility required.

    Returns:
        Optional[Tuple[float, float]]: Normalized (x, y) coordinates, or None.
    """
    if pose is None or not pose.has_pose:
        return None

    side_lower = side.strip().lower()
    shoulder_name = "LEFT_SHOULDER" if side_lower == "left" else "RIGHT_SHOULDER" if side_lower == "right" else None
    if shoulder_name is None:
        return None

    shoulder = pose.get_landmark_by_name(shoulder_name)
    return extract_landmark_point(shoulder, min_visibility=min_visibility)


def extract_elbow_position(
    pose: Optional[PoseResult],
    side: str = "left",
    min_visibility: float = 0.5,
) -> Optional[Tuple[float, float]]:
    """Extract the normalized 2D coordinates (x, y) of the specified elbow.

    Args:
        pose: PoseResult container.
        side: "left" or "right" (case-insensitive).
        min_visibility: Minimum visibility required.

    Returns:
        Optional[Tuple[float, float]]: Normalized (x, y) coordinates, or None.
    """
    if pose is None or not pose.has_pose:
        return None

    side_lower = side.strip().lower()
    elbow_name = "LEFT_ELBOW" if side_lower == "left" else "RIGHT_ELBOW" if side_lower == "right" else None
    if elbow_name is None:
        return None

    elbow = pose.get_landmark_by_name(elbow_name)
    return extract_landmark_point(elbow, min_visibility=min_visibility)

