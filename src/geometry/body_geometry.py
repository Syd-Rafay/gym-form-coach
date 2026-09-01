"""Derived Body Geometry extraction and representation.

Provides single-source, decoupled computation for:
- Scale-invariant body center (center_x, center_y)
- Torso length, shoulder width, hip width, and limb lengths
- Standing spinal axis inclination angle and lateral center offset
- 2D foreshortening aspect ratio
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

from ..pose.landmarks import PoseResult


@dataclass(frozen=True)
class DerivedBodyGeometry:
    """Encapsulates instantaneous derived body geometric measurements for a single frame."""

    # Key Centers
    center_x: float = 0.50
    center_y: float = 0.50
    mid_shoulder: Tuple[float, float] = (0.50, 0.35)
    mid_hip: Tuple[float, float] = (0.50, 0.65)
    mid_ankle: Optional[Tuple[float, float]] = None

    # Spatial Dimensions (normalized coordinates)
    torso_length: float = 0.30
    shoulder_width: float = 0.24            # Euclidean 2D distance
    projected_shoulder_width: float = 0.24  # Absolute horizontal distance |lx - rx|
    hip_width: float = 0.16                 # Euclidean 2D distance
    projected_hip_width: float = 0.16       # Absolute horizontal distance |lx - rx|
    upper_arm_length: float = 0.27
    forearm_length: float = 0.23
    head_height: float = 0.12
    leg_length: float = 0.35

    # Torso & Standing Posture Metrics
    torso_axis_deg: float = 0.0             # Deviation of shoulder-to-hip axis from vertical (degrees)
    torso_lateral_offset: float = 0.0       # Horizontal displacement |mid_sh_x - mid_hip_x|
    torso_aspect_ratio: float = 1.25        # Torso length / shoulder width foreshortening ratio

    # Validity & Confidence
    is_valid: bool = False
    core_landmarks_visible: bool = False


def extract_body_geometry(
    pose: Optional[PoseResult],
    min_visibility: float = 0.4,
) -> DerivedBodyGeometry:
    """Extract single-source derived body geometry from a PoseResult.

    Args:
        pose: PoseResult container (or None).
        min_visibility: Minimum confidence required for key landmarks (default: 0.4).

    Returns:
        DerivedBodyGeometry: Unified instantaneous body geometry.
    """
    if pose is None or not pose.has_pose or not pose.landmarks:
        return DerivedBodyGeometry(is_valid=False, core_landmarks_visible=False)

    l_sh = pose.get_landmark(11) or pose.get_landmark_by_name("LEFT_SHOULDER")
    r_sh = pose.get_landmark(12) or pose.get_landmark_by_name("RIGHT_SHOULDER")
    l_hip = pose.get_landmark(23) or pose.get_landmark_by_name("LEFT_HIP")
    r_hip = pose.get_landmark(24) or pose.get_landmark_by_name("RIGHT_HIP")
    l_el = pose.get_landmark(13) or pose.get_landmark_by_name("LEFT_ELBOW")
    r_el = pose.get_landmark(14) or pose.get_landmark_by_name("RIGHT_ELBOW")
    l_wr = pose.get_landmark(15) or pose.get_landmark_by_name("LEFT_WRIST")
    r_wr = pose.get_landmark(16) or pose.get_landmark_by_name("RIGHT_WRIST")
    l_ank = pose.get_landmark(27) or pose.get_landmark_by_name("LEFT_ANKLE")
    r_ank = pose.get_landmark(28) or pose.get_landmark_by_name("RIGHT_ANKLE")
    nose = pose.get_landmark(0) or pose.get_landmark_by_name("NOSE")

    def is_vis(lm) -> bool:
        return lm is not None and getattr(lm, "visibility", 1.0) >= min_visibility

    def dist(pt1, pt2) -> float:
        return math.hypot(pt1.x - pt2.x, pt1.y - pt2.y)

    sh_visible = is_vis(l_sh) and is_vis(r_sh)
    hip_visible = is_vis(l_hip) and is_vis(r_hip)

    if not sh_visible:
        return DerivedBodyGeometry(is_valid=False, core_landmarks_visible=False)

    # 1. Shoulders
    sh_w = dist(l_sh, r_sh)
    proj_sh_w = abs(l_sh.x - r_sh.x)
    mid_sh_x = (l_sh.x + r_sh.x) / 2.0
    mid_sh_y = (l_sh.y + r_sh.y) / 2.0

    # Shoulder width bounds validation
    if sh_w > 0.85:
        return DerivedBodyGeometry(is_valid=False, core_landmarks_visible=False)

    # 2. Hips & Torso
    if hip_visible:
        hip_w = dist(l_hip, r_hip)
        proj_hip_w = abs(l_hip.x - r_hip.x)
        mid_hip_x = (l_hip.x + r_hip.x) / 2.0
        mid_hip_y = (l_hip.y + r_hip.y) / 2.0
        dx_t = abs(mid_sh_x - mid_hip_x)
        dy_t = mid_hip_y - mid_sh_y
        torso_l = math.hypot(dx_t, dy_t)
        cx = (mid_sh_x + mid_hip_x) / 2.0
        cy = (mid_sh_y + mid_hip_y) / 2.0
        torso_lat_offset = dx_t
        if dy_t > 0.001:
            torso_axis_deg = math.degrees(math.atan2(dx_t, dy_t))
        else:
            torso_axis_deg = 45.0
        core_visible = True
    else:
        # Fallback when hips are not visible or occluded
        torso_l = max(0.15, sh_w * 1.6)
        hip_w = sh_w * 0.7
        proj_hip_w = proj_sh_w * 0.7
        mid_hip_x = mid_sh_x
        mid_hip_y = mid_sh_y + torso_l
        cx = mid_sh_x
        cy = mid_sh_y + (torso_l * 0.5)
        torso_lat_offset = 0.0
        torso_axis_deg = 0.0
        core_visible = False

    effective_sh_w = max(0.01, proj_sh_w if proj_sh_w > 0.05 else sh_w)
    torso_aspect_ratio = torso_l / effective_sh_w

    # 3. Upper Arm Length
    ua_samples = []
    if is_vis(l_el):
        d = dist(l_sh, l_el)
        if 0.12 <= d <= 0.45:
            ua_samples.append(d)
    if is_vis(r_el):
        d = dist(r_sh, r_el)
        if 0.12 <= d <= 0.45:
            ua_samples.append(d)
    ua_len = min(ua_samples) if ua_samples else (sh_w * 1.1)

    # 4. Forearm Length
    fa_samples = []
    if is_vis(l_el) and is_vis(l_wr):
        d = dist(l_el, l_wr)
        if 0.10 <= d <= 0.40:
            fa_samples.append(d)
    if is_vis(r_el) and is_vis(r_wr):
        d = dist(r_el, r_wr)
        if 0.10 <= d <= 0.40:
            fa_samples.append(d)
    fa_len = min(fa_samples) if fa_samples else (sh_w * 0.95)

    # 5. Head Height
    if is_vis(nose):
        head_h = dist(nose, l_sh)
    else:
        head_h = sh_w * 0.5

    # 6. Leg Length
    mid_ank = None
    if is_vis(l_ank) and is_vis(r_ank):
        mid_ank_x = (l_ank.x + r_ank.x) / 2.0
        mid_ank_y = (l_ank.y + r_ank.y) / 2.0
        mid_ank = (mid_ank_x, mid_ank_y)
        leg_l = abs(mid_ank_y - mid_hip_y)
    else:
        leg_l = torso_l * 1.15

    is_valid = (sh_w <= 0.85) and (torso_l >= 0.08)

    return DerivedBodyGeometry(
        center_x=cx,
        center_y=cy,
        mid_shoulder=(mid_sh_x, mid_sh_y),
        mid_hip=(mid_hip_x, mid_hip_y),
        mid_ankle=mid_ank,
        torso_length=torso_l,
        shoulder_width=sh_w,
        projected_shoulder_width=proj_sh_w,
        hip_width=hip_w,
        projected_hip_width=proj_hip_w,
        upper_arm_length=ua_len,
        forearm_length=fa_len,
        head_height=head_h,
        leg_length=leg_l,
        torso_axis_deg=torso_axis_deg,
        torso_lateral_offset=torso_lat_offset,
        torso_aspect_ratio=torso_aspect_ratio,
        is_valid=is_valid,
        core_landmarks_visible=core_visible,
    )
