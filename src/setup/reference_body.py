"""Two-Layer Adaptive Reference Body and Proportion Estimation for guided exercise setup.

Implements:
- Layer 1: User-Adaptive Placement & Scale (smoothly tracks position in frame, distance, scale, and body dimensions).
- Layer 2: Invariant Ideal Exercise Guide (encapsulates canonical standing bicep curl starting stance: upright vertical torso, level horizontal shoulders, upper arms hanging naturally by sides, forearms extended downwards).
"""

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, List, Optional, Tuple

from ..pose.landmarks import PoseResult


@dataclass
class UserPlacementFrame:
    """Dynamic placement, framing, and scale representation of the user in normalized camera coordinates."""

    center_x: float = 0.50
    center_y: float = 0.45
    scale: float = 1.0
    shoulder_width: float = 0.24
    torso_length: float = 0.40
    upper_arm_length: float = 0.27
    forearm_length: float = 0.23
    hip_width: float = 0.16
    head_height: float = 0.12
    samples_collected: int = 0
    is_valid: bool = False


# Retain BodyProportions as alias for full backward compatibility
BodyProportions = UserPlacementFrame


@dataclass
class AdaptiveReferencePose:
    """Ideal normalized joint coordinates representing expected standing curl starting posture."""

    head: Tuple[float, float]
    mid_shoulder: Tuple[float, float]
    left_shoulder: Tuple[float, float]
    right_shoulder: Tuple[float, float]
    left_elbow: Tuple[float, float]
    right_elbow: Tuple[float, float]
    left_wrist: Tuple[float, float]
    right_wrist: Tuple[float, float]
    left_hip: Tuple[float, float]
    right_hip: Tuple[float, float]
    left_knee: Optional[Tuple[float, float]] = None
    right_knee: Optional[Tuple[float, float]] = None
    proportions: Optional[UserPlacementFrame] = None
    placement: Optional[UserPlacementFrame] = None


class BodyProportionsEstimator:
    """Smoothly tracks user body placement, framing, and dimensions across consecutive setup frames."""

    def __init__(self, window_size: int = 8, min_visibility: float = 0.5) -> None:
        """Initialize the proportion and placement estimator.

        Args:
            window_size: Number of frames in sliding buffer for temporal smoothing.
            min_visibility: Minimum confidence required for key landmarks.
        """
        self.window_size: int = window_size
        self.min_visibility: float = min_visibility

        self._sh_widths: Deque[float] = deque(maxlen=window_size)
        self._torso_lengths: Deque[float] = deque(maxlen=window_size)
        self._upper_arm_lengths: Deque[float] = deque(maxlen=window_size)
        self._forearm_lengths: Deque[float] = deque(maxlen=window_size)
        self._hip_widths: Deque[float] = deque(maxlen=window_size)
        self._head_heights: Deque[float] = deque(maxlen=window_size)
        self._center_xs: Deque[float] = deque(maxlen=window_size)
        self._center_ys: Deque[float] = deque(maxlen=window_size)

        self._current_proportions: UserPlacementFrame = UserPlacementFrame()
        self._is_locked: bool = False

    @property
    def current_proportions(self) -> UserPlacementFrame:
        """Return the latest smoothed body placement and proportions."""
        return self._current_proportions

    @property
    def is_stable(self) -> bool:
        """True when buffer has enough valid samples to generate a trustworthy reference."""
        return len(self._sh_widths) >= max(3, self.window_size // 2)

    @property
    def is_locked(self) -> bool:
        """True when proportion estimation is frozen."""
        return self._is_locked

    @property
    def can_lock(self) -> bool:
        """True if sufficient stable frames exist to lock the reference."""
        return self.is_stable and len(self._sh_widths) >= 3

    def lock(self) -> None:
        """Lock/freeze the current proportions."""
        if self.is_stable:
            self._is_locked = True

    def unlock(self) -> None:
        """Unlock proportion estimation."""
        self._is_locked = False

    def reset(self) -> None:
        """Clear temporal buffers and reset estimated proportions."""
        self._sh_widths.clear()
        self._torso_lengths.clear()
        self._upper_arm_lengths.clear()
        self._forearm_lengths.clear()
        self._hip_widths.clear()
        self._head_heights.clear()
        self._center_xs.clear()
        self._center_ys.clear()
        self._current_proportions = UserPlacementFrame()
        self._is_locked = False

    def update(self, pose: Optional[PoseResult]) -> UserPlacementFrame:
        """Extract and temporally smooth user placement and body proportions from current frame.

        Args:
            pose: Detected pose landmarks from PoseEstimator.

        Returns:
            UserPlacementFrame: Updated smoothed user placement frame.
        """
        if self._is_locked:
            return self._current_proportions

        if pose is None or not pose.has_pose or not pose.landmarks:
            return self._current_proportions

        # Required landmarks for scale estimation
        l_sh = pose.get_landmark(11) or pose.get_landmark_by_name("LEFT_SHOULDER")
        r_sh = pose.get_landmark(12) or pose.get_landmark_by_name("RIGHT_SHOULDER")
        l_el = pose.get_landmark(13) or pose.get_landmark_by_name("LEFT_ELBOW")
        r_el = pose.get_landmark(14) or pose.get_landmark_by_name("RIGHT_ELBOW")
        l_wr = pose.get_landmark(15) or pose.get_landmark_by_name("LEFT_WRIST")
        r_wr = pose.get_landmark(16) or pose.get_landmark_by_name("RIGHT_WRIST")
        l_hip = pose.get_landmark(23) or pose.get_landmark_by_name("LEFT_HIP")
        r_hip = pose.get_landmark(24) or pose.get_landmark_by_name("RIGHT_HIP")
        nose = pose.get_landmark(0) or pose.get_landmark_by_name("NOSE")

        # Check shoulder presence and visibility
        if (
            l_sh is None or r_sh is None
            or l_sh.visibility < self.min_visibility
            or r_sh.visibility < self.min_visibility
        ):
            return self._current_proportions

        def dist(pt1, pt2) -> float:
            return math.hypot(pt1.x - pt2.x, pt1.y - pt2.y)

        # 1. Shoulder Width
        sh_w = dist(l_sh, r_sh)
        if sh_w < 0.08 or sh_w > 0.65:
            return self._current_proportions

        # 2. Torso Length & Body Center
        mid_sh_x = (l_sh.x + r_sh.x) / 2.0
        mid_sh_y = (l_sh.y + r_sh.y) / 2.0

        if (
            l_hip is not None and r_hip is not None
            and l_hip.visibility >= self.min_visibility
            and r_hip.visibility >= self.min_visibility
        ):
            mid_hip_x = (l_hip.x + r_hip.x) / 2.0
            mid_hip_y = (l_hip.y + r_hip.y) / 2.0
            torso_l = math.hypot(mid_sh_x - mid_hip_x, mid_sh_y - mid_hip_y)
            center_x = (mid_sh_x + mid_hip_x) / 2.0
            center_y = (mid_sh_y + mid_hip_y) / 2.0
            hip_w = dist(l_hip, r_hip)
        else:
            torso_l = sh_w * 1.6
            hip_w = sh_w * 0.7
            center_x = mid_sh_x
            center_y = mid_sh_y + (sh_w * 0.8)

        # 3. Upper Arm Length (use valid anatomical range [0.12, 0.45])
        ua_samples: List[float] = []
        if l_el is not None and l_el.visibility >= self.min_visibility:
            d = dist(l_sh, l_el)
            if 0.12 <= d <= 0.45:
                ua_samples.append(d)
        if r_el is not None and r_el.visibility >= self.min_visibility:
            d = dist(r_sh, r_el)
            if 0.12 <= d <= 0.45:
                ua_samples.append(d)
        ua_len = (min(ua_samples)) if ua_samples else (sh_w * 1.1)

        # 4. Forearm Length (use valid anatomical range [0.10, 0.40])
        fa_samples: List[float] = []
        if l_el is not None and l_wr is not None and l_el.visibility >= self.min_visibility and l_wr.visibility >= self.min_visibility:
            d = dist(l_el, l_wr)
            if 0.10 <= d <= 0.40:
                fa_samples.append(d)
        if r_el is not None and r_wr is not None and r_el.visibility >= self.min_visibility and r_wr.visibility >= self.min_visibility:
            d = dist(r_el, r_wr)
            if 0.10 <= d <= 0.40:
                fa_samples.append(d)
        fa_len = (min(fa_samples)) if fa_samples else (sh_w * 0.95)

        # 5. Head Height
        head_h = dist(nose, l_sh) if (nose and nose.visibility >= self.min_visibility) else (sh_w * 0.5)

        # Append to temporal sliding deques
        self._sh_widths.append(sh_w)
        self._torso_lengths.append(torso_l)
        self._upper_arm_lengths.append(ua_len)
        self._forearm_lengths.append(fa_len)
        self._hip_widths.append(hip_w)
        self._head_heights.append(head_h)
        self._center_xs.append(center_x)
        self._center_ys.append(center_y)

        def med(d: Deque[float]) -> float:
            s = sorted(d)
            return s[len(s) // 2]

        self._current_proportions = UserPlacementFrame(
            shoulder_width=med(self._sh_widths),
            torso_length=med(self._torso_lengths),
            upper_arm_length=med(self._upper_arm_lengths),
            forearm_length=med(self._forearm_lengths),
            hip_width=med(self._hip_widths),
            head_height=med(self._head_heights),
            center_x=med(self._center_xs),
            center_y=med(self._center_ys),
            samples_collected=len(self._sh_widths),
            is_valid=self.is_stable,
        )

        return self._current_proportions


def generate_reference_pose(
    proportions: UserPlacementFrame,
    anchor_center_x: Optional[float] = None,
    anchor_center_y: Optional[float] = None,
) -> AdaptiveReferencePose:
    """Generate an invariant ideal standing reference pose scaled and translated to the user's placement frame.

    Layer 1 (Adaptive Placement & Scale):
        Translates to (cx, cy) and scales by observed shoulder width, torso length, and arm lengths.
    Layer 2 (Invariant Ideal Posture):
        Enforces canonical exercise posture relationships (upright vertical torso, level horizontal shoulders,
        upper arms hanging naturally by sides, forearms extending downwards).

    Args:
        proportions: UserPlacementFrame containing current placement and dimensions.
        anchor_center_x: Optional overridden horizontal center (0.0 to 1.0).
        anchor_center_y: Optional overridden vertical center (0.0 to 1.0).

    Returns:
        AdaptiveReferencePose: Transformed ideal reference joint coordinates.
    """
    cx = anchor_center_x if anchor_center_x is not None else proportions.center_x
    cy = anchor_center_y if anchor_center_y is not None else proportions.center_y

    sh_w = proportions.shoulder_width
    torso_l = proportions.torso_length
    ua_l = proportions.upper_arm_length
    fa_l = proportions.forearm_length
    hip_w = proportions.hip_width
    head_h = proportions.head_height

    # 1. Torso Anchors (Invariant: perfectly vertical torso centered at cx)
    mid_sh_y = cy - (0.5 * torso_l)
    mid_hip_y = cy + (0.5 * torso_l)

    mid_sh = (cx, mid_sh_y)
    head = (cx, max(0.04, mid_sh_y - head_h))

    # 2. Shoulders (Invariant: perfectly level horizontal line, 0 deg tilt)
    l_sh = (cx + (0.5 * sh_w), mid_sh_y)
    r_sh = (cx - (0.5 * sh_w), mid_sh_y)

    l_hip = (cx + (0.5 * hip_w), mid_hip_y)
    r_hip = (cx - (0.5 * hip_w), mid_hip_y)

    # 3. Standing Bicep Curl Starting Arms (Invariant: upper arms hanging naturally by sides)
    l_el = (l_sh[0] + (ua_l * 0.06), l_sh[1] + (ua_l * 0.998))
    r_el = (r_sh[0] - (ua_l * 0.06), r_sh[1] + (ua_l * 0.998))

    # 4. Forearms (Invariant: hanging naturally down to starting extension ~155 deg)
    l_wr = (l_el[0] + (fa_l * 0.03), l_el[1] + (fa_l * 0.995))
    r_wr = (r_el[0] - (fa_l * 0.03), r_el[1] + (fa_l * 0.995))

    # 5. Lower Body Framing (Knees)
    thigh_l = torso_l * 0.85
    l_knee = (l_hip[0], min(0.98, l_hip[1] + thigh_l))
    r_knee = (r_hip[0], min(0.98, r_hip[1] + thigh_l))

    return AdaptiveReferencePose(
        head=head,
        mid_shoulder=mid_sh,
        left_shoulder=l_sh,
        right_shoulder=r_sh,
        left_elbow=l_el,
        right_elbow=r_el,
        left_wrist=l_wr,
        right_wrist=r_wr,
        left_hip=l_hip,
        right_hip=r_hip,
        left_knee=l_knee,
        right_knee=r_knee,
        proportions=proportions,
        placement=proportions,
    )
