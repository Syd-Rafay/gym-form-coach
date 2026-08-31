"""Multi-View Posture Calibration v1: Side-View Profile Detection and Sagittal Torso Calibration."""

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Optional, Tuple

from ..geometry.metrics import SquatObservationMetrics
from ..pose.landmarks import PoseResult
from .alignment_scorer import AlignmentState


class ProfileOrientation(str, Enum):
    """Detected user body orientation relative to camera."""

    UNKNOWN = "UNKNOWN"
    LEFT_PROFILE = "LEFT_PROFILE"      # User turned facing camera left
    RIGHT_PROFILE = "RIGHT_PROFILE"    # User turned facing camera right
    FRONT_FACING = "FRONT_FACING"      # User facing front toward camera


@dataclass
class AdaptiveSideReferencePose:
    """Invariant ideal standing side reference pose scaled to user dimensions."""

    head: Tuple[float, float]
    neck: Tuple[float, float]
    shoulder: Tuple[float, float]
    spine_mid: Tuple[float, float]
    hip: Tuple[float, float]
    knee: Tuple[float, float]
    ankle: Tuple[float, float]
    facing_direction: str = "left"


@dataclass
class SideCalibrationFeedback:
    """Feedback and alignment telemetry for side profile calibration."""

    orientation: ProfileOrientation = ProfileOrientation.UNKNOWN
    is_profile: bool = False
    is_front_facing: bool = False
    sagittal_torso_angle: float = 0.0
    abs_sagittal_angle: float = 0.0
    state: AlignmentState = AlignmentState.RED
    message: str = "Turn sideways to the camera"
    advisory: str = "Keep your head neutral and stand upright"
    hold_progress: float = 0.0
    consecutive_ready_frames: int = 0
    is_confirmed_ready: bool = False
    reference_pose: Optional[AdaptiveSideReferencePose] = None


class ProfileDetector:
    """Evaluates 2D landmark geometry to determine whether the user is in profile or front-facing."""

    def __init__(
        self,
        window_size: int = 5,
        max_profile_sh_w: float = 0.125,
        max_profile_hip_w: float = 0.105,
        min_front_sh_w: float = 0.155,
        min_front_hip_w: float = 0.100,
    ) -> None:
        """Initialize profile detector with configurable thresholds.

        Args:
            window_size: Sliding window size for temporal smoothing.
            max_profile_sh_w: Max normalized shoulder width for profile.
            max_profile_hip_w: Max normalized hip width for profile.
            min_front_sh_w: Min normalized shoulder width for front view.
            min_front_hip_w: Min normalized hip width for front view.
        """
        self.window_size = window_size
        self.max_profile_sh_w = max_profile_sh_w
        self.max_profile_hip_w = max_profile_hip_w
        self.min_front_sh_w = min_front_sh_w
        self.min_front_hip_w = min_front_hip_w
        self._history: Deque[ProfileOrientation] = deque(maxlen=window_size)

    def reset(self) -> None:
        """Clear temporal history."""
        self._history.clear()

    def update(self, pose: Optional[PoseResult]) -> ProfileOrientation:
        """Process current pose landmarks and return smoothed ProfileOrientation."""
        if pose is None or not pose.has_pose:
            self._history.append(ProfileOrientation.UNKNOWN)
            return ProfileOrientation.UNKNOWN

        l_sh = pose.get_landmark(11) or pose.get_landmark_by_name("LEFT_SHOULDER")
        r_sh = pose.get_landmark(12) or pose.get_landmark_by_name("RIGHT_SHOULDER")
        l_hip = pose.get_landmark(23) or pose.get_landmark_by_name("LEFT_HIP")
        r_hip = pose.get_landmark(24) or pose.get_landmark_by_name("RIGHT_HIP")
        nose = pose.get_landmark(0) or pose.get_landmark_by_name("NOSE")

        if not (l_sh and r_sh and l_hip and r_hip):
            self._history.append(ProfileOrientation.UNKNOWN)
            return ProfileOrientation.UNKNOWN

        sh_w = abs(l_sh.x - r_sh.x)
        hip_w = abs(l_hip.x - r_hip.x)
        mid_sh_x = (l_sh.x + r_sh.x) / 2.0
        mid_sh_y = (l_sh.y + r_sh.y) / 2.0
        mid_hip_x = (l_hip.x + r_hip.x) / 2.0
        mid_hip_y = (l_hip.y + r_hip.y) / 2.0
        torso_l = math.hypot(mid_sh_x - mid_hip_x, mid_sh_y - mid_hip_y)

        # 1. Front-Facing Detection
        if sh_w >= self.min_front_sh_w and hip_w >= self.min_front_hip_w:
            raw_orientation = ProfileOrientation.FRONT_FACING
        # 2. Side Profile Detection
        elif (sh_w <= self.max_profile_sh_w and hip_w <= self.max_profile_hip_w) or (
            torso_l > 0.15 and (sh_w / torso_l) <= 0.36
        ):
            # Determine profile direction (left vs right)
            if nose is not None:
                if nose.x < mid_sh_x - 0.01:
                    raw_orientation = ProfileOrientation.LEFT_PROFILE
                elif nose.x > mid_sh_x + 0.01:
                    raw_orientation = ProfileOrientation.RIGHT_PROFILE
                else:
                    raw_orientation = (
                        ProfileOrientation.LEFT_PROFILE
                        if l_sh.x < r_sh.x
                        else ProfileOrientation.RIGHT_PROFILE
                    )
            else:
                raw_orientation = (
                    ProfileOrientation.LEFT_PROFILE
                    if l_sh.x < r_sh.x
                    else ProfileOrientation.RIGHT_PROFILE
                )
        else:
            raw_orientation = ProfileOrientation.UNKNOWN

        self._history.append(raw_orientation)

        # Smooth using majority vote across sliding window
        counts = {
            ProfileOrientation.LEFT_PROFILE: 0,
            ProfileOrientation.RIGHT_PROFILE: 0,
            ProfileOrientation.FRONT_FACING: 0,
            ProfileOrientation.UNKNOWN: 0,
        }
        for item in self._history:
            counts[item] += 1

        # Return majority orientation if it has at least 2 occurrences
        sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        top_orient, top_count = sorted_counts[0]
        if top_count >= 2:
            return top_orient
        return raw_orientation


def generate_side_reference_pose(
    pose: Optional[PoseResult],
    facing_direction: str = "left",
) -> AdaptiveSideReferencePose:
    """Generate invariant ideal upright profile skeleton scaled to user position and height."""
    cx = 0.50
    cy = 0.50
    torso_l = 0.28
    leg_l = 0.35

    if pose and pose.has_pose:
        l_sh = pose.get_landmark(11) or pose.get_landmark_by_name("LEFT_SHOULDER")
        r_sh = pose.get_landmark(12) or pose.get_landmark_by_name("RIGHT_SHOULDER")
        l_hip = pose.get_landmark(23) or pose.get_landmark_by_name("LEFT_HIP")
        r_hip = pose.get_landmark(24) or pose.get_landmark_by_name("RIGHT_HIP")
        l_ank = pose.get_landmark(27) or pose.get_landmark_by_name("LEFT_ANKLE")
        r_ank = pose.get_landmark(28) or pose.get_landmark_by_name("RIGHT_ANKLE")

        if l_sh and r_sh and l_hip and r_hip:
            mid_sh_x = (l_sh.x + r_sh.x) / 2.0
            mid_sh_y = (l_sh.y + r_sh.y) / 2.0
            mid_hip_x = (l_hip.x + r_hip.x) / 2.0
            mid_hip_y = (l_hip.y + r_hip.y) / 2.0

            cx = (mid_sh_x + mid_hip_x) / 2.0
            cy = (mid_sh_y + mid_hip_y) / 2.0
            torso_l = max(0.18, min(0.45, abs(mid_hip_y - mid_sh_y)))

            if l_ank and r_ank:
                mid_ank_y = (l_ank.y + r_ank.y) / 2.0
                leg_l = max(0.20, min(0.55, abs(mid_ank_y - mid_hip_y)))

    # Invariant ideal side stance: perfectly vertical spine line (0 tilt)
    head_y = cy - torso_l * 0.85
    neck_y = cy - torso_l * 0.55
    shoulder_y = cy - torso_l * 0.50
    spine_mid_y = cy
    hip_y = cy + torso_l * 0.50
    knee_y = hip_y + leg_l * 0.48
    ankle_y = hip_y + leg_l

    # Facing offset for head
    facing_dir = facing_direction.lower()
    head_offset_x = -0.015 if "left" in facing_dir else 0.015

    return AdaptiveSideReferencePose(
        head=(cx + head_offset_x, head_y),
        neck=(cx, neck_y),
        shoulder=(cx, shoulder_y),
        spine_mid=(cx, spine_mid_y),
        hip=(cx, hip_y),
        knee=(cx, knee_y),
        ankle=(cx, ankle_y),
        facing_direction=facing_direction,
    )


class SidePostureChecker:
    """Evaluates profile posture, measures sagittal torso inclination, and confirms side baseline."""

    def __init__(
        self,
        green_max_lean_deg: float = 10.0,
        yellow_max_lean_deg: float = 16.0,
        required_ready_frames: int = 10,
        max_yellow_grace_frames: int = 2,
    ) -> None:
        """Initialize the side posture checker.

        Args:
            green_max_lean_deg: Maximum sagittal angle deviation for GREEN.
            yellow_max_lean_deg: Maximum sagittal angle deviation for YELLOW.
            required_ready_frames: Consecutive valid frames required for calibration.
            max_yellow_grace_frames: Consecutive YELLOW frames tolerated before hold reset.
        """
        self.green_max_lean_deg = green_max_lean_deg
        self.yellow_max_lean_deg = yellow_max_lean_deg
        self.required_ready_frames = required_ready_frames
        self.max_yellow_grace_frames = max_yellow_grace_frames

        self.detector = ProfileDetector()
        self.consecutive_ready_frames: int = 0
        self._yellow_grace_frames: int = 0
        self.is_confirmed_ready: bool = False

    def reset(self) -> None:
        """Reset internal calibration state."""
        self.detector.reset()
        self.consecutive_ready_frames = 0
        self._yellow_grace_frames = 0
        self.is_confirmed_ready = False

    def check(
        self,
        pose: Optional[PoseResult],
        metrics: Optional[SquatObservationMetrics] = None,
    ) -> SideCalibrationFeedback:
        """Evaluate current frame for side profile orientation and sagittal torso inclination."""
        orientation = self.detector.update(pose)
        is_profile = orientation in (
            ProfileOrientation.LEFT_PROFILE,
            ProfileOrientation.RIGHT_PROFILE,
        )
        is_front = orientation == ProfileOrientation.FRONT_FACING

        ref_pose = generate_side_reference_pose(
            pose,
            facing_direction="left" if orientation == ProfileOrientation.LEFT_PROFILE else "right",
        )

        if not (pose and pose.has_pose):
            self.consecutive_ready_frames = 0
            self._yellow_grace_frames = 0
            return SideCalibrationFeedback(
                orientation=orientation,
                is_profile=False,
                is_front_facing=False,
                state=AlignmentState.RED,
                message="Step into camera view",
                reference_pose=ref_pose,
            )

        if not is_profile:
            self.consecutive_ready_frames = 0
            self._yellow_grace_frames = 0
            return SideCalibrationFeedback(
                orientation=orientation,
                is_profile=False,
                is_front_facing=is_front,
                state=AlignmentState.RED,
                message="Turn sideways to the camera",
                advisory="Position your body in profile",
                reference_pose=ref_pose,
            )

        # Profile detected! Measure Sagittal Torso Angle
        l_sh = pose.get_landmark(11) or pose.get_landmark_by_name("LEFT_SHOULDER")
        r_sh = pose.get_landmark(12) or pose.get_landmark_by_name("RIGHT_SHOULDER")
        l_hip = pose.get_landmark(23) or pose.get_landmark_by_name("LEFT_HIP")
        r_hip = pose.get_landmark(24) or pose.get_landmark_by_name("RIGHT_HIP")

        if not (l_sh and r_sh and l_hip and r_hip):
            self.consecutive_ready_frames = 0
            self._yellow_grace_frames = 0
            return SideCalibrationFeedback(
                orientation=orientation,
                is_profile=True,
                state=AlignmentState.RED,
                message="Ensure shoulders and hips are clearly visible",
                reference_pose=ref_pose,
            )

        mid_sh_x = (l_sh.x + r_sh.x) / 2.0
        mid_sh_y = (l_sh.y + r_sh.y) / 2.0
        mid_hip_x = (l_hip.x + r_hip.x) / 2.0
        mid_hip_y = (l_hip.y + r_hip.y) / 2.0

        dx = mid_sh_x - mid_hip_x
        dy = mid_hip_y - mid_sh_y  # Inverted screen coordinates: up is positive dy

        # Angle relative to vertical (0 deg is perfectly vertical)
        sagittal_torso_angle = math.degrees(math.atan2(dx, max(0.001, dy)))
        abs_sagittal = abs(sagittal_torso_angle)

        # Regional evaluation
        if abs_sagittal <= self.green_max_lean_deg:
            state = AlignmentState.GREEN
            message = "Hold steady — capturing side posture"
            advisory = "Stand naturally upright"
        elif abs_sagittal <= self.yellow_max_lean_deg:
            state = AlignmentState.YELLOW
            # Determine whether leaning forward or backward based on profile orientation
            if (orientation == ProfileOrientation.LEFT_PROFILE and dx < 0) or (
                orientation == ProfileOrientation.RIGHT_PROFILE and dx > 0
            ):
                message = "Stand upright — avoid leaning forward"
            else:
                message = "Stand upright — avoid leaning backward"
            advisory = "Keep shoulders stacked above hips"
        else:
            state = AlignmentState.RED
            if (orientation == ProfileOrientation.LEFT_PROFILE and dx < 0) or (
                orientation == ProfileOrientation.RIGHT_PROFILE and dx > 0
            ):
                message = "Stand upright — do not lean forward"
            else:
                message = "Stand upright — do not lean backward"
            advisory = "Align torso vertically over hips"

        # Debounced hold confirmation
        if state == AlignmentState.GREEN:
            self.consecutive_ready_frames += 1
            self._yellow_grace_frames = 0
            if self.consecutive_ready_frames >= self.required_ready_frames:
                self.is_confirmed_ready = True
        elif state == AlignmentState.YELLOW:
            self._yellow_grace_frames += 1
            if self._yellow_grace_frames > self.max_yellow_grace_frames:
                self.consecutive_ready_frames = 0
        else:
            self.consecutive_ready_frames = 0
            self._yellow_grace_frames = 0

        hold_prog = min(1.0, self.consecutive_ready_frames / max(1, self.required_ready_frames))

        return SideCalibrationFeedback(
            orientation=orientation,
            is_profile=True,
            is_front_facing=is_front,
            sagittal_torso_angle=sagittal_torso_angle,
            abs_sagittal_angle=abs_sagittal,
            state=state,
            message=message,
            advisory=advisory,
            hold_progress=hold_prog,
            consecutive_ready_frames=self.consecutive_ready_frames,
            is_confirmed_ready=self.is_confirmed_ready,
            reference_pose=ref_pose,
        )
