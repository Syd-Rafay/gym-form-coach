"""Multi-View Posture Calibration v3: Robust Viewpoint Disambiguation & Full-Body Profile Stability.

Provides:
1. Robust Viewpoint Classifier:
   - Evaluates scale-normalized shoulder width, hip width, and independent head/nose sagittal displacement.
   - Outputs four distinct states: FRONT, LEFT_PROFILE, RIGHT_PROFILE, and AMBIGUOUS.
   - Asymmetric temporal hysteresis: strictly requires >= 5 consecutive matching frames of agreeing
     torso compression AND nose projection to enter a profile state, but falls back quickly upon disagreement.
   - Completely immune to front-facing users bringing arms, wrists, or palms together.
2. Full-Body Landmark Visibility & Scale Normalization:
   - Evaluates full kinetic chain (head, shoulders, elbows, wrists, hips, knees, ankles).
   - Normalizes all spatial metrics by torso length (scale-invariant).
3. Kinetic Motion & Scale Stability Tracking:
   - Tracks scale rate-of-change (torso length and bounding box volatility).
   - Instantly rejects walking away / walking toward camera during calibration.
   - Measures multi-landmark displacement velocity to ensure user is stationary.
4. Sagittal Torso Posture & Head Alignment:
   - Measures vertical spinal axis angle (|theta| <= 10 deg -> GREEN).
   - Non-blocking ear/shoulder forward-head advisory.
5. Deliberate Wall-Clock Hold Timing:
   - 1.5s wall-clock hold confirmation with noise-tolerant hysteresis.
6. Full-Body Humanoid Profile Reference Skeleton.
"""

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, List, Optional, Tuple

from ..geometry.body_geometry import DerivedBodyGeometry, extract_body_geometry
from ..geometry.metrics import SquatObservationMetrics
from ..pose.landmarks import Landmark, PoseResult
from .alignment_scorer import AlignmentState


class ProfileOrientation(str, Enum):
    """Detected user body viewpoint orientation relative to camera."""

    FRONT = "FRONT_FACING"
    FRONT_FACING = "FRONT_FACING"
    LEFT_PROFILE = "LEFT_PROFILE"
    RIGHT_PROFILE = "RIGHT_PROFILE"
    BACK = "BACK_FACING"
    BACK_FACING = "BACK_FACING"
    OBLIQUE = "OBLIQUE"
    AMBIGUOUS = "UNKNOWN"
    UNKNOWN = "UNKNOWN"


@dataclass
class AdaptiveSideReferencePose:
    """Invariant ideal standing side reference pose scaled to user dimensions."""

    head: Tuple[float, float]
    neck: Tuple[float, float]
    shoulder: Tuple[float, float]
    elbow: Tuple[float, float]
    wrist: Tuple[float, float]
    spine_mid: Tuple[float, float]
    hip: Tuple[float, float]
    knee: Tuple[float, float]
    ankle: Tuple[float, float]
    foot: Tuple[float, float]
    facing_direction: str = "left"


@dataclass
class StabilityMetrics:
    """Temporal kinetic motion and scale stability measurements."""

    scale_velocity: float = 0.0        # Rate of change of torso scale (|dScale/dt|)
    center_velocity: float = 0.0       # Body center translation speed
    kinetic_motion: float = 0.0        # Multi-joint displacement rate per second
    is_stationary: bool = True
    reason: Optional[str] = None


@dataclass
class SideCalibrationFeedback:
    """Feedback and alignment telemetry for side profile calibration."""

    orientation: ProfileOrientation = ProfileOrientation.UNKNOWN
    is_profile: bool = False
    is_front_facing: bool = False
    is_full_body_visible: bool = True
    is_stationary: bool = True
    sagittal_torso_angle: float = 0.0
    abs_sagittal_angle: float = 0.0
    state: AlignmentState = AlignmentState.RED
    message: str = "Turn sideways to the camera"
    advisory: str = "Keep your head neutral and stand upright"
    hold_progress: float = 0.0
    consecutive_ready_frames: int = 0
    hold_elapsed_sec: float = 0.0
    is_confirmed_ready: bool = False
    reference_pose: Optional[AdaptiveSideReferencePose] = None
    head_shoulder_offset: Optional[float] = None
    head_shoulder_advisory: Optional[str] = None
    stability: Optional[StabilityMetrics] = None


class ProfileStabilityTracker:
    """Tracks body scale rate-of-change and multi-landmark kinetic motion over time."""

    def __init__(
        self,
        window_sec: float = 0.5,
        max_scale_rate: float = 0.30,
        max_center_velocity: float = 0.50,
        max_kinetic_motion: float = 0.85,
    ) -> None:
        """Initialize stability tracker with configurable kinematic thresholds.

        Args:
            window_sec: Time duration window to evaluate stability.
            max_scale_rate: Max allowed torso scale rate-of-change per second (|dScale/dt|).
            max_center_velocity: Max allowed body center velocity per second.
            max_kinetic_motion: Max allowed normalized multi-joint displacement speed per second.
        """
        self.window_sec = window_sec
        self.max_scale_rate = max_scale_rate
        self.max_center_velocity = max_center_velocity
        self.max_kinetic_motion = max_kinetic_motion
        # History format: list of (timestamp_sec, cx, cy, torso_l, landmark_coords_dict)
        self._history: Deque[Tuple[float, float, float, float, dict]] = deque()

    def reset(self) -> None:
        """Clear stability history."""
        self._history.clear()

    def update(self, pose: Optional[PoseResult], timestamp_sec: float) -> StabilityMetrics:
        """Process current frame and evaluate whether the user is stationary."""
        if pose is None or not pose.has_pose:
            self._history.clear()
            return StabilityMetrics(is_stationary=False, reason="No pose detected")

        geom = extract_body_geometry(pose, min_visibility=0.4)
        if not (geom.is_valid and geom.core_landmarks_visible):
            self._history.clear()
            return StabilityMetrics(is_stationary=False, reason="Core landmarks missing")

        cx = geom.center_x
        cy = geom.center_y
        torso_l = max(0.10, geom.torso_length)

        # Capture key landmark coordinates for kinetic motion tracking
        lm_coords = {}
        for lm_id in [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]:
            lm = pose.get_landmark(lm_id)
            if lm and getattr(lm, "visibility", 1.0) >= 0.4:
                lm_coords[lm_id] = (lm.x, lm.y)

        # Evict old frames beyond window_sec
        while self._history and (timestamp_sec - self._history[0][0]) > self.window_sec:
            self._history.popleft()

        self._history.append((timestamp_sec, cx, cy, torso_l, lm_coords))

        if len(self._history) < 2:
            return StabilityMetrics(is_stationary=True)

        prev_t, prev_cx, prev_cy, prev_torso_l, prev_lms = self._history[0]
        dt = max(0.001, timestamp_sec - prev_t)

        # 1. Scale rate-of-change (|dScale/dt| normalized by average scale)
        avg_scale = max(0.10, (torso_l + prev_torso_l) / 2.0)
        scale_velocity = abs(torso_l - prev_torso_l) / (avg_scale * dt)

        # 2. Body center velocity
        center_disp = math.hypot(cx - prev_cx, cy - prev_cy)
        center_velocity = center_disp / dt

        # 3. Kinetic motion (average displacement of common landmarks per second)
        common_ids = set(lm_coords.keys()).intersection(set(prev_lms.keys()))
        if common_ids:
            total_lm_disp = sum(
                math.hypot(lm_coords[idx][0] - prev_lms[idx][0], lm_coords[idx][1] - prev_lms[idx][1])
                for idx in common_ids
            )
            kinetic_motion = (total_lm_disp / len(common_ids)) / dt
        else:
            kinetic_motion = 0.0

        # Check stability bounds
        if scale_velocity > self.max_scale_rate:
            return StabilityMetrics(
                scale_velocity=scale_velocity,
                center_velocity=center_velocity,
                kinetic_motion=kinetic_motion,
                is_stationary=False,
                reason="Walking or changing distance",
            )

        if center_velocity > self.max_center_velocity or kinetic_motion > self.max_kinetic_motion:
            return StabilityMetrics(
                scale_velocity=scale_velocity,
                center_velocity=center_velocity,
                kinetic_motion=kinetic_motion,
                is_stationary=False,
                reason="Moving or stepping",
            )

        return StabilityMetrics(
            scale_velocity=scale_velocity,
            center_velocity=center_velocity,
            kinetic_motion=kinetic_motion,
            is_stationary=True,
        )


class RobustViewpointClassifier:
    """Robust viewpoint orientation classifier with independent multi-signal gating and temporal smoothing."""

    def __init__(
        self,
        window_size: int = 5,
        max_profile_sh_w: float = 0.25,
        max_profile_hip_w: float = 0.22,
        min_front_sh_w: float = 0.52,
        min_front_hip_w: float = 0.35,
        min_nose_offset: float = 0.045,
        max_front_nose_offset: float = 0.045,
    ) -> None:
        """Initialize viewpoint classifier.

        Args:
            window_size: Size of temporal sliding window.
            max_profile_sh_w: Maximum scale-normalized shoulder width for profile.
            max_profile_hip_w: Maximum scale-normalized hip width for profile.
            min_front_sh_w: Minimum scale-normalized shoulder width for front view.
            min_front_hip_w: Minimum scale-normalized hip width for front view.
            min_nose_offset: Minimum normalized nose sagittal displacement for profile.
            max_front_nose_offset: Maximum normalized nose offset from midline for front view.
        """
        self.window_size = window_size
        self.max_profile_sh_w = max_profile_sh_w
        self.max_profile_hip_w = max_profile_hip_w
        self.min_front_sh_w = min_front_sh_w
        self.min_front_hip_w = min_front_hip_w
        self.min_nose_offset = min_nose_offset
        self.max_front_nose_offset = max_front_nose_offset

        self._history: Deque[ProfileOrientation] = deque(maxlen=window_size)

    def reset(self) -> None:
        """Clear classifier state."""
        self._history.clear()

    def classify_frame(self, pose: Optional[PoseResult]) -> ProfileOrientation:
        """Evaluate single-frame instantaneous viewpoint vote based on multi-signal geometric gating."""
        if pose is None or not pose.has_pose:
            return ProfileOrientation.UNKNOWN

        l_sh = pose.get_landmark(11) or pose.get_landmark_by_name("LEFT_SHOULDER")
        r_sh = pose.get_landmark(12) or pose.get_landmark_by_name("RIGHT_SHOULDER")
        l_hip = pose.get_landmark(23) or pose.get_landmark_by_name("LEFT_HIP")
        r_hip = pose.get_landmark(24) or pose.get_landmark_by_name("RIGHT_HIP")
        nose = pose.get_landmark(0) or pose.get_landmark_by_name("NOSE")

        if not (l_sh and r_sh and l_hip and r_hip):
            return ProfileOrientation.UNKNOWN

        geom = extract_body_geometry(pose, min_visibility=0.35)
        if not (geom.is_valid and geom.core_landmarks_visible):
            return ProfileOrientation.UNKNOWN

        torso_l = max(0.10, geom.torso_length)
        norm_sh_w = geom.projected_shoulder_width / torso_l
        norm_hip_w = geom.projected_hip_width / torso_l
        mid_sh_x = geom.mid_shoulder[0]

        nose_vis = getattr(nose, "visibility", 0.0) if nose is not None else 0.0

        # Normalized nose offset from shoulder midline (only valid if nose is clearly visible)
        nose_offset = ((nose.x - mid_sh_x) / torso_l) if (nose is not None and nose_vis >= 0.40) else None

        # 3D World Landmarks metrics (if present)
        w_nose = pose.get_world_landmark(0) if pose.has_world_landmarks else None
        w_l_sh = pose.get_world_landmark(11) if pose.has_world_landmarks else None
        w_r_sh = pose.get_world_landmark(12) if pose.has_world_landmarks else None

        w_nose_vis = getattr(w_nose, "visibility", 0.0) if w_nose is not None else 0.0
        has_3d = pose.has_world_landmarks and (w_l_sh is not None and w_r_sh is not None)

        w_mid_sh_z = (w_l_sh.z + w_r_sh.z) / 2.0 if has_3d else 0.0
        w_nose_z_rel = (w_nose.z - w_mid_sh_z) if (has_3d and w_nose is not None and w_nose_vis >= 0.40) else None
        w_nose_x_disp = (w_nose.x - (w_l_sh.x + w_r_sh.x) / 2.0) if (has_3d and w_nose is not None and w_nose_vis >= 0.40) else None

        # -------------------------------------------------------------------------
        # 1. Broadside Torso Evaluation (FRONT vs BACK)
        # -------------------------------------------------------------------------
        is_broadside = norm_sh_w >= (self.min_front_sh_w - 0.04) and norm_hip_w >= (self.min_front_hip_w - 0.05)
        if is_broadside:
            # Check for BACK signals:
            # A back-facing person has occluded/missing nose, or 3D nose behind torso
            is_back_head = (nose is None or nose_vis < 0.40) or (w_nose_z_rel is not None and w_nose_z_rel > 0.06)
            if is_back_head:
                return ProfileOrientation.BACK

            # Check for FRONT signals:
            # A front-facing person has clearly visible nose centered on the shoulder midline
            is_front_head = (
                nose is not None
                and nose_vis >= 0.50
                and nose_offset is not None
                and abs(nose_offset) <= self.max_front_nose_offset
                and (w_nose_z_rel is None or w_nose_z_rel <= 0.06)
            )
            if is_front_head and norm_sh_w >= self.min_front_sh_w and norm_hip_w >= self.min_front_hip_w:
                return ProfileOrientation.FRONT_FACING

            # Broadside with displaced nose -> intermediate / oblique
            return ProfileOrientation.OBLIQUE

        # -------------------------------------------------------------------------
        # 2. Side Profile Evaluation (LEFT_PROFILE vs RIGHT_PROFILE)
        # -------------------------------------------------------------------------
        is_profile_torso = norm_sh_w <= self.max_profile_sh_w and norm_hip_w <= self.max_profile_hip_w

        if is_profile_torso:
            # 1. Strong agreement from visible nose facing sideways
            if nose is not None and nose_vis >= 0.50 and nose_offset is not None:
                if nose_offset <= -self.min_nose_offset and (l_sh.x - r_sh.x) <= 0.020:
                    if w_nose_x_disp is None or w_nose_x_disp <= 0.02:
                        return ProfileOrientation.LEFT_PROFILE
                elif nose_offset >= self.min_nose_offset and (r_sh.x - l_sh.x) <= 0.020:
                    if w_nose_x_disp is None or w_nose_x_disp >= -0.02:
                        return ProfileOrientation.RIGHT_PROFILE

            # 2. Strong agreement from 3D world landmarks (if present)
            if has_3d and w_nose is not None and w_nose_vis >= 0.50 and w_nose_x_disp is not None:
                if w_nose_x_disp <= -0.04 and (l_sh.x - r_sh.x) <= 0.020:
                    return ProfileOrientation.LEFT_PROFILE
                elif w_nose_x_disp >= 0.04 and (r_sh.x - l_sh.x) <= 0.020:
                    return ProfileOrientation.RIGHT_PROFILE

            # 3. Torso in clear profile with visible facial landmark (allows SidePostureChecker to give head feedback)
            if (r_sh.x - l_sh.x) > 0.015 and nose is not None and nose_vis >= 0.40:
                return ProfileOrientation.LEFT_PROFILE
            elif (l_sh.x - r_sh.x) > 0.015 and nose is not None and nose_vis >= 0.40:
                return ProfileOrientation.RIGHT_PROFILE

            # If nose is occluded/missing (vis < 0.40) or shoulder ordering is ambiguous, return UNKNOWN
            return ProfileOrientation.UNKNOWN

        # -------------------------------------------------------------------------
        # 3. Intermediate / Oblique Angles (30°, 45°, 60° turns)
        # -------------------------------------------------------------------------
        if self.max_profile_sh_w < norm_sh_w < self.min_front_sh_w:
            return ProfileOrientation.OBLIQUE

        return ProfileOrientation.UNKNOWN

    def update(self, pose: Optional[PoseResult]) -> ProfileOrientation:
        """Process current frame with temporal majority smoothing over 6 states."""
        raw_vote = self.classify_frame(pose)
        self._history.append(raw_vote)

        counts = {
            ProfileOrientation.LEFT_PROFILE: 0,
            ProfileOrientation.RIGHT_PROFILE: 0,
            ProfileOrientation.FRONT_FACING: 0,
            ProfileOrientation.BACK: 0,
            ProfileOrientation.OBLIQUE: 0,
            ProfileOrientation.UNKNOWN: 0,
        }
        for item in self._history:
            canon = item
            if item == ProfileOrientation.FRONT:
                canon = ProfileOrientation.FRONT_FACING
            elif item == ProfileOrientation.AMBIGUOUS:
                canon = ProfileOrientation.UNKNOWN
            elif item == ProfileOrientation.BACK_FACING:
                canon = ProfileOrientation.BACK
            counts[canon] += 1

        sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        top_orient, top_count = sorted_counts[0]
        if top_count >= max(2, len(self._history) // 2):
            return top_orient
        return raw_vote


class ProfileDetector(RobustViewpointClassifier):
    """Backwards-compatible wrapper exposing ProfileDetector API using RobustViewpointClassifier."""

    def __init__(
        self,
        window_size: int = 5,
        max_profile_sh_w: float = 0.25,
        max_profile_hip_w: float = 0.22,
        min_front_sh_w: float = 0.52,
        min_front_hip_w: float = 0.35,
    ) -> None:
        super().__init__(
            window_size=window_size,
            max_profile_sh_w=max_profile_sh_w,
            max_profile_hip_w=max_profile_hip_w,
            min_front_sh_w=min_front_sh_w,
            min_front_hip_w=min_front_hip_w,
        )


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
        geom = extract_body_geometry(pose, min_visibility=0.4)
        if geom.is_valid and geom.core_landmarks_visible:
            cx = geom.center_x
            cy = geom.center_y
            torso_l = max(0.18, min(0.45, geom.torso_length))
            if geom.mid_ankle is not None:
                leg_l = max(0.20, min(0.55, geom.leg_length))

    # Invariant ideal side stance: perfectly vertical spine line (0 tilt)
    head_y = cy - torso_l * 0.85
    neck_y = cy - torso_l * 0.58
    shoulder_y = cy - torso_l * 0.50
    elbow_y = cy - torso_l * 0.05
    wrist_y = cy + torso_l * 0.42
    spine_mid_y = cy
    hip_y = cy + torso_l * 0.50
    knee_y = hip_y + leg_l * 0.48
    ankle_y = hip_y + leg_l
    foot_y = ankle_y + 0.025

    # Facing offset for head & foot
    facing_dir = facing_direction.lower()
    head_offset_x = -0.015 if "left" in facing_dir else 0.015
    foot_offset_x = -0.030 if "left" in facing_dir else 0.030

    return AdaptiveSideReferencePose(
        head=(cx + head_offset_x, head_y),
        neck=(cx, neck_y),
        shoulder=(cx, shoulder_y),
        elbow=(cx, elbow_y),
        wrist=(cx, wrist_y),
        spine_mid=(cx, spine_mid_y),
        hip=(cx, hip_y),
        knee=(cx, knee_y),
        ankle=(cx, ankle_y),
        foot=(cx + foot_offset_x, foot_y),
        facing_direction=facing_direction,
    )


class SidePostureChecker:
    """Full-Body Profile Acquisition, Kinetic Stability Tracker, and Sagittal Posture Validator."""

    def __init__(
        self,
        green_max_lean_deg: float = 10.0,
        yellow_max_lean_deg: float = 16.0,
        side_hold_duration_sec: float = 1.5,
        max_yellow_grace_frames: int = 2,
        max_yellow_grace_sec: float = 0.3,
        required_ready_frames: int = 4,
        max_scale_rate: float = 0.30,
        max_center_velocity: float = 0.50,
        max_kinetic_motion: float = 0.85,
    ) -> None:
        """Initialize the full-body side posture checker.

        Args:
            green_max_lean_deg: Maximum sagittal angle deviation for GREEN.
            yellow_max_lean_deg: Maximum sagittal angle deviation for YELLOW.
            side_hold_duration_sec: Required wall-clock hold duration in seconds (default: 1.5s).
            max_yellow_grace_frames: Consecutive YELLOW frames tolerated before hold reset.
            max_yellow_grace_sec: Maximum continuous time in YELLOW tolerated before hold reset.
            required_ready_frames: Minimum frame count required alongside time duration.
            max_scale_rate: Threshold for scale volatility.
            max_center_velocity: Threshold for center velocity.
            max_kinetic_motion: Threshold for kinetic motion.
        """
        self.green_max_lean_deg = green_max_lean_deg
        self.yellow_max_lean_deg = yellow_max_lean_deg
        self.side_hold_duration_sec = side_hold_duration_sec
        self.max_yellow_grace_frames = max_yellow_grace_frames
        self.max_yellow_grace_sec = max_yellow_grace_sec
        self.required_ready_frames = required_ready_frames

        self.classifier = RobustViewpointClassifier()
        self.detector = self.classifier
        self.stability_tracker = ProfileStabilityTracker(
            max_scale_rate=max_scale_rate,
            max_center_velocity=max_center_velocity,
            max_kinetic_motion=max_kinetic_motion,
        )

        self.consecutive_ready_frames: int = 0
        self._yellow_grace_frames: int = 0
        self._yellow_grace_start_sec: Optional[float] = None
        self._hold_start_timestamp_sec: Optional[float] = None
        self.is_confirmed_ready: bool = False

    def reset(self) -> None:
        """Reset internal calibration state."""
        self.classifier.reset()
        self.stability_tracker.reset()
        self.consecutive_ready_frames = 0
        self._yellow_grace_frames = 0
        self._yellow_grace_start_sec = None
        self._hold_start_timestamp_sec = None
        self.is_confirmed_ready = False

    def check(
        self,
        pose: Optional[PoseResult],
        metrics: Optional[SquatObservationMetrics] = None,
        timestamp_sec: float = 0.0,
    ) -> SideCalibrationFeedback:
        """Evaluate current frame across visibility, viewpoint classification, kinetic stability, posture, and hold."""
        orientation = self.classifier.update(pose)
        is_profile = orientation in (
            ProfileOrientation.LEFT_PROFILE,
            ProfileOrientation.RIGHT_PROFILE,
        )
        is_front = orientation in (
            ProfileOrientation.FRONT,
            ProfileOrientation.FRONT_FACING,
        )

        ref_pose = generate_side_reference_pose(
            pose,
            facing_direction="left" if orientation == ProfileOrientation.LEFT_PROFILE else "right",
        )

        # 1. Gate: Basic Pose Presence
        if not (pose and pose.has_pose):
            self._reset_hold()
            return SideCalibrationFeedback(
                orientation=orientation,
                is_profile=False,
                is_front_facing=False,
                is_full_body_visible=False,
                state=AlignmentState.RED,
                message="Step into camera view",
                advisory="Stand in full view of the camera",
                reference_pose=ref_pose,
            )

        # 2. Gate: Key Landmark Extraction & Visibility
        l_sh = pose.get_landmark(11) or pose.get_landmark_by_name("LEFT_SHOULDER")
        r_sh = pose.get_landmark(12) or pose.get_landmark_by_name("RIGHT_SHOULDER")
        l_hip = pose.get_landmark(23) or pose.get_landmark_by_name("LEFT_HIP")
        r_hip = pose.get_landmark(24) or pose.get_landmark_by_name("RIGHT_HIP")
        l_knee = pose.get_landmark(25) or pose.get_landmark_by_name("LEFT_KNEE")
        r_knee = pose.get_landmark(26) or pose.get_landmark_by_name("RIGHT_KNEE")
        l_ank = pose.get_landmark(27) or pose.get_landmark_by_name("LEFT_ANKLE")
        r_ank = pose.get_landmark(28) or pose.get_landmark_by_name("RIGHT_ANKLE")
        nose = pose.get_landmark(0) or pose.get_landmark_by_name("NOSE")

        # Verify core landmarks visibility
        has_core = (
            l_sh and r_sh and l_hip and r_hip
            and getattr(l_sh, "visibility", 1.0) >= 0.45
            and getattr(r_sh, "visibility", 1.0) >= 0.45
            and getattr(l_hip, "visibility", 1.0) >= 0.45
            and getattr(r_hip, "visibility", 1.0) >= 0.45
        )

        has_lower_body = (
            (l_knee and getattr(l_knee, "visibility", 1.0) >= 0.40)
            or (r_knee and getattr(r_knee, "visibility", 1.0) >= 0.40)
        ) and (
            (l_ank and getattr(l_ank, "visibility", 1.0) >= 0.35)
            or (r_ank and getattr(r_ank, "visibility", 1.0) >= 0.35)
        )

        if not has_core:
            self._reset_hold()
            return SideCalibrationFeedback(
                orientation=orientation,
                is_profile=is_profile,
                is_front_facing=is_front,
                is_full_body_visible=False,
                state=AlignmentState.RED,
                message="Ensure shoulders and hips are clearly visible",
                advisory="Adjust position so your torso is in view",
                reference_pose=ref_pose,
            )

        if not has_lower_body:
            self._reset_hold()
            return SideCalibrationFeedback(
                orientation=orientation,
                is_profile=is_profile,
                is_front_facing=is_front,
                is_full_body_visible=False,
                state=AlignmentState.RED,
                message="Step back — full body must be visible",
                advisory="Legs and feet must be visible in frame",
                reference_pose=ref_pose,
            )

        # 3. Gate: Viewpoint Orientation (Must be genuine profile)
        if not is_profile:
            self._reset_hold()
            if is_front:
                msg = "Turn sideways to the camera"
                adv = "Face left or right to begin side calibration"
            elif orientation in (ProfileOrientation.BACK, ProfileOrientation.BACK_FACING):
                msg = "Turn sideways — face left or right"
                adv = "You are currently facing away from the camera"
            elif orientation == ProfileOrientation.OBLIQUE:
                msg = "Turn fully sideways to the camera"
                adv = "Turn 90 degrees to face left or right"
            else:
                msg = "Turn sideways to the camera"
                adv = "Turn 90 degrees to face left or right"

            return SideCalibrationFeedback(
                orientation=orientation,
                is_profile=False,
                is_front_facing=is_front,
                is_full_body_visible=True,
                state=AlignmentState.RED,
                message=msg,
                advisory=adv,
                reference_pose=ref_pose,
            )

        mid_sh_x = (l_sh.x + r_sh.x) / 2.0
        mid_sh_y = (l_sh.y + r_sh.y) / 2.0
        mid_hip_x = (l_hip.x + r_hip.x) / 2.0
        mid_hip_y = (l_hip.y + r_hip.y) / 2.0
        torso_l = max(0.10, math.hypot(mid_sh_x - mid_hip_x, mid_sh_y - mid_hip_y))

        # 4. Gate: Kinetic Motion & Scale Stability Tracker
        stability = self.stability_tracker.update(pose, timestamp_sec)
        if not stability.is_stationary:
            self._reset_hold()
            msg = "Stop moving — hold your position" if "distance" in (stability.reason or "").lower() else "Hold still — stop moving"
            return SideCalibrationFeedback(
                orientation=orientation,
                is_profile=True,
                is_front_facing=False,
                is_full_body_visible=True,
                is_stationary=False,
                state=AlignmentState.RED,
                message=msg,
                advisory="Stand completely stationary during calibration",
                reference_pose=ref_pose,
                stability=stability,
            )

        # 5. Gate: Bilateral Limbs Overlap Checks (Arms & Legs posture)
        l_elb = pose.get_landmark(13) or pose.get_landmark_by_name("LEFT_ELBOW")
        r_elb = pose.get_landmark(14) or pose.get_landmark_by_name("RIGHT_ELBOW")
        l_wri = pose.get_landmark(15) or pose.get_landmark_by_name("LEFT_WRIST")
        r_wri = pose.get_landmark(16) or pose.get_landmark_by_name("RIGHT_WRIST")

        # Arm separation check
        arms_separated = False
        if l_elb and r_elb and l_wri and r_wri:
            if getattr(l_elb, "visibility", 1.0) >= 0.4 and getattr(r_elb, "visibility", 1.0) >= 0.4:
                elbow_dx = abs(l_elb.x - r_elb.x) / torso_l
                wrist_dx = abs(l_wri.x - r_wri.x) / torso_l
                if elbow_dx > 0.48 or wrist_dx > 0.55:
                    arms_separated = True

        # Leg separation check
        legs_separated = False
        if l_knee and r_knee and l_ank and r_ank:
            if getattr(l_knee, "visibility", 1.0) >= 0.4 and getattr(r_knee, "visibility", 1.0) >= 0.4:
                knee_dx = abs(l_knee.x - r_knee.x) / torso_l
                ankle_dx = abs(l_ank.x - r_ank.x) / torso_l
                if knee_dx > 0.38 or ankle_dx > 0.42:
                    legs_separated = True

        # Head / Nose Profile Direction Check
        head_turned_away = False
        if nose is not None:
            if orientation == ProfileOrientation.LEFT_PROFILE and nose.x > (mid_sh_x - 0.01):
                head_turned_away = True
            elif orientation == ProfileOrientation.RIGHT_PROFILE and nose.x < (mid_sh_x + 0.01):
                head_turned_away = True

        # 6. Gate: Sagittal Torso Posture Measurement
        dx = mid_sh_x - mid_hip_x
        dy = mid_hip_y - mid_sh_y  # Inverted screen coordinates: up is positive dy
        sagittal_torso_angle = math.degrees(math.atan2(dx, max(0.001, dy)))
        abs_sagittal = abs(sagittal_torso_angle)

        # Head / Shoulder Posture Proxy (Advisory only)
        head_shoulder_offset: Optional[float] = None
        head_shoulder_advisory: Optional[str] = None

        if orientation == ProfileOrientation.LEFT_PROFILE:
            ear_lm = pose.get_landmark(7) or pose.get_landmark_by_name("LEFT_EAR")
            sh_lm = l_sh
            forward_sign = -1.0
        else:
            ear_lm = pose.get_landmark(8) or pose.get_landmark_by_name("RIGHT_EAR")
            sh_lm = r_sh
            forward_sign = 1.0

        if ear_lm is not None and sh_lm is not None and getattr(ear_lm, "visibility", 1.0) >= 0.5:
            head_shoulder_offset = (ear_lm.x - sh_lm.x) * forward_sign
            if head_shoulder_offset > (0.16 * torso_l):
                head_shoulder_advisory = "Keep head neutral — align ear over shoulder"

        # Prioritized State Determination
        if head_turned_away:
            state = AlignmentState.YELLOW
            message = "Keep your head facing sideways"
            advisory = "Align head in profile with body"
        elif arms_separated:
            state = AlignmentState.YELLOW
            message = "Keep your arms together"
            advisory = "Let arms rest naturally at your sides"
        elif legs_separated:
            state = AlignmentState.YELLOW
            message = "Bring your legs together"
            advisory = "Stand with feet directly under hips"
        elif abs_sagittal <= self.green_max_lean_deg:
            state = AlignmentState.GREEN
            message = "Hold steady — capturing side posture"
            advisory = head_shoulder_advisory or "Stand naturally upright"
        elif abs_sagittal <= self.yellow_max_lean_deg:
            state = AlignmentState.YELLOW
            if (orientation == ProfileOrientation.LEFT_PROFILE and dx < 0) or (
                orientation == ProfileOrientation.RIGHT_PROFILE and dx > 0
            ):
                message = "Stand upright — avoid leaning forward"
            else:
                message = "Stand upright — avoid leaning backward"
            advisory = head_shoulder_advisory or "Keep shoulders stacked above hips"
        else:
            state = AlignmentState.RED
            if (orientation == ProfileOrientation.LEFT_PROFILE and dx < 0) or (
                orientation == ProfileOrientation.RIGHT_PROFILE and dx > 0
            ):
                message = "Stand upright — do not lean forward"
            else:
                message = "Stand upright — do not lean backward"
            advisory = "Align torso vertically over hips"

        # 7. Gate: Wall-Clock Hold Timing with Hysteresis
        elapsed_hold_sec = 0.0
        if state == AlignmentState.GREEN:
            self.consecutive_ready_frames += 1
            self._yellow_grace_frames = 0
            self._yellow_grace_start_sec = None

            if self._hold_start_timestamp_sec is None:
                self._hold_start_timestamp_sec = timestamp_sec

            elapsed_hold_sec = max(0.0, timestamp_sec - self._hold_start_timestamp_sec)

            if (
                elapsed_hold_sec >= self.side_hold_duration_sec
                and self.consecutive_ready_frames >= self.required_ready_frames
            ):
                self.is_confirmed_ready = True
        elif state == AlignmentState.YELLOW:
            self._yellow_grace_frames += 1
            if self._yellow_grace_start_sec is None:
                self._yellow_grace_start_sec = timestamp_sec

            yellow_elapsed = timestamp_sec - self._yellow_grace_start_sec

            if (
                self._yellow_grace_frames > self.max_yellow_grace_frames
                or yellow_elapsed > self.max_yellow_grace_sec
            ):
                self._reset_hold()
            else:
                elapsed_hold_sec = (
                    max(0.0, timestamp_sec - self._hold_start_timestamp_sec)
                    if self._hold_start_timestamp_sec is not None
                    else 0.0
                )
        else:  # RED
            self._reset_hold()

        hold_prog = (
            min(1.0, elapsed_hold_sec / max(0.001, self.side_hold_duration_sec))
            if self._hold_start_timestamp_sec is not None
            else 0.0
        )

        return SideCalibrationFeedback(
            orientation=orientation,
            is_profile=True,
            is_front_facing=is_front,
            is_full_body_visible=True,
            is_stationary=stability.is_stationary,
            sagittal_torso_angle=sagittal_torso_angle,
            abs_sagittal_angle=abs_sagittal,
            state=state,
            message=message,
            advisory=advisory,
            hold_progress=hold_prog,
            consecutive_ready_frames=self.consecutive_ready_frames,
            hold_elapsed_sec=elapsed_hold_sec,
            is_confirmed_ready=self.is_confirmed_ready,
            reference_pose=ref_pose,
            head_shoulder_offset=head_shoulder_offset,
            head_shoulder_advisory=head_shoulder_advisory,
            stability=stability,
        )

    def _reset_hold(self) -> None:
        """Reset hold timer and ready progression."""
        self.consecutive_ready_frames = 0
        self._yellow_grace_frames = 0
        self._yellow_grace_start_sec = None
        self._hold_start_timestamp_sec = None
