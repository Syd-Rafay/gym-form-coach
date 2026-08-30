"""Setup and calibration positioning checker.

Evaluates user positioning against normalized target zones, body framing,
and posture requirements before allowing active exercise tracking to commence.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple

from ..geometry.metrics import SquatObservationMetrics
from ..pose.landmarks import POSE_LANDMARK_NAMES, PoseResult


class SetupCondition(str, Enum):
    """Categorized status codes for pre-exercise positioning checks."""

    MISSING_LANDMARKS = "missing_landmarks"
    OUT_OF_FRAME = "out_of_frame"
    TORSO_NOT_UPRIGHT = "torso_not_upright"
    ARMS_NOT_EXTENDED = "arms_not_extended"
    LEFT_ELBOW_OFF_TARGET = "left_elbow_off_target"
    RIGHT_ELBOW_OFF_TARGET = "right_elbow_off_target"
    ALIGNED = "aligned"


@dataclass
class SetupTargetLayout:
    """Configurable normalized spatial targets and tolerances for starting posture.

    Coordinates are specified in the raw camera coordinate space:
    - User's anatomical left elbow is on camera sensor's right half (x ~ 0.62).
    - User's anatomical right elbow is on camera sensor's left half (x ~ 0.38).
    When rendered with horizontal display mirroring, these appear at screen x ~ 0.38 (left)
    and screen x ~ 0.62 (right) respectively from the user's selfie perspective.
    """

    # Expected normalized elbow center positions in raw camera frame (0.0 to 1.0)
    left_elbow_x: float = 0.62
    left_elbow_y: float = 0.52
    right_elbow_x: float = 0.38
    right_elbow_y: float = 0.52

    # Spatial tolerances (normalized distance radius)
    elbow_x_tolerance: float = 0.14
    elbow_y_tolerance: float = 0.16

    # Posture limits
    max_torso_tilt_deg: float = 22.0
    min_starting_elbow_angle_deg: float = 125.0

    # Framing safety boundaries (normalized)
    min_frame_bound_x: float = 0.08
    max_frame_bound_x: float = 0.92
    min_frame_bound_y: float = 0.08
    max_frame_bound_y: float = 0.95

    # Debounced readiness duration (frames)
    required_ready_frames: int = 15  # ~0.5s at 30 fps


@dataclass
class ExerciseBaseline:
    """Anchored reference posture and spatial landmarks captured at READY."""

    left_upper_arm_angle: Optional[float] = None
    right_upper_arm_angle: Optional[float] = None
    left_elbow_pos: Optional[Tuple[float, float]] = None
    right_elbow_pos: Optional[Tuple[float, float]] = None
    left_shoulder_pos: Optional[Tuple[float, float]] = None
    right_shoulder_pos: Optional[Tuple[float, float]] = None
    torso_angle: Optional[float] = None
    body_center_x: Optional[float] = None


@dataclass
class SetupFeedback:
    """Structured feedback result produced per-frame during setup calibration or active set."""

    condition: SetupCondition
    priority: int
    message: str
    affected_landmarks: List[str] = field(default_factory=list)
    is_aligned: bool = False
    is_hard_invalid: bool = False  # True for unrecoverable dropouts (missing pose, severe out-of-frame)
    left_elbow_aligned: bool = False
    right_elbow_aligned: bool = False
    torso_aligned: bool = False
    framing_aligned: bool = False
    left_target_pos: Tuple[float, float] = (0.62, 0.52)   # Raw camera coords
    right_target_pos: Tuple[float, float] = (0.38, 0.52)  # Raw camera coords
    left_current_pos: Optional[Tuple[float, float]] = None
    right_current_pos: Optional[Tuple[float, float]] = None
    ready_progress: float = 0.0  # 0.0 to 1.0


class SetupChecker:
    """Evaluates user positioning against starting posture targets with temporal debouncing."""

    def __init__(
        self,
        layout: Optional[SetupTargetLayout] = None,
        min_visibility: float = 0.5,
    ) -> None:
        """Initialize the setup checker.

        Args:
            layout: Target layout geometry and tolerances (default: standard standing setup).
            min_visibility: Minimum confidence required for key landmarks.
        """
        self.layout: SetupTargetLayout = layout or SetupTargetLayout()
        self.min_visibility: float = min_visibility
        self._consecutive_ready_frames: int = 0
        self._is_confirmed_ready: bool = False

    @property
    def consecutive_ready_frames(self) -> int:
        """Return number of consecutive frames user has been in acceptable position."""
        return self._consecutive_ready_frames

    @property
    def is_confirmed_ready(self) -> bool:
        """True when user has held correct setup continuously for the required duration."""
        return self._is_confirmed_ready

    @property
    def ready_progress(self) -> float:
        """Return fractional readiness progress [0.0, 1.0]."""
        return min(1.0, self._consecutive_ready_frames / max(1, self.layout.required_ready_frames))

    def reset(self) -> None:
        """Reset internal readiness counters."""
        self._consecutive_ready_frames = 0
        self._is_confirmed_ready = False

    def check(
        self,
        pose: Optional[PoseResult],
        metrics: Optional[SquatObservationMetrics],
    ) -> SetupFeedback:
        """Perform full positioning check on current frame.

        Args:
            pose: Detected pose landmarks from PoseEstimator (in raw camera coordinates).
            metrics: Calculated joint angle metrics.

        Returns:
            SetupFeedback: Structured evaluation with actionable guidance message.
        """
        l = self.layout
        left_target = (l.left_elbow_x, l.left_elbow_y)
        right_target = (l.right_elbow_x, l.right_elbow_y)

        # Helper default for missing pose
        if pose is None or not pose.has_pose or not pose.landmarks:
            self._consecutive_ready_frames = 0
            self._is_confirmed_ready = False
            return SetupFeedback(
                condition=SetupCondition.MISSING_LANDMARKS,
                priority=1,
                message="Step in front of camera to begin setup",
                affected_landmarks=["all"],
                is_hard_invalid=True,
                left_target_pos=left_target,
                right_target_pos=right_target,
                ready_progress=0.0,
            )

        # 1. Check required landmarks visibility (Shoulders: 11, 12; Elbows: 13, 14; Wrists: 15, 16; Hips: 23, 24)
        req_indices = [11, 12, 13, 14, 15, 16, 23, 24]
        for idx in req_indices:
            lm = pose.get_landmark(idx)
            if lm is None or lm.visibility < self.min_visibility:
                self._consecutive_ready_frames = 0
                self._is_confirmed_ready = False
                name = POSE_LANDMARK_NAMES.get(idx, str(idx))
                return SetupFeedback(
                    condition=SetupCondition.MISSING_LANDMARKS,
                    priority=1,
                    message="Ensure both arms and upper body are visible",
                    affected_landmarks=[name],
                    is_hard_invalid=True,
                    left_target_pos=left_target,
                    right_target_pos=right_target,
                    ready_progress=0.0,
                )

        # Extract landmark points (raw camera coordinates)
        l_sh = pose.get_landmark(11)
        r_sh = pose.get_landmark(12)
        l_el = pose.get_landmark(13)
        r_el = pose.get_landmark(14)
        l_wr = pose.get_landmark(15)
        r_wr = pose.get_landmark(16)

        left_curr = (l_el.x, l_el.y)
        right_curr = (r_el.x, r_el.y)

        # 2. Check Framing Boundaries
        key_landmarks = [l_sh, r_sh, l_el, r_el, l_wr, r_wr]
        for lm in key_landmarks:
            if (
                lm.x < l.min_frame_bound_x
                or lm.x > l.max_frame_bound_x
                or lm.y < l.min_frame_bound_y
                or lm.y > l.max_frame_bound_y
            ):
                self._consecutive_ready_frames = 0
                self._is_confirmed_ready = False
                return SetupFeedback(
                    condition=SetupCondition.OUT_OF_FRAME,
                    priority=2,
                    message="Step back to center yourself inside the frame",
                    affected_landmarks=["body"],
                    is_hard_invalid=True,
                    left_target_pos=left_target,
                    right_target_pos=right_target,
                    left_current_pos=left_curr,
                    right_current_pos=right_curr,
                    ready_progress=0.0,
                )

        framing_ok = True

        # 3. Check Torso Upright Posture
        torso_angle = metrics.torso if metrics else None
        if torso_angle is not None and torso_angle > l.max_torso_tilt_deg:
            self._consecutive_ready_frames = 0
            self._is_confirmed_ready = False
            return SetupFeedback(
                condition=SetupCondition.TORSO_NOT_UPRIGHT,
                priority=3,
                message="Stand upright with straight posture",
                affected_landmarks=["torso"],
                framing_aligned=True,
                left_target_pos=left_target,
                right_target_pos=right_target,
                left_current_pos=left_curr,
                right_current_pos=right_curr,
                ready_progress=0.0,
            )

        torso_ok = True

        # 4. Check Starting Arm Extension
        l_elbow_angle = metrics.left_elbow if metrics else None
        r_elbow_angle = metrics.right_elbow if metrics else None
        if (
            (l_elbow_angle is not None and l_elbow_angle < l.min_starting_elbow_angle_deg)
            or (r_elbow_angle is not None and r_elbow_angle < l.min_starting_elbow_angle_deg)
        ):
            self._consecutive_ready_frames = 0
            self._is_confirmed_ready = False
            return SetupFeedback(
                condition=SetupCondition.ARMS_NOT_EXTENDED,
                priority=4,
                message="Lower both arms to starting extension at your sides",
                affected_landmarks=["left_elbow", "right_elbow"],
                framing_aligned=True,
                torso_aligned=True,
                left_target_pos=left_target,
                right_target_pos=right_target,
                left_current_pos=left_curr,
                right_current_pos=right_curr,
                ready_progress=0.0,
            )

        # 5. Check Left Elbow Spatial Target
        l_dx = abs(l_el.x - l.left_elbow_x)
        l_dy = abs(l_el.y - l.left_elbow_y)
        left_elbow_ok = (l_dx <= l.elbow_x_tolerance) and (l_dy <= l.elbow_y_tolerance)

        if not left_elbow_ok:
            self._consecutive_ready_frames = 0
            self._is_confirmed_ready = False
            hint = []
            # In user's mirrored screen view: screen_x = 1.0 - raw_x
            l_screen_x = 1.0 - l_el.x
            l_target_screen_x = 1.0 - l.left_elbow_x
            if l_screen_x < l_target_screen_x - l.elbow_x_tolerance:
                hint.append("right")
            elif l_screen_x > l_target_screen_x + l.elbow_x_tolerance:
                hint.append("left")
            if l_el.y < l.left_elbow_y - l.elbow_y_tolerance:
                hint.append("down")
            elif l_el.y > l.left_elbow_y + l.elbow_y_tolerance:
                hint.append("up")
            dir_text = " and ".join(hint) if hint else "into target"

            return SetupFeedback(
                condition=SetupCondition.LEFT_ELBOW_OFF_TARGET,
                priority=5,
                message=f"Move left elbow slightly {dir_text}",
                affected_landmarks=["left_elbow"],
                framing_aligned=True,
                torso_aligned=True,
                left_elbow_aligned=False,
                right_elbow_aligned=True,
                left_target_pos=left_target,
                right_target_pos=right_target,
                left_current_pos=left_curr,
                right_current_pos=right_curr,
                ready_progress=0.0,
            )

        # 6. Check Right Elbow Spatial Target
        r_dx = abs(r_el.x - l.right_elbow_x)
        r_dy = abs(r_el.y - l.right_elbow_y)
        right_elbow_ok = (r_dx <= l.elbow_x_tolerance) and (r_dy <= l.elbow_y_tolerance)

        if not right_elbow_ok:
            self._consecutive_ready_frames = 0
            self._is_confirmed_ready = False
            hint = []
            # In user's mirrored screen view: screen_x = 1.0 - raw_x
            r_screen_x = 1.0 - r_el.x
            r_target_screen_x = 1.0 - l.right_elbow_x
            if r_screen_x < r_target_screen_x - l.elbow_x_tolerance:
                hint.append("right")
            elif r_screen_x > r_target_screen_x + l.elbow_x_tolerance:
                hint.append("left")
            if r_el.y < l.right_elbow_y - l.elbow_y_tolerance:
                hint.append("down")
            elif r_el.y > l.right_elbow_y + l.elbow_y_tolerance:
                hint.append("up")
            dir_text = " and ".join(hint) if hint else "into target"

            return SetupFeedback(
                condition=SetupCondition.RIGHT_ELBOW_OFF_TARGET,
                priority=5,
                message=f"Move right elbow slightly {dir_text}",
                affected_landmarks=["right_elbow"],
                framing_aligned=True,
                torso_aligned=True,
                left_elbow_aligned=True,
                right_elbow_aligned=False,
                left_target_pos=left_target,
                right_target_pos=right_target,
                left_current_pos=left_curr,
                right_current_pos=right_curr,
                ready_progress=0.0,
            )

        # 7. All conditions satisfied! Advance readiness counter
        self._consecutive_ready_frames += 1
        if self._consecutive_ready_frames >= l.required_ready_frames:
            self._is_confirmed_ready = True

        progress = self.ready_progress
        status_msg = "READY - Hold position..." if not self._is_confirmed_ready else "READY TO BEGIN!"

        return SetupFeedback(
            condition=SetupCondition.ALIGNED,
            priority=99,
            message=status_msg,
            is_aligned=True,
            left_elbow_aligned=True,
            right_elbow_aligned=True,
            torso_aligned=True,
            framing_aligned=True,
            left_target_pos=left_target,
            right_target_pos=right_target,
            left_current_pos=left_curr,
            right_current_pos=right_curr,
            ready_progress=progress,
        )

    def capture_baseline(
        self,
        pose: Optional[PoseResult],
        metrics: Optional[SquatObservationMetrics],
    ) -> ExerciseBaseline:
        """Capture anchored postural and spatial baseline landmarks when entering READY.

        Args:
            pose: Detected pose landmarks from PoseEstimator.
            metrics: Calculated joint angle metrics.

        Returns:
            ExerciseBaseline: Anchored reference measurements.
        """
        if pose is None or not pose.has_pose:
            return ExerciseBaseline()

        l_sh = pose.get_landmark_by_name("LEFT_SHOULDER")
        r_sh = pose.get_landmark_by_name("RIGHT_SHOULDER")
        l_el = pose.get_landmark_by_name("LEFT_ELBOW")
        r_el = pose.get_landmark_by_name("RIGHT_ELBOW")

        l_sh_pt = (l_sh.x, l_sh.y) if l_sh else None
        r_sh_pt = (r_sh.x, r_sh.y) if r_sh else None
        l_el_pt = (l_el.x, l_el.y) if l_el else None
        r_el_pt = (r_el.x, r_el.y) if r_el else None

        body_center_x = None
        if l_sh_pt and r_sh_pt:
            body_center_x = (l_sh_pt[0] + r_sh_pt[0]) / 2.0

        return ExerciseBaseline(
            left_upper_arm_angle=metrics.left_upper_arm if metrics else None,
            right_upper_arm_angle=metrics.right_upper_arm if metrics else None,
            left_elbow_pos=l_el_pt,
            right_elbow_pos=r_el_pt,
            left_shoulder_pos=l_sh_pt,
            right_shoulder_pos=r_sh_pt,
            torso_angle=metrics.torso if metrics else None,
            body_center_x=body_center_x,
        )

    def check_active(
        self,
        pose: Optional[PoseResult],
        metrics: Optional[SquatObservationMetrics],
        baseline: Optional[ExerciseBaseline] = None,
    ) -> SetupFeedback:
        """Continuously evaluate user positioning during ACTIVE mode.

        Distinguishes between hard invalid dropouts (missing pose, severe out of frame)
        and soft postural deviations (minor torso tilt, lateral shift).

        Args:
            pose: Detected pose landmarks in raw camera coordinates.
            metrics: Calculated joint angle metrics.
            baseline: Anchored baseline captured at READY.

        Returns:
            SetupFeedback: Structured evaluation with hard/soft validity flag.
        """
        l = self.layout
        left_target = (l.left_elbow_x, l.left_elbow_y)
        right_target = (l.right_elbow_x, l.right_elbow_y)

        # 1. Hard Check: Pose Presence & Key Landmarks Visibility
        if pose is None or not pose.has_pose or not pose.landmarks:
            return SetupFeedback(
                condition=SetupCondition.MISSING_LANDMARKS,
                priority=1,
                message="Tracking lost — step back into camera view",
                affected_landmarks=["all"],
                is_hard_invalid=True,
                is_aligned=False,
                left_target_pos=left_target,
                right_target_pos=right_target,
            )

        req_indices = [11, 12, 13, 14, 15, 16]  # Shoulders, Elbows, Wrists
        for idx in req_indices:
            lm = pose.get_landmark(idx)
            if lm is None or lm.visibility < self.min_visibility:
                name = POSE_LANDMARK_NAMES.get(idx, str(idx))
                return SetupFeedback(
                    condition=SetupCondition.MISSING_LANDMARKS,
                    priority=1,
                    message=f"Arms obscured ({name}) — keep upper body in view",
                    affected_landmarks=[name],
                    is_hard_invalid=True,
                    is_aligned=False,
                    left_target_pos=left_target,
                    right_target_pos=right_target,
                )

        l_sh = pose.get_landmark(11)
        r_sh = pose.get_landmark(12)
        l_el = pose.get_landmark(13)
        r_el = pose.get_landmark(14)
        l_wr = pose.get_landmark(15)
        r_wr = pose.get_landmark(16)

        left_curr = (l_el.x, l_el.y)
        right_curr = (r_el.x, r_el.y)

        # 2. Hard Check: Boundary framing (severe exit from sensor boundaries [0.03, 0.97])
        key_landmarks = [l_sh, r_sh, l_el, r_el, l_wr, r_wr]
        for lm in key_landmarks:
            if lm.x < 0.03 or lm.x > 0.97 or lm.y < 0.03 or lm.y > 0.97:
                return SetupFeedback(
                    condition=SetupCondition.OUT_OF_FRAME,
                    priority=2,
                    message="Move back into camera frame",
                    affected_landmarks=["body"],
                    is_hard_invalid=True,
                    is_aligned=False,
                    left_target_pos=left_target,
                    right_target_pos=right_target,
                    left_current_pos=left_curr,
                    right_current_pos=right_curr,
                )

        # 3. Soft Check: Torso Upright Posture deviation
        torso_angle = metrics.torso if metrics else None
        max_active_torso_tilt = 32.0  # Slightly more permissive during active exercise
        if torso_angle is not None and torso_angle > max_active_torso_tilt:
            return SetupFeedback(
                condition=SetupCondition.TORSO_NOT_UPRIGHT,
                priority=3,
                message="Keep torso upright and steady",
                affected_landmarks=["torso"],
                is_hard_invalid=False,  # Soft deviation
                is_aligned=False,
                framing_aligned=True,
                left_target_pos=left_target,
                right_target_pos=right_target,
                left_current_pos=left_curr,
                right_current_pos=right_curr,
            )

        # 4. Soft Check: Body lateral drift relative to baseline center
        if baseline and baseline.body_center_x is not None:
            cur_center_x = (l_sh.x + r_sh.x) / 2.0
            drift = abs(cur_center_x - baseline.body_center_x)
            if drift > 0.22:
                hint_dir = "left" if (1.0 - cur_center_x) > (1.0 - baseline.body_center_x) else "right"
                return SetupFeedback(
                    condition=SetupCondition.OUT_OF_FRAME,
                    priority=4,
                    message=f"Center yourself — step slightly {hint_dir}",
                    affected_landmarks=["torso"],
                    is_hard_invalid=False,  # Soft deviation
                    is_aligned=False,
                    framing_aligned=True,
                    left_target_pos=left_target,
                    right_target_pos=right_target,
                    left_current_pos=left_curr,
                    right_current_pos=right_curr,
                )

        # All conditions satisfied for active exercise
        return SetupFeedback(
            condition=SetupCondition.ALIGNED,
            priority=99,
            message="ACTIVE",
            is_aligned=True,
            is_hard_invalid=False,
            left_elbow_aligned=True,
            right_elbow_aligned=True,
            torso_aligned=True,
            framing_aligned=True,
            left_target_pos=left_target,
            right_target_pos=right_target,
            left_current_pos=left_curr,
            right_current_pos=right_curr,
            ready_progress=1.0,
        )

