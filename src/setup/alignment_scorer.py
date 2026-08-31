"""Setup Alignment Scoring and Per-Body-Part Regional State Evaluator.

Evaluates user pose landmarks against an AdaptiveReferencePose (Layer 1 Placement + Layer 2 Invariant Ideal Pose)
through:
- Per-body-part regional evaluation with explicit RED, YELLOW, GREEN states
- Calibrated strict-but-natural posture constraints
- Constraint-based readiness gating where all required regions must achieve GREEN
"""

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Dict, List, Optional, Tuple

from ..geometry.metrics import SquatObservationMetrics
from ..pose.landmarks import PoseResult
from .reference_body import AdaptiveReferencePose


class AlignmentState(str, Enum):
    """Regional alignment quality states."""

    RED = "red"        # Clearly incorrect / out of acceptable bounds
    YELLOW = "yellow"  # Close / adjusting (near target tolerance)
    GREEN = "green"    # Acceptable / compliant with ideal posture


class SetupCheckpoint(str, Enum):
    """Sequential checkpoint stages for pre-exercise setup calibration."""

    PERSON_DETECTED = "person_detected"      # Step 1: Body visibility & tracking
    FRAMING = "framing"                      # Step 2: Camera boundary safety
    BODY_ORIENTATION = "body_orientation"    # Step 3: Front-facing 2D orientation
    TORSO_POSTURE = "torso_posture"          # Step 4: Torso verticality
    SHOULDERS = "shoulders"                  # Step 5: Shoulder levelness & relaxation
    ELBOWS = "elbows"                        # Step 6: Elbow spatial placement by torso sides
    WRISTS_FOREARMS = "wrists_forearms"      # Step 7: Natural hanging forearm trajectory
    STARTING_POSITION = "starting_position"  # Step 8: Full starting arm extension & upper arm stillness
    HOLD_STEADY = "hold_steady"              # Debounced confirmation hold
    READY = "ready"                          # Confirmed ready state


@dataclass
class RegionalAlignment:
    """Individual alignment status and metrics for a specific body region."""

    region_id: str                   # Unique identifier (e.g. "torso", "shoulders", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "extension")
    name: str                        # Display label (e.g. "Torso", "Shoulders", "Left Elbow", "Right Elbow")
    score: float = 0.0               # Component score [0.0, 1.0]
    state: AlignmentState = AlignmentState.RED
    error_val: float = 0.0           # Measured deviation (degrees or normalized distance)
    is_required: bool = True         # True if this region must be GREEN for READY eligibility
    passed: bool = False             # True if state == AlignmentState.GREEN
    message: str = ""
    priority_arrow: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None
    highlight_region: str = "none"


@dataclass
class CheckpointStatus:
    """Evaluation status for a sequential setup checkpoint."""

    checkpoint: SetupCheckpoint
    step_number: int                 # 1 to 8
    name: str                        # Human-readable short name (e.g. "PERSON", "FRAME", "ORIENT")
    passed: bool = False
    score: float = 0.0               # Component score [0.0, 1.0]
    state: AlignmentState = AlignmentState.RED
    message: str = ""
    priority_arrow: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None
    highlight_region: str = "none"


@dataclass
class AlignmentScores:
    """Multi-signal alignment evaluation, regional states, and sequential checkpoint progression."""

    overall: float = 0.0             # Overall composite alignment score [0.0, 1.0]
    posture: float = 0.0             # Posture component score [0.0, 1.0]
    arm_position: float = 0.0        # Elbow spatial score [0.0, 1.0]
    wrist_position: float = 0.0      # Forearm/wrist score [0.0, 1.0]
    extension: float = 0.0           # Arm starting extension score [0.0, 1.0]
    framing: float = 0.0             # Framing safety score [0.0, 1.0]
    visibility: float = 0.0          # Landmark confidence score [0.0, 1.0]
    orientation_score: float = 0.0   # Front-facing orientation score [0.0, 1.0]

    # Specific joint scores
    left_elbow_score: float = 0.0
    right_elbow_score: float = 0.0
    left_wrist_score: float = 0.0
    right_wrist_score: float = 0.0
    torso_score: float = 0.0
    shoulders_score: float = 0.0

    # Per-Body-Part Regional Results
    regions: Dict[str, RegionalAlignment] = field(default_factory=dict)
    has_red_region: bool = True
    has_yellow_region: bool = False
    all_required_green: bool = False

    # Sequential Checkpoint Status
    current_checkpoint: SetupCheckpoint = SetupCheckpoint.PERSON_DETECTED
    checkpoint_statuses: List[CheckpointStatus] = field(default_factory=list)
    active_step_index: int = 1       # 1 to 8
    total_steps: int = 8
    all_checkpoints_passed: bool = False

    # Actionable guidance for user
    priority_message: str = "Step in front of camera to begin setup"
    priority_arrow: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None
    highlight_region: str = "body"
    is_ready: bool = False           # True only when all required regions are GREEN simultaneously


@dataclass
class AlignmentTolerances:
    """Configurable engineering tolerances and weights for regional setup alignment evaluation."""

    # 1. Torso tilt & standing axis tolerances
    green_max_torso_tilt_deg: float = 12.0
    yellow_max_torso_tilt_deg: float = 18.0
    green_max_torso_lateral_offset: float = 0.050
    yellow_max_torso_lateral_offset: float = 0.085
    min_torso_aspect_ratio: float = 1.15  # Supporting secondary forward-lean foreshortening threshold

    # 2. Shoulder tilt and height asymmetry
    green_max_shoulder_tilt_deg: float = 8.0
    yellow_max_shoulder_tilt_deg: float = 14.0
    green_max_shoulder_height_diff: float = 0.035
    yellow_max_shoulder_height_diff: float = 0.060

    # 3. Elbow spatial placement (normalized distance radius to transformed reference)
    green_max_elbow_dist: float = 0.075
    yellow_max_elbow_dist: float = 0.120

    # 4. Forearms / Wrists natural hanging trajectory
    green_max_forearm_angle_deg: float = 18.0
    yellow_max_forearm_angle_deg: float = 26.0
    green_max_wrist_horiz_offset: float = 0.075
    yellow_max_wrist_horiz_offset: float = 0.110
    green_min_wrist_below_elbow: float = 0.035
    yellow_min_wrist_below_elbow: float = 0.015

    # 5. Starting arm extension & upper arm stability
    green_min_extension_deg: float = 140.0
    yellow_min_extension_deg: float = 128.0
    green_max_upper_arm_tilt_deg: float = 14.0
    yellow_max_upper_arm_tilt_deg: float = 20.0

    # 6. 2D Front-Facing Orientation
    green_min_shoulder_width_ratio: float = 0.85
    yellow_min_shoulder_width_ratio: float = 0.70
    green_max_lateral_offset: float = 0.06
    yellow_max_lateral_offset: float = 0.09
    min_absolute_shoulder_width: float = 0.12
    min_absolute_hip_width: float = 0.07

    # 7. Framing safety boundaries (normalized coordinates)
    min_frame_bound_x: float = 0.05
    max_frame_bound_x: float = 0.95
    min_frame_bound_y: float = 0.05
    max_frame_bound_y: float = 0.95

    # Target readiness threshold for overall composite score
    target_readiness_score: float = 0.85

    # Weights for overall score calculation
    weight_posture: float = 0.20
    weight_arm_position: float = 0.25
    weight_wrist_position: float = 0.15
    weight_extension: float = 0.15
    weight_orientation: float = 0.10
    weight_framing: float = 0.08
    weight_visibility: float = 0.07


class AlignmentScorer:
    """Computes per-body-part regional alignment states, sequential checkpoints, and guidance."""

    def __init__(
        self,
        tolerances: Optional[AlignmentTolerances] = None,
        min_visibility: float = 0.5,
    ) -> None:
        """Initialize the alignment scorer.

        Args:
            tolerances: Configurable tolerance thresholds and weights.
            min_visibility: Minimum confidence required for key landmarks.
        """
        self.tolerances: AlignmentTolerances = tolerances or AlignmentTolerances()
        self.min_visibility: float = min_visibility

    def score(
        self,
        pose: Optional[PoseResult],
        metrics: Optional[SquatObservationMetrics],
        reference: Optional[AdaptiveReferencePose],
    ) -> AlignmentScores:
        """Evaluate detected pose against per-body-part regional constraints and transformed ideal reference.

        Args:
            pose: Detected pose landmarks from PoseEstimator.
            metrics: Calculated joint angles.
            reference: Transformed ideal reference pose tailored to user placement.

        Returns:
            AlignmentScores: Checkpoint list, per-body-part regional states, and highest-priority instruction.
        """
        tol = self.tolerances

        # If no pose or reference, return early with all regions in RED state
        if pose is None or not pose.has_pose or not pose.landmarks or reference is None:
            initial_statuses = [
                CheckpointStatus(SetupCheckpoint.PERSON_DETECTED, 1, "PERSON", False, 0.0, AlignmentState.RED, "Step in front of camera to begin setup", highlight_region="body"),
                CheckpointStatus(SetupCheckpoint.FRAMING, 2, "FRAME", False, 0.0, AlignmentState.RED, "Step back to center yourself inside frame", highlight_region="frame"),
                CheckpointStatus(SetupCheckpoint.BODY_ORIENTATION, 3, "ORIENT", False, 0.0, AlignmentState.RED, "Face the camera directly", highlight_region="orientation"),
                CheckpointStatus(SetupCheckpoint.TORSO_POSTURE, 4, "TORSO", False, 0.0, AlignmentState.RED, "Straighten your torso — stand upright", highlight_region="torso"),
                CheckpointStatus(SetupCheckpoint.SHOULDERS, 5, "SHOULDERS", False, 0.0, AlignmentState.RED, "Level your shoulders and relax", highlight_region="shoulders"),
                CheckpointStatus(SetupCheckpoint.ELBOWS, 6, "ELBOWS", False, 0.0, AlignmentState.RED, "Bring elbows by your sides", highlight_region="elbows"),
                CheckpointStatus(SetupCheckpoint.WRISTS_FOREARMS, 7, "WRISTS", False, 0.0, AlignmentState.RED, "Lower hands and hang forearms down naturally", highlight_region="wrists"),
                CheckpointStatus(SetupCheckpoint.STARTING_POSITION, 8, "EXTEND", False, 0.0, AlignmentState.RED, "Fully extend both arms to starting position", highlight_region="arms"),
            ]
            empty_regions = {
                "visibility": RegionalAlignment("visibility", "Visibility", 0.0, AlignmentState.RED, 1.0, True, False, "Step in front of camera", highlight_region="body"),
                "framing": RegionalAlignment("framing", "Framing", 0.0, AlignmentState.RED, 1.0, True, False, "Step back inside frame", highlight_region="frame"),
                "orientation": RegionalAlignment("orientation", "Orientation", 0.0, AlignmentState.RED, 1.0, True, False, "Face camera", highlight_region="orientation"),
                "torso": RegionalAlignment("torso", "Torso", 0.0, AlignmentState.RED, 0.0, True, False, "Straighten torso", highlight_region="torso"),
                "shoulders": RegionalAlignment("shoulders", "Shoulders", 0.0, AlignmentState.RED, 0.0, True, False, "Level shoulders", highlight_region="shoulders"),
                "left_elbow": RegionalAlignment("left_elbow", "Left Elbow", 0.0, AlignmentState.RED, 0.20, True, False, "Position left elbow", highlight_region="left_elbow"),
                "right_elbow": RegionalAlignment("right_elbow", "Right Elbow", 0.0, AlignmentState.RED, 0.20, True, False, "Position right elbow", highlight_region="right_elbow"),
                "left_wrist": RegionalAlignment("left_wrist", "Left Wrist", 0.0, AlignmentState.RED, 0.20, True, False, "Lower left hand", highlight_region="left_wrist"),
                "right_wrist": RegionalAlignment("right_wrist", "Right Wrist", 0.0, AlignmentState.RED, 0.20, True, False, "Lower right hand", highlight_region="right_wrist"),
                "extension": RegionalAlignment("extension", "Starting Extension", 0.0, AlignmentState.RED, 0.0, True, False, "Extend arms", highlight_region="arms"),
            }
            return AlignmentScores(
                current_checkpoint=SetupCheckpoint.PERSON_DETECTED,
                checkpoint_statuses=initial_statuses,
                regions=empty_regions,
                has_red_region=True,
                has_yellow_region=False,
                all_required_green=False,
                active_step_index=1,
                priority_message="Step in front of camera to begin setup",
                highlight_region="body",
                is_ready=False,
            )

        # -------------------------------------------------------------------------
        # Extract Key Landmarks
        # -------------------------------------------------------------------------
        l_sh = pose.get_landmark(11) or pose.get_landmark_by_name("LEFT_SHOULDER")
        r_sh = pose.get_landmark(12) or pose.get_landmark_by_name("RIGHT_SHOULDER")
        l_el = pose.get_landmark(13) or pose.get_landmark_by_name("LEFT_ELBOW")
        r_el = pose.get_landmark(14) or pose.get_landmark_by_name("RIGHT_ELBOW")
        l_wr = pose.get_landmark(15) or pose.get_landmark_by_name("LEFT_WRIST")
        r_wr = pose.get_landmark(16) or pose.get_landmark_by_name("RIGHT_WRIST")
        l_hip = pose.get_landmark(23) or pose.get_landmark_by_name("LEFT_HIP")
        r_hip = pose.get_landmark(24) or pose.get_landmark_by_name("RIGHT_HIP")

        def calc_dist(pt1: Tuple[float, float], pt2: Tuple[float, float]) -> float:
            return math.hypot(pt1[0] - pt2[0], pt1[1] - pt2[1])

        regions_dict: Dict[str, RegionalAlignment] = {}

        # -------------------------------------------------------------------------
        # 1. Region & Checkpoint 1: PERSON_DETECTED (Visibility)
        # -------------------------------------------------------------------------
        req_landmarks = [l_sh, r_sh, l_el, r_el, l_wr, r_wr, l_hip, r_hip]
        vis_count = sum(1 for lm in req_landmarks if (lm is not None and lm.visibility >= self.min_visibility))
        vis_score = vis_count / max(1, len(req_landmarks))

        if vis_score >= 0.85:
            vis_state = AlignmentState.GREEN
        elif vis_score >= 0.60:
            vis_state = AlignmentState.YELLOW
        else:
            vis_state = AlignmentState.RED

        cp1_passed = vis_state == AlignmentState.GREEN
        cp1_msg = "Person detected" if cp1_passed else "Step in front of camera — ensure upper body is visible"
        cp1 = CheckpointStatus(
            checkpoint=SetupCheckpoint.PERSON_DETECTED,
            step_number=1,
            name="PERSON",
            passed=cp1_passed,
            score=vis_score,
            state=vis_state,
            message=cp1_msg,
            highlight_region="body",
        )
        regions_dict["visibility"] = RegionalAlignment(
            region_id="visibility",
            name="Visibility",
            score=vis_score,
            state=vis_state,
            error_val=1.0 - vis_score,
            is_required=True,
            passed=cp1_passed,
            message=cp1_msg,
            highlight_region="body",
        )

        # -------------------------------------------------------------------------
        # 2. Region & Checkpoint 2: FRAMING
        # -------------------------------------------------------------------------
        key_lms = [lm for lm in req_landmarks if lm is not None]
        out_of_bounds_count = 0
        for lm in key_lms:
            if (
                lm.x < tol.min_frame_bound_x
                or lm.x > tol.max_frame_bound_x
                or lm.y < tol.min_frame_bound_y
                or lm.y > tol.max_frame_bound_y
            ):
                out_of_bounds_count += 1

        framing_score = max(0.0, 1.0 - (out_of_bounds_count * 0.40))
        if out_of_bounds_count == 0 and cp1_passed:
            framing_state = AlignmentState.GREEN
        elif out_of_bounds_count == 1:
            framing_state = AlignmentState.YELLOW
        else:
            framing_state = AlignmentState.RED

        cp2_passed = framing_state == AlignmentState.GREEN
        cp2_msg = "Framing OK" if cp2_passed else "Step back to center yourself inside frame"
        cp2 = CheckpointStatus(
            checkpoint=SetupCheckpoint.FRAMING,
            step_number=2,
            name="FRAME",
            passed=cp2_passed,
            score=framing_score,
            state=framing_state,
            message=cp2_msg,
            highlight_region="frame",
        )
        regions_dict["framing"] = RegionalAlignment(
            region_id="framing",
            name="Framing",
            score=framing_score,
            state=framing_state,
            error_val=float(out_of_bounds_count),
            is_required=True,
            passed=cp2_passed,
            message=cp2_msg,
            highlight_region="frame",
        )

        # -------------------------------------------------------------------------
        # 3. Region & Checkpoint 3: BODY_ORIENTATION (2D Front-Facing)
        # -------------------------------------------------------------------------
        orient_score = 0.0
        orient_state = AlignmentState.RED
        if l_sh and r_sh and l_hip and r_hip:
            sh_w = abs(l_sh.x - r_sh.x)
            hip_w = abs(l_hip.x - r_hip.x)
            mid_sh_x = (l_sh.x + r_sh.x) / 2.0
            mid_hip_x = (l_hip.x + r_hip.x) / 2.0
            lateral_offset = abs(mid_sh_x - mid_hip_x)

            ref_sh_w = reference.proportions.shoulder_width if reference.proportions else tol.min_absolute_shoulder_width
            width_ratio = min(1.0, sh_w / max(0.10, ref_sh_w))
            offset_penalty = max(0.0, 1.0 - (lateral_offset / tol.yellow_max_lateral_offset))
            orient_score = (width_ratio * 0.70) + (offset_penalty * 0.30)

            if (
                sh_w >= tol.min_absolute_shoulder_width
                and hip_w >= tol.min_absolute_hip_width
                and width_ratio >= tol.green_min_shoulder_width_ratio
                and lateral_offset <= tol.green_max_lateral_offset
            ):
                orient_state = AlignmentState.GREEN
            elif (
                sh_w >= tol.min_absolute_shoulder_width * 0.8
                and width_ratio >= tol.yellow_min_shoulder_width_ratio
                and lateral_offset <= tol.yellow_max_lateral_offset
            ):
                orient_state = AlignmentState.YELLOW
            else:
                orient_state = AlignmentState.RED

        cp3_passed = orient_state == AlignmentState.GREEN
        cp3_msg = "Orientation OK" if cp3_passed else "Face the camera directly"
        cp3 = CheckpointStatus(
            checkpoint=SetupCheckpoint.BODY_ORIENTATION,
            step_number=3,
            name="ORIENT",
            passed=cp3_passed,
            score=orient_score,
            state=orient_state,
            message=cp3_msg,
            highlight_region="orientation",
        )
        regions_dict["orientation"] = RegionalAlignment(
            region_id="orientation",
            name="Orientation",
            score=orient_score,
            state=orient_state,
            error_val=1.0 - orient_score,
            is_required=True,
            passed=cp3_passed,
            message=cp3_msg,
            highlight_region="orientation",
        )

        # -------------------------------------------------------------------------
        # 4. Region & Checkpoint 4: TORSO_POSTURE & STANDING AXIS
        # -------------------------------------------------------------------------
        # Primary signals:
        #  - Torso axis inclination (mid-hip -> mid-shoulder vector vs vertical)
        #  - Lateral center alignment (|mid_sh_x - mid_hip_x|)
        #  - Observed side torso tilt (metrics.torso)
        # Secondary supporting signal:
        #  - 2D torso-length / shoulder-width aspect ratio (supporting forward lean check)
        torso_angle = metrics.torso if (metrics and metrics.torso is not None) else 0.0
        torso_axis_deg = torso_angle
        torso_lat_offset = 0.0
        torso_aspect_ratio = 1.60

        if l_sh and r_sh and l_hip and r_hip:
            mid_sh_x = (l_sh.x + r_sh.x) / 2.0
            mid_sh_y = (l_sh.y + r_sh.y) / 2.0
            mid_hip_x = (l_hip.x + r_hip.x) / 2.0
            mid_hip_y = (l_hip.y + r_hip.y) / 2.0

            dx_t = abs(mid_sh_x - mid_hip_x)
            dy_t = mid_hip_y - mid_sh_y
            torso_lat_offset = dx_t

            if dy_t > 0.001:
                torso_axis_deg = math.degrees(math.atan2(dx_t, dy_t))
            else:
                torso_axis_deg = 45.0  # Inverted or extreme lean

            curr_sh_w = abs(l_sh.x - r_sh.x)
            curr_torso_l = math.hypot(dx_t, dy_t)
            if curr_sh_w > 0.05:
                torso_aspect_ratio = curr_torso_l / curr_sh_w

        primary_torso_tilt = max(torso_angle, torso_axis_deg)
        torso_score = max(0.0, min(1.0, 1.0 - (primary_torso_tilt / (2.0 * tol.yellow_max_torso_tilt_deg))))

        if (
            primary_torso_tilt <= tol.green_max_torso_tilt_deg
            and torso_lat_offset <= tol.green_max_torso_lateral_offset
        ):
            # Check secondary supporting signal for mild forward lean
            if torso_aspect_ratio < tol.min_torso_aspect_ratio:
                torso_state = AlignmentState.YELLOW
                cp4_msg = "Stand upright — avoid leaning forward"
            else:
                torso_state = AlignmentState.GREEN
                cp4_msg = "Torso upright"
        elif (
            primary_torso_tilt <= tol.yellow_max_torso_tilt_deg
            and torso_lat_offset <= tol.yellow_max_torso_lateral_offset
        ):
            # If multiple signals agree on severe forward lean (aspect ratio < 0.95 + elevated tilt) -> RED
            if torso_aspect_ratio < 0.95 and primary_torso_tilt > tol.green_max_torso_tilt_deg:
                torso_state = AlignmentState.RED
                cp4_msg = "Stand upright — do not lean forward"
            elif torso_aspect_ratio < tol.min_torso_aspect_ratio:
                torso_state = AlignmentState.YELLOW
                cp4_msg = "Stand upright — do not lean forward"
            elif torso_lat_offset > tol.green_max_torso_lateral_offset:
                torso_state = AlignmentState.YELLOW
                cp4_msg = "Align shoulders directly over hips"
            else:
                torso_state = AlignmentState.YELLOW
                cp4_msg = "Straighten your torso — stand upright"
        else:
            # Significant primary deviation or signal agreement -> RED
            torso_state = AlignmentState.RED
            if torso_aspect_ratio < 0.95:
                cp4_msg = "Stand upright — do not lean forward"
            elif torso_lat_offset > tol.yellow_max_torso_lateral_offset:
                cp4_msg = "Straighten posture — center shoulders over hips"
            else:
                cp4_msg = "Straighten your torso — stand upright"

        cp4_passed = torso_state == AlignmentState.GREEN
        cp4 = CheckpointStatus(
            checkpoint=SetupCheckpoint.TORSO_POSTURE,
            step_number=4,
            name="TORSO",
            passed=cp4_passed,
            score=torso_score,
            state=torso_state,
            message=cp4_msg,
            highlight_region="torso",
        )
        regions_dict["torso"] = RegionalAlignment(
            region_id="torso",
            name="Torso",
            score=torso_score,
            state=torso_state,
            error_val=primary_torso_tilt,
            is_required=True,
            passed=cp4_passed,
            message=cp4_msg,
            highlight_region="torso",
        )

        # -------------------------------------------------------------------------
        # 5. Region & Checkpoint 5: SHOULDERS
        # -------------------------------------------------------------------------
        sh_tilt_deg = 0.0
        sh_height_diff = 0.0
        if l_sh and r_sh:
            dy = abs(l_sh.y - r_sh.y)
            dx = max(0.05, abs(l_sh.x - r_sh.x))
            sh_tilt_deg = math.degrees(math.atan2(dy, dx))
            sh_height_diff = dy

        shoulders_score = max(0.0, min(1.0, 1.0 - (sh_tilt_deg / (2.0 * tol.yellow_max_shoulder_tilt_deg))))
        if (
            sh_tilt_deg <= tol.green_max_shoulder_tilt_deg
            and sh_height_diff <= tol.green_max_shoulder_height_diff
        ):
            shoulders_state = AlignmentState.GREEN
        elif (
            sh_tilt_deg <= tol.yellow_max_shoulder_tilt_deg
            and sh_height_diff <= tol.yellow_max_shoulder_height_diff
        ):
            shoulders_state = AlignmentState.YELLOW
        else:
            shoulders_state = AlignmentState.RED

        cp5_passed = shoulders_state == AlignmentState.GREEN
        cp5_msg = "Shoulders level" if cp5_passed else "Level your shoulders and relax"
        cp5 = CheckpointStatus(
            checkpoint=SetupCheckpoint.SHOULDERS,
            step_number=5,
            name="SHOULDERS",
            passed=cp5_passed,
            score=shoulders_score,
            state=shoulders_state,
            message=cp5_msg,
            highlight_region="shoulders",
        )
        regions_dict["shoulders"] = RegionalAlignment(
            region_id="shoulders",
            name="Shoulders",
            score=shoulders_score,
            state=shoulders_state,
            error_val=sh_tilt_deg,
            is_required=True,
            passed=cp5_passed,
            message=cp5_msg,
            highlight_region="shoulders",
        )

        # -------------------------------------------------------------------------
        # 6. Region & Checkpoint 6: ELBOWS (Left & Right Evaluated Separately)
        # -------------------------------------------------------------------------
        l_el_dist = calc_dist((l_el.x, l_el.y), reference.left_elbow) if l_el else 0.20
        r_el_dist = calc_dist((r_el.x, r_el.y), reference.right_elbow) if r_el else 0.20

        l_el_score = max(0.0, min(1.0, 1.0 - (l_el_dist / (2.0 * tol.yellow_max_elbow_dist))))
        r_el_score = max(0.0, min(1.0, 1.0 - (r_el_dist / (2.0 * tol.yellow_max_elbow_dist))))

        if l_el_dist <= tol.green_max_elbow_dist:
            l_el_state = AlignmentState.GREEN
        elif l_el_dist <= tol.yellow_max_elbow_dist:
            l_el_state = AlignmentState.YELLOW
        else:
            l_el_state = AlignmentState.RED

        if r_el_dist <= tol.green_max_elbow_dist:
            r_el_state = AlignmentState.GREEN
        elif r_el_dist <= tol.yellow_max_elbow_dist:
            r_el_state = AlignmentState.YELLOW
        else:
            r_el_state = AlignmentState.RED

        # Directional guidance
        l_arrow = ((l_el.x, l_el.y), reference.left_elbow) if (l_el and l_el_state != AlignmentState.GREEN) else None
        r_arrow = ((r_el.x, r_el.y), reference.right_elbow) if (r_el and r_el_state != AlignmentState.GREEN) else None

        l_el_msg = "Left elbow in position" if l_el_state == AlignmentState.GREEN else "Bring left elbow closer to side"
        r_el_msg = "Right elbow in position" if r_el_state == AlignmentState.GREEN else "Bring right elbow closer to side"

        regions_dict["left_elbow"] = RegionalAlignment(
            region_id="left_elbow",
            name="Left Elbow",
            score=l_el_score,
            state=l_el_state,
            error_val=l_el_dist,
            is_required=True,
            passed=(l_el_state == AlignmentState.GREEN),
            message=l_el_msg,
            priority_arrow=l_arrow,
            highlight_region="left_elbow",
        )
        regions_dict["right_elbow"] = RegionalAlignment(
            region_id="right_elbow",
            name="Right Elbow",
            score=r_el_score,
            state=r_el_state,
            error_val=r_el_dist,
            is_required=True,
            passed=(r_el_state == AlignmentState.GREEN),
            message=r_el_msg,
            priority_arrow=r_arrow,
            highlight_region="right_elbow",
        )

        elbow_score = (l_el_score + r_el_score) / 2.0
        cp6_passed = (l_el_state == AlignmentState.GREEN) and (r_el_state == AlignmentState.GREEN)
        if cp6_passed:
            cp6_state = AlignmentState.GREEN
            cp6_msg = "Elbows in position"
            cp6_arrow = None
            cp6_region = "elbows"
        else:
            cp6_state = AlignmentState.RED if (l_el_state == AlignmentState.RED or r_el_state == AlignmentState.RED) else AlignmentState.YELLOW
            if (l_el_score <= r_el_score and l_el is not None) or (r_el is None and l_el is not None):
                hint = []
                dx_raw = reference.left_elbow[0] - l_el.x
                dy = reference.left_elbow[1] - l_el.y
                if dx_raw > 0.03:
                    hint.append("left")
                elif dx_raw < -0.03:
                    hint.append("right")
                if dy > 0.03:
                    hint.append("down")
                elif dy < -0.03:
                    hint.append("up")
                dir_text = " and ".join(hint) if hint else "toward side"
                cp6_msg = f"Move left elbow slightly {dir_text}"
                cp6_arrow = l_arrow
                cp6_region = "left_elbow"
            elif r_el is not None:
                hint = []
                dx_raw = reference.right_elbow[0] - r_el.x
                dy = reference.right_elbow[1] - r_el.y
                if dx_raw > 0.03:
                    hint.append("left")
                elif dx_raw < -0.03:
                    hint.append("right")
                if dy > 0.03:
                    hint.append("down")
                elif dy < -0.03:
                    hint.append("up")
                dir_text = " and ".join(hint) if hint else "toward side"
                cp6_msg = f"Move right elbow slightly {dir_text}"
                cp6_arrow = r_arrow
                cp6_region = "right_elbow"
            else:
                cp6_msg = "Bring elbows by your sides"

        cp6 = CheckpointStatus(
            checkpoint=SetupCheckpoint.ELBOWS,
            step_number=6,
            name="ELBOWS",
            passed=cp6_passed,
            score=elbow_score,
            state=cp6_state,
            message=cp6_msg,
            priority_arrow=cp6_arrow,
            highlight_region=cp6_region,
        )

        # -------------------------------------------------------------------------
        # 7. Region & Checkpoint 7: WRISTS_FOREARMS (Left & Right Evaluated Separately)
        # -------------------------------------------------------------------------
        l_fa_angle_deg = 0.0
        r_fa_angle_deg = 0.0
        l_wr_score = 0.0
        r_wr_score = 0.0
        l_wr_state = AlignmentState.RED
        r_wr_state = AlignmentState.RED

        if l_el and l_wr and l_wr.visibility >= self.min_visibility:
            dx_l = abs(l_wr.x - l_el.x)
            dy_l = l_wr.y - l_el.y
            if dy_l > 0.0:
                l_fa_angle_deg = math.degrees(math.atan2(dx_l, dy_l))
                l_wr_score = max(0.0, 1.0 - (l_fa_angle_deg / (2.0 * tol.yellow_max_forearm_angle_deg)))
                if (
                    l_fa_angle_deg <= tol.green_max_forearm_angle_deg
                    and dy_l >= tol.green_min_wrist_below_elbow
                    and dx_l <= tol.green_max_wrist_horiz_offset
                ):
                    l_wr_state = AlignmentState.GREEN
                elif (
                    l_fa_angle_deg <= tol.yellow_max_forearm_angle_deg
                    and dy_l >= tol.yellow_min_wrist_below_elbow
                    and dx_l <= tol.yellow_max_wrist_horiz_offset
                ):
                    l_wr_state = AlignmentState.YELLOW
                else:
                    l_wr_state = AlignmentState.RED

        if r_el and r_wr and r_wr.visibility >= self.min_visibility:
            dx_r = abs(r_wr.x - r_el.x)
            dy_r = r_wr.y - r_el.y
            if dy_r > 0.0:
                r_fa_angle_deg = math.degrees(math.atan2(dx_r, dy_r))
                r_wr_score = max(0.0, 1.0 - (r_fa_angle_deg / (2.0 * tol.yellow_max_forearm_angle_deg)))
                if (
                    r_fa_angle_deg <= tol.green_max_forearm_angle_deg
                    and dy_r >= tol.green_min_wrist_below_elbow
                    and dx_r <= tol.green_max_wrist_horiz_offset
                ):
                    r_wr_state = AlignmentState.GREEN
                elif (
                    r_fa_angle_deg <= tol.yellow_max_forearm_angle_deg
                    and dy_r >= tol.yellow_min_wrist_below_elbow
                    and dx_r <= tol.yellow_max_wrist_horiz_offset
                ):
                    r_wr_state = AlignmentState.YELLOW
                else:
                    r_wr_state = AlignmentState.RED

        l_wr_arrow = ((l_wr.x, l_wr.y), reference.left_wrist) if (l_wr and l_wr_state != AlignmentState.GREEN) else None
        r_wr_arrow = ((r_wr.x, r_wr.y), reference.right_wrist) if (r_wr and r_wr_state != AlignmentState.GREEN) else None

        l_wr_msg = "Left wrist positioned" if l_wr_state == AlignmentState.GREEN else "Lower left hand down naturally by side"
        r_wr_msg = "Right wrist positioned" if r_wr_state == AlignmentState.GREEN else "Lower right hand down naturally by side"

        regions_dict["left_wrist"] = RegionalAlignment(
            region_id="left_wrist",
            name="Left Wrist",
            score=l_wr_score,
            state=l_wr_state,
            error_val=l_fa_angle_deg,
            is_required=True,
            passed=(l_wr_state == AlignmentState.GREEN),
            message=l_wr_msg,
            priority_arrow=l_wr_arrow,
            highlight_region="left_wrist",
        )
        regions_dict["right_wrist"] = RegionalAlignment(
            region_id="right_wrist",
            name="Right Wrist",
            score=r_wr_score,
            state=r_wr_state,
            error_val=r_fa_angle_deg,
            is_required=True,
            passed=(r_wr_state == AlignmentState.GREEN),
            message=r_wr_msg,
            priority_arrow=r_wr_arrow,
            highlight_region="right_wrist",
        )

        wrist_score = (l_wr_score + r_wr_score) / 2.0
        cp7_passed = (l_wr_state == AlignmentState.GREEN) and (r_wr_state == AlignmentState.GREEN)
        if cp7_passed:
            cp7_state = AlignmentState.GREEN
            cp7_msg = "Wrists & forearms positioned"
            cp7_arrow = None
            cp7_region = "wrists"
        else:
            cp7_state = AlignmentState.RED if (l_wr_state == AlignmentState.RED or r_wr_state == AlignmentState.RED) else AlignmentState.YELLOW
            if (l_wr_score <= r_wr_score and l_wr is not None) or (r_wr is None and l_wr is not None):
                hint = []
                dx_raw = reference.left_wrist[0] - l_wr.x
                dy_raw = reference.left_wrist[1] - l_wr.y
                if dx_raw > 0.03:
                    hint.append("left")
                elif dx_raw < -0.03:
                    hint.append("right")
                if dy_raw > 0.03:
                    hint.append("down")
                elif dy_raw < -0.03:
                    hint.append("up")
                dir_text = " and ".join(hint) if hint else "down by side"
                cp7_msg = f"Move left hand slightly {dir_text}"
                cp7_arrow = l_wr_arrow
                cp7_region = "left_wrist"
            elif r_wr is not None:
                hint = []
                dx_raw = reference.right_wrist[0] - r_wr.x
                dy_raw = reference.right_wrist[1] - r_wr.y
                if dx_raw > 0.03:
                    hint.append("left")
                elif dx_raw < -0.03:
                    hint.append("right")
                if dy_raw > 0.03:
                    hint.append("down")
                elif dy_raw < -0.03:
                    hint.append("up")
                dir_text = " and ".join(hint) if hint else "down by side"
                cp7_msg = f"Move right hand slightly {dir_text}"
                cp7_arrow = r_wr_arrow
                cp7_region = "right_wrist"
            else:
                cp7_msg = "Lower hands down naturally by sides"
                cp7_arrow = None
                cp7_region = "wrists"

        cp7 = CheckpointStatus(
            checkpoint=SetupCheckpoint.WRISTS_FOREARMS,
            step_number=7,
            name="WRISTS",
            passed=cp7_passed,
            score=wrist_score,
            state=cp7_state,
            message=cp7_msg,
            priority_arrow=cp7_arrow,
            highlight_region=cp7_region,
        )

        # -------------------------------------------------------------------------
        # 8. Region & Checkpoint 8: STARTING_POSITION (Extension)
        # -------------------------------------------------------------------------
        l_ext = metrics.left_elbow if (metrics and metrics.left_elbow is not None) else 150.0
        r_ext = metrics.right_elbow if (metrics and metrics.right_elbow is not None) else 150.0
        l_ua = metrics.left_upper_arm if (metrics and metrics.left_upper_arm is not None) else 0.0
        r_ua = metrics.right_upper_arm if (metrics and metrics.right_upper_arm is not None) else 0.0

        def score_ext(angle: float) -> float:
            if angle >= tol.green_min_extension_deg:
                return 1.0
            deficit = max(0.0, tol.green_min_extension_deg - angle)
            return max(0.0, min(1.0, 1.0 - (deficit / 40.0)))

        ext_score = (score_ext(l_ext) + score_ext(r_ext)) / 2.0
        min_ext = min(l_ext, r_ext)
        max_ua = max(l_ua, r_ua)

        if min_ext >= tol.green_min_extension_deg and max_ua <= tol.green_max_upper_arm_tilt_deg:
            ext_state = AlignmentState.GREEN
        elif min_ext >= tol.yellow_min_extension_deg and max_ua <= tol.yellow_max_upper_arm_tilt_deg:
            ext_state = AlignmentState.YELLOW
        else:
            ext_state = AlignmentState.RED

        cp8_passed = ext_state == AlignmentState.GREEN
        cp8_msg = "Starting position ready" if cp8_passed else "Fully extend both arms to starting position"
        cp8 = CheckpointStatus(
            checkpoint=SetupCheckpoint.STARTING_POSITION,
            step_number=8,
            name="EXTEND",
            passed=cp8_passed,
            score=ext_score,
            state=ext_state,
            message=cp8_msg,
            highlight_region="arms",
        )
        regions_dict["extension"] = RegionalAlignment(
            region_id="extension",
            name="Starting Extension",
            score=ext_score,
            state=ext_state,
            error_val=180.0 - min_ext,
            is_required=True,
            passed=cp8_passed,
            message=cp8_msg,
            highlight_region="arms",
        )

        # -------------------------------------------------------------------------
        # Strict Constraint Readiness Gate: All Required Regions Must Be GREEN
        # -------------------------------------------------------------------------
        all_checkpoints = [cp1, cp2, cp3, cp4, cp5, cp6, cp7, cp8]

        has_red = any(r.state == AlignmentState.RED for r in regions_dict.values() if r.is_required)
        has_yellow = any(r.state == AlignmentState.YELLOW for r in regions_dict.values() if r.is_required)
        all_required_green = all(r.state == AlignmentState.GREEN for r in regions_dict.values() if r.is_required)

        first_failing: Optional[CheckpointStatus] = None
        for cp in all_checkpoints:
            if not cp.passed:
                if first_failing is None:
                    first_failing = cp

        # Overall composite score
        overall_score = (
            (torso_score * tol.weight_posture)
            + (elbow_score * tol.weight_arm_position)
            + (wrist_score * tol.weight_wrist_position)
            + (ext_score * tol.weight_extension)
            + (orient_score * tol.weight_orientation)
            + (framing_score * tol.weight_framing)
            + (vis_score * tol.weight_visibility)
        )
        if not all_required_green:
            overall_score = min(0.78, overall_score)
            if has_red:
                overall_score = min(0.55, overall_score)
        else:
            overall_score = max(0.85, overall_score)
        overall_score = max(0.0, min(1.0, overall_score))

        # Determine active stage & instruction
        if all_required_green:
            active_step = 8
            curr_cp = SetupCheckpoint.HOLD_STEADY
            priority_message = "Hold position to begin!"
            priority_arrow = None
            highlight_region = "none"
            is_ready = True
        else:
            assert first_failing is not None
            active_step = first_failing.step_number
            curr_cp = first_failing.checkpoint
            priority_message = first_failing.message
            priority_arrow = first_failing.priority_arrow
            highlight_region = first_failing.highlight_region
            is_ready = False

        return AlignmentScores(
            overall=overall_score,
            posture=(torso_score * 0.65) + (shoulders_score * 0.35),
            arm_position=elbow_score,
            wrist_position=wrist_score,
            extension=ext_score,
            framing=framing_score,
            visibility=vis_score,
            orientation_score=orient_score,
            left_elbow_score=l_el_score,
            right_elbow_score=r_el_score,
            left_wrist_score=l_wr_score,
            right_wrist_score=r_wr_score,
            torso_score=torso_score,
            shoulders_score=shoulders_score,
            regions=regions_dict,
            has_red_region=has_red,
            has_yellow_region=has_yellow,
            all_required_green=all_required_green,
            current_checkpoint=curr_cp,
            checkpoint_statuses=all_checkpoints,
            active_step_index=active_step,
            total_steps=8,
            all_checkpoints_passed=all_required_green,
            priority_message=priority_message,
            priority_arrow=priority_arrow,
            highlight_region=highlight_region,
            is_ready=is_ready,
        )
