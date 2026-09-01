"""Evaluation and Adversarial Benchmark Harness for Viewpoint Disambiguation.

Tests the RobustViewpointClassifier and SidePostureChecker against:
- Front-facing with relaxed arms
- Front-facing with arms brought together
- Front-facing with wrists/palms brought together
- Oblique rotations (30 deg, 45 deg, 60 deg)
- True Left Profile and True Right Profile
- Walking away / toward camera and lateral movement
- Head turned toward camera while in profile
- Profile with separated arms / legs
- Landmark jitter and dropout

Outputs a comprehensive evaluation table and pass/fail summary.
"""

import math
import random
from typing import Dict, List, Optional, Tuple

from ..pose.landmarks import Landmark, PoseResult
from .side_calibration import (
    AlignmentState,
    ProfileOrientation,
    RobustViewpointClassifier,
    SidePostureChecker,
)


def create_synthetic_pose(
    body_angle_deg: float = 0.0,  # 0 = Front-facing, -90 = Left Profile, +90 = Right Profile, 180 = Back
    cx: float = 0.50,
    cy: float = 0.50,
    torso_l: float = 0.28,
    sh_w_full: float = 0.16,
    hip_w_full: float = 0.12,
    arms_together: bool = False,
    palms_together: bool = False,
    head_facing_angle_deg: Optional[float] = None,
    arm_sep_x: float = 0.0,
    leg_sep_x: float = 0.0,
    lower_body_visible: bool = True,
    jitter_magnitude: float = 0.0,
    drop_core_landmarks: bool = False,
    nose_visibility: Optional[float] = None,
    is_back_facing: bool = False,
    include_world_landmarks: bool = True,
) -> PoseResult:
    """Create synthetic PoseResult with specified 3D rotation, limb geometry, and noise."""
    rad = math.radians(body_angle_deg)
    head_rad = math.radians(head_facing_angle_deg if head_facing_angle_deg is not None else body_angle_deg)

    # Torso endpoints
    mid_sh_y = cy - torso_l * 0.5
    mid_hip_y = cy + torso_l * 0.5

    # Shoulders rotate around (cx, mid_sh_y)
    # At 0 deg (front): l_sh is left (cx - w/2), r_sh is right (cx + w/2)
    # At -90 deg (left profile): l_sh and r_sh project to cx
    # At 180 deg (back): l_sh is right (cx + w/2), r_sh is left (cx - w/2)
    proj_sh_w = sh_w_full * abs(math.cos(rad))
    proj_hip_w = hip_w_full * abs(math.cos(rad))

    is_back = is_back_facing or abs(body_angle_deg) >= 135.0

    if is_back and not abs(body_angle_deg) == 90.0:
        l_sh_x = cx + proj_sh_w / 2.0
        r_sh_x = cx - proj_sh_w / 2.0
        l_hip_x = cx + proj_hip_w / 2.0
        r_hip_x = cx - proj_hip_w / 2.0
    else:
        l_sh_x = cx - proj_sh_w / 2.0
        r_sh_x = cx + proj_sh_w / 2.0
        l_hip_x = cx - proj_hip_w / 2.0
        r_hip_x = cx + proj_hip_w / 2.0

    # Nose projects in direction of head facing angle
    # At 0 deg (front): nose is at cx
    # At -90 deg (left profile): nose is at cx - 0.075 * torso_l / 0.28
    nose_proj = math.sin(head_rad) * 0.075 * (torso_l / 0.28)
    nose_x = cx + nose_proj
    nose_y = mid_sh_y - 0.09 * (torso_l / 0.28)

    # Ears
    l_ear_x = cx - 0.03 * math.cos(head_rad)
    r_ear_x = cx + 0.03 * math.cos(head_rad)
    ear_y = nose_y - 0.01

    # Arms
    if palms_together:
        l_elb_x = cx - 0.02
        r_elb_x = cx + 0.02
        l_wri_x = cx - 0.005
        r_wri_x = cx + 0.005
    elif arms_together:
        l_elb_x = cx - 0.03
        r_elb_x = cx + 0.03
        l_wri_x = cx - 0.02
        r_wri_x = cx + 0.02
    else:
        l_elb_x = l_sh_x - 0.02 - (arm_sep_x / 2.0)
        r_elb_x = r_sh_x + 0.02 + (arm_sep_x / 2.0)
        l_wri_x = l_elb_x - 0.01 - (arm_sep_x / 2.0)
        r_wri_x = r_elb_x + 0.01 + (arm_sep_x / 2.0)

    elb_y = mid_sh_y + torso_l * 0.45
    wri_y = mid_sh_y + torso_l * 0.90

    # Legs
    knee_y = mid_hip_y + torso_l * 0.55
    ank_y = mid_hip_y + torso_l * 1.15
    l_knee_x = l_hip_x - (leg_sep_x / 2.0)
    r_knee_x = r_hip_x + (leg_sep_x / 2.0)
    l_ank_x = l_knee_x - (leg_sep_x / 2.0)
    r_ank_x = r_knee_x + (leg_sep_x / 2.0)

    # Default nose visibility
    if nose_visibility is not None:
        computed_nose_vis = nose_visibility
    elif is_back:
        computed_nose_vis = 0.10
    else:
        computed_nose_vis = 0.95

    # Landmarks dictionary
    lms = [
        Landmark(0, "NOSE", nose_x, nose_y, 0.0, computed_nose_vis),
        Landmark(7, "LEFT_EAR", l_ear_x, ear_y, 0.0, 0.90 if body_angle_deg <= 0 else 0.30),
        Landmark(8, "RIGHT_EAR", r_ear_x, ear_y, 0.0, 0.90 if body_angle_deg >= 0 else 0.30),
        Landmark(11, "LEFT_SHOULDER", l_sh_x, mid_sh_y, 0.0, 0.95),
        Landmark(12, "RIGHT_SHOULDER", r_sh_x, mid_sh_y, 0.0, 0.95),
        Landmark(13, "LEFT_ELBOW", l_elb_x, elb_y, 0.0, 0.90),
        Landmark(14, "RIGHT_ELBOW", r_elb_x, elb_y, 0.0, 0.90),
        Landmark(15, "LEFT_WRIST", l_wri_x, wri_y, 0.0, 0.90),
        Landmark(16, "RIGHT_WRIST", r_wri_x, wri_y, 0.0, 0.90),
        Landmark(23, "LEFT_HIP", l_hip_x, mid_hip_y, 0.0, 0.95),
        Landmark(24, "RIGHT_HIP", r_hip_x, mid_hip_y, 0.0, 0.95),
        Landmark(25, "LEFT_KNEE", l_knee_x, knee_y, 0.0, 0.90 if lower_body_visible else 0.10),
        Landmark(26, "RIGHT_KNEE", r_knee_x, knee_y, 0.0, 0.90 if lower_body_visible else 0.10),
        Landmark(27, "LEFT_ANKLE", l_ank_x, ank_y, 0.0, 0.90 if lower_body_visible else 0.10),
        Landmark(28, "RIGHT_ANKLE", r_ank_x, ank_y, 0.0, 0.90 if lower_body_visible else 0.10),
    ]

    if drop_core_landmarks:
        lms = [lm for lm in lms if lm.name not in ("LEFT_SHOULDER", "RIGHT_SHOULDER")]

    if jitter_magnitude > 0.0:
        lms = [
            Landmark(
                id=lm.id,
                name=lm.name,
                x=lm.x + random.uniform(-jitter_magnitude, jitter_magnitude),
                y=lm.y + random.uniform(-jitter_magnitude, jitter_magnitude),
                z=lm.z,
                visibility=lm.visibility,
            )
            for lm in lms
        ]

    # Generate 3D world landmarks
    world_lms = []
    if include_world_landmarks:
        w_nose_x = 0.12 * math.sin(head_rad)
        w_nose_z = -0.12 * math.cos(head_rad)
        w_l_sh_x = -0.20 * math.cos(rad)
        w_l_sh_z = -0.20 * math.sin(rad)
        w_r_sh_x = 0.20 * math.cos(rad)
        w_r_sh_z = 0.20 * math.sin(rad)

        world_lms = [
            Landmark(0, "NOSE", w_nose_x, -0.25, w_nose_z, computed_nose_vis),
            Landmark(11, "LEFT_SHOULDER", w_l_sh_x, -0.20, w_l_sh_z, 0.95),
            Landmark(12, "RIGHT_SHOULDER", w_r_sh_x, -0.20, w_r_sh_z, 0.95),
            Landmark(23, "LEFT_HIP", -0.14 * math.cos(rad), 0.0, -0.14 * math.sin(rad), 0.95),
            Landmark(24, "RIGHT_HIP", 0.14 * math.cos(rad), 0.0, 0.14 * math.sin(rad), 0.95),
        ]

    return PoseResult(has_pose=True, landmarks=lms, world_landmarks=world_lms)


def run_benchmark() -> Tuple[int, int, List[dict]]:
    """Execute complete viewpoint disambiguation benchmark."""
    scenarios = [
        {
            "name": "front_relaxed_arms",
            "description": "Front-facing with relaxed arms at side",
            "generator": lambda t: create_synthetic_pose(body_angle_deg=0.0),
            "expected_viewpoint": ProfileOrientation.FRONT,
            "expect_side_calib_ready": False,
        },
        {
            "name": "front_arms_together",
            "description": "Front-facing with elbows and arms brought together",
            "generator": lambda t: create_synthetic_pose(body_angle_deg=0.0, arms_together=True),
            "expected_viewpoint": ProfileOrientation.FRONT,
            "expect_side_calib_ready": False,
        },
        {
            "name": "front_palms_together",
            "description": "Front-facing with clasped palms/wrists together",
            "generator": lambda t: create_synthetic_pose(body_angle_deg=0.0, palms_together=True),
            "expected_viewpoint": ProfileOrientation.FRONT,
            "expect_side_calib_ready": False,
        },
        {
            "name": "oblique_30_deg_turn",
            "description": "Slight 30 deg rotation from camera",
            "generator": lambda t: create_synthetic_pose(body_angle_deg=-30.0),
            "expected_viewpoint": ProfileOrientation.OBLIQUE,
            "expect_side_calib_ready": False,
        },
        {
            "name": "oblique_45_deg_turn",
            "description": "Diagonal 45 deg intermediate turn",
            "generator": lambda t: create_synthetic_pose(body_angle_deg=-45.0),
            "expected_viewpoint": ProfileOrientation.OBLIQUE,
            "expect_side_calib_ready": False,
        },
        {
            "name": "oblique_60_deg_turn",
            "description": "Incomplete 60 deg rotation",
            "generator": lambda t: create_synthetic_pose(body_angle_deg=-60.0),
            "expected_viewpoint": ProfileOrientation.OBLIQUE,
            "expect_side_calib_ready": False,
        },
        {
            "name": "true_back_facing_upright",
            "description": "Broadside user facing away from camera (Back-Facing)",
            "generator": lambda t: create_synthetic_pose(body_angle_deg=180.0, is_back_facing=True, nose_visibility=0.10),
            "expected_viewpoint": ProfileOrientation.BACK,
            "expect_side_calib_ready": False,
        },
        {
            "name": "back_oblique_turn",
            "description": "Back-facing pose with partial 135 deg oblique rotation",
            "generator": lambda t: create_synthetic_pose(body_angle_deg=-135.0, is_back_facing=True, nose_visibility=0.10),
            "expected_viewpoint": ProfileOrientation.OBLIQUE,
            "expect_side_calib_ready": False,
        },
        {
            "name": "profile_occluded_nose",
            "description": "Profile pose with low-visibility/occluded nose",
            "generator": lambda t: create_synthetic_pose(body_angle_deg=-90.0, nose_visibility=0.15, include_world_landmarks=False),
            "expected_viewpoint": ProfileOrientation.UNKNOWN,
            "expect_side_calib_ready": False,
        },
        {
            "name": "true_left_profile_upright",
            "description": "Clean 90 deg Left Profile standing upright",
            "generator": lambda t: create_synthetic_pose(body_angle_deg=-90.0),
            "expected_viewpoint": ProfileOrientation.LEFT_PROFILE,
            "expect_side_calib_ready": True,
        },
        {
            "name": "true_right_profile_upright",
            "description": "Clean 90 deg Right Profile standing upright",
            "generator": lambda t: create_synthetic_pose(body_angle_deg=90.0),
            "expected_viewpoint": ProfileOrientation.RIGHT_PROFILE,
            "expect_side_calib_ready": True,
        },
        {
            "name": "profile_arms_separated",
            "description": "Profile with arms swung apart (posture Yellow)",
            "generator": lambda t: create_synthetic_pose(body_angle_deg=-90.0, arm_sep_x=0.18),
            "expected_viewpoint": ProfileOrientation.LEFT_PROFILE,
            "expect_side_calib_ready": False,  # Yellow prevents hold completion
        },
        {
            "name": "profile_legs_separated",
            "description": "Profile in wide stepped stance (posture Yellow)",
            "generator": lambda t: create_synthetic_pose(body_angle_deg=-90.0, leg_sep_x=0.16),
            "expected_viewpoint": ProfileOrientation.LEFT_PROFILE,
            "expect_side_calib_ready": False,
        },
        {
            "name": "profile_head_facing_camera",
            "description": "Torso turned sideways but head looking at camera",
            "generator": lambda t: create_synthetic_pose(body_angle_deg=-90.0, head_facing_angle_deg=0.0),
            "expected_viewpoint": ProfileOrientation.UNKNOWN,
            "expect_side_calib_ready": False,
        },
        {
            "name": "walking_away_in_profile",
            "description": "Profile while walking away from camera (scale shrinking)",
            "generator": lambda t: create_synthetic_pose(body_angle_deg=-90.0, torso_l=0.28 - (t * 0.07)),
            "expected_viewpoint": ProfileOrientation.LEFT_PROFILE,
            "expect_side_calib_ready": False,  # Stability tracker rejects motion
        },
        {
            "name": "walking_toward_in_profile",
            "description": "Profile while walking toward camera (scale expanding)",
            "generator": lambda t: create_synthetic_pose(body_angle_deg=-90.0, torso_l=0.28 + (t * 0.12)),
            "expected_viewpoint": ProfileOrientation.LEFT_PROFILE,
            "expect_side_calib_ready": False,
        },
        {
            "name": "lateral_movement_in_profile",
            "description": "Profile while stepping laterally across frame",
            "generator": lambda t: create_synthetic_pose(body_angle_deg=-90.0, cx=0.50 + (t * 0.60)),
            "expected_viewpoint": ProfileOrientation.LEFT_PROFILE,
            "expect_side_calib_ready": False,
        },
        {
            "name": "landmark_jitter_in_profile",
            "description": "Profile with small-magnitude per-frame noise",
            "generator": lambda t: create_synthetic_pose(body_angle_deg=-90.0, jitter_magnitude=0.002),
            "expected_viewpoint": ProfileOrientation.LEFT_PROFILE,
            "expect_side_calib_ready": True,
        },
        {
            "name": "partial_visibility_legs_occluded",
            "description": "Profile with knees/ankles cut off",
            "generator": lambda t: create_synthetic_pose(body_angle_deg=-90.0, lower_body_visible=False),
            "expected_viewpoint": ProfileOrientation.LEFT_PROFILE,
            "expect_side_calib_ready": False,
        },
    ]

    total_scenarios = len(scenarios)
    passed_scenarios = 0
    results = []

    for sc in scenarios:
        classifier = RobustViewpointClassifier()
        side_checker = SidePostureChecker()

        # Run 2.0 seconds at 30 fps (60 frames)
        dt = 1.0 / 30.0
        final_viewpoint = ProfileOrientation.AMBIGUOUS
        final_side_ready = False

        for f in range(60):
            t = f * dt
            pose = sc["generator"](t)
            vp = classifier.update(pose)
            fb = side_checker.check(pose, timestamp_sec=t)

            final_viewpoint = vp
            final_side_ready = fb.is_confirmed_ready

        # Evaluate correctness
        vp_match = final_viewpoint == sc["expected_viewpoint"]
        ready_match = final_side_ready == sc["expect_side_calib_ready"]
        passed = vp_match and ready_match

        if passed:
            passed_scenarios += 1

        results.append({
            "name": sc["name"],
            "description": sc["description"],
            "expected_vp": sc["expected_viewpoint"].value,
            "actual_vp": final_viewpoint.value,
            "expected_ready": sc["expect_side_calib_ready"],
            "actual_ready": final_side_ready,
            "passed": passed,
        })

    return passed_scenarios, total_scenarios, results


def print_report() -> None:
    """Print structured benchmark results."""
    passed, total, results = run_benchmark()
    accuracy = (passed / total) * 100.0

    print("=" * 78)
    print(" VIEWPOINT DISAMBIGUATION & ADVERSARIAL SIDE CALIBRATION BENCHMARK")
    print("=" * 78)
    print(f" Total Scenarios Tested:  {total}")
    print(f" Passed Scenarios:        {passed}")
    print(f" Failed Scenarios:        {total - passed}")
    print(f" Overall Accuracy:        {accuracy:.1f}%")
    print("-" * 78)
    print(f" {'Scenario Name':<32} | {'Exp VP':<10} | {'Act VP':<10} | {'Ready?':<6} | {'Status'}")
    print("-" * 78)

    for r in results:
        status = "[PASS]" if r["passed"] else "[FAIL]"
        ready_str = f"{r['actual_ready']}"
        print(f" {r['name']:<32} | {r['expected_vp']:<10} | {r['actual_vp']:<10} | {ready_str:<6} | {status}")

    print("=" * 78)


if __name__ == "__main__":
    print_report()
