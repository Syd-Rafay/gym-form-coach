"""Unit tests for the Geometry module."""

import math
import unittest

from src.geometry.angle import (
    calculate_angle_2d,
    calculate_angle_3d,
    calculate_angle_with_vertical,
)
from src.geometry.joint_angles import (
    calculate_joint_angle_from_landmarks,
    calculate_joint_angle_from_pose,
    extract_landmark_point,
    get_elbow_angle,
    get_hip_angle,
    get_knee_angle,
    get_torso_angle,
)
from src.pose.landmarks import Landmark, PoseResult


class TestAngle2D(unittest.TestCase):
    """Test 2D angle calculations with synthetic points and edge cases."""

    def test_90_degree_angles(self):
        # Cardinal axis 90 degrees
        angle = calculate_angle_2d((0.0, 1.0), (0.0, 0.0), (1.0, 0.0))
        self.assertIsNotNone(angle)
        self.assertAlmostEqual(angle, 90.0, places=4)

        # Reversed point order
        angle_rev = calculate_angle_2d((1.0, 0.0), (0.0, 0.0), (0.0, 1.0))
        self.assertIsNotNone(angle_rev)
        self.assertAlmostEqual(angle_rev, 90.0, places=4)

        # Translated origin
        angle_offset = calculate_angle_2d((10.0, 15.0), (10.0, 10.0), (15.0, 10.0))
        self.assertIsNotNone(angle_offset)
        self.assertAlmostEqual(angle_offset, 90.0, places=4)

    def test_180_degree_angles(self):
        # Straight line along Y-axis
        angle_y = calculate_angle_2d((0.0, 1.0), (0.0, 0.0), (0.0, -1.0))
        self.assertIsNotNone(angle_y)
        self.assertAlmostEqual(angle_y, 180.0, places=4)

        # Straight line along X-axis
        angle_x = calculate_angle_2d((-1.0, 0.0), (0.0, 0.0), (1.0, 0.0))
        self.assertIsNotNone(angle_x)
        self.assertAlmostEqual(angle_x, 180.0, places=4)

    def test_0_degree_angles(self):
        # Collinear overlapping rays in same direction
        angle_same = calculate_angle_2d((1.0, 0.0), (0.0, 0.0), (2.0, 0.0))
        self.assertIsNotNone(angle_same)
        self.assertAlmostEqual(angle_same, 0.0, places=4)

        angle_same_y = calculate_angle_2d((0.0, 2.0), (0.0, 0.0), (0.0, 5.0))
        self.assertIsNotNone(angle_same_y)
        self.assertAlmostEqual(angle_same_y, 0.0, places=4)

    def test_non_trivial_angles(self):
        # 45 degrees
        angle_45 = calculate_angle_2d((1.0, 1.0), (0.0, 0.0), (1.0, 0.0))
        self.assertIsNotNone(angle_45)
        self.assertAlmostEqual(angle_45, 45.0, places=4)

        # 135 degrees
        angle_135 = calculate_angle_2d((-1.0, 1.0), (0.0, 0.0), (1.0, 0.0))
        self.assertIsNotNone(angle_135)
        self.assertAlmostEqual(angle_135, 135.0, places=4)

        # 120 degrees
        angle_120 = calculate_angle_2d(
            (-0.5, math.sqrt(3) / 2.0), (0.0, 0.0), (1.0, 0.0)
        )
        self.assertIsNotNone(angle_120)
        self.assertAlmostEqual(angle_120, 120.0, places=4)

    def test_coincident_points_and_zero_vectors(self):
        # A == B
        self.assertIsNone(calculate_angle_2d((0.0, 0.0), (0.0, 0.0), (1.0, 0.0)))
        # B == C
        self.assertIsNone(calculate_angle_2d((1.0, 0.0), (0.0, 0.0), (0.0, 0.0)))
        # A == B == C
        self.assertIsNone(calculate_angle_2d((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)))

    def test_invalid_and_missing_inputs(self):
        self.assertIsNone(calculate_angle_2d(None, (0.0, 0.0), (1.0, 0.0)))
        self.assertIsNone(calculate_angle_2d((0.0, 0.0), None, (1.0, 0.0)))
        self.assertIsNone(calculate_angle_2d((0.0, 0.0), (1.0, 0.0), None))
        self.assertIsNone(calculate_angle_2d("invalid", (0.0, 0.0), (1.0, 0.0)))
        self.assertIsNone(calculate_angle_2d((1.0,), (0.0, 0.0), (1.0, 0.0)))


class TestAngle3D(unittest.TestCase):
    """Test depth-aware joint-angle calculations."""

    def test_depth_axis_right_angle(self):
        angle = calculate_angle_3d(
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
        )
        self.assertIsNotNone(angle)
        self.assertAlmostEqual(angle, 90.0, places=4)

    def test_coincident_points_are_invalid(self):
        self.assertIsNone(
            calculate_angle_3d((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
        )


class TestAngleWithVertical(unittest.TestCase):
    """Test directional vector angles relative to vertical reference."""

    def test_vertical_angles(self):
        # Perfectly vertical upwards (0.0 degrees)
        angle_up = calculate_angle_with_vertical((0.5, 0.8), (0.5, 0.3))
        self.assertIsNotNone(angle_up)
        self.assertAlmostEqual(angle_up, 0.0, places=4)

        # Perfectly horizontal (90.0 degrees)
        angle_right = calculate_angle_with_vertical((0.5, 0.5), (0.9, 0.5))
        self.assertIsNotNone(angle_right)
        self.assertAlmostEqual(angle_right, 90.0, places=4)

        # 45 degree tilt
        angle_tilt = calculate_angle_with_vertical((0.5, 0.5), (0.8, 0.2))
        self.assertIsNotNone(angle_tilt)
        self.assertAlmostEqual(angle_tilt, 45.0, places=4)

        # Directly downwards (180.0 degrees from upward vertical)
        angle_down = calculate_angle_with_vertical((0.5, 0.3), (0.5, 0.8))
        self.assertIsNotNone(angle_down)
        self.assertAlmostEqual(angle_down, 180.0, places=4)

    def test_vertical_edge_cases(self):
        self.assertIsNone(calculate_angle_with_vertical(None, (0.5, 0.5)))
        self.assertIsNone(calculate_angle_with_vertical((0.5, 0.5), (0.5, 0.5)))
        self.assertIsNone(
            calculate_angle_with_vertical((0.0, 0.0), (1.0, 1.0), vertical_direction=(0.0, 0.0))
        )


class TestJointAnglesIntegration(unittest.TestCase):
    """Test Landmark and PoseResult angle extraction helpers."""

    def test_extract_landmark_point(self):
        lm_valid = Landmark(id=0, name="NOSE", x=0.5, y=0.2, visibility=0.9)
        lm_low_vis = Landmark(id=1, name="LEFT_EYE", x=0.5, y=0.2, visibility=0.3)

        self.assertEqual(extract_landmark_point(lm_valid, min_visibility=0.5), (0.5, 0.2))
        self.assertIsNone(extract_landmark_point(lm_low_vis, min_visibility=0.5))
        self.assertIsNone(extract_landmark_point(None))

    def test_calculate_joint_angle_from_landmarks(self):
        lm_a = Landmark(id=11, name="LEFT_SHOULDER", x=0.5, y=0.2, visibility=0.9)
        lm_b = Landmark(id=23, name="LEFT_HIP", x=0.5, y=0.5, visibility=0.85)
        lm_c = Landmark(id=25, name="LEFT_KNEE", x=0.5, y=0.8, visibility=0.95)

        # Straight vertical line -> 180 degrees
        angle = calculate_joint_angle_from_landmarks(lm_a, lm_b, lm_c)
        self.assertIsNotNone(angle)
        self.assertAlmostEqual(angle, 180.0, places=4)

        # Low visibility threshold check
        lm_c_low = Landmark(id=25, name="LEFT_KNEE", x=0.5, y=0.8, visibility=0.2)
        self.assertIsNone(
            calculate_joint_angle_from_landmarks(lm_a, lm_b, lm_c_low, min_visibility=0.5)
        )

    def test_elbow_prefers_world_landmarks_and_falls_back_to_image_landmarks(self):
        image_landmarks = [
            Landmark(id=i, name=f"LM_{i}", x=0.0, y=0.0, visibility=1.0)
            for i in range(33)
        ]
        image_landmarks[11] = Landmark(11, "LEFT_SHOULDER", 0.5, 0.2)
        image_landmarks[13] = Landmark(13, "LEFT_ELBOW", 0.5, 0.5)
        image_landmarks[15] = Landmark(15, "LEFT_WRIST", 0.8, 0.5)

        world_landmarks = [
            Landmark(id=i, name=f"LM_{i}", x=0.0, y=0.0, z=0.0, visibility=1.0)
            for i in range(33)
        ]
        world_landmarks[11] = Landmark(11, "LEFT_SHOULDER", 0.0, -1.0, 0.0)
        world_landmarks[13] = Landmark(13, "LEFT_ELBOW", 0.0, 0.0, 0.0)
        world_landmarks[15] = Landmark(15, "LEFT_WRIST", 0.0, 0.0, 1.0)

        with_world = PoseResult(True, image_landmarks, world_landmarks)
        without_world = PoseResult(True, image_landmarks)
        self.assertAlmostEqual(get_elbow_angle(with_world, "left"), 90.0, places=4)
        self.assertAlmostEqual(get_elbow_angle(without_world, "left"), 90.0, places=4)

    def test_synthetic_knee_and_hip_angles(self):
        # Create a synthetic 33-landmark pose container
        landmarks = [
            Landmark(id=i, name=f"LM_{i}", x=0.0, y=0.0, visibility=1.0)
            for i in range(33)
        ]

        # Construct a 90-degree bent left knee:
        # Left Hip (23) at (0.5, 0.4)
        # Left Knee (25) at (0.5, 0.6)  [Vertex]
        # Left Ankle (27) at (0.3, 0.6)
        landmarks[23] = Landmark(id=23, name="LEFT_HIP", x=0.5, y=0.4, visibility=0.9)
        landmarks[25] = Landmark(id=25, name="LEFT_KNEE", x=0.5, y=0.6, visibility=0.9)
        landmarks[27] = Landmark(id=27, name="LEFT_ANKLE", x=0.3, y=0.6, visibility=0.9)

        # Left Shoulder (11) at (0.5, 0.2)
        landmarks[11] = Landmark(id=11, name="LEFT_SHOULDER", x=0.5, y=0.2, visibility=0.9)

        pose = PoseResult(has_pose=True, landmarks=landmarks)

        # Knee angle (Hip -> Knee -> Ankle) should be 90 degrees
        knee_angle = get_knee_angle(pose, side="left")
        self.assertIsNotNone(knee_angle)
        self.assertAlmostEqual(knee_angle, 90.0, places=4)

        # Hip angle (Shoulder -> Hip -> Knee):
        # Shoulder (0.5, 0.2) -> Hip (0.5, 0.4) -> Knee (0.5, 0.6) is straight (180 degrees)
        hip_angle = get_hip_angle(pose, side="left")
        self.assertIsNotNone(hip_angle)
        self.assertAlmostEqual(hip_angle, 180.0, places=4)

        # Torso angle (Hip -> Shoulder):
        # Vector from (0.5, 0.4) to (0.5, 0.2) is directly upward -> 0 degrees
        torso_angle = get_torso_angle(pose, side="left")
        self.assertIsNotNone(torso_angle)
        self.assertAlmostEqual(torso_angle, 0.0, places=4)

    def test_synthetic_elbow_angles(self):
        landmarks = [
            Landmark(id=i, name=f"LM_{i}", x=0.0, y=0.0, visibility=1.0)
            for i in range(33)
        ]

        # 90-degree curled Left Elbow:
        # Left Shoulder (11) at (0.5, 0.2)
        # Left Elbow (13)    at (0.5, 0.5) [Vertex]
        # Left Wrist (15)    at (0.3, 0.5)
        landmarks[11] = Landmark(id=11, name="LEFT_SHOULDER", x=0.5, y=0.2, visibility=0.95)
        landmarks[13] = Landmark(id=13, name="LEFT_ELBOW", x=0.5, y=0.5, visibility=0.95)
        landmarks[15] = Landmark(id=15, name="LEFT_WRIST", x=0.3, y=0.5, visibility=0.95)

        # 180-degree extended Right Elbow (straight arm):
        # Right Shoulder (12) at (0.7, 0.2)
        # Right Elbow (14)    at (0.7, 0.5) [Vertex]
        # Right Wrist (16)    at (0.7, 0.8)
        landmarks[12] = Landmark(id=12, name="RIGHT_SHOULDER", x=0.7, y=0.2, visibility=0.95)
        landmarks[14] = Landmark(id=14, name="RIGHT_ELBOW", x=0.7, y=0.5, visibility=0.95)
        landmarks[16] = Landmark(id=16, name="RIGHT_WRIST", x=0.7, y=0.8, visibility=0.95)

        pose = PoseResult(has_pose=True, landmarks=landmarks)

        left_elbow = get_elbow_angle(pose, side="left")
        self.assertIsNotNone(left_elbow)
        self.assertAlmostEqual(left_elbow, 90.0, places=4)

        right_elbow = get_elbow_angle(pose, side="right")
        self.assertIsNotNone(right_elbow)
        self.assertAlmostEqual(right_elbow, 180.0, places=4)

class TestDerivedBodyGeometry(unittest.TestCase):
    """Test single-source derived body geometry extraction."""

    def test_upright_body_geometry(self):
        from src.geometry.body_geometry import extract_body_geometry

        landmarks = [
            Landmark(id=i, name=f"LM_{i}", x=0.0, y=0.0, visibility=1.0)
            for i in range(33)
        ]
        # Shoulders at (0.38, 0.30) and (0.62, 0.30) -> width = 0.24, mid = (0.50, 0.30)
        landmarks[11] = Landmark(id=11, name="LEFT_SHOULDER", x=0.62, y=0.30, visibility=0.95)
        landmarks[12] = Landmark(id=12, name="RIGHT_SHOULDER", x=0.38, y=0.30, visibility=0.95)
        # Hips at (0.42, 0.70) and (0.58, 0.70) -> width = 0.16, mid = (0.50, 0.70)
        landmarks[23] = Landmark(id=23, name="LEFT_HIP", x=0.58, y=0.70, visibility=0.95)
        landmarks[24] = Landmark(id=24, name="RIGHT_HIP", x=0.42, y=0.70, visibility=0.95)
        # Nose at (0.50, 0.20)
        landmarks[0] = Landmark(id=0, name="NOSE", x=0.50, y=0.20, visibility=0.95)

        pose = PoseResult(has_pose=True, landmarks=landmarks)
        geom = extract_body_geometry(pose)

        self.assertTrue(geom.is_valid)
        self.assertTrue(geom.core_landmarks_visible)
        self.assertAlmostEqual(geom.center_x, 0.50, places=4)
        self.assertAlmostEqual(geom.center_y, 0.50, places=4)
        self.assertAlmostEqual(geom.shoulder_width, 0.24, places=4)
        self.assertAlmostEqual(geom.projected_shoulder_width, 0.24, places=4)
        self.assertAlmostEqual(geom.hip_width, 0.16, places=4)
        self.assertAlmostEqual(geom.projected_hip_width, 0.16, places=4)
        self.assertAlmostEqual(geom.torso_length, 0.40, places=4)
        self.assertAlmostEqual(geom.torso_axis_deg, 0.0, places=2)
        self.assertAlmostEqual(geom.torso_lateral_offset, 0.0, places=4)
        self.assertAlmostEqual(geom.torso_aspect_ratio, 0.40 / 0.24, places=4)

    def test_tilted_body_geometry(self):
        from src.geometry.body_geometry import extract_body_geometry

        landmarks = [
            Landmark(id=i, name=f"LM_{i}", x=0.0, y=0.0, visibility=1.0)
            for i in range(33)
        ]
        # Shoulders tilted to the right by dx=0.06: mid_sh = (0.56, 0.30)
        landmarks[11] = Landmark(id=11, name="LEFT_SHOULDER", x=0.68, y=0.30, visibility=0.95)
        landmarks[12] = Landmark(id=12, name="RIGHT_SHOULDER", x=0.44, y=0.30, visibility=0.95)
        # Hips at center: mid_hip = (0.50, 0.70)
        landmarks[23] = Landmark(id=23, name="LEFT_HIP", x=0.58, y=0.70, visibility=0.95)
        landmarks[24] = Landmark(id=24, name="RIGHT_HIP", x=0.42, y=0.70, visibility=0.95)

        pose = PoseResult(has_pose=True, landmarks=landmarks)
        geom = extract_body_geometry(pose)

        self.assertTrue(geom.is_valid)
        self.assertAlmostEqual(geom.torso_lateral_offset, 0.06, places=4)
        # atan2(0.06, 0.40) in degrees = ~8.53 deg
        expected_deg = math.degrees(math.atan2(0.06, 0.40))
        self.assertAlmostEqual(geom.torso_axis_deg, expected_deg, places=2)

    def test_missing_pose_or_landmarks(self):
        from src.geometry.body_geometry import extract_body_geometry

        no_pose = PoseResult(has_pose=False, landmarks=[])
        geom = extract_body_geometry(no_pose)
        self.assertFalse(geom.is_valid)
        self.assertFalse(geom.core_landmarks_visible)

        geom_none = extract_body_geometry(None)
        self.assertFalse(geom_none.is_valid)


if __name__ == "__main__":
    unittest.main()
