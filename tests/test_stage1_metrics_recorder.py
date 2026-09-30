"""Stage 1 verification test: Widen metrics capture and CSV recording for curl analysis."""

import csv
import os
import shutil
import tempfile
import unittest

from src.geometry.metrics import SquatObservationMetrics, extract_squat_angles
from src.pose.landmarks import Landmark, PoseResult
from src.recording.recorder import AngleRecorder


class TestStage1MetricsRecorder(unittest.TestCase):
    """Verify widened metrics extraction and extended CSV columns."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def _create_synthetic_pose(self) -> PoseResult:
        landmarks = [
            Landmark(id=i, name=f"LM_{i}", x=0.5, y=0.5, visibility=1.0)
            for i in range(33)
        ]
        # Shoulders (slight tilt: dy = 0.02, dx = 0.20)
        landmarks[11] = Landmark(id=11, name="LEFT_SHOULDER", x=0.40, y=0.20, visibility=0.95)
        landmarks[12] = Landmark(id=12, name="RIGHT_SHOULDER", x=0.60, y=0.22, visibility=0.95)

        # Left arm: hanging down, elbow at (0.40, 0.40), wrist laterally displaced at (0.35, 0.40)
        landmarks[13] = Landmark(id=13, name="LEFT_ELBOW", x=0.40, y=0.40, visibility=0.95)
        landmarks[15] = Landmark(id=15, name="LEFT_WRIST", x=0.35, y=0.40, visibility=0.95)

        # Right arm: elbow at (0.62, 0.40), wrist at (0.70, 0.50)
        landmarks[14] = Landmark(id=14, name="RIGHT_ELBOW", x=0.62, y=0.40, visibility=0.95)
        landmarks[16] = Landmark(id=16, name="RIGHT_WRIST", x=0.70, y=0.50, visibility=0.95)

        # Hips: vertical torso alignment
        landmarks[23] = Landmark(id=23, name="LEFT_HIP", x=0.40, y=0.55, visibility=0.95)
        landmarks[24] = Landmark(id=24, name="RIGHT_HIP", x=0.60, y=0.55, visibility=0.95)

        # Knees & Ankles
        landmarks[25] = Landmark(id=25, name="LEFT_KNEE", x=0.40, y=0.75, visibility=0.95)
        landmarks[26] = Landmark(id=26, name="RIGHT_KNEE", x=0.60, y=0.75, visibility=0.95)
        landmarks[27] = Landmark(id=27, name="LEFT_ANKLE", x=0.40, y=0.95, visibility=0.95)
        landmarks[28] = Landmark(id=28, name="RIGHT_ANKLE", x=0.60, y=0.95, visibility=0.95)

        return PoseResult(has_pose=True, landmarks=landmarks)

    def test_widened_metrics_populated_and_recorded(self):
        pose = self._create_synthetic_pose()

        # 1. Extraction step
        metrics = extract_squat_angles(pose, min_visibility=0.5)

        # Check existing core signals
        self.assertIsNotNone(metrics.left_elbow)
        self.assertIsNotNone(metrics.right_elbow)
        self.assertIsNotNone(metrics.torso)

        # Check required Stage 1 raw fields
        self.assertIsNotNone(metrics.left_upper_arm, "left_upper_arm must be populated")
        self.assertIsNotNone(metrics.right_upper_arm, "right_upper_arm must be populated")
        self.assertIsNotNone(metrics.left_upper_arm_dev, "left_upper_arm_dev must be populated")
        self.assertIsNotNone(metrics.right_upper_arm_dev, "right_upper_arm_dev must be populated")
        self.assertIsNotNone(metrics.left_wrist_lateral_dev, "left_wrist_lateral_dev must be populated")
        self.assertIsNotNone(metrics.right_wrist_lateral_dev, "right_wrist_lateral_dev must be populated")
        self.assertIsNotNone(metrics.torso_dev, "torso_dev must be populated")
        self.assertIsNotNone(metrics.shoulder_tilt, "shoulder_tilt must be populated")

        # 2. Recording step
        recorder = AngleRecorder(output_dir=self.test_dir)
        csv_path = recorder.start()
        recorder.record_frame(frame_idx=1, timestamp_sec=0.033, metrics=metrics)
        recorder.stop()

        # 3. Verify CSV contents
        with open(csv_path, mode="r", encoding="utf-8") as f:
            reader = list(csv.reader(f))

        header = reader[0]
        row = reader[1]

        expected_new_headers = [
            "left_upper_arm",
            "right_upper_arm",
            "left_upper_arm_dev",
            "right_upper_arm_dev",
            "left_wrist_lateral_dev",
            "right_wrist_lateral_dev",
            "torso_dev",
            "shoulder_tilt",
            "left_shoulder_x",
            "left_shoulder_y",
            "right_shoulder_x",
            "right_shoulder_y",
        ]
        for col in expected_new_headers:
            self.assertIn(col, header, f"Missing expected column header: {col}")

        # Check values in row correspond to expected non-empty floats
        col_to_idx = {name: idx for idx, name in enumerate(header)}
        for col in expected_new_headers:
            val_str = row[col_to_idx[col]]
            self.assertNotEqual(val_str, "", f"Column {col} should not be empty")
            val_float = float(val_str)
            self.assertIsInstance(val_float, float)


if __name__ == "__main__":
    unittest.main()
