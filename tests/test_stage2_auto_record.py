"""Stage 2 verification test: Auto start/stop, rep boundaries, and metadata columns."""

import csv
import os
import shutil
import tempfile
import unittest

from src.exercise.config import CurlGripVariation, ExerciseConfig
from src.exercise.curl_state_machine import CurlThresholds
from src.exercise.curl_tracker import BicepCurlTracker
from src.geometry.metrics import SquatObservationMetrics
from src.recording.recorder import AngleRecorder
from src.session.models import SessionState
from src.session.session_manager import SessionManager
from tests.test_setup_checker import create_mock_pose


class TestStage2AutoRecordAndBoundaries(unittest.TestCase):
    """Test auto start/stop at SessionState boundaries and rep metadata columns."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.config = ExerciseConfig(
            selected_variation=CurlGripVariation.NEUTRAL,
            target_reps=2,
            thresholds=CurlThresholds(
                extension_angle=140.0,
                curling_angle=125.0,
                contraction_angle=50.0,
                uncurling_angle=65.0,
                min_rep_frames=2,
                min_contraction_frames=1,
                min_rep_duration_sec=0.0,
            ),
        )
        self.tracker = BicepCurlTracker(
            thresholds=self.config.thresholds,
            smoothing_alpha=1.0,  # Deterministic test mode
        )
        self.mgr = SessionManager(
            config=self.config,
            tracker=self.tracker,
            require_side_calibration=False,
        )
        self.aligned_pose = create_mock_pose()

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_auto_record_lifecycle_and_rep_boundaries(self):
        recorder = AngleRecorder(output_dir=self.test_dir)
        self.mgr.attach_recorder(recorder)

        # 1. Initially in SETUP/CONFIGURING, not recording
        self.assertFalse(recorder.is_recording)

        # 2. Enter ACTIVE set — recording must auto-start without manual input
        self.mgr.set_target_reps(2)
        self.mgr.start_active_set(timestamp_sec=1.0)
        self.assertEqual(self.mgr.state, SessionState.ACTIVE)
        self.assertTrue(recorder.is_recording, "Recording must auto-start upon ACTIVE transition")
        csv_path = recorder.current_filepath
        self.assertIsNotNone(csv_path)

        # 3. Execute Rep 1 (Angles: 155 -> 115 -> 40 -> 80 -> 150)
        t = 1.0
        frame_idx = 1
        rep1_angles = [155.0, 115.0, 40.0, 80.0, 150.0]
        for a in rep1_angles:
            m = SquatObservationMetrics(
                left_elbow=a,
                right_elbow=a,
                left_shoulder_pos=(0.4, 0.2),
                right_shoulder_pos=(0.6, 0.2),
            )
            self.mgr.update(self.aligned_pose, m, timestamp_sec=t, frame_idx=frame_idx)
            t += 0.1
            frame_idx += 1

        self.assertEqual(self.mgr.session.completed_reps, 1)

        # Rest between reps at extension (155 deg)
        for _ in range(2):
            m = SquatObservationMetrics(
                left_elbow=155.0,
                right_elbow=155.0,
                left_shoulder_pos=(0.4, 0.2),
                right_shoulder_pos=(0.6, 0.2),
            )
            self.mgr.update(self.aligned_pose, m, timestamp_sec=t, frame_idx=frame_idx)
            t += 0.1
            frame_idx += 1

        # 4. Execute Rep 2 (Angles: 155 -> 115 -> 40 -> 80 -> 150)
        rep2_angles = [155.0, 115.0, 40.0, 80.0, 150.0]
        for a in rep2_angles:
            m = SquatObservationMetrics(
                left_elbow=a,
                right_elbow=a,
                left_shoulder_pos=(0.4, 0.2),
                right_shoulder_pos=(0.6, 0.2),
            )
            self.mgr.update(self.aligned_pose, m, timestamp_sec=t, frame_idx=frame_idx)
            t += 0.1
            frame_idx += 1

        # 5. Target reps (2) reached -> State transitions to COMPLETE
        self.assertEqual(self.mgr.session.completed_reps, 2)
        self.assertEqual(self.mgr.state, SessionState.COMPLETE)

        # 6. Recording must auto-stop on COMPLETE without manual input
        self.assertFalse(recorder.is_recording, "Recording must auto-stop upon COMPLETE transition")

        # 7. Verify CSV contents & metadata columns
        with open(csv_path, mode="r", encoding="utf-8") as f:
            rows = list(csv.reader(f))

        header = rows[0]
        data_rows = rows[1:]

        expected_meta = ["exercise", "session_id", "arm_variation", "rep_number"]
        for col in expected_meta:
            self.assertIn(col, header, f"Expected metadata column missing: {col}")

        col_map = {name: i for i, name in enumerate(header)}

        # Verify exercise and session_id populated on every row
        for row in data_rows:
            self.assertEqual(row[col_map["exercise"]], "bicep_curl")
            self.assertEqual(row[col_map["session_id"]], self.mgr.session.session_id)
            self.assertEqual(row[col_map["arm_variation"]], "neutral")

        # Check rep_number segmentation:
        # Rep 1 active frames should have rep_number == "1"
        rep1_rows = [r for r in data_rows if r[col_map["rep_number"]] == "1"]
        self.assertGreater(len(rep1_rows), 0, "Rep 1 frames must have rep_number == 1")

        # Rest frames between reps should be blank
        blank_rows = [r for r in data_rows if r[col_map["rep_number"]] == ""]
        self.assertGreater(len(blank_rows), 0, "Rest frames between reps must have blank rep_number")

        # Rep 2 active frames should have rep_number == "2"
        rep2_rows = [r for r in data_rows if r[col_map["rep_number"]] == "2"]
        self.assertGreater(len(rep2_rows), 0, "Rep 2 frames must have rep_number == 2")

        # 8. Verify rep boundaries captured: 2 arms × 2 reps = 4 boundaries (or at least 2 unique rep_numbers)
        self.assertGreaterEqual(len(recorder.rep_boundaries), 2)

        rep1_boundaries = [b for b in recorder.rep_boundaries if b.rep_number == 1]
        self.assertGreater(len(rep1_boundaries), 0, "Expected rep boundary with rep_number=1")
        rep1_b = rep1_boundaries[0]
        self.assertEqual(rep1_b.rep_number, 1)
        self.assertLess(rep1_b.start_frame, rep1_b.end_frame)
        self.assertLess(rep1_b.start_time_sec, rep1_b.end_time_sec)

        rep2_boundaries = [b for b in recorder.rep_boundaries if b.rep_number == 2]
        self.assertGreater(len(rep2_boundaries), 0, "Expected rep boundary with rep_number=2")
        rep2_b = rep2_boundaries[0]
        self.assertEqual(rep2_b.rep_number, 2)
        self.assertLess(rep2_b.start_frame, rep2_b.end_frame)
        self.assertLess(rep2_b.start_time_sec, rep2_b.end_time_sec)

        # 9. Verify companion reps CSV file
        reps_csv_path = csv_path.replace(".csv", "_reps.csv")
        self.assertTrue(os.path.exists(reps_csv_path), "Companion reps CSV must exist")
        with open(reps_csv_path, mode="r", encoding="utf-8") as f:
            rep_file_rows = list(csv.reader(f))
        # Header + at least 2 boundary rows (may have up to 4: left+right per rep)
        self.assertGreaterEqual(len(rep_file_rows), 3)


if __name__ == "__main__":
    unittest.main()
