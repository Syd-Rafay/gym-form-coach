"""Unit tests for the AngleRecorder CSV recording module."""

import csv
import os
import shutil
import tempfile
import unittest

from src.geometry.metrics import SquatObservationMetrics
from src.recording.recorder import AngleRecorder


class TestAngleRecorder(unittest.TestCase):
    """Test CSV file initialization, row recording, start/stop/toggle, and formatting."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_recorder_start_and_header(self):
        recorder = AngleRecorder(output_dir=self.test_dir)
        csv_path = recorder.start()

        self.assertTrue(recorder.is_recording)
        self.assertEqual(recorder.current_filepath, csv_path)
        self.assertTrue(os.path.exists(csv_path))

        saved_path = recorder.stop()
        self.assertFalse(recorder.is_recording)
        self.assertEqual(saved_path, csv_path)

        with open(csv_path, mode="r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            self.assertEqual(header, AngleRecorder.CSV_HEADERS)

    def test_record_frames_and_values(self):
        recorder = AngleRecorder(output_dir=self.test_dir)
        csv_path = recorder.start()

        # Frame 1: Full metrics
        m1 = SquatObservationMetrics(
            left_knee=92.456,
            right_knee=89.123,
            left_hip=100.5,
            right_hip=98.7,
            torso=14.2,
            left_elbow=45.678,
            right_elbow=175.432,
        )
        recorder.record_frame(frame_idx=1, timestamp_sec=0.033, metrics=m1)

        # Frame 2: Missing/None values
        m2 = SquatObservationMetrics(
            left_knee=None,
            right_knee=90.0,
            left_hip=None,
            right_hip=None,
            torso=None,
            left_elbow=None,
            right_elbow=85.0,
        )
        recorder.record_frame(frame_idx=2, timestamp_sec=0.066, metrics=m2)

        self.assertEqual(recorder.frames_recorded, 2)
        recorder.stop()

        with open(csv_path, mode="r", encoding="utf-8") as f:
            reader = list(csv.reader(f))
            self.assertEqual(len(reader), 3)  # Header + 2 rows

            row1 = reader[1]
            self.assertEqual(row1[0], "0.033")
            self.assertEqual(row1[1], "1")
            self.assertEqual(row1[2], "92.46")
            self.assertEqual(row1[3], "89.12")
            self.assertEqual(row1[4], "100.50")
            self.assertEqual(row1[5], "98.70")
            self.assertEqual(row1[6], "14.20")
            self.assertEqual(row1[7], "45.68")
            self.assertEqual(row1[8], "175.43")

            row2 = reader[2]
            self.assertEqual(row2[0], "0.066")
            self.assertEqual(row2[1], "2")
            self.assertEqual(row2[2], "")  # None formatted as empty
            self.assertEqual(row2[3], "90.00")
            self.assertEqual(row2[4], "")
            self.assertEqual(row2[7], "")
            self.assertEqual(row2[8], "85.00")

    def test_toggle_recording(self):
        recorder = AngleRecorder(output_dir=self.test_dir)
        self.assertFalse(recorder.is_recording)

        # Toggle ON
        state, path = recorder.toggle()
        self.assertTrue(state)
        self.assertTrue(recorder.is_recording)
        self.assertTrue(os.path.exists(path))

        # Toggle OFF
        state, saved_path = recorder.toggle()
        self.assertFalse(state)
        self.assertFalse(recorder.is_recording)
        self.assertEqual(path, saved_path)

    def test_context_manager(self):
        custom_csv = os.path.join(self.test_dir, "custom.csv")
        with AngleRecorder() as rec:
            rec.start(filepath=custom_csv)
            self.assertTrue(rec.is_recording)
            rec.record_frame(1, 0.1, SquatObservationMetrics(left_knee=175.0))

        self.assertFalse(rec.is_recording)
        self.assertTrue(os.path.exists(custom_csv))


if __name__ == "__main__":
    unittest.main()
