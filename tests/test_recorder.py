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

    def test_start_frame_uses_timestamp_not_stale_arm_dict(self):
        """Regression: start_frame for each arm's rep must correspond to THAT arm's
        RepResult.start_time, not a stale entry keyed only by rep_number integer.

        Previously, _rep_start_frames[rep_number] was shared across arms, so if
        right-arm rep 1 started first (frame 10), left-arm rep 1's lookup would
        return frame 10 instead of its own start frame (frame 80).

        The fix: start_frame is derived from find_frame_for_timestamp(rep.start_time),
        which looks up _frame_timestamp_map — correctly per-arm because each arm's
        RepResult carries its own arm-specific start_time timestamp.
        """
        recorder = AngleRecorder(output_dir=self.test_dir)
        recorder.start()

        # Simulate timeline: right arm starts rep 1 early (frames 10-50),
        # then left arm starts rep 1 later (frames 80-120).
        # Both carry rep_number=1, which was the collision scenario.

        m = SquatObservationMetrics()

        # Pre-rep frames (both arms at rest, rep_number=None)
        for fi in range(1, 10):
            recorder.record_frame(frame_idx=fi, timestamp_sec=fi * 0.033, metrics=m)

        # Right-arm rep 1: frames 10–50, timestamps 0.330–1.650s
        for fi in range(10, 51):
            recorder.record_frame(frame_idx=fi, timestamp_sec=fi * 0.033, metrics=m,
                                  rep_number=1)

        # Between-rep gap
        for fi in range(51, 80):
            recorder.record_frame(frame_idx=fi, timestamp_sec=fi * 0.033, metrics=m)

        # Left-arm rep 1: frames 80–120, timestamps 2.640–3.960s
        for fi in range(80, 121):
            recorder.record_frame(frame_idx=fi, timestamp_sec=fi * 0.033, metrics=m,
                                  rep_number=1)

        # Simulate right-arm rep 1 boundary call
        # RepResult.start_time = 0.330 (frame 10), end_time = 1.650 (frame 50)
        right_start_f = recorder.find_frame_for_timestamp(0.330)  # expect frame 10
        recorder.record_rep_boundary(
            rep_number=1,
            start_frame=right_start_f or 50,
            end_frame=50,
            start_time_sec=0.330,
            end_time_sec=1.650,
            duration_sec=1.320,
            arm="right",
        )

        # Simulate left-arm rep 1 boundary call
        # RepResult.start_time = 2.640 (frame 80), end_time = 3.960 (frame 120)
        left_start_f = recorder.find_frame_for_timestamp(2.640)   # expect frame 80
        recorder.record_rep_boundary(
            rep_number=1,
            start_frame=left_start_f or 120,
            end_frame=120,
            start_time_sec=2.640,
            end_time_sec=3.960,
            duration_sec=1.320,
            arm="left",
        )

        recorder.stop()

        # Verify: each arm's recorded start_frame matches its OWN start_time
        right_boundary = next(b for b in recorder.rep_boundaries if b.arm == "right")
        left_boundary  = next(b for b in recorder.rep_boundaries if b.arm == "left")

        self.assertEqual(right_boundary.start_frame, 10,
            f"right/rep1 start_frame should be 10 (ts=0.330s), got {right_boundary.start_frame}")
        self.assertEqual(left_boundary.start_frame, 80,
            f"left/rep1 start_frame should be 80 (ts=2.640s), got {left_boundary.start_frame}")

        # Also verify internal consistency: frame span must be compatible with duration
        # at 1/0.033 ≈ 30.3 fps. span/fps ≈ duration.
        fps = 1.0 / 0.033
        for b in [right_boundary, left_boundary]:
            span = b.end_frame - b.start_frame
            implied_dur = span / fps
            self.assertAlmostEqual(implied_dur, b.duration_sec, delta=0.15,
                msg=f"{b.arm}/rep{b.rep_number}: frame span {span} implies {implied_dur:.3f}s "
                    f"but duration_sec={b.duration_sec:.3f}s — internal contradiction")


if __name__ == "__main__":
    unittest.main()
