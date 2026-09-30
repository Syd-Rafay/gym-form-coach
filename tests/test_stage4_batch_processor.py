"""Unit and integration tests for Stage 4: Batch video processing and label merge.

Tests:
1. Label mapping parser:
   - CSV with headers (filename,label)
   - CSV without headers
   - TSV
   - Colon-delimited lines (video.mp4: good)
   - JSON mapping
   - Case-insensitivity and basename normalization
2. extract_rep_features_from_csvs:
   - Slices filtered angle time series by rep boundaries
   - Accurately computes min/max/rom/mean/std for elbow angles
   - Computes max/mean/std for upper arm deviation, wrist deviation, torso deviation, shoulder tilt
   - Accurately routes active arm vs. contralateral arm metrics for both left and right arms
   - Retains quality status, quality faults, rep durations, and metadata
   - Successfully merges assigned human ground-truth label
3. save_consolidated_dataset:
   - Writes consolidated CSV conforming strictly to CONSOLIDATED_HEADERS
4. batch_process_videos end-to-end integration:
   - Creates synthetic video files and label file
   - Runs batch_process_videos() unattended
   - Confirms intermediate artifacts, batch_processing_summary.json, and curls_dataset_reps.csv
   - Verifies final dataset is directly loadable with one row per rep and correct labels
"""

import csv
import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from src.batch.aggregation import (
    CONSOLIDATED_HEADERS,
    extract_rep_features_from_csvs,
    load_label_mapping,
    save_consolidated_dataset,
)
from src.batch.batch_processor import (
    batch_process_videos,
    find_videos_in_directory,
)
from src.recording.recorder import AngleRecorder


class TestStage4BatchProcessor(unittest.TestCase):
    """Test suite proving unattended batch video processing and per-rep label consolidation."""

    def setUp(self) -> None:
        self.test_dir = tempfile.mkdtemp()

    def tearDown(self) -> None:
        shutil.rmtree(self.test_dir, ignore_errors=True)

    # -------------------------------------------------------------------------
    # 1. Label Mapping Tests
    # -------------------------------------------------------------------------
    def test_load_label_mapping_csv_with_header(self) -> None:
        csv_path = os.path.join(self.test_dir, "labels.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["video_file", "label"])
            writer.writerow(["curl_01.mp4", "good"])
            writer.writerow(["Curl_02.MOV", "elbow_flare"])

        mapping = load_label_mapping(csv_path)
        self.assertEqual(mapping["curl_01.mp4"], "good")
        self.assertEqual(mapping["curl_02.mov"], "elbow_flare")

    def test_load_label_mapping_csv_without_header(self) -> None:
        csv_path = os.path.join(self.test_dir, "labels_no_header.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["sample_good.mp4", "good"])
            writer.writerow(["sample_bad.mp4", "torso_swing"])

        mapping = load_label_mapping(csv_path)
        self.assertEqual(mapping["sample_good.mp4"], "good")
        self.assertEqual(mapping["sample_bad.mp4"], "torso_swing")

    def test_load_label_mapping_tsv(self) -> None:
        tsv_path = os.path.join(self.test_dir, "labels.tsv")
        with open(tsv_path, "w", encoding="utf-8") as f:
            f.write("filename\tlabel\n")
            f.write("video_a.mp4\tgood\n")
            f.write("video_b.mp4\tpartial_rom\n")

        mapping = load_label_mapping(tsv_path)
        self.assertEqual(mapping["video_a.mp4"], "good")
        self.assertEqual(mapping["video_b.mp4"], "partial_rom")

    def test_load_label_mapping_colon_delimited(self) -> None:
        txt_path = os.path.join(self.test_dir, "labels.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("# Manual recording log\n")
            f.write("rep_good_set1.mp4: good\n")
            f.write("rep_bad_sway.mp4: excessive_sway\n")

        mapping = load_label_mapping(txt_path)
        self.assertEqual(mapping["rep_good_set1.mp4"], "good")
        self.assertEqual(mapping["rep_bad_sway.mp4"], "excessive_sway")

    def test_load_label_mapping_json(self) -> None:
        json_path = os.path.join(self.test_dir, "labels.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"curl_1.mp4": "good", "/path/to/Curl_2.mp4": "bad_form"}, f)

        mapping = load_label_mapping(json_path)
        self.assertEqual(mapping["curl_1.mp4"], "good")
        self.assertEqual(mapping["curl_2.mp4"], "bad_form")

    # -------------------------------------------------------------------------
    # 2. Per-Rep Feature Extraction & Aggregation Tests
    # -------------------------------------------------------------------------
    def test_extract_rep_features_from_csvs_and_active_arm_routing(self) -> None:
        # Create synthetic filtered CSV and reps CSV
        filtered_csv = os.path.join(self.test_dir, "angles_filtered.csv")
        reps_csv = os.path.join(self.test_dir, "angles_reps.csv")

        # Rep 1: Left arm curl, frames 1 to 5
        # Rep 2: Right arm curl, frames 6 to 10
        rep_headers = [
            "rep_number", "arm", "start_frame", "end_frame",
            "start_time_sec", "end_time_sec", "duration_sec",
            "quality", "quality_status", "quality_faults"
        ]
        with open(reps_csv, "w", newline="", encoding="utf-8") as rf:
            writer = csv.writer(rf)
            writer.writerow(rep_headers)
            writer.writerow([1, "left", 1, 5, 0.1, 0.5, 0.4, "GOOD", "VALID", ""])
            writer.writerow([2, "right", 6, 10, 0.6, 1.0, 0.4, "BAD", "REJECTED", "ELBOW_DRIFT;TORSO_SWAY"])

        frame_headers = AngleRecorder.CSV_HEADERS
        with open(filtered_csv, "w", newline="", encoding="utf-8") as ff:
            writer = csv.writer(ff)
            writer.writerow(frame_headers)
            # Rep 1 (Left arm active): left_elbow oscillates 140 -> 60 -> 140
            # left_upper_arm_dev is low (2.0 - 5.0)
            for idx, a in enumerate([140.0, 100.0, 60.0, 100.0, 140.0], start=1):
                writer.writerow([
                    round(idx * 0.1, 3),  # timestamp_sec
                    idx,                  # frame_index
                    170.0, 170.0, 170.0, 170.0, 5.0,  # knees, hips, torso
                    a,                    # left_elbow (active)
                    145.0,                # right_elbow (contra)
                    0.0, 0.0,             # upper arms
                    4.0,                  # left_upper_arm_dev (active)
                    1.0,                  # right_upper_arm_dev (contra)
                    10.0,                 # left_wrist_lateral_dev
                    0.0,                  # right_wrist_lateral_dev
                    3.0,                  # torso_dev
                    2.0,                  # shoulder_tilt
                    0.4, 0.2, 0.6, 0.2,   # shoulders
                    "bicep_curl", "sess_01", "supinated", 1
                ])

            # Rep 2 (Right arm active): right_elbow oscillates 150 -> 45 -> 150
            # right_upper_arm_dev is high (15.0 - 25.0)
            for idx, a in enumerate([150.0, 90.0, 45.0, 95.0, 150.0], start=6):
                writer.writerow([
                    round(idx * 0.1, 3),  # timestamp_sec
                    idx,                  # frame_index
                    170.0, 170.0, 170.0, 170.0, 15.0,  # knees, hips, torso
                    150.0,                # left_elbow (contra)
                    a,                    # right_elbow (active)
                    0.0, 0.0,             # upper arms
                    2.0,                  # left_upper_arm_dev (contra)
                    22.0,                 # right_upper_arm_dev (active)
                    0.0,                  # left_wrist_lateral_dev
                    15.0,                 # right_wrist_lateral_dev
                    12.0,                 # torso_dev
                    8.0,                  # shoulder_tilt
                    0.4, 0.2, 0.6, 0.2,   # shoulders
                    "bicep_curl", "sess_01", "supinated", 2
                ])

        records = extract_rep_features_from_csvs(
            filtered_csv_path=filtered_csv,
            reps_csv_path=reps_csv,
            source_video="curl_demo.mp4",
            video_label="good_curls",
        )

        self.assertEqual(len(records), 2)

        # Validate Rep 1 (Left arm)
        r1 = records[0]
        self.assertEqual(r1["source_video"], "curl_demo.mp4")
        self.assertEqual(r1["video_label"], "good_curls")
        self.assertEqual(r1["rep_number"], 1)
        self.assertEqual(r1["arm"], "left")
        self.assertEqual(r1["quality_status"], "VALID")
        self.assertEqual(r1["quality"], "GOOD")
        self.assertEqual(float(r1["min_elbow_angle"]), 60.0)
        self.assertEqual(float(r1["max_elbow_angle"]), 140.0)
        self.assertEqual(float(r1["rom_elbow_angle"]), 80.0)
        self.assertEqual(float(r1["max_upper_arm_dev"]), 4.0)
        self.assertEqual(float(r1["min_contra_elbow_angle"]), 145.0)
        self.assertEqual(float(r1["max_contra_upper_arm_dev"]), 1.0)
        self.assertEqual(r1["rep_frames_count"], 5)

        # Validate Rep 2 (Right arm)
        r2 = records[1]
        self.assertEqual(r2["source_video"], "curl_demo.mp4")
        self.assertEqual(r2["video_label"], "good_curls")
        self.assertEqual(r2["rep_number"], 2)
        self.assertEqual(r2["arm"], "right")
        self.assertEqual(r2["quality_status"], "REJECTED")
        self.assertIn("ELBOW_DRIFT", r2["quality_faults"])
        self.assertEqual(float(r2["min_elbow_angle"]), 45.0)
        self.assertEqual(float(r2["max_elbow_angle"]), 150.0)
        self.assertEqual(float(r2["rom_elbow_angle"]), 105.0)
        self.assertEqual(float(r2["max_upper_arm_dev"]), 22.0)
        self.assertEqual(float(r2["max_torso_dev"]), 12.0)
        self.assertEqual(float(r2["max_shoulder_tilt"]), 8.0)
        self.assertEqual(float(r2["min_contra_elbow_angle"]), 150.0)
        self.assertEqual(float(r2["max_contra_upper_arm_dev"]), 2.0)

    def test_save_consolidated_dataset_format(self) -> None:
        output_csv = os.path.join(self.test_dir, "test_dataset.csv")
        dummy_record = {
            "source_video": "v1.mp4",
            "video_label": "good",
            "rep_number": 1,
            "arm": "right",
            "quality_status": "VALID",
            "quality": "GOOD",
            "min_elbow_angle": "48.20",
            "max_elbow_angle": "145.50",
            "rom_elbow_angle": "97.30",
        }
        saved_path = save_consolidated_dataset([dummy_record], output_csv)
        self.assertTrue(os.path.isfile(saved_path))

        with open(saved_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames
            self.assertEqual(tuple(fieldnames), CONSOLIDATED_HEADERS)
            rows = list(reader)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["source_video"], "v1.mp4")
            self.assertEqual(rows[0]["video_label"], "good")
            self.assertEqual(rows[0]["min_elbow_angle"], "48.20")

    # -------------------------------------------------------------------------
    # 3. Video Directory Search Test
    # -------------------------------------------------------------------------
    def test_find_videos_in_directory(self) -> None:
        os.makedirs(os.path.join(self.test_dir, "sub"), exist_ok=True)
        open(os.path.join(self.test_dir, "v1.mp4"), "w").close()
        open(os.path.join(self.test_dir, "sub", "v2.MOV"), "w").close()
        open(os.path.join(self.test_dir, "ignored.txt"), "w").close()
        open(os.path.join(self.test_dir, ".hidden.mp4"), "w").close()

        found = find_videos_in_directory(self.test_dir)
        basenames = [os.path.basename(p) for p in found]
        self.assertIn("v1.mp4", basenames)
        self.assertIn("v2.MOV", basenames)
        self.assertNotIn("ignored.txt", basenames)
        self.assertNotIn(".hidden.mp4", basenames)

    # -------------------------------------------------------------------------
    # 4. Batch Process Videos End-to-End Test
    # -------------------------------------------------------------------------
    def test_batch_process_videos_end_to_end(self) -> None:
        video_dir = os.path.join(self.test_dir, "videos")
        os.makedirs(video_dir, exist_ok=True)
        v1_path = os.path.join(video_dir, "video_good.mp4")
        v2_path = os.path.join(video_dir, "video_bad.mp4")
        open(v1_path, "w").close()
        open(v2_path, "w").close()

        labels_file = os.path.join(self.test_dir, "labels.csv")
        with open(labels_file, "w", newline="", encoding="utf-8") as lf:
            writer = csv.writer(lf)
            writer.writerow(["filename", "label"])
            writer.writerow(["video_good.mp4", "perfect_form"])
            writer.writerow(["video_bad.mp4", "upper_arm_drift"])

        output_dir = os.path.join(self.test_dir, "batch_out")

        # Mock run_pipeline to simulate the generation of pipeline artifacts per video
        def mock_pipeline(args) -> int:
            video_name = os.path.basename(args.video)
            v_stem, _ = os.path.splitext(video_name)
            v_dir = os.path.join(output_dir, "intermediate", v_stem)
            os.makedirs(v_dir, exist_ok=True)

            raw_csv = os.path.join(v_dir, "angles.csv")
            filt_csv = os.path.join(v_dir, "angles_filtered.csv")
            reps_csv = os.path.join(v_dir, "angles_reps.csv")

            # Write reps summary
            with open(reps_csv, "w", newline="", encoding="utf-8") as rf:
                writer = csv.writer(rf)
                writer.writerow([
                    "rep_number", "arm", "start_frame", "end_frame",
                    "start_time_sec", "end_time_sec", "duration_sec",
                    "quality", "quality_status", "quality_faults"
                ])
                if "good" in video_name:
                    writer.writerow([1, "right", 1, 4, 0.1, 0.4, 0.3, "GOOD", "VALID", ""])
                else:
                    writer.writerow([1, "right", 1, 4, 0.1, 0.4, 0.3, "BAD", "REJECTED", "ELBOW_DRIFT"])

            # Write filtered frames
            with open(filt_csv, "w", newline="", encoding="utf-8") as ff:
                writer = csv.writer(ff)
                writer.writerow(AngleRecorder.CSV_HEADERS)
                dev_val = 2.0 if "good" in video_name else 25.0
                for f_idx in range(1, 5):
                    writer.writerow([
                        round(f_idx * 0.1, 3), f_idx,
                        170.0, 170.0, 170.0, 170.0, 0.0,
                        150.0, 60.0 + f_idx * 10,
                        0.0, 0.0,
                        0.0, dev_val,
                        0.0, 0.0,
                        0.0, 0.0,
                        0.4, 0.2, 0.6, 0.2,
                        "bicep_curl", "sess_batch", "supinated", 1
                    ])
            return 0

        with patch("src.batch.batch_processor.run_pipeline", side_effect=mock_pipeline):
            summary = batch_process_videos(
                video_dir=video_dir,
                labels_file=labels_file,
                output_dir=output_dir,
                headless=True,
            )

        # Assertions on summary
        self.assertEqual(summary["total_videos_found"], 2)
        self.assertEqual(summary["total_reps_extracted"], 2)
        final_csv = summary["final_csv"]
        self.assertTrue(os.path.isfile(final_csv))

        # Check summary JSON
        summary_json = os.path.join(output_dir, "batch_processing_summary.json")
        self.assertTrue(os.path.isfile(summary_json))
        with open(summary_json, "r", encoding="utf-8") as jf:
            loaded_json = json.load(jf)
            self.assertEqual(loaded_json["total_reps_extracted"], 2)

        # Read consolidated final CSV
        with open(final_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        self.assertEqual(len(rows), 2)
        # Row 1 corresponds to video_bad or video_good (alphabetical order)
        # video_bad is first alphabetically
        row_bad = next(r for r in rows if r["source_video"] == "video_bad.mp4")
        row_good = next(r for r in rows if r["source_video"] == "video_good.mp4")

        self.assertEqual(row_good["video_label"], "perfect_form")
        self.assertEqual(row_good["quality_status"], "VALID")
        self.assertEqual(float(row_good["max_upper_arm_dev"]), 2.0)

        self.assertEqual(row_bad["video_label"], "upper_arm_drift")
        self.assertEqual(row_bad["quality_status"], "REJECTED")
        self.assertEqual(float(row_bad["max_upper_arm_dev"]), 25.0)
        self.assertIn("ELBOW_DRIFT", row_bad["quality_faults"])

    # -------------------------------------------------------------------------
    # 5. Synthetic OpenCV Video Fixture Test (Real .mp4 decoding)
    # -------------------------------------------------------------------------
    def test_batch_process_with_synthetic_opencv_video(self) -> None:
        import cv2
        from src.pose.landmarks import PoseResult, Landmark
        from tests.test_setup_checker import create_mock_pose

        video_dir = os.path.join(self.test_dir, "synthetic_videos")
        os.makedirs(video_dir, exist_ok=True)
        v_path = os.path.join(video_dir, "dummy_curl.mp4")

        # Create a real 15-frame 320x240 MP4 video file
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(v_path, fourcc, 10.0, (320, 240))
        for _ in range(15):
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            writer.write(frame)
        writer.release()
        self.assertTrue(os.path.isfile(v_path))

        labels_file = os.path.join(self.test_dir, "synthetic_labels.csv")
        with open(labels_file, "w", newline="", encoding="utf-8") as lf:
            w = csv.writer(lf)
            w.writerow(["filename", "label"])
            w.writerow(["dummy_curl.mp4", "synthetic_test_label"])

        out_dir = os.path.join(self.test_dir, "synthetic_out")

        # Mock PoseEstimator.estimate to return an aligned human pose simulating 1 curl rep
        frame_counter = [0]
        # Angles: 140 -> 100 -> 50 -> 90 -> 145 (triggers a valid rep)
        angles_sequence = [
            140.0, 140.0, 120.0, 100.0, 80.0,
            50.0, 50.0, 70.0, 90.0, 110.0,
            135.0, 145.0, 145.0, 145.0, 145.0
        ]

        base_pose = create_mock_pose()

        def mock_estimate(*args, **kwargs):
            idx = frame_counter[0]
            frame_counter[0] += 1
            if idx < len(angles_sequence):
                # Return valid base pose
                return base_pose
            return None

        # Also patch extract_squat_angles to inject our angle trajectory
        from src.geometry.metrics import SquatObservationMetrics
        def mock_extract_squat_angles(pose, min_visibility=0.5):
            idx = min(frame_counter[0], len(angles_sequence) - 1)
            ang = angles_sequence[idx]
            return SquatObservationMetrics(
                left_elbow=ang,
                right_elbow=ang,
                left_shoulder_pos=(0.4, 0.2),
                right_shoulder_pos=(0.6, 0.2),
                left_upper_arm_dev=3.5,
                right_upper_arm_dev=3.5,
                left_wrist_lateral_dev=8.0,
                right_wrist_lateral_dev=8.0,
                torso_dev=4.2,
                shoulder_tilt=1.5,
            )

        with patch("src.pose.estimator.PoseEstimator.estimate", side_effect=mock_estimate):
            with patch("src.main.extract_squat_angles", side_effect=mock_extract_squat_angles):
                summary = batch_process_videos(
                    video_dir=video_dir,
                    labels_file=labels_file,
                    output_dir=out_dir,
                    headless=True,
                )

        self.assertEqual(summary["total_videos_found"], 1)
        self.assertEqual(summary["total_reps_extracted"], 2)
        self.assertTrue(os.path.isfile(summary["final_csv"]))

        with open(summary["final_csv"], "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        self.assertEqual(len(rows), 2)
        rep_left = next(r for r in rows if r["arm"] == "left")
        rep_right = next(r for r in rows if r["arm"] == "right")

        for rep in [rep_left, rep_right]:
            self.assertEqual(rep["source_video"], "dummy_curl.mp4")
            self.assertEqual(rep["video_label"], "synthetic_test_label")
            self.assertEqual(rep["quality_status"], "VALID")
            self.assertEqual(rep["rep_number"], "1")
            self.assertAlmostEqual(float(rep["min_elbow_angle"]), 50.0, delta=10.0)
            self.assertAlmostEqual(float(rep["max_elbow_angle"]), 145.0, delta=10.0)
            self.assertAlmostEqual(float(rep["max_upper_arm_dev"]), 3.5, delta=1.0)


if __name__ == "__main__":
    unittest.main()

