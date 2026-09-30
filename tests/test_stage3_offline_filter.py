"""Unit and integration tests for Stage 3: Offline high-accuracy pass and zero-phase Butterworth filtering.

Tests:
1. Synthetic noisy signal through Butterworth lowpass filter -> assert output RMS error
   vs. clean signal is meaningfully lower than raw signal's RMS error.
2. Zero phase distortion verification (forward-backward filtering preserves peak/valley alignment).
3. filter_csv() end-to-end -> generates a second _filtered.csv, preserves raw CSV untouched,
   copies all metadata columns verbatim, and reduces noise in angle columns.
4. Robust NaN handling and short series fallback.
5. AngleRecorder stop() auto-generates companion _filtered.csv.
6. CLI argument resolution: --video mode elevates model_complexity to 2 and
   min_detection/tracking confidence to 0.7, while live mode keeps defaults.
"""

import csv
import os
import shutil
import tempfile
import unittest
import numpy as np

from src.main import parse_args
from src.recording.filter import (
    DEFAULT_CUTOFF_HZ,
    DEFAULT_ORDER,
    DEFAULT_SAMPLE_RATE_HZ,
    apply_filter_to_series,
    design_butter_lowpass,
    filter_csv,
)
from src.recording.recorder import AngleRecorder
from src.geometry.metrics import SquatObservationMetrics


class TestStage3OfflineFilter(unittest.TestCase):
    """Test suite proving offline zero-phase Butterworth filtering and video-mode accuracy."""

    def setUp(self) -> None:
        self.test_dir = tempfile.mkdtemp()

    def tearDown(self) -> None:
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def _generate_synthetic_curl_signal(
        self,
        duration_sec: float = 5.0,
        sample_rate_hz: float = 60.0,
        rep_freq_hz: float = 0.5,
    ):
        """Generate clean curl angle oscillation + realistic high-frequency landmark jitter."""
        num_samples = int(duration_sec * sample_rate_hz)
        t = np.linspace(0.0, duration_sec, num_samples, endpoint=False)

        # Ground truth clean human curl movement: 0.5 Hz (2-sec rep), 45° to 135° elbow angle
        clean = 90.0 + 45.0 * np.sin(2.0 * np.pi * rep_freq_hz * t)

        # Injected high-frequency jitter (18 Hz and 24 Hz camera/landmark tremble)
        noise = 8.0 * np.sin(2.0 * np.pi * 18.0 * t) + 4.0 * np.cos(2.0 * np.pi * 24.0 * t)

        noisy = clean + noise
        return t, clean, noisy

    def test_butterworth_filter_reduces_rms_error(self) -> None:
        """Filter meaningfully reduces RMS error vs clean signal compared to raw noisy signal."""
        t, clean, noisy = self._generate_synthetic_curl_signal()

        rms_raw = float(np.sqrt(np.mean((noisy - clean) ** 2)))

        sos = design_butter_lowpass(
            cutoff_hz=DEFAULT_CUTOFF_HZ,
            sample_rate_hz=DEFAULT_SAMPLE_RATE_HZ,
            order=DEFAULT_ORDER,
        )
        filtered = apply_filter_to_series(noisy, sos)

        rms_filtered = float(np.sqrt(np.mean((filtered - clean) ** 2)))

        # Assert meaningful error reduction: filtered RMS error must be < 25% of raw RMS error (>75% noise removal)
        self.assertLess(
            rms_filtered,
            0.25 * rms_raw,
            f"Filtered RMS error ({rms_filtered:.4f}) should be < 25% of raw RMS error ({rms_raw:.4f})",
        )

        # Filtered signal must closely track clean signal (within 1.5° RMS error)
        self.assertLess(rms_filtered, 1.5)

    def test_zero_phase_lag(self) -> None:
        """Zero-phase forward-backward filtering introduces zero temporal lag at inflection points."""
        t, clean, noisy = self._generate_synthetic_curl_signal(duration_sec=4.0, rep_freq_hz=0.5)

        sos = design_butter_lowpass(cutoff_hz=6.0, sample_rate_hz=60.0, order=4)
        filtered = apply_filter_to_series(noisy, sos)

        # Locate first peak in clean signal vs filtered signal
        # Clean peak occurs at t = 0.5s -> index 30
        clean_peak_idx = int(np.argmax(clean[:60]))
        filtered_peak_idx = int(np.argmax(filtered[:60]))

        # With zero-phase filtering, peak index must align with <= 1 frame tolerance
        self.assertAlmostEqual(clean_peak_idx, filtered_peak_idx, delta=1)

    def test_filter_csv_end_to_end_creates_second_csv(self) -> None:
        """filter_csv produces a second _filtered.csv, leaves raw untouched, and preserves metadata."""
        raw_csv_path = os.path.join(self.test_dir, "test_session_angles.csv")
        t, clean, noisy = self._generate_synthetic_curl_signal(duration_sec=3.0)

        # Write raw CSV with full headers
        with open(raw_csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(AngleRecorder.CSV_HEADERS)
            for i in range(len(t)):
                writer.writerow([
                    f"{t[i]:.3f}",
                    str(i + 1),
                    "90.00",           # left_knee
                    "90.00",           # right_knee
                    "100.00",          # left_hip
                    "100.00",          # right_hip
                    "15.00",           # torso
                    f"{noisy[i]:.2f}", # left_elbow (noisy)
                    f"{noisy[i]:.2f}", # right_elbow (noisy)
                    "10.00",           # left_upper_arm
                    "10.00",           # right_upper_arm
                    "2.50",            # left_upper_arm_dev
                    "2.50",            # right_upper_arm_dev
                    "1.20",            # left_wrist_lateral_dev
                    "1.20",            # right_wrist_lateral_dev
                    "0.80",            # torso_dev
                    "1.10",            # shoulder_tilt
                    "0.40",            # left_shoulder_x
                    "0.30",            # left_shoulder_y
                    "0.60",            # right_shoulder_x
                    "0.30",            # right_shoulder_y
                    "bicep_curl",      # exercise
                    "session_test_99", # session_id
                    "supinated",       # arm_variation
                    "1",               # rep_number
                ])

        # Run offline filtering
        filtered_csv_path = filter_csv(raw_csv_path)

        # 1. Assert second CSV was created with _filtered suffix
        expected_filtered_path = os.path.join(self.test_dir, "test_session_angles_filtered.csv")
        self.assertEqual(filtered_csv_path, expected_filtered_path)
        self.assertTrue(os.path.isfile(filtered_csv_path))

        # 2. Assert raw CSV was not modified or overwritten
        with open(raw_csv_path, mode="r", encoding="utf-8") as rf:
            raw_rows = list(csv.reader(rf))
        with open(filtered_csv_path, mode="r", encoding="utf-8") as ff:
            filtered_rows = list(csv.reader(ff))

        self.assertEqual(len(raw_rows), len(filtered_rows))
        self.assertEqual(raw_rows[0], filtered_rows[0])  # Headers match

        # 3. Assert metadata and non-filtered columns are copied verbatim
        raw_header = raw_rows[0]
        meta_cols = ["timestamp_sec", "frame_index", "exercise", "session_id", "arm_variation", "rep_number"]
        for col_name in meta_cols:
            col_idx = raw_header.index(col_name)
            for r_row, f_row in zip(raw_rows[1:], filtered_rows[1:]):
                self.assertEqual(r_row[col_idx], f_row[col_idx])

        # 4. Assert angle columns in filtered CSV have lower RMS error vs clean
        elbow_col_idx = raw_header.index("left_elbow")
        raw_elbow = [float(r[elbow_col_idx]) for r in raw_rows[1:]]
        filt_elbow = [float(r[elbow_col_idx]) for r in filtered_rows[1:]]

        rms_raw = float(np.sqrt(np.mean((np.array(raw_elbow) - clean) ** 2)))
        rms_filt = float(np.sqrt(np.mean((np.array(filt_elbow) - clean) ** 2)))

        self.assertLess(rms_filt, 0.30 * rms_raw)

    def test_nan_handling_and_short_series(self) -> None:
        """Filter handles NaNs gracefully by preserving NaN positions, and handles short series."""
        sos = design_butter_lowpass(cutoff_hz=6.0, sample_rate_hz=60.0, order=4)

        # Series with fewer than minimum samples returns raw unchanged
        short_series = [10.0, 20.0, 30.0, None, 50.0]
        out_short = apply_filter_to_series(short_series, sos)
        self.assertEqual(len(out_short), len(short_series))
        self.assertTrue(np.isnan(out_short[3]))
        self.assertEqual(out_short[0], 10.0)

        # Longer series with missing frames (NaNs)
        _, clean, noisy = self._generate_synthetic_curl_signal(duration_sec=2.0)
        noisy_with_gaps = list(noisy)
        noisy_with_gaps[40:45] = [None] * 5  # 5-frame tracking loss

        filtered = apply_filter_to_series(noisy_with_gaps, sos)
        self.assertEqual(len(filtered), len(noisy_with_gaps))
        # Missing indices must remain NaN
        for idx in range(40, 45):
            self.assertTrue(np.isnan(filtered[idx]))
        # Non-missing indices must be valid floats
        self.assertFalse(np.isnan(filtered[39]))
        self.assertFalse(np.isnan(filtered[45]))

    def test_angle_recorder_stop_auto_generates_filtered_csv(self) -> None:
        """AngleRecorder.stop() automatically generates companion _filtered.csv."""
        recorder = AngleRecorder(output_dir=self.test_dir, auto_filter=True)
        raw_path = recorder.start()

        # Record 60 frames to exceed filter minimum sample requirement
        for i in range(60):
            m = SquatObservationMetrics(
                left_elbow=90.0 + float(i),
                right_elbow=90.0 + float(i),
                left_upper_arm=10.0,
                right_upper_arm=10.0,
            )
            recorder.record_frame(frame_idx=i + 1, timestamp_sec=i * 0.016, metrics=m)

        saved_path = recorder.stop()
        self.assertEqual(saved_path, raw_path)
        self.assertTrue(os.path.isfile(raw_path))

        # Filtered companion CSV must exist
        filtered_path = recorder.last_filtered_filepath
        self.assertIsNotNone(filtered_path)
        assert filtered_path is not None
        self.assertTrue(os.path.isfile(filtered_path))
        self.assertTrue(filtered_path.endswith("_filtered.csv"))

    def test_video_mode_high_accuracy_parameters(self) -> None:
        """Video mode elevates model_complexity to 2 and confidences to 0.7; live mode stays default."""
        # 1. Live mode defaults
        args_live = parse_args([])
        self.assertIsNone(args_live.video)
        self.assertEqual(args_live.model_complexity, 1)
        self.assertEqual(args_live.min_detection_confidence, 0.5)
        self.assertEqual(args_live.min_tracking_confidence, 0.5)

        # 2. Video mode automatically raises to high accuracy
        args_video = parse_args(["--video", "curl_sample.mp4"])
        self.assertEqual(args_video.video, "curl_sample.mp4")
        self.assertEqual(args_video.model_complexity, 2)
        self.assertEqual(args_video.min_detection_confidence, 0.7)
        self.assertEqual(args_video.min_tracking_confidence, 0.7)

        # 3. Explicit CLI overrides are respected
        args_override = parse_args([
            "--video", "curl_sample.mp4",
            "--model-complexity", "0",
            "--min-detection-confidence", "0.85",
            "--min-tracking-confidence", "0.65",
            "--filter-cutoff", "4.5",
        ])
        self.assertEqual(args_override.model_complexity, 0)
        self.assertEqual(args_override.min_detection_confidence, 0.85)
        self.assertEqual(args_override.min_tracking_confidence, 0.65)
        self.assertEqual(args_override.filter_cutoff, 4.5)


if __name__ == "__main__":
    unittest.main()
