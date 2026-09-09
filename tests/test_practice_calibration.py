"""Unit and integration tests for practice rep calibration and post-rep feedback."""

import unittest
from unittest.mock import MagicMock
import numpy as np

from src.exercise.config import CurlGripVariation, ExerciseConfig
from src.exercise.curl_state_machine import CurlThresholds
from src.exercise.curl_tracker import BicepCurlTracker
from src.exercise.rep_result import RepResult
from src.geometry.metrics import SquatObservationMetrics
from src.session.models import PostRepFeedback, PracticeRepCalibration, SessionState
from src.session.session_manager import SessionManager
from src.setup.setup_checker import SetupChecker, SetupTargetLayout
from src.visualization.visualizer import PoseVisualizer
from tests.test_setup_checker import create_mock_pose


def make_rep(
    rep_number: int = 1,
    arm: str = "left",
    start_angle: float = 150.0,
    minimum_angle: float = 55.0,
    final_angle: float = 150.0,
    concentric_duration: float = 1.2,
    peak_duration: float = 0.5,
    eccentric_duration: float = 1.6,
    quality_faults: list = None,
    quality_status: str = "VALID",
    counted: bool = True,
) -> RepResult:
    """Helper to construct valid RepResult instances for testing."""
    if quality_faults is None:
        quality_faults = []
    tot_dur = concentric_duration + peak_duration + eccentric_duration
    rom = max(start_angle, final_angle) - minimum_angle
    return RepResult(
        rep_number=rep_number,
        arm=arm,
        start_time=1.0,
        end_time=1.0 + tot_dur,
        duration=tot_dur,
        start_angle=start_angle,
        minimum_angle=minimum_angle,
        final_angle=final_angle,
        range_of_motion=rom,
        full_rom_achieved=True,
        detected_faults=list(quality_faults),
        quality_status=quality_status,
        counted=counted,
        quality="GOOD" if len(quality_faults) == 0 else "BAD",
        quality_faults=list(quality_faults),
        concentric_duration=concentric_duration,
        peak_duration=peak_duration,
        eccentric_duration=eccentric_duration,
        tempo_status="ON_PACE",
        tempo_advisories=[],
    )


class TestPracticeRepCalibration(unittest.TestCase):
    """Test calibration stage lifecycle, validation gates, escape hatches, and camera loss."""

    def setUp(self):
        self.config = ExerciseConfig(
            selected_variation=CurlGripVariation.SUPINATED,
            target_reps=5,
            thresholds=CurlThresholds(
                extension_angle=150.0,
                curling_angle=130.0,
                contraction_angle=50.0,
                uncurling_angle=70.0,
                min_rep_frames=2,
                min_contraction_frames=1,
                min_rep_duration_sec=0.0,
            ),
        )
        self.setup_checker = SetupChecker(
            layout=SetupTargetLayout(required_ready_frames=3),
            min_visibility=0.5,
        )
        self.tracker = BicepCurlTracker(
            thresholds=self.config.thresholds,
            smoothing_alpha=1.0,
        )
        self.mgr = SessionManager(
            config=self.config,
            setup_checker=self.setup_checker,
            tracker=self.tracker,
            require_side_calibration=False,
            require_practice_calibration=True,
            target_practice_reps=3,
            max_practice_attempts=8,
        )
        self.aligned_pose = create_mock_pose()
        self.extended_metrics = SquatObservationMetrics(
            left_elbow=155.0, right_elbow=155.0, torso=5.0
        )

    def _transition_to_ready(self):
        """Helper to advance session from SETUP into READY."""
        for t in [0.1, 0.2, 0.3]:
            self.mgr.update(self.aligned_pose, self.extended_metrics, timestamp_sec=t)
        self.assertEqual(self.mgr.state, SessionState.READY)

    def test_single_trigger_redirects_to_calibration_when_enabled(self):
        """Confirm curling movement in READY jumps to CALIBRATION (not ACTIVE) with no competing trigger."""
        self._transition_to_ready()

        # User starts curling (angle drops below curling_thresh)
        curling_metrics = SquatObservationMetrics(
            left_elbow=120.0, right_elbow=155.0, torso=5.0
        )
        self.mgr.update(self.aligned_pose, curling_metrics, timestamp_sec=0.4)

        # Must jump to CALIBRATION
        self.assertEqual(self.mgr.state, SessionState.CALIBRATION)
        self.assertIsNotNone(self.mgr.session.start_time)
        self.assertEqual(self.mgr.session.completed_reps, 0)

    def test_single_trigger_redirects_to_active_when_calibration_disabled(self):
        """When require_practice_calibration is False, the exact same trigger goes to ACTIVE."""
        mgr_no_calib = SessionManager(
            config=self.config,
            setup_checker=self.setup_checker,
            tracker=self.tracker,
            require_side_calibration=False,
            require_practice_calibration=False,
        )
        for t in [0.1, 0.2, 0.3]:
            mgr_no_calib.update(self.aligned_pose, self.extended_metrics, timestamp_sec=t)
        self.assertEqual(mgr_no_calib.state, SessionState.READY)

        curling_metrics = SquatObservationMetrics(
            left_elbow=120.0, right_elbow=155.0, torso=5.0
        )
        mgr_no_calib.update(self.aligned_pose, curling_metrics, timestamp_sec=0.4)
        self.assertEqual(mgr_no_calib.state, SessionState.ACTIVE)

    def test_single_trigger_redirects_to_active_when_already_calibrated(self):
        """After practice calibration is complete in set 1, subsequent sets go straight to ACTIVE."""
        self.mgr.practice_calibration = PracticeRepCalibration(calibrated=True)
        self._transition_to_ready()

        curling_metrics = SquatObservationMetrics(
            left_elbow=120.0, right_elbow=155.0, torso=5.0
        )
        self.mgr.update(self.aligned_pose, curling_metrics, timestamp_sec=0.4)
        self.assertEqual(self.mgr.state, SessionState.ACTIVE)

    def test_practice_rep_validation_rejects_faulty_reps(self):
        """Validate that faulty practice reps are caught and rejected."""
        # 1. Incomplete ROM (minimum angle > 100 deg)
        rep_shallow = make_rep(minimum_angle=108.0)
        is_valid, faults = self.mgr._validate_practice_rep(rep_shallow)
        self.assertFalse(is_valid)
        self.assertTrue(any("INCOMPLETE_ROM" in f for f in faults))

        # 2. Fast concentric (lifting < 0.5s)
        rep_fast_lift = make_rep(concentric_duration=0.3)
        is_valid, faults = self.mgr._validate_practice_rep(rep_fast_lift)
        self.assertFalse(is_valid)
        self.assertIn("LIFT_TOO_FAST", faults)

        # 3. Fast eccentric (descent < 0.5s)
        rep_fast_drop = make_rep(eccentric_duration=0.3)
        is_valid, faults = self.mgr._validate_practice_rep(rep_fast_drop)
        self.assertFalse(is_valid)
        self.assertIn("DESCENT_TOO_FAST", faults)

        # 4. Lack of peak hold pause (< 0.1s)
        rep_no_pause = make_rep(peak_duration=0.05)
        is_valid, faults = self.mgr._validate_practice_rep(rep_no_pause)
        self.assertFalse(is_valid)
        self.assertIn("NO_PEAK_HOLD", faults)

        # 5. Excessive elbow drift
        rep_drift = make_rep(quality_faults=["EXCESSIVE_ELBOW_DRIFT"])
        is_valid, faults = self.mgr._validate_practice_rep(rep_drift)
        self.assertFalse(is_valid)
        self.assertIn("EXCESSIVE_ELBOW_DRIFT", faults)

        # 6. Clean practice rep
        rep_clean = make_rep(minimum_angle=55.0, concentric_duration=1.2, peak_duration=0.4, eccentric_duration=1.5)
        is_valid, faults = self.mgr._validate_practice_rep(rep_clean)
        self.assertTrue(is_valid)
        self.assertEqual(faults, [])

    def test_practice_reps_averaging_and_transition_to_active(self):
        """Confirm 3 valid practice reps are averaged to set personal thresholds and transition to ACTIVE."""
        self.mgr.start_calibration_set(timestamp_sec=1.0)
        self.assertEqual(self.mgr.state, SessionState.CALIBRATION)

        reps = [
            make_rep(rep_number=1, start_angle=150.0, minimum_angle=56.0, final_angle=150.0,
                     concentric_duration=1.2, peak_duration=0.6, eccentric_duration=1.8),
            make_rep(rep_number=2, start_angle=152.0, minimum_angle=60.0, final_angle=152.0,
                     concentric_duration=1.4, peak_duration=0.7, eccentric_duration=2.0),
            make_rep(rep_number=3, start_angle=148.0, minimum_angle=52.0, final_angle=148.0,
                     concentric_duration=1.0, peak_duration=0.5, eccentric_duration=1.6),
        ]

        # Simulate rep completions in CALIBRATION
        for i, rep in enumerate(reps):
            is_valid, faults = self.mgr._validate_practice_rep(rep)
            self.assertTrue(is_valid)
            self.mgr._calibration_valid_reps.append(rep)
            if len(self.mgr._calibration_valid_reps) >= self.mgr.target_practice_reps:
                self.mgr._finalize_practice_calibration(timestamp_sec=10.0 + i)

        # Must have transitioned to ACTIVE
        self.assertEqual(self.mgr.state, SessionState.ACTIVE)
        self.assertIsNotNone(self.mgr.practice_calibration)
        self.assertTrue(self.mgr.practice_calibration.calibrated)
        self.assertFalse(self.mgr.practice_calibration.fallback_used)

        # Check threshold calculations:
        # mean_peak = (56 + 60 + 52) / 3 = 56.0
        # mean_ext = (150 + 152 + 148) / 3 = 150.0 -> max(130, 150 - 5) = 145.0
        # mean_con = (1.2 + 1.4 + 1.0) / 3 = 1.2
        # mean_peak_dur = (0.6 + 0.7 + 0.5) / 3 = 0.6
        # mean_ecc = (1.8 + 2.0 + 1.6) / 3 = 1.8
        calib_t = self.mgr.tracker.thresholds
        self.assertAlmostEqual(calib_t.contraction_angle, 56.0, places=1)
        self.assertAlmostEqual(calib_t.extension_angle, 145.0, places=1)
        self.assertAlmostEqual(calib_t.tempo_target.concentric_sec, 1.2, places=1)
        self.assertAlmostEqual(calib_t.tempo_target.peak_hold_sec, 0.6, places=1)
        self.assertAlmostEqual(calib_t.tempo_target.eccentric_sec, 1.8, places=1)

    def test_shallow_rom_user_calibration(self):
        """User with 94 deg peak bend is accepted and sets contraction_angle=94 deg."""
        self.mgr.start_calibration_set(timestamp_sec=1.0)

        shallow_reps = [
            make_rep(rep_number=1, start_angle=146.0, minimum_angle=94.0, final_angle=146.0,
                     concentric_duration=1.5, peak_duration=0.5, eccentric_duration=1.8),
            make_rep(rep_number=2, start_angle=144.0, minimum_angle=92.0, final_angle=144.0,
                     concentric_duration=1.4, peak_duration=0.4, eccentric_duration=1.7),
            make_rep(rep_number=3, start_angle=148.0, minimum_angle=96.0, final_angle=148.0,
                     concentric_duration=1.6, peak_duration=0.6, eccentric_duration=1.9),
        ]

        for rep in shallow_reps:
            is_valid, _ = self.mgr._validate_practice_rep(rep)
            self.assertTrue(is_valid, "94 deg bend should be accepted since <= 100 deg")
            self.mgr._calibration_valid_reps.append(rep)

        self.mgr._finalize_practice_calibration(timestamp_sec=15.0)
        self.assertEqual(self.mgr.state, SessionState.ACTIVE)
        # Mean peak is (94 + 92 + 96) / 3 = 94.0
        self.assertAlmostEqual(self.mgr.tracker.thresholds.contraction_angle, 94.0, places=1)

    def test_escape_hatch_max_attempts(self):
        """Confirm 8 failed attempts auto-transitions to ACTIVE with nominal default thresholds."""
        self.mgr.start_calibration_set(timestamp_sec=1.0)
        nominal_contraction = self.mgr._nominal_thresholds.contraction_angle

        # Feed 8 rejected reps (e.g. lifting too fast)
        bad_rep = make_rep(concentric_duration=0.2)

        for attempt in range(1, 9):
            self.mgr._practice_attempts += 1
            is_valid, faults = self.mgr._validate_practice_rep(bad_rep)
            self.assertFalse(is_valid)
            self.mgr._calibration_rejected_reps.append(bad_rep)
            if self.mgr._practice_attempts >= self.mgr.max_practice_attempts:
                self.mgr.skip_calibration(timestamp_sec=20.0)

        self.assertEqual(self.mgr.state, SessionState.ACTIVE)
        self.assertTrue(self.mgr.practice_calibration.calibrated)
        self.assertTrue(self.mgr.practice_calibration.fallback_used)
        self.assertEqual(self.mgr.tracker.thresholds.contraction_angle, nominal_contraction)

    def test_escape_hatch_manual_skip_key(self):
        """Confirm manual skip (SPACE/k key) transitions to ACTIVE with nominal thresholds."""
        self.mgr.start_calibration_set(timestamp_sec=1.0)
        self.assertEqual(self.mgr.state, SessionState.CALIBRATION)

        self.mgr.skip_calibration(timestamp_sec=2.5)

        self.assertEqual(self.mgr.state, SessionState.ACTIVE)
        self.assertTrue(self.mgr.practice_calibration.calibrated)
        self.assertTrue(self.mgr.practice_calibration.fallback_used)
        self.assertEqual(
            self.mgr.tracker.thresholds.contraction_angle,
            self.mgr._nominal_thresholds.contraction_angle,
        )

    def test_camera_loss_during_calibration_pauses_and_recovers_to_calibration(self):
        """Confirm leaving frame during CALIBRATION pauses to TEMPORARILY_INVALID and safely resumes CALIBRATION."""
        self.mgr.start_calibration_set(timestamp_sec=1.0)
        self.assertEqual(self.mgr.state, SessionState.CALIBRATION)

        # 1 valid rep already recorded
        good_rep = make_rep(minimum_angle=55.0)
        self.mgr._calibration_valid_reps.append(good_rep)

        # Simulate user stepping out of frame (hard invalid: pose is None)
        for i in range(self.mgr.invalid_frames_threshold):
            self.mgr.update(None, self.extended_metrics, timestamp_sec=2.0 + i * 0.1)

        # Must transition to TEMPORARILY_INVALID, saving _pre_invalid_state = CALIBRATION
        self.assertEqual(self.mgr.state, SessionState.TEMPORARILY_INVALID)
        self.assertEqual(self.mgr._pre_invalid_state, SessionState.CALIBRATION)

        # Half-rep discarded, but already accepted practice rep is preserved
        self.assertEqual(len(self.mgr._calibration_valid_reps), 1)

        # User steps back into frame, recovers
        for i in range(self.mgr.recovery_frames_required):
            self.mgr.update(self.aligned_pose, self.extended_metrics, timestamp_sec=4.0 + i * 0.1)

        # Must resume CALIBRATION (not ACTIVE!)
        self.assertEqual(self.mgr.state, SessionState.CALIBRATION)
        self.assertEqual(len(self.mgr._calibration_valid_reps), 1)

    def test_post_rep_feedback_creation_and_expiration(self):
        """Confirm post-rep feedback is generated and visualizer respects the 3-second fade duration."""
        visualizer = PoseVisualizer()
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        feedback = PostRepFeedback(
            rep_number=1,
            arm="left",
            quality="BAD",
            quality_faults=["EXCESSIVE_ELBOW_DRIFT", "FAST_ECCENTRIC"],
            completion_timestamp_sec=10.0,
            fade_duration_sec=3.0,
        )

        # At t=11.0s (age=1.0s <= 3.0s): drawn with full/solid alpha
        out_frame_active = dummy_frame.copy()
        visualizer.draw_post_rep_popup(out_frame_active, feedback, current_time_sec=11.0)
        # Verify drawing modified frame pixels
        self.assertFalse(np.array_equal(dummy_frame, out_frame_active))

        # At t=13.5s (age=3.5s > 3.0s): expired, popup does not draw
        out_frame_expired = dummy_frame.copy()
        visualizer.draw_post_rep_popup(out_frame_expired, feedback, current_time_sec=13.5)
        self.assertTrue(np.array_equal(dummy_frame, out_frame_expired))

    def test_video_mode_no_frame_skipping_loop(self):
        """Verify that main.py does not contain the wall-clock frame skipping loop."""
        import inspect
        import src.main as main_mod

        src_text = inspect.getsource(main_mod.run_pipeline)
        # The skipped frames loop was: while (frame_idx / camera.fps) < wall_elapsed:
        self.assertNotIn("while (frame_idx / camera.fps) < wall_elapsed", src_text)

    def test_small_rom_falls_back_to_nominal(self):
        """Confirm that users with very small measured ROM (< 20 deg) fall back to nominal defaults without crashing."""
        self.mgr.start_calibration_set(timestamp_sec=1.0)
        nominal_contraction = self.mgr._nominal_thresholds.contraction_angle

        # Reps with ROM = 110 - 95 = 15 deg (< MIN_CALIB_RANGE_DEG = 20 deg)
        small_rom_reps = [
            make_rep(rep_number=1, start_angle=110.0, minimum_angle=95.0, final_angle=110.0,
                     concentric_duration=1.2, peak_duration=0.5, eccentric_duration=1.5),
            make_rep(rep_number=2, start_angle=110.0, minimum_angle=95.0, final_angle=110.0,
                     concentric_duration=1.2, peak_duration=0.5, eccentric_duration=1.5),
            make_rep(rep_number=3, start_angle=110.0, minimum_angle=95.0, final_angle=110.0,
                     concentric_duration=1.2, peak_duration=0.5, eccentric_duration=1.5),
        ]

        for rep in small_rom_reps:
            is_valid, _ = self.mgr._validate_practice_rep(rep)
            self.assertTrue(is_valid, "Rep meets individual validity criteria")
            self.mgr._calibration_valid_reps.append(rep)

        # Finalize calibration
        self.mgr._finalize_practice_calibration(timestamp_sec=10.0)

        # Must have fallen back to nominal thresholds and transitioned to ACTIVE
        self.assertEqual(self.mgr.state, SessionState.ACTIVE)
        self.assertTrue(self.mgr.practice_calibration.calibrated)
        self.assertTrue(self.mgr.practice_calibration.fallback_used)
        self.assertEqual(self.mgr.tracker.thresholds.contraction_angle, nominal_contraction)

    def test_threshold_ordering_violation_falls_back_gracefully(self):
        """Confirm that if CurlThresholds raises ValueError (ordering violation), it falls back safely without crashing."""
        self.mgr.start_calibration_set(timestamp_sec=1.0)
        nominal_contraction = self.mgr._nominal_thresholds.contraction_angle

        valid_reps = [
            make_rep(rep_number=1, start_angle=150.0, minimum_angle=55.0, final_angle=150.0,
                     concentric_duration=1.2, peak_duration=0.5, eccentric_duration=1.5),
            make_rep(rep_number=2, start_angle=150.0, minimum_angle=55.0, final_angle=150.0,
                     concentric_duration=1.2, peak_duration=0.5, eccentric_duration=1.5),
            make_rep(rep_number=3, start_angle=150.0, minimum_angle=55.0, final_angle=150.0,
                     concentric_duration=1.2, peak_duration=0.5, eccentric_duration=1.5),
        ]
        self.mgr._calibration_valid_reps.extend(valid_reps)

        # Monkeypatch CurlThresholds to simulate an unexpected ordering violation
        from unittest.mock import patch
        with patch("src.exercise.curl_state_machine.CurlThresholds.__init__", side_effect=ValueError("Test ordering violation")):
            # Should not raise exception
            self.mgr._finalize_practice_calibration(timestamp_sec=10.0)

        # Must fall back to nominal and reach ACTIVE
        self.assertEqual(self.mgr.state, SessionState.ACTIVE)
        self.assertTrue(self.mgr.practice_calibration.calibrated)
        self.assertTrue(self.mgr.practice_calibration.fallback_used)
        self.assertEqual(self.mgr.tracker.thresholds.contraction_angle, nominal_contraction)


if __name__ == "__main__":
    unittest.main()
