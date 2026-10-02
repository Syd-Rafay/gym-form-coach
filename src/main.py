"""Entry point for the Gym Form Coach workout session experience.

Orchestrates:
Camera -> PoseEstimator -> Landmark representation -> Geometry Extraction
-> Setup/Calibration Guide -> Session Manager -> Repetition Tracking
-> PoseVisualizer -> CSV AngleRecorder.

Controls:
- '1' / '2' / '3' : Select Grip Variation (1: Supinated, 2: Neutral/Hammer, 3: Pronated/Reverse)
- '+' / '-'       : Increase / Decrease target repetition count
- SPACE           : Force start active set from READY/SETUP
- 's'             : Reset session and start a new set
- 'r'             : Start / Stop CSV recording of joint angles
- 'q' or ESC      : Quit application cleanly
"""

import argparse
import collections
import json
import os
import queue
import sys
import threading
import time
import traceback
from typing import Optional, List, Sequence
import cv2

# Ensure repository root is on sys.path if invoked directly
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.camera import Camera
from src.exercise import (
    BicepCurlTracker,
    CurlGripVariation,
    CurlThresholds,
    CurlTrackingResult,
    ExerciseConfig,
    TempoTarget,
)
from src.geometry import extract_squat_angles
from src.pose import PoseEstimator, PoseResult
from src.recording import AngleRecorder
from src.session import SessionManager, SessionState
from src.session.models import RepCountingMode
from src.setup import SetupChecker, SetupTargetLayout
from src.visualization import PoseVisualizer
from src.ml import LiveFormCoach, RepTier, RepEvaluation
import os
import joblib
import numpy as np
import pandas as pd


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for the workout session application."""
    parser = argparse.ArgumentParser(
        description="Gym Form Coach - Guided Exercise Session & Bicep Curl Counter"
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Path to video file to process instead of live webcam (default: None)",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Path to personal biomechanical profile JSON generated from ideal video analysis (default: data/ideal_curl_profile.json if present)",
    )
    parser.add_argument(
        "--camera-id",
        type=int,
        default=0,
        help="Webcam device index (default: 0)",
    )
    parser.add_argument(
        "--skip-side-calibration",
        action="store_true",
        help="Skip side profile calibration and start directly in front setup (default: False)",
    )
    parser.add_argument(
        "--direct-active",
        action="store_true",
        help="Immediately start in ACTIVE workout tracking mode without waiting for setup (default: False)",
    )
    parser.add_argument(
        "--playback-speed",
        type=float,
        default=1.0,
        help="Playback speed multiplier for video files (1.0 = real-time, 0 = max speed / no delay; default: 1.0)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Capture frame width (default: 1280)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Capture frame height (default: 720)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=60.0,
        help="Target capture frame rate for webcam (default: 60.0)",
    )
    parser.add_argument(
        "--variation",
        type=str,
        default="supinated",
        choices=["supinated", "neutral", "pronated", "hammer", "reverse"],
        help="Bicep curl grip variation (supinated, neutral, pronated; default: supinated)",
    )
    parser.add_argument(
        "--target-reps",
        type=int,
        default=10,
        help="Target number of repetitions for the session (default: 10)",
    )
    parser.add_argument(
        "--model-complexity",
        type=int,
        choices=[0, 1, 2],
        default=None,
        help="MediaPipe model complexity (0=lite, 1=full, 2=heavy; default: 2 for --video, 1 for live webcam)",
    )
    parser.add_argument(
        "--min-detection-confidence",
        type=float,
        default=None,
        help="Minimum confidence value ([0.0, 1.0]) for pose detection (default: 0.7 for --video, 0.5 for live webcam)",
    )
    parser.add_argument(
        "--min-tracking-confidence",
        type=float,
        default=None,
        help="Minimum confidence value ([0.0, 1.0]) for pose tracking (default: 0.7 for --video, 0.5 for live webcam)",
    )
    parser.add_argument(
        "--smoothing-alpha",
        type=float,
        default=0.65,
        help="Exponential moving average factor for angle smoothing (default: 0.65)",
    )
    parser.add_argument(
        "--extension-angle",
        type=float,
        default=140.0,
        help="Elbow angle threshold for full arm extension (default: 140.0)",
    )
    parser.add_argument(
        "--curling-angle",
        type=float,
        default=125.0,
        help="Elbow angle threshold to trigger curling phase (default: 125.0)",
    )
    parser.add_argument(
        "--contraction-angle",
        type=float,
        default=65.0,
        help="Elbow angle threshold for peak contraction (default: 65.0)",
    )
    parser.add_argument(
        "--uncurling-angle",
        type=float,
        default=75.0,
        help="Elbow angle threshold to trigger uncurling phase (default: 75.0)",
    )
    parser.add_argument(
        "--min-rep-frames",
        type=int,
        default=4,
        help="Minimum frame duration across a full cycle to reject single-frame glitches (default: 4)",
    )
    parser.add_argument(
        "--min-contraction-frames",
        type=int,
        default=2,
        help="Minimum consecutive frames in peak contraction zone before confirming (default: 2)",
    )
    parser.add_argument(
        "--max-missing-frames",
        type=int,
        default=30,
        help="Missing tracking frames before state resets to EXTENDED (default: 30)",
    )
    parser.add_argument(
        "--concentric-sec",
        type=float,
        default=0.5,
        help="Target concentric lifting duration in seconds (default: 0.5)",
    )
    parser.add_argument(
        "--peak-sec",
        type=float,
        default=0.5,
        help="Target peak contraction hold duration in seconds (default: 0.5)",
    )
    parser.add_argument(
        "--eccentric-sec",
        type=float,
        default=0.5,
        help="Target eccentric lowering duration in seconds (default: 0.5)",
    )
    parser.add_argument(
        "--tempo-tolerance",
        type=float,
        default=0.70,
        help="Permissible tempo deviation window in seconds (default: 0.70)",
    )
    parser.add_argument(
        "--min-rep-duration",
        type=float,
        default=0.50,
        help="Minimum duration in seconds across a full rep cycle (default: 0.50)",
    )
    parser.add_argument(
        "--min-contraction-hold",
        type=float,
        default=0.06,
        help="Minimum hold duration in seconds at peak contraction (default: 0.06)",
    )
    parser.add_argument(
        "--max-missing-duration",
        type=float,
        default=1.0,
        help="Tracking loss duration in seconds before resetting active movement (default: 1.0)",
    )
    parser.add_argument(
        "--record-csv",
        type=str,
        default=None,
        help="Optional custom CSV output path for recorded joint angles",
    )
    parser.add_argument(
        "--auto-record",
        action="store_true",
        help="Automatically begin CSV recording upon application start",
    )
    parser.add_argument(
        "--wave-detector",
        action="store_true",
        default=True,
        help="Use peak/valley wave detector for rep counting instead of rigid angle gates (default: True)",
    )
    parser.add_argument(
        "--counting-mode",
        type=str,
        default="simultaneous_pairs",
        choices=["sum_total", "max_either", "simultaneous_pairs", "left_only", "right_only"],
        help=(
            "How to count reps across both arms. "
            "'sum_total' = left+right combined (alternating curls); "
            "'max_either' = whichever arm has more; "
            "'simultaneous_pairs' = both arms must curl together (default); "
            "'left_only' / 'right_only' = single arm only"
        ),
    )
    parser.add_argument(
        "--filter-csv",
        action="store_true",
        default=True,
        help="Automatically generate a companion zero-phase Butterworth filtered CSV alongside raw recordings (default: True)",
    )
    parser.add_argument(
        "--no-filter-csv",
        action="store_false",
        dest="filter_csv",
        help="Disable automatic post-recording Butterworth filtering",
    )
    parser.add_argument(
        "--filter-cutoff",
        type=float,
        default=6.0,
        help="Cutoff frequency in Hz for offline Butterworth filter (default: 6.0)",
    )
    parser.add_argument(
        "--filter-order",
        type=int,
        default=4,
        help="Filter order for offline Butterworth filter (default: 4)",
    )
    parser.add_argument(
        "--skip-practice-calibration",
        action="store_true",
        default=False,
        help="Skip practice-rep calibration stage and proceed directly to active workout with default/profile thresholds",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        default=False,
        help="Run without displaying OpenCV GUI window (unattended / batch processing)",
    )
    parser.add_argument(
        "--batch-mode",
        action="store_true",
        default=False,
        dest="batch_mode",
        help=(
            "Batch/offline extraction mode: validity-rule failures are recorded as "
            "HEURISTIC_REJECT rows instead of being dropped, ensuring every detected "
            "rep cycle becomes a unique dataset row. Does NOT affect the live path."
        ),
    )

    args = parser.parse_args(argv)

    # Resolve offline (--video) vs live webcam defaults
    is_offline = args.video is not None
    if args.model_complexity is None:
        args.model_complexity = 2 if is_offline else 1
    if args.min_detection_confidence is None:
        args.min_detection_confidence = 0.7 if is_offline else 0.5
    if args.min_tracking_confidence is None:
        args.min_tracking_confidence = 0.7 if is_offline else 0.5

    return args


class PoseInferenceWorker:
    """Decoupled worker that computes pose estimation on captured frames asynchronously.

    Two-path design:
    - Rep-counting path: pop_oldest() drains results in strict FIFO order.
      Under normal load (inference roughly keeping pace with capture) zero results
      are ever dropped. Under sustained overload the deque overflows and oldest
      results are evicted — this is logged as a warning.
    - Display path: peek_newest() reads the most recent available result without
      consuming it, so display always shows the freshest skeleton with no lag.

    Inference runs on every captured frame — no pre-inference drops.
    """

    # Deque capacity: 600 results = 20 seconds at 30 fps. Overflow only occurs
    # when the main loop stalls for >20 s, which is not a normal operating condition.
    _RESULTS_MAXLEN: int = 600

    def __init__(self, camera: Camera, estimator: PoseEstimator) -> None:
        self.camera = camera
        self.estimator = estimator
        # Shared deque: worker appends right, rep-counting pops left,
        # display peeks right — all protected by _results_lock.
        self._results: "collections.deque[PoseResult]" = collections.deque(
            maxlen=self._RESULTS_MAXLEN
        )
        self._results_lock = threading.Lock()
        self._overflow_count: int = 0
        self._last_overflow_warn_sec: float = 0.0
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

        # Backward-compatible alias so existing code that uses
        # inference_worker.results_queue.get_nowait() keeps working.
        self.results_queue = _DequeQueueShim(self)

    # ------------------------------------------------------------------
    # Public two-path API
    # ------------------------------------------------------------------

    def pop_oldest(self) -> Optional["PoseResult"]:
        """Remove and return the oldest inference result (rep-counting path).

        Returns None if no result is currently available.
        """
        with self._results_lock:
            if self._results:
                return self._results.popleft()
            return None

    def pop_all_ordered(self) -> "List[PoseResult]":
        """Remove and return all currently queued results in FIFO order.

        Used by the main loop to drain the rep-counting backlog each iteration.
        """
        with self._results_lock:
            results = list(self._results)
            self._results.clear()
            return results

    def peek_newest(self) -> Optional["PoseResult"]:
        """Return the most recent inference result without consuming it (display path).

        Returns None if no result is available yet.
        """
        with self._results_lock:
            if self._results:
                return self._results[-1]
            return None

    def pending_count(self) -> int:
        """Return the number of results queued but not yet consumed by rep-counting."""
        with self._results_lock:
            return len(self._results)

    def start(self) -> None:
        self._stop_event.clear()
        self._worker_thread = threading.Thread(target=self._run, daemon=True)
        self._worker_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            # Block until a captured frame is available — inference runs on EVERY frame.
            packet = self.camera.get_queued_frame(block=True, timeout=0.05)
            if packet is None:
                continue

            pose_result = self.estimator.estimate(
                packet.frame,
                timestamp_sec=packet.timestamp_sec,
                frame_index=packet.frame_index,
            )

            with self._results_lock:
                if len(self._results) >= self._RESULTS_MAXLEN:
                    # Deque is full — the oldest result will be evicted by maxlen.
                    # This only happens under severe sustained overload.
                    self._overflow_count += 1
                    now = time.monotonic()
                    if now - self._last_overflow_warn_sec >= 1.0:
                        print(
                            f"[WARN] PoseInferenceWorker: results buffer full "
                            f"(overflowed {self._overflow_count}x total). "
                            "Inference is significantly slower than capture — "
                            "rep-counting may miss frames. "
                            "Consider reducing capture FPS or using a faster machine.",
                            flush=True,
                        )
                        self._last_overflow_warn_sec = now
                self._results.append(pose_result)


class _DequeQueueShim:
    """Thin shim that exposes a queue.Queue-like get_nowait() interface over
    PoseInferenceWorker's internal deque, so existing code paths that call
    inference_worker.results_queue.get_nowait() continue to work unchanged.

    This is intentionally minimal — only get_nowait() is implemented.
    New code should use pop_oldest() / pop_all_ordered() / peek_newest() directly.
    """

    def __init__(self, worker: "PoseInferenceWorker") -> None:
        self._worker = worker

    def get_nowait(self) -> "PoseResult":
        result = self._worker.pop_oldest()
        if result is None:
            raise queue.Empty
        return result


def run_pipeline(args: argparse.Namespace) -> int:
    """Run the live camera capture, calibration, session lifecycle, and visualization loop.

    Args:
        args: Parsed command line arguments.

    Returns:
        int: Exit status code (0 for success, non-zero for error).
    """
    window_name = "Gym Form Coach - Guided Exercise Session"
    camera = Camera(
        camera_id=args.camera_id,
        video_path=args.video,
        width=args.width,
        height=args.height,
        target_fps=args.fps,
    )
    estimator = PoseEstimator(
        model_complexity=args.model_complexity,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )
    visualizer = PoseVisualizer()
    recorder = AngleRecorder(
        auto_filter=args.filter_csv,
        filter_cutoff_hz=args.filter_cutoff,
        filter_order=args.filter_order,
    )

    # 1. Parse exercise variation & configuration
    initial_variation = CurlGripVariation.from_string(args.variation)
    tempo_target = TempoTarget(
        concentric_sec=args.concentric_sec,
        peak_hold_sec=args.peak_sec,
        eccentric_sec=args.eccentric_sec,
        tolerance_sec=args.tempo_tolerance,
    )
    thresholds = CurlThresholds(
        extension_angle=args.extension_angle,
        curling_angle=args.curling_angle,
        contraction_angle=args.contraction_angle,
        uncurling_angle=args.uncurling_angle,
        min_rep_frames=args.min_rep_frames,
        min_contraction_frames=args.min_contraction_frames,
        max_missing_frames=args.max_missing_frames,
        min_rep_duration_sec=args.min_rep_duration,
        min_contraction_hold_sec=args.min_contraction_hold,
        max_missing_duration_sec=args.max_missing_duration,
        tempo_target=tempo_target,
        use_wave_detector=args.wave_detector,
        enforce_validity_rejection=not args.batch_mode,
    )

    # Automatically load personal biomechanical profile if available
    prof_data: Optional[dict] = None
    profile_candidate = args.profile or "data/ideal_curl_profile.json"
    if os.path.exists(profile_candidate):
        try:
            with open(profile_candidate, "r") as pf:
                prof_data = json.load(pf)
            rec = prof_data.get("recommended_coach_config", {})
            tempo_data = prof_data.get("tempo", {})
            if rec:
                print(f"[INFO] Applied personal biomechanical profile from '{profile_candidate}':")
                if "contraction_angle" in rec:
                    thresholds.contraction_angle = float(rec["contraction_angle"])
                if "extension_angle" in rec:
                    thresholds.extension_angle = float(rec["extension_angle"])
                if "curling_angle" in rec:
                    thresholds.curling_angle = float(rec["curling_angle"])
                if "uncurling_angle" in rec:
                    thresholds.uncurling_angle = float(rec["uncurling_angle"])
                if "max_upper_arm_swing_deg" in rec:
                    thresholds.max_upper_arm_deviation_deg = float(rec["max_upper_arm_swing_deg"])
                if "max_torso_sway_deg" in rec:
                    thresholds.max_torso_deviation_deg = float(rec["max_torso_sway_deg"])
                if "max_elbow_deviation_3d" in rec:
                    thresholds.max_elbow_deviation_3d = float(rec["max_elbow_deviation_3d"])
                if "min_rep_duration_sec" in rec:
                    thresholds.min_rep_duration_sec = float(rec["min_rep_duration_sec"])

                # Configure wave detector boundaries
                if "wave_peak_angle" in rec:
                    thresholds.wave_peak_angle = float(rec["wave_peak_angle"])
                else:
                    thresholds.wave_peak_angle = thresholds.contraction_angle + 5.0

                if "wave_rest_angle" in rec:
                    thresholds.wave_rest_angle = float(rec["wave_rest_angle"])
                else:
                    thresholds.wave_rest_angle = thresholds.extension_angle - 5.0

                # Calibrate tempo targets to your exact ideal cadence
                if tempo_data:
                    c_sec = tempo_data.get("concentric_sec", {}).get("mean")
                    p_sec = tempo_data.get("peak_hold_sec", {}).get("mean")
                    e_sec = tempo_data.get("eccentric_sec", {}).get("mean")
                    if c_sec is not None and p_sec is not None and e_sec is not None:
                        total_dur_data = tempo_data.get("total_duration_sec", {})
                        c_data = tempo_data.get("concentric_sec", {})
                        e_data = tempo_data.get("eccentric_sec", {})
                        c_spread = max(
                            float(c_sec) - float(c_data.get("min", c_sec)),
                            float(c_data.get("max", c_sec)) - float(c_sec),
                        )
                        e_spread = max(
                            float(e_sec) - float(e_data.get("min", e_sec)),
                            float(e_data.get("max", e_sec)) - float(e_sec),
                        )
                        sub_phase_tol = round(max(c_spread, e_spread, 1.60), 2)
                        min_total = round(float(total_dur_data.get("min", 2.0)) * 0.80, 2)
                        max_total = round(float(total_dur_data.get("max", 5.0)) * 1.30, 2)
                        tempo_target = TempoTarget(
                            concentric_sec=round(float(c_sec), 2),
                            peak_hold_sec=round(float(p_sec), 2),
                            eccentric_sec=round(float(e_sec), 2),
                            tolerance_sec=sub_phase_tol,
                            min_total_rep_sec=min_total,
                            max_total_rep_sec=max_total,
                        )
                        thresholds.tempo_target = tempo_target


                print(
                    f"       • Squeeze: {thresholds.contraction_angle:.1f}° | "
                    f"Lockout: {thresholds.extension_angle:.1f}° | "
                    f"Tempo: {tempo_target.concentric_sec:.1f}s / {tempo_target.peak_hold_sec:.1f}s / {tempo_target.eccentric_sec:.1f}s"
                )
        except Exception as p_err:
            print(f"[WARNING] Could not read biomechanical profile '{profile_candidate}': {p_err}")

    exercise_config = ExerciseConfig(
        selected_variation=initial_variation,
        target_reps=args.target_reps,
        thresholds=thresholds,
        tempo_target=tempo_target,
    )

    # 2. Initialize setup checker and curl tracker
    setup_checker = SetupChecker(
        layout=SetupTargetLayout(),
        min_visibility=args.min_detection_confidence,
    )
    curl_tracker = BicepCurlTracker(
        config=exercise_config,
        smoothing_alpha=args.smoothing_alpha,
    )

    # 3. Initialize session manager (skip side calibration by default for video files or --direct-active)
    require_side_calib = not args.skip_side_calibration and args.video is None and not args.direct_active
    require_practice_calib = not args.skip_practice_calibration and not args.direct_active
    session_manager = SessionManager(
        config=exercise_config,
        setup_checker=setup_checker,
        tracker=curl_tracker,
        require_side_calibration=require_side_calib,
        require_practice_calibration=require_practice_calib,
    )
    # Apply the requested rep counting mode (default: simultaneous pairs).
    try:
        session_manager.set_counting_mode(RepCountingMode(args.counting_mode))
    except (ValueError, AttributeError):
        pass  # Unknown mode — fall back to model default

    # Attach recorder to session manager for lifecycle-bound rep boundaries and frame recording
    session_manager.attach_recorder(recorder)

    # 4. Initialize ML Coach (Architecture 1 Score Model & Architecture 3 Live In-Rep Coach)
    live_coach = LiveFormCoach()
    score_model = None
    model_path = "models/curl_score_model.joblib"
    if os.path.exists(model_path):
        try:
            score_model = joblib.load(model_path)
            print(f"[INFO] ML Quality Score Model loaded successfully from {model_path}.")
        except Exception as err:
            print(f"[WARNING] Failed to load ML score model: {err}")
    last_evaluation: Optional[RepEvaluation] = None

    if args.auto_record or args.record_csv is not None:
        rec_path = recorder.start(filepath=args.record_csv)
        print(f"[INFO] Recording started. Saving angles to: {rec_path}")

    if args.direct_active:
        session_manager.start_active_set(timestamp_sec=0.0)

    print("[INFO] Starting Gym Form Coach Session...")
    print(f"[INFO] Selected Exercise: {exercise_config.display_name} ({exercise_config.variation_display_name})")
    print(f"[INFO] Target Reps: {exercise_config.target_reps}")
    if args.video is not None:
        print(f"[INFO] Opening video file: {args.video}...")
    else:
        print(f"[INFO] Opening camera {args.camera_id} ({args.width}x{args.height})...")

    try:
        if not camera.open():
            if args.video is not None:
                print(
                    f"[ERROR] Failed to open video file '{args.video}'.\n"
                    "Please verify that the file exists and is a supported video format.",
                    file=sys.stderr,
                )
            else:
                print(
                    f"\n[ERROR] Failed to open camera device at index {args.camera_id}.\n"
                    "Please verify that your webcam is connected and accessible.\n"
                    "On macOS, ensure Camera permissions are granted to your terminal or IDE.",
                    file=sys.stderr,
                )
            return 1
        inference_worker: Optional[PoseInferenceWorker] = None
        if camera.is_video:
            print(f"[INFO] Video opened successfully ({camera.fps:.2f} FPS).")
        else:
            print(f"[INFO] Camera stream opened successfully ({camera.fps:.1f} FPS).")
            camera.start_capture_thread()
            inference_worker = PoseInferenceWorker(camera, estimator)
            inference_worker.start()
        print("[INFO] Controls:")
        print("  - [1/2/3] Select Grip: 1=Supinated, 2=Neutral (Hammer), 3=Pronated (Reverse)")
        print("  - [+/-] Adjust Target Reps")
        print("  - [SPACE] Start Workout / Ready New Set (does NOT skip calibration)")
        print("  - [k] Skip Practice Calibration (use during CALIBRATION stage)")
        print("  - [s] Reset / Start New Set")
        print("  - [r] Toggle CSV Recording")
        print("  - [q] / ESC Quit")


        start_time = time.perf_counter()
        frame_idx = 0
        prev_session_state: Optional[SessionState] = None
        active_res: Optional[CurlTrackingResult] = None
        session = session_manager.session
        pose_result = PoseResult(has_pose=False, landmarks=[])
        _last_display_pose: Optional[PoseResult] = None  # cached skeleton for display path
        angle_metrics = {}
        live_coach_state = None
        elapsed_sec = 0.0

        while True:

            if camera.is_video:
                success, frame = camera.read_frame()
                if not success or frame is None:
                    print("[INFO] Reached end of video file. Session completed.")
                    if recorder.is_recording:
                        saved_path = recorder.stop()
                        print(f"[INFO] Finalized CSV recording at video EOF -> {saved_path}")
                        if recorder.last_filtered_filepath:
                            print(f"[INFO] Generated companion filtered CSV -> {recorder.last_filtered_filepath}")
                    break
                frame_idx += 1
                elapsed_sec = (frame_idx - 1) / camera.fps
                pose_result = estimator.estimate(
                    frame,
                    timestamp_sec=elapsed_sec,
                    frame_index=frame_idx,
                )
                incoming_results = [pose_result]
                display_frame = frame
            else:
                assert inference_worker is not None
                # Rep-counting path: drain every queued result in FIFO order.
                # pop_all_ordered() removes them all from the deque atomically;
                # none are ever skipped under normal load.
                incoming_results = inference_worker.pop_all_ordered()

                display_packet = camera.get_latest_frame(timeout=0.01)
                if display_packet is None and not incoming_results:
                    time.sleep(0.001)
                    continue
                display_frame = display_packet.frame if display_packet is not None else None
                if display_packet is not None:
                    elapsed_sec = (
                        display_packet.timestamp_sec
                        if display_packet.timestamp_sec >= 0.0
                        else (time.perf_counter() - start_time)
                    )

            for res in incoming_results:
                pose_result = res
                if pose_result.frame_index is not None:
                    res_frame_idx = pose_result.frame_index
                else:
                    frame_idx += 1
                    res_frame_idx = frame_idx

                res_elapsed_sec = (
                    pose_result.timestamp_sec
                    if pose_result.timestamp_sec is not None and pose_result.timestamp_sec >= 0.0
                    else elapsed_sec
                )

                # 2. Extract observable joint angles
                angle_metrics = extract_squat_angles(
                    pose_result, min_visibility=args.min_detection_confidence
                )

                # 3. Update Session Manager lifecycle
                session = session_manager.update(
                    pose=pose_result,
                    metrics=angle_metrics,
                    timestamp_sec=res_elapsed_sec,
                )
                active_res = session_manager.active_tracking_result

            # Display path: after processing all rep-counting results, update
            # pose_result to the newest available skeleton so the visualizer
            # always shows the freshest overlay rather than the last item in the
            # rep-counting batch (which may itself be stale if the deque had backlog).
            # Cache the last valid display pose so peek_newest() returning None
            # (queue momentarily empty) doesn't silently fall back to stale rep data.
            if inference_worker is not None:
                newest = inference_worker.peek_newest()
                if newest is not None:
                    _last_display_pose = newest
                if _last_display_pose is not None:
                    pose_result = _last_display_pose

                # State transition notifications
                just_completed_set = (session.state == SessionState.COMPLETE and prev_session_state == SessionState.ACTIVE)
                if session.state != prev_session_state:
                    print(f"[STATE] Session transitioned -> {session.state.value}")
                    if session.state == SessionState.READY:
                        print("[STATE] Position held! Begin curling or press SPACE to start active set.")
                    elif session.state == SessionState.ACTIVE:
                        print(f"[STATE] Active set in progress! Target: {session.target_reps} reps.")
                    elif session.state == SessionState.TEMPORARILY_INVALID:
                        print("[STATE] Tracking lost/paused! Move back into camera frame to resume.")
                    elif session.state == SessionState.RECOVERY:
                        print("[STATE] Position recovered. Hold steady to resume active set...")
                    elif session.state == SessionState.COMPLETE:
                        print(f"[STATE] ★ SET COMPLETE! ★ Finished {session.completed_reps} reps in {session.elapsed_time:.1f}s.")

                # Live In-Rep Coach evaluation (Architecture 3)
                live_coach_state = None
                if session.state == SessionState.ACTIVE and active_res:
                    l_st = active_res.left_state.value if active_res.left_state else "EXTENDED"
                    r_st = active_res.right_state.value if active_res.right_state else "EXTENDED"
                    live_coach_state = live_coach.evaluate_frame(
                        metrics=angle_metrics,
                        timestamp_sec=res_elapsed_sec,
                        left_arm_state=l_st,
                        right_arm_state=r_st,
                    )

                # Rep notifications & ML Form Evaluation during ACTIVE mode.
                # Only process the final completed rep once when the set transitions from ACTIVE to COMPLETE.
                if active_res and (session.state == SessionState.ACTIVE or just_completed_set):
                    completed_reps = []
                    if active_res.left_rep_completed and active_res.latest_left_rep:
                        completed_reps.append(active_res.latest_left_rep)
                    if active_res.right_rep_completed and active_res.latest_right_rep:
                        completed_reps.append(active_res.latest_right_rep)

                    for rep in completed_reps:
                        faults_str = f" | Faults: {', '.join(rep.quality_faults)}" if rep.quality_faults else ""
                        print(
                            f"[REP] {rep.arm.capitalize()} {exercise_config.labeling_format} Rep #{rep.rep_number} complete! [{rep.quality}] "
                            f"(ROM: {rep.range_of_motion:.1f}°, Duration: {rep.duration:.2f}s | "
                            f"Tempo: C:{rep.concentric_duration:.1f}s P:{rep.peak_duration:.1f}s E:{rep.eccentric_duration:.1f}s [{rep.tempo_status}]{faults_str})"
                        )

                        # Architecture 1 Form Evaluation
                        if prof_data is not None:
                            score = 100.0
                            for fault in rep.quality_faults:
                                if "ELBOW_DRIFT" in fault:
                                    score -= 15.0
                                elif "SWING" in fault:
                                    score -= 20.0
                                elif "TORSO" in fault:
                                    score -= 20.0
                                elif "INCOMPLETE_ROM" in fault:
                                    score -= 25.0
                                else:
                                    score -= 10.0
                            pred_score = float(max(20.0, min(100.0, score)))
                            tier = RepTier.from_score(pred_score)
                            last_evaluation = RepEvaluation(score=round(pred_score, 1), tier=tier)
                        elif score_model is not None:
                            feat_dict = {
                                "minimum_angle": float(rep.minimum_angle),
                                "range_of_motion": float(rep.range_of_motion),
                                "concentric_duration": float(rep.concentric_duration),
                                "eccentric_duration": float(rep.eccentric_duration),
                                "peak_duration": float(rep.peak_duration),
                                "max_upper_arm_dev": float(getattr(rep, "max_upper_arm_dev_in_rep", 8.0) or 8.0),
                                "max_elbow_dev": float(getattr(rep, "max_elbow_dev_in_rep", 0.05) or 0.05),
                                "max_torso_dev": float(getattr(rep, "max_torso_dev_in_rep", 5.0) or 5.0),
                                "max_wrist_lateral_dev": float(getattr(rep, "max_wrist_lateral_dev_in_rep", 0.05) or 0.05),
                            }
                            pred_score = float(np.clip(score_model.predict(pd.DataFrame([feat_dict]))[0], 0.0, 100.0))
                            tier = RepTier.from_score(pred_score)
                            last_evaluation = RepEvaluation(score=round(pred_score, 1), tier=tier)

                        if last_evaluation is not None:
                            tier = last_evaluation.tier
                            pred_score = last_evaluation.score
                            tier_emojis = {
                                "EXCELLENT": "🏆",
                                "GOOD": "✅",
                                "FAIR": "⚠️",
                                "POOR": "❌",
                                "INVALID": "🚫",
                            }
                            emoji = tier_emojis.get(tier.value, "")
                            print(
                                f"[AI FORM SCORE] Rep #{rep.rep_number}: {pred_score:.0f}/100 "
                                f"-> Tier: {tier.value} {emoji}"
                            )

                # 4. If CSV recording is active and session_manager is not handling frames, log the frame
                if recorder.is_recording and session_manager._recorder is None:
                    recorder.record_frame(
                        frame_idx=res_frame_idx,
                        timestamp_sec=res_elapsed_sec,
                        metrics=angle_metrics,
                    )

            if session.state == SessionState.COMPLETE:
                print("[INFO] Target rep goal reached; ending playback loop.")
                break

            if display_frame is not None and not getattr(args, "headless", False):
                # 5. Render context-aware UI
                rendered_frame = visualizer.render(
                    frame=display_frame,
                    pose_result=pose_result,
                    session=session,
                    metrics=angle_metrics,
                    curl_result=active_res,
                    is_recording=recorder.is_recording,
                    live_coach_state=live_coach_state,
                    last_evaluation=last_evaluation,
                    timestamp_sec=elapsed_sec,
                )

                # 6. Display frame
                visualizer.show(window_name, rendered_frame)

            # 7. Check keyboard input and frame pacing (interactive mode only)
            if not getattr(args, "headless", False):
                if camera.is_video:
                    if args.playback_speed <= 0:
                        delay_ms = 1
                    else:
                        target_time = frame_idx / (camera.fps * args.playback_speed)
                        actual_elapsed = time.perf_counter() - start_time
                        remaining_ms = int((target_time - actual_elapsed) * 1000)
                        delay_ms = max(1, remaining_ms)
                else:
                    delay_ms = 1

                key = cv2.waitKey(delay_ms) & 0xFF
                if key == ord("q") or key == 27:
                    print("[INFO] Quit requested by user.")
                    break
                elif key == ord("r") or key == ord("R"):
                    # Toggle recording
                    new_state, path = recorder.toggle(filepath=args.record_csv)
                    if new_state:
                        print(f"[INFO] Started CSV recording -> {path}")
                    else:
                        print(f"[INFO] Stopped CSV recording. Saved {recorder.frames_recorded} frames -> {path}")
                elif key == ord("1"):
                    session_manager.select_variation(CurlGripVariation.SUPINATED)
                    print(f"[CONFIG] Variation set to: {session_manager.config.variation_display_name}")
                elif key == ord("2"):
                    session_manager.select_variation(CurlGripVariation.NEUTRAL)
                    print(f"[CONFIG] Variation set to: {session_manager.config.variation_display_name}")
                elif key == ord("3"):
                    session_manager.select_variation(CurlGripVariation.PRONATED)
                    print(f"[CONFIG] Variation set to: {session_manager.config.variation_display_name}")
                elif key == ord("+") or key == ord("="):
                    session_manager.set_target_reps(session_manager.session.target_reps + 1)
                    print(f"[CONFIG] Target reps increased -> {session_manager.session.target_reps}")
                elif key == ord("-") or key == ord("_"):
                    session_manager.set_target_reps(max(1, session_manager.session.target_reps - 1))
                    print(f"[CONFIG] Target reps decreased -> {session_manager.session.target_reps}")
                elif key == 32:  # SPACEBAR — does NOT skip calibration; use [k] for that
                    if session.state == SessionState.COMPLETE:
                        session_manager.soft_start(pose_result, angle_metrics, timestamp_sec=elapsed_sec)
                        if session_manager.session.state == SessionState.READY:
                            print("[INFO] New set ready! Returning directly to READY stage.")
                        else:
                            print("[INFO] Posture not aligned; returning to SETUP stage for re-approval.")
                    elif session.state in (SessionState.SETUP, SessionState.READY):
                        session_manager.start_active_set(timestamp_sec=elapsed_sec)
                        print("[INFO] Active set started manually via SPACE key.")
                elif key == ord("k") or key == ord("K"):
                    if session.state == SessionState.CALIBRATION:
                        session_manager.skip_calibration(timestamp_sec=elapsed_sec)
                        print("[INFO] Practice calibration skipped via [k]. Starting ACTIVE set with nominal thresholds.")
                elif key == ord("s") or key == ord("S"):
                    session_manager.reset()
                    print("[INFO] Session reset! Returning to SETUP stage.")
                elif key == ord("c") or key == ord("C"):
                    session_manager.recalibrate_side()
                    print("[INFO] Side recalibration triggered! Returning to SIDE_CALIBRATION stage.")

                # Check if user clicked window 'X' close button
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    print("[INFO] Window closed by user.")
                    break

        return 0

    except KeyboardInterrupt:
        print("\n[INFO] Application interrupted via keyboard (Ctrl+C).")
        return 0
    except Exception as exc:
        print(f"[ERROR] Unexpected runtime error: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 1
    finally:
        print("[INFO] Cleaning up and releasing resources...")
        if inference_worker is not None:
            inference_worker.stop()
        if recorder.is_recording:
            saved_path = recorder.stop()
            print(f"[INFO] Finalized CSV recording -> {saved_path}")
            if recorder.last_filtered_filepath:
                print(f"[INFO] Generated companion filtered CSV -> {recorder.last_filtered_filepath}")
        camera.release()
        estimator.close()
        visualizer.destroy_windows()
        print("[INFO] Shutdown complete.")


def main() -> None:
    """Entry point script."""
    args = parse_args()
    sys.exit(run_pipeline(args))


if __name__ == "__main__":
    main()
