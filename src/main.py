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
import sys
import time
import traceback
from typing import Optional
import cv2

from src.camera import Camera
from src.exercise import (
    BicepCurlTracker,
    CurlGripVariation,
    CurlThresholds,
    ExerciseConfig,
    TempoTarget,
)
from src.geometry import extract_squat_angles
from src.pose import PoseEstimator
from src.recording import AngleRecorder
from src.session import SessionManager, SessionState
from src.setup import SetupChecker, SetupTargetLayout
from src.visualization import PoseVisualizer


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the workout session application."""
    parser = argparse.ArgumentParser(
        description="Gym Form Coach - Guided Exercise Session & Bicep Curl Counter"
    )
    parser.add_argument(
        "--camera-id",
        type=int,
        default=0,
        help="Webcam device index (default: 0)",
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
        "--min-detection-confidence",
        type=float,
        default=0.5,
        help="Minimum confidence value ([0.0, 1.0]) for pose detection (default: 0.5)",
    )
    parser.add_argument(
        "--min-tracking-confidence",
        type=float,
        default=0.5,
        help="Minimum confidence value ([0.0, 1.0]) for pose tracking (default: 0.5)",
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
        default=50.0,
        help="Elbow angle threshold for peak contraction (default: 50.0)",
    )
    parser.add_argument(
        "--uncurling-angle",
        type=float,
        default=65.0,
        help="Elbow angle threshold to trigger uncurling phase (default: 65.0)",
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
        default=1.5,
        help="Target concentric lifting duration in seconds (default: 1.5)",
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
        default=2.0,
        help="Target eccentric lowering duration in seconds (default: 2.0)",
    )
    parser.add_argument(
        "--tempo-tolerance",
        type=float,
        default=0.6,
        help="Permissible tempo deviation window in seconds (default: 0.6)",
    )
    parser.add_argument(
        "--min-rep-duration",
        type=float,
        default=0.13,
        help="Minimum duration in seconds across a full rep cycle (default: 0.13)",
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
    return parser.parse_args()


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
        width=args.width,
        height=args.height,
    )
    estimator = PoseEstimator(
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )
    visualizer = PoseVisualizer()
    recorder = AngleRecorder()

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
    )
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
        thresholds=thresholds,
        smoothing_alpha=args.smoothing_alpha,
    )

    # 3. Initialize session manager
    session_manager = SessionManager(
        config=exercise_config,
        setup_checker=setup_checker,
        tracker=curl_tracker,
    )

    print("[INFO] Starting Gym Form Coach Session...")
    print(f"[INFO] Selected Exercise: {exercise_config.display_name} ({exercise_config.variation_display_name})")
    print(f"[INFO] Target Reps: {exercise_config.target_reps}")
    print(f"[INFO] Opening camera {args.camera_id} ({args.width}x{args.height})...")

    try:
        if not camera.open():
            print(
                f"[ERROR] Failed to open camera device at index {args.camera_id}.\n"
                "Please verify that your webcam is connected and terminal permissions are granted.",
                file=sys.stderr,
            )
            return 1

        print("[INFO] Camera stream opened successfully.")
        print("[INFO] Controls:")
        print("  - [1/2/3] Select Grip: 1=Supinated, 2=Neutral (Hammer), 3=Pronated (Reverse)")
        print("  - [+/-] Adjust Target Reps")
        print("  - [SPACE] Force Start Active Set")
        print("  - [s] Reset / Start New Set")
        print("  - [r] Toggle CSV Recording")
        print("  - [q] / ESC Quit")

        if args.auto_record:
            rec_path = recorder.start(filepath=args.record_csv)
            print(f"[INFO] Auto-recording started. Saving angles to: {rec_path}")

        start_time = time.perf_counter()
        frame_idx = 0
        prev_session_state: Optional[SessionState] = None

        while True:
            success, frame = camera.read_frame()
            if not success or frame is None:
                print("[WARNING] Failed to grab frame from camera stream. Exiting...", file=sys.stderr)
                break

            current_time = time.perf_counter()
            elapsed_sec = current_time - start_time
            frame_idx += 1

            # 1. Pose estimation on current frame
            pose_result = estimator.estimate(frame)

            # 2. Extract observable joint angles
            angle_metrics = extract_squat_angles(
                pose_result, min_visibility=args.min_detection_confidence
            )

            # 3. Update Session Manager lifecycle
            session = session_manager.update(
                pose=pose_result,
                metrics=angle_metrics,
                timestamp_sec=elapsed_sec,
            )

            # State transition notifications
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
                prev_session_state = session.state

            # Rep notifications during ACTIVE mode
            active_res = session_manager.active_tracking_result
            if active_res:
                if active_res.left_rep_completed and active_res.latest_left_rep:
                    rep = active_res.latest_left_rep
                    faults_str = f" | Faults: {', '.join(rep.quality_faults)}" if rep.quality_faults else ""
                    print(
                        f"[REP] Left Arm Rep #{rep.rep_number} complete! [{rep.quality}] "
                        f"(ROM: {rep.range_of_motion:.1f}°, Duration: {rep.duration:.2f}s | "
                        f"Tempo: C:{rep.concentric_duration:.1f}s P:{rep.peak_duration:.1f}s E:{rep.eccentric_duration:.1f}s [{rep.tempo_status}]{faults_str})"
                    )
                if active_res.right_rep_completed and active_res.latest_right_rep:
                    rep = active_res.latest_right_rep
                    faults_str = f" | Faults: {', '.join(rep.quality_faults)}" if rep.quality_faults else ""
                    print(
                        f"[REP] Right Arm Rep #{rep.rep_number} complete! [{rep.quality}] "
                        f"(ROM: {rep.range_of_motion:.1f}°, Duration: {rep.duration:.2f}s | "
                        f"Tempo: C:{rep.concentric_duration:.1f}s P:{rep.peak_duration:.1f}s E:{rep.eccentric_duration:.1f}s [{rep.tempo_status}]{faults_str})"
                    )

            # 4. If CSV recording is active, log the frame
            if recorder.is_recording:
                recorder.record_frame(
                    frame_idx=frame_idx,
                    timestamp_sec=elapsed_sec,
                    metrics=angle_metrics,
                )

            # 5. Render context-aware UI
            rendered_frame = visualizer.render(
                frame=frame,
                pose_result=pose_result,
                session=session,
                metrics=angle_metrics,
                curl_result=active_res,
                is_recording=recorder.is_recording,
            )

            # 6. Display frame
            visualizer.show(window_name, rendered_frame)

            # 7. Check keyboard input
            key = cv2.waitKey(1) & 0xFF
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
            elif key == 32:  # SPACEBAR
                if session.state == SessionState.COMPLETE:
                    session_manager.soft_start(pose_result, angle_metrics, timestamp_sec=elapsed_sec)
                    if session_manager.session.state == SessionState.READY:
                        print("[INFO] New set ready! Returning directly to READY stage.")
                    else:
                        print("[INFO] Posture not aligned; returning to SETUP stage for re-approval.")
                elif session.state in (SessionState.SETUP, SessionState.READY):
                    session_manager.start_active_set(timestamp_sec=elapsed_sec)
                    print("[INFO] Active set started manually via SPACE key.")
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
        if recorder.is_recording:
            saved_path = recorder.stop()
            print(f"[INFO] Finalized CSV recording -> {saved_path}")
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
