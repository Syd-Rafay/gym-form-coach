"""Entry point for the Gym Form Coach prototype (Milestones 1-3B).

Orchestrates:
Camera -> PoseEstimator -> Landmark representation -> Geometry Extraction -> BicepCurlTracker -> PoseVisualizer -> CSV AngleRecorder.

Controls:
- 'q' or ESC : Quit application cleanly.
- 'r'        : Start / Stop CSV recording of joint angles.
"""

import argparse
import sys
import time
from typing import Optional
import cv2

from src.camera import Camera
from src.exercise import BicepCurlTracker, CurlThresholds
from src.geometry import extract_squat_angles
from src.pose import PoseEstimator
from src.recording import AngleRecorder
from src.visualization import PoseVisualizer


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the application."""
    parser = argparse.ArgumentParser(
        description="Gym Form Coach - Milestone 3B (Live Joint Observation, Bicep Curl State Machine & Rep Counter)"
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
        default=145.0,
        help="Elbow angle threshold for full arm extension (default: 145.0)",
    )
    parser.add_argument(
        "--curling-angle",
        type=float,
        default=130.0,
        help="Elbow angle threshold to trigger curling phase (default: 130.0)",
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
    """Run the live camera capture, pose estimation, angle extraction, curl tracking, and visualization loop.

    Args:
        args: Parsed command line arguments.

    Returns:
        int: Exit status code (0 for success, non-zero for error).
    """
    window_name = "Gym Form Coach - Milestone 3B (Bicep Curl Counter | 'r': Record, 'q': Quit)"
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

    # Configure curl state machine thresholds & dual-arm tracker
    thresholds = CurlThresholds(
        extension_angle=args.extension_angle,
        curling_angle=args.curling_angle,
        contraction_angle=args.contraction_angle,
        uncurling_angle=args.uncurling_angle,
    )
    curl_tracker = BicepCurlTracker(
        thresholds=thresholds,
        smoothing_alpha=args.smoothing_alpha,
    )

    print("[INFO] Starting Gym Form Coach (Milestone 3B)...")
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
        print("[INFO] Controls: Press 'r' to Start/Stop CSV recording | 'q' or ESC to quit.")

        if args.auto_record:
            rec_path = recorder.start(filepath=args.record_csv)
            print(f"[INFO] Auto-recording started. Saving angles to: {rec_path}")

        start_time = time.perf_counter()
        frame_idx = 0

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

            # 2. Extract observable joint angles (knees, hips, torso, elbows)
            angle_metrics = extract_squat_angles(
                pose_result, min_visibility=args.min_detection_confidence
            )

            # 3. Update Bicep Curl State Machine (smoothing + rep counter)
            curl_result = curl_tracker.update(
                left_elbow_raw=angle_metrics.left_elbow,
                right_elbow_raw=angle_metrics.right_elbow,
            )

            if curl_result.left_rep_completed:
                print(f"[REP] Left Arm completed rep #{curl_result.left_reps}!")
            if curl_result.right_rep_completed:
                print(f"[REP] Right Arm completed rep #{curl_result.right_reps}!")

            # 4. If CSV recording is active, log the frame
            if recorder.is_recording:
                recorder.record_frame(
                    frame_idx=frame_idx,
                    timestamp_sec=elapsed_sec,
                    metrics=angle_metrics,
                )

            # 5. Render skeleton, HUD, angle diagnostic panel, curl state, and recording status
            rendered_frame = visualizer.render(
                frame=frame,
                pose_result=pose_result,
                metrics=angle_metrics,
                curl_result=curl_result,
                is_recording=recorder.is_recording,
            )

            # 6. Display frame
            visualizer.show(window_name, rendered_frame)

            # 7. Check keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                print("[INFO] Quit requested by user.")
                break
            elif key == ord("r"):
                # Toggle recording
                new_state, path = recorder.toggle(filepath=args.record_csv)
                if new_state:
                    print(f"[INFO] Started CSV recording -> {path}")
                else:
                    print(f"[INFO] Stopped CSV recording. Saved {recorder.frames_recorded} frames -> {path}")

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
