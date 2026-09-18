"""Diagnostic: measure display lag introduced by Phase 0 capture/inference decoupling.

Logs once per second:
  - inference_worker.results_queue depth (backlog)
  - gap_sec between time.monotonic() 'now' and pose_result.timestamp_sec
  - capture_queue depth

Run: .venv/bin/python -m src.diag_lag
Press 'q' or ESC to quit after ~15 seconds.
"""

import queue
import sys
import threading
import time

import cv2

from src.camera.camera import Camera, FramePacket
from src.pose.estimator import PoseEstimator
from src.pose.landmarks import PoseResult
from src.main import PoseInferenceWorker


def main() -> None:
    camera = Camera(camera_id=0, width=1280, height=720, target_fps=30)
    estimator = PoseEstimator()

    if not camera.open():
        print("[ERROR] Could not open camera 0.", file=sys.stderr)
        sys.exit(1)

    camera.start_capture_thread()
    inference_worker = PoseInferenceWorker(camera, estimator)
    inference_worker.start()

    print("[DIAG] Running 15-second diagnostic. Move your arms normally. Press q/ESC to stop early.\n")
    print(f"{'Time(s)':>7}  {'RQ_depth':>8}  {'CQ_depth':>8}  {'lag_sec':>9}  {'frames_drained':>14}")
    print("-" * 60)

    start = time.monotonic()
    pose_result: PoseResult = PoseResult(has_pose=False, landmarks=[])
    last_log = start
    incoming_results = []

    while True:
        now = time.monotonic()

        # Drain ALL available inference results (same as main loop)
        incoming_results = []
        while True:
            try:
                res = inference_worker.results_queue.get_nowait()
                incoming_results.append(res)
            except queue.Empty:
                break

        if incoming_results:
            pose_result = incoming_results[-1]  # last = newest processed (same as main loop)

        # Sample latest display frame (just for timing reference — not rendered)
        display_packet = camera.get_latest_frame(timeout=0.005)
        display_ts = display_packet.timestamp_sec if display_packet is not None else None

        # Log once per second
        if now - last_log >= 1.0:
            rq_depth = inference_worker.results_queue.qsize()
            cq_depth = camera._capture_queue.qsize()
            elapsed = now - start

            if pose_result.timestamp_sec is not None and display_ts is not None:
                # Gap between latest displayed/camera frame and the pose result being used for overlay
                lag_sec = display_ts - pose_result.timestamp_sec
            elif pose_result.timestamp_sec is not None:
                lag_sec = now - pose_result.timestamp_sec
            else:
                lag_sec = float("nan")

            print(
                f"{elapsed:>7.1f}  {rq_depth:>8d}  {cq_depth:>8d}  {lag_sec:>9.3f}  {len(incoming_results):>14d}"
            )
            last_log = now

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

        elapsed_total = now - start
        if elapsed_total >= 20.0:
            break

        time.sleep(0.002)

    inference_worker.stop()
    camera.release()
    cv2.destroyAllWindows()

    print("\n[DIAG] Done.")
    print("Interpretation:")
    print("  - If RQ_depth grows over time -> results queue backing up; the theory is confirmed.")
    print("  - If lag_sec grows over time -> display skeleton is showing stale pose data.")
    print("  - If RQ_depth stays near 0 and lag_sec stays near 0 -> something else causing lag.")


if __name__ == "__main__":
    main()
