"""Diagnostic: measure display lag for the two-path capture/inference pipeline.

Logs once per second:
  - inference_worker pending_count (rep-counting backlog depth)
  - capture_queue depth
  - rep_lag_s: staleness of last rep-counting result vs. current camera frame
  - disp_lag_s: staleness of display skeleton (peek_newest) vs. current camera frame
  - rc_drained: rep-counting results drained this second

Run: .venv/bin/python -m src.diag_lag
Press 'q' or ESC to quit after ~20 seconds.
"""

import sys
import time

import cv2

from src.camera.camera import Camera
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

    print("[DIAG] Running 20-second diagnostic. Move your arms normally. Press q/ESC to stop early.\n")
    print(f"{'Time(s)':>7}  {'RQ_pend':>7}  {'CQ_depth':>8}  {'rep_lag_s':>9}  {'disp_lag_s':>10}  {'rc_drained':>10}")
    print("-" * 70)

    start = time.monotonic()
    rep_count_pose: PoseResult = PoseResult(has_pose=False, landmarks=[])
    display_pose: Optional[PoseResult] = None
    last_log = start

    while True:
        now = time.monotonic()

        # Display path: peek newest available before draining, or fallback to popped results
        newest = inference_worker.peek_newest()
        if newest is not None:
            display_pose = newest

        # Rep-counting path: drain ALL queued results in FIFO order (zero drops).
        results = inference_worker.pop_all_ordered()
        if results:
            rep_count_pose = results[-1]
            if display_pose is None:
                display_pose = results[-1]

        # Sample latest camera frame for lag reference.
        display_packet = camera.get_latest_frame(timeout=0.005)
        display_ts = display_packet.timestamp_sec if display_packet is not None else None

        if now - last_log >= 1.0:
            rq_pending = inference_worker.pending_count()
            cq_depth = camera._capture_queue.qsize()
            elapsed = now - start

            # Rep-counting lag: staleness of last FIFO-processed result.
            if rep_count_pose.timestamp_sec is not None and display_ts is not None:
                rep_lag = display_ts - rep_count_pose.timestamp_sec
            elif rep_count_pose.timestamp_sec is not None:
                rep_lag = now - rep_count_pose.timestamp_sec
            else:
                rep_lag = float("nan")

            # Display lag: staleness of the skeleton the visualizer would draw.
            if display_pose is not None and display_pose.timestamp_sec is not None and display_ts is not None:
                disp_lag = display_ts - display_pose.timestamp_sec
            elif display_pose is not None and display_pose.timestamp_sec is not None:
                disp_lag = now - display_pose.timestamp_sec
            else:
                disp_lag = float("nan")

            print(
                f"{elapsed:>7.1f}  {rq_pending:>7d}  {cq_depth:>8d}  "
                f"{rep_lag:>9.3f}  {disp_lag:>10.3f}  {len(results):>10d}"
            )
            last_log = now

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

        if now - start >= 20.0:
            break

        time.sleep(0.002)

    inference_worker.stop()
    camera.release()
    cv2.destroyAllWindows()

    print("\n[DIAG] Done.")
    print("Columns:")
    print("  RQ_pend    = rep-counting deque depth (results awaiting session_manager)")
    print("  CQ_depth   = capture queue depth (frames awaiting inference)")
    print("  rep_lag_s  = staleness of last rep-counting result vs. current camera frame")
    print("  disp_lag_s = staleness of display skeleton vs. current camera frame (~0 expected)")
    print("  rc_drained = rep-counting results drained this second")


if __name__ == "__main__":
    main()
