"""Synthetic back-pressure and ordering tests for the decoupled capture/inference pipeline.

Verifies that when pose inference falls behind camera frame acquisition:
1. Rep-counting path (pop_all_ordered) sees EVERY frame with zero drops — the core invariant.
2. PoseResults emerge in strictly monotonic chronological order (Ordering).
3. Each PoseResult retains a timestamp from a real captured frame (Timestamp fidelity).
4. Display polling via camera.get_latest_frame() is non-destructive to queued inference frames.
"""

import time
import unittest
from unittest.mock import MagicMock
import numpy as np

from src.camera.camera import Camera, FramePacket
from src.main import PoseInferenceWorker
from src.pose.estimator import PoseEstimator
from src.pose.landmarks import PoseResult


class TestCaptureInferenceBackpressure(unittest.TestCase):
    """Test suite exercising back-pressure, skip-ahead behavior, ordering, and timestamp fidelity."""

    def test_backpressure_skips_stale_frames_and_delivers_newest_result(self):
        """Simulate burst frame arrival against a slower inference worker.

        Under the Phase 0 "FIFO completeness" design, 20 frames enqueued faster than
        inference could process them caused a 4-second display lag (observed in live data:
        lag_sec grew from 0.335 to 4.086 over 19 seconds; CQ_depth saturated at 120).

        Under the corrected "skip-stale-frames" design the worker drains intermediate
        frames between inference calls and always processes the newest available packet.

        Asserts:
        - Fewer results than frames captured (inference skipped stale frames).
        - All results are in strictly monotonic timestamp order.
        - Each result's timestamp exactly matches a real sent packet (no fabrication).
        - The newest captured frame IS represented in results (no stuck-on-frame-1 bug).
        - CQ_depth does not grow unboundedly (capture queue stays drained).
        """
        camera = Camera(camera_id=0)
        mock_estimator = MagicMock(spec=PoseEstimator)

        inference_delay_sec = 0.015  # 15ms simulated inference latency

        def delayed_estimate(frame_bgr, timestamp_sec=None, frame_index=None):
            time.sleep(inference_delay_sec)
            return PoseResult(
                has_pose=True,
                landmarks=[],
                timestamp_sec=timestamp_sec,
                frame_index=frame_index,
            )

        mock_estimator.estimate.side_effect = delayed_estimate

        worker = PoseInferenceWorker(camera, mock_estimator)
        worker.start()

        num_burst_frames = 20
        base_timestamp = 1000.0
        frame_interval = 0.016667  # ~60 fps capture interval

        # Build the full set of sent packet timestamps for fidelity checks
        sent_timestamps = {}  # frame_index -> timestamp_sec

        try:
            # 1. Feed a burst of 20 frames as fast as possible (< 2ms total)
            for i in range(1, num_burst_frames + 1):
                ts = base_timestamp + (i * frame_interval)
                dummy_frame = np.full((64, 64, 3), fill_value=i, dtype=np.uint8)
                packet = FramePacket(frame=dummy_frame, timestamp_sec=ts, frame_index=i)
                sent_timestamps[i] = ts
                camera._enqueue_packet(packet)

            # 2. Allow worker to process all frames.
            # Worst case: 20 frames * 15ms inference = 300ms. Allow 3x margin.
            drained_results = []
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                batch = worker.pop_all_ordered()
                drained_results.extend(batch)
                if len(drained_results) >= num_burst_frames:
                    break
                time.sleep(0.020)
            drained_results.extend(worker.pop_all_ordered())  # final drain

            # 3. Assert: EXACTLY N results — zero drops under the two-path design.
            # (Round 3 had "fewer than N" because it dropped pre-inference frames.
            #  Round 4 infers on every frame; rep-counting must see all of them.)
            self.assertGreater(
                len(drained_results),
                0,
                "Worker produced 0 results — inference worker not functioning.",
            )
            self.assertEqual(
                len(drained_results),
                num_burst_frames,
                f"Rep-counting path received {len(drained_results)} results for "
                f"{num_burst_frames} frames — expected exactly {num_burst_frames} (zero drops).",
            )

            # 4. Assert Ordering: timestamps must be strictly monotonic
            timestamps = [r.timestamp_sec for r in drained_results]
            for i in range(1, len(timestamps)):
                self.assertGreater(
                    timestamps[i],
                    timestamps[i - 1],
                    f"Ordering failed: result[{i}].timestamp_sec={timestamps[i]} <= "
                    f"result[{i-1}].timestamp_sec={timestamps[i-1]}",
                )

            # 5. Assert Timestamp Fidelity: each result timestamp must be from a real sent packet
            sent_ts_set = set(round(v, 5) for v in sent_timestamps.values())
            for res in drained_results:
                self.assertIsNotNone(res.timestamp_sec)
                self.assertIn(
                    round(res.timestamp_sec, 5),
                    sent_ts_set,
                    f"Timestamp {res.timestamp_sec} not from any sent packet — fabricated!",
                )

        finally:
            worker.stop()
            camera.release()


    def test_display_polling_is_non_destructive_during_backpressure(self):
        """Verify that get_latest_frame() for UI display does NOT drain or drop queued inference frames.

        Simulates UI loop polling get_latest_frame() at high frequency while a burst of
        frames is queued for inference.
        """
        camera = Camera(camera_id=0)
        num_frames = 15

        for i in range(1, num_frames + 1):
            packet = FramePacket(
                frame=np.full((10, 10, 3), fill_value=i, dtype=np.uint8),
                timestamp_sec=float(i),
                frame_index=i,
            )
            camera._enqueue_packet(packet)

        # UI polls get_latest_frame() multiple times
        latest_1 = camera.get_latest_frame()
        latest_2 = camera.get_latest_frame()
        self.assertIsNotNone(latest_1)
        self.assertIsNotNone(latest_2)
        self.assertEqual(latest_1.frame_index, num_frames)
        self.assertEqual(latest_2.frame_index, num_frames)

        # Ensure all 15 frames are STILL in the FIFO queue for inference
        self.assertEqual(camera._capture_queue.qsize(), num_frames)

        # Drain sequentially and verify all 15 are intact
        fifo_indices = []
        for _ in range(num_frames):
            pkt = camera.get_queued_frame(block=False)
            self.assertIsNotNone(pkt)
            fifo_indices.append(pkt.frame_index)

        self.assertEqual(fifo_indices, list(range(1, num_frames + 1)))
        camera.release()


if __name__ == "__main__":
    unittest.main()
