"""Synthetic back-pressure and ordering tests for the decoupled capture/inference pipeline.

Verifies that when pose inference falls behind camera frame acquisition:
1. Backlog builds up in the queue without frames being dropped.
2. Every captured frame produces exactly one PoseResult (Completeness).
3. PoseResults emerge in strict FIFO chronological order (Ordering).
4. Each PoseResult retains its original capture timestamp and frame index (Timestamp fidelity).
5. Display polling via camera.get_latest_frame() is non-destructive to queued inference frames.
"""

import queue
import time
import unittest
from unittest.mock import MagicMock
import numpy as np

from src.camera.camera import Camera, FramePacket
from src.main import PoseInferenceWorker
from src.pose.estimator import PoseEstimator
from src.pose.landmarks import PoseResult


class TestCaptureInferenceBackpressure(unittest.TestCase):
    """Test suite exercising back-pressure, backlog buffering, ordering, and timestamp fidelity."""

    def test_backpressure_completeness_ordering_and_timestamp_fidelity(self):
        """Simulate burst frame arrival against a slower inference worker.

        Asserts:
        - Backlog of at least 5-10 frames builds up during burst.
        - Completeness: Exactly N results for N input frames (0 dropped).
        - Ordering: Sequential frame_index and strictly monotonic timestamps.
        - Timestamp fidelity: Each result retains original acquisition timestamp_sec.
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

        try:
            # 1. Feed a burst of 20 frames as fast as possible (< 2ms total)
            sent_packets = []
            for i in range(1, num_burst_frames + 1):
                ts = base_timestamp + (i * frame_interval)
                dummy_frame = np.full((64, 64, 3), fill_value=i, dtype=np.uint8)
                packet = FramePacket(frame=dummy_frame, timestamp_sec=ts, frame_index=i)
                sent_packets.append(packet)
                camera._enqueue_packet(packet)

            # 2. Verify that back-pressure created a significant backlog in the capture queue
            backlog_observed = camera._capture_queue.qsize()
            self.assertGreaterEqual(
                backlog_observed,
                8,
                f"Expected backlog of at least 8 frames during burst, observed {backlog_observed}",
            )

            # 3. Drain all results from the worker's results_queue as they finish
            drained_results = []
            start_drain_time = time.monotonic()
            timeout_sec = 2.0  # 20 frames * 15ms = 300ms nominal; 2.0s is plenty

            while len(drained_results) < num_burst_frames:
                if time.monotonic() - start_drain_time > timeout_sec:
                    break
                try:
                    res = worker.results_queue.get(timeout=0.05)
                    drained_results.append(res)
                except queue.Empty:
                    continue

            # 4. Assert Completeness
            self.assertEqual(
                len(drained_results),
                num_burst_frames,
                f"Completeness failed: expected {num_burst_frames} results, got {len(drained_results)}. "
                f"Dropped frames count: {camera.dropped_frames_count}",
            )
            self.assertEqual(
                camera.dropped_frames_count,
                0,
                "Expected 0 dropped frames in capture queue within buffer capacity",
            )

            # 5. Assert Ordering
            received_indices = [r.frame_index for r in drained_results]
            expected_indices = list(range(1, num_burst_frames + 1))
            self.assertEqual(
                received_indices,
                expected_indices,
                f"Ordering failed: expected {expected_indices}, got {received_indices}",
            )

            # 6. Assert Timestamp Fidelity
            for idx, res in enumerate(drained_results):
                expected_pkt = sent_packets[idx]
                self.assertIsNotNone(res.timestamp_sec)
                self.assertAlmostEqual(
                    res.timestamp_sec,
                    expected_pkt.timestamp_sec,
                    places=5,
                    msg=f"Timestamp fidelity failed for frame {res.frame_index}: "
                    f"expected {expected_pkt.timestamp_sec}, got {res.timestamp_sec}",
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
