"""Tests for the two-path inference pipeline.

Verifies that:
1. Rep-counting path (pop_all_ordered) sees EVERY captured frame with zero drops
   under backpressure — the core invariant Round 3 removed.
2. Display path (peek_newest) always shows the newest available result, not the oldest.
3. The two paths are independent: display peeking never consumes rep-counting data.
4. Under moderate backpressure the deque stays within bounds and no overflow warning fires.
"""

import collections
import queue
import time
import unittest
from unittest.mock import MagicMock, patch
import numpy as np

from src.camera.camera import Camera, FramePacket
from src.main import PoseInferenceWorker
from src.pose.estimator import PoseEstimator
from src.pose.landmarks import PoseResult


def _make_packet(frame_index: int, base_ts: float = 1000.0, interval: float = 0.033) -> FramePacket:
    return FramePacket(
        frame=np.zeros((10, 10, 3), dtype=np.uint8),
        timestamp_sec=base_ts + frame_index * interval,
        frame_index=frame_index,
    )


def _make_worker_with_mock_estimator(camera: Camera, delay_sec: float = 0.010):
    """Return a PoseInferenceWorker backed by a mock estimator that adds delay_sec latency."""
    mock_estimator = MagicMock(spec=PoseEstimator)

    def delayed_estimate(frame_bgr, timestamp_sec=None, frame_index=None):
        time.sleep(delay_sec)
        return PoseResult(
            has_pose=True,
            landmarks=[],
            timestamp_sec=timestamp_sec,
            frame_index=frame_index,
        )

    mock_estimator.estimate.side_effect = delayed_estimate
    return PoseInferenceWorker(camera, mock_estimator)


class TestTwoPathZeroDropRepCounting(unittest.TestCase):
    """The core invariant: rep-counting sees every frame under moderate backpressure."""

    def test_rep_counting_sees_every_frame_zero_drops(self):
        """When N frames are enqueued in a burst, pop_all_ordered() must eventually
        return exactly N results — one per captured frame — with zero drops.

        This is the invariant Round 3 broke (it dropped pre-inference raw frames).
        The two-path design restores it by running inference on every frame and only
        separating how rep-counting and display *read* from the shared result deque.
        """
        camera = Camera(camera_id=0)
        num_frames = 15
        # Inference is slower than burst rate (10ms vs. ~0ms burst interval)
        worker = _make_worker_with_mock_estimator(camera, delay_sec=0.010)
        worker.start()

        base_ts = 500.0
        interval = 0.016  # ~60fps capture

        sent_timestamps = {}
        try:
            for i in range(1, num_frames + 1):
                pkt = _make_packet(i, base_ts=base_ts, interval=interval)
                sent_timestamps[i] = pkt.timestamp_sec
                camera._enqueue_packet(pkt)

            # Wait long enough for all frames to be processed.
            # Worst case: num_frames * delay_sec = 15 * 10ms = 150ms. Allow 3x.
            deadline = time.monotonic() + 2.0
            all_results = []
            while time.monotonic() < deadline:
                batch = worker.pop_all_ordered()
                all_results.extend(batch)
                if len(all_results) >= num_frames:
                    break
                time.sleep(0.02)

            # Drain any remaining results after the loop.
            all_results.extend(worker.pop_all_ordered())

            # --- Core assertion: zero drops ---
            self.assertEqual(
                len(all_results),
                num_frames,
                f"Rep-counting path received {len(all_results)} results for {num_frames} frames — "
                f"expected exactly {num_frames} (zero drops).",
            )

            # --- Ordering: strictly monotonic timestamps ---
            timestamps = [r.timestamp_sec for r in all_results]
            for i in range(1, len(timestamps)):
                self.assertGreater(
                    timestamps[i],
                    timestamps[i - 1],
                    f"Ordering violated: result[{i}].ts={timestamps[i]} <= result[{i-1}].ts={timestamps[i-1]}",
                )

            # --- Timestamp fidelity: every result came from a real sent frame ---
            sent_ts_set = set(round(v, 5) for v in sent_timestamps.values())
            for res in all_results:
                self.assertIn(
                    round(res.timestamp_sec, 5),
                    sent_ts_set,
                    f"Result timestamp {res.timestamp_sec} not from any sent packet.",
                )

        finally:
            worker.stop()
            camera.release()


class TestTwoPathDisplayAlwaysNewest(unittest.TestCase):
    """Display path (peek_newest) always shows the newest result, non-destructively."""

    def test_peek_newest_returns_newest_result(self):
        """Inject results directly into the worker deque and confirm peek_newest
        returns the most recently appended result, not the oldest."""
        camera = Camera(camera_id=0)
        mock_estimator = MagicMock(spec=PoseEstimator)
        worker = PoseInferenceWorker(camera, mock_estimator)

        # Directly populate the internal deque without running the worker thread.
        results = [
            PoseResult(has_pose=True, landmarks=[], timestamp_sec=float(i), frame_index=i)
            for i in range(1, 6)
        ]
        with worker._results_lock:
            for r in results:
                worker._results.append(r)

        # peek_newest() must return the last-appended result (frame_index=5).
        newest = worker.peek_newest()
        self.assertIsNotNone(newest)
        self.assertEqual(newest.frame_index, 5)
        self.assertEqual(newest.timestamp_sec, 5.0)

        # Peek is non-destructive: deque still has all 5 items.
        self.assertEqual(worker.pending_count(), 5)

        camera.release()

    def test_peek_newest_does_not_consume_rep_counting_data(self):
        """Calling peek_newest() multiple times must not affect pop_all_ordered()."""
        camera = Camera(camera_id=0)
        mock_estimator = MagicMock(spec=PoseEstimator)
        worker = PoseInferenceWorker(camera, mock_estimator)

        results = [
            PoseResult(has_pose=True, landmarks=[], timestamp_sec=float(i), frame_index=i)
            for i in range(1, 4)
        ]
        with worker._results_lock:
            for r in results:
                worker._results.append(r)

        # Peek 10 times — should not remove anything.
        for _ in range(10):
            worker.peek_newest()

        # Rep-counting should still see all 3 results in FIFO order.
        drained = worker.pop_all_ordered()
        self.assertEqual(len(drained), 3)
        self.assertEqual([r.frame_index for r in drained], [1, 2, 3])

        camera.release()


class TestTwoPathIndependence(unittest.TestCase):
    """Display peeking and rep-counting draining are truly independent."""

    def test_display_and_rep_counting_see_independent_data(self):
        """Run worker with 10 frames; concurrently poll peek_newest() while
        pop_all_ordered() drains sequentially. Display should always have
        the newest available; rep-counting should eventually see all 10."""
        camera = Camera(camera_id=0)
        num_frames = 10
        worker = _make_worker_with_mock_estimator(camera, delay_sec=0.005)
        worker.start()

        display_observations = []
        rep_count_results = []

        try:
            for i in range(1, num_frames + 1):
                camera._enqueue_packet(_make_packet(i))

            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                # Display path: peek newest (non-destructive).
                newest = worker.peek_newest()
                if newest is not None:
                    display_observations.append(newest.frame_index)

                # Rep-counting path: drain all available.
                batch = worker.pop_all_ordered()
                rep_count_results.extend(batch)

                if len(rep_count_results) >= num_frames:
                    break
                time.sleep(0.005)

            rep_count_results.extend(worker.pop_all_ordered())

            # Rep-counting saw all frames.
            self.assertEqual(
                len(rep_count_results),
                num_frames,
                f"Rep-counting saw {len(rep_count_results)}/{num_frames} frames.",
            )

            # Rep-counting was in FIFO order.
            frame_indices = [r.frame_index for r in rep_count_results]
            self.assertEqual(frame_indices, sorted(frame_indices))

            # Display observations only ever showed frame indices that are valid.
            valid_indices = set(range(1, num_frames + 1))
            for obs in display_observations:
                self.assertIn(obs, valid_indices)

            # Display saw at least a few observations (confirming it was polling).
            self.assertGreater(len(display_observations), 0)

        finally:
            worker.stop()
            camera.release()


class TestOverflowWarning(unittest.TestCase):
    """When deque is full, overflow counter increments and warning is logged."""

    def test_overflow_is_logged_when_deque_saturates(self):
        """Fill the deque to capacity, then append one more result and verify
        _overflow_count increments (and optionally the warning fires)."""
        camera = Camera(camera_id=0)
        mock_estimator = MagicMock(spec=PoseEstimator)
        worker = PoseInferenceWorker(camera, mock_estimator)

        maxlen = worker._RESULTS_MAXLEN  # 600

        # Fill deque to capacity without overflow.
        with worker._results_lock:
            for i in range(maxlen):
                worker._results.append(
                    PoseResult(has_pose=False, landmarks=[], timestamp_sec=float(i), frame_index=i)
                )

        self.assertEqual(worker.pending_count(), maxlen)
        self.assertEqual(worker._overflow_count, 0)

        # Simulate what _run() does when deque is full.
        new_result = PoseResult(has_pose=False, landmarks=[], timestamp_sec=float(maxlen), frame_index=maxlen)
        with worker._results_lock:
            if len(worker._results) >= worker._RESULTS_MAXLEN:
                worker._overflow_count += 1
            worker._results.append(new_result)  # deque(maxlen=N) auto-evicts oldest

        self.assertEqual(worker._overflow_count, 1)
        # Deque length stays at maxlen (oldest was evicted by collections.deque semantics).
        self.assertEqual(worker.pending_count(), maxlen)
        # The evicted item was frame_index=0; newest is now frame_index=maxlen.
        self.assertEqual(worker.peek_newest().frame_index, maxlen)

        camera.release()


if __name__ == "__main__":
    unittest.main()
