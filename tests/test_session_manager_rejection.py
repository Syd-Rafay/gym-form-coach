"""Round 7 regression: rejected reps (counted=False) must NOT increment session.left_reps/right_reps.

Root cause: session_manager.py incremented session.left_reps unconditionally on
left_rep_completed=True, ignoring res.left_counted.  The state machine's rep_count -= 1
fix from Round 6 was invisible to SessionManager's own counter.

These tests go through SessionManager.update() — the same layer where the live app
showed "REP #1" incorrectly after a cross-body cheat — not just the state machine layer.
"""

import unittest

from src.exercise.curl_state_machine import CurlThresholds
from src.exercise.curl_tracker import BicepCurlTracker
from src.geometry.metrics import SquatObservationMetrics
from src.pose.landmarks import Landmark, PoseResult
from src.session.models import SessionState
from src.session.session_manager import SessionManager


def _make_manager(use_wave_detector: bool = True) -> SessionManager:
    """Build a SessionManager wired directly to ACTIVE state, matching the live --direct-active flag."""
    thresholds = CurlThresholds(
        use_wave_detector=use_wave_detector,
        min_rep_duration_sec=0.40,
    )
    tracker = BicepCurlTracker(thresholds=thresholds)
    mgr = SessionManager(
        tracker=tracker,
        require_side_calibration=False,
        require_practice_calibration=False,
    )
    mgr.start_active_set(timestamp_sec=0.0)
    assert mgr.session.state == SessionState.ACTIVE
    return mgr


def _pose() -> PoseResult:
    """Valid PoseResult so setup_checker.check_active remains ALIGNED."""
    landmarks = [
        Landmark(id=11, name="left_shoulder", x=0.38, y=0.25, z=0.0, visibility=0.9),
        Landmark(id=12, name="right_shoulder", x=0.62, y=0.25, z=0.0, visibility=0.9),
        Landmark(id=13, name="left_elbow", x=0.38, y=0.55, z=0.0, visibility=0.9),
        Landmark(id=14, name="right_elbow", x=0.62, y=0.55, z=0.0, visibility=0.9),
        Landmark(id=15, name="left_wrist", x=0.38, y=0.75, z=0.0, visibility=0.9),
        Landmark(id=16, name="right_wrist", x=0.62, y=0.75, z=0.0, visibility=0.9),
        Landmark(id=23, name="left_hip", x=0.38, y=0.65, z=0.0, visibility=0.9),
        Landmark(id=24, name="right_hip", x=0.62, y=0.65, z=0.0, visibility=0.9),
    ]
    return PoseResult(landmarks=landmarks, has_pose=True)


def _metrics(
    l_angle: float,
    r_angle: float,
    lw: tuple,
    rw: tuple,
    ls: tuple = (0.38, 0.25),
    rs: tuple = (0.62, 0.25),
    le: tuple = (0.38, 0.55),
    re: tuple = (0.62, 0.55),
    body_scale: float = 1.25,
    upper_arm: float = 6.0,
) -> SquatObservationMetrics:
    return SquatObservationMetrics(
        left_elbow=l_angle,
        right_elbow=r_angle,
        left_upper_arm=upper_arm,
        right_upper_arm=upper_arm,
        left_wrist_pos=lw,
        right_wrist_pos=rw,
        left_shoulder_pos=ls,
        right_shoulder_pos=rs,
        left_elbow_pos=le,
        right_elbow_pos=re,
        body_scale=body_scale,
    )


class TestSessionManagerRejectsCrossBody(unittest.TestCase):
    """Verified at the SessionManager layer (not just state-machine) with use_wave_detector=True."""

    def test_cross_body_cheat_does_not_increment_right_reps(self) -> None:
        """Cross-body shoulder-touch must not increment session.right_reps (use_wave_detector=True)."""
        mgr = _make_manager(use_wave_detector=True)
        pose = _pose()

        # Right arm resting at (0.62, 0.75), left (opposite) shoulder at (0.38, 0.25)
        # Frame 0: extended rest
        mgr.update(pose, _metrics(
            l_angle=160.0, r_angle=160.0,
            lw=(0.38, 0.75), rw=(0.62, 0.75),
        ), timestamp_sec=0.0)

        # Frames 1-9: diagonal cross-body reach — right wrist travels toward left shoulder (0.38, 0.25)
        cb_trajectory = [
            (130.0, 0.58, 0.65),
            (100.0, 0.52, 0.55),
            (70.0,  0.46, 0.42),
            (45.0,  0.42, 0.28),
            (45.0,  0.42, 0.28),  # peak hold at opposite shoulder
            (70.0,  0.46, 0.42),
            (100.0, 0.52, 0.55),
            (130.0, 0.58, 0.65),
            (160.0, 0.62, 0.75),  # return to rest
        ]
        for step, (ang, rx, ry) in enumerate(cb_trajectory, start=1):
            mgr.update(pose, _metrics(
                l_angle=160.0, r_angle=ang,
                lw=(0.38, 0.75), rw=(rx, ry),
                # Right arm: right shoulder = (0.62, 0.25), contra = left shoulder (0.38, 0.25)
                ls=(0.38, 0.25), rs=(0.62, 0.25),
                le=(0.38, 0.55), re=(0.62, 0.55),
            ), timestamp_sec=step * 0.2)

        self.assertEqual(mgr.session.state, SessionState.ACTIVE)
        self.assertEqual(
            mgr.session.right_reps, 0,
            f"Cross-body cheat must NOT increment session.right_reps, got {mgr.session.right_reps}",
        )
        self.assertEqual(
            mgr.session.completed_reps, 0,
            f"completed_reps must be 0 after rejected rep, got {mgr.session.completed_reps}",
        )
        self.assertEqual(len(mgr.session.reps), 1, "Rep record must still be logged in session.reps")
        self.assertFalse(mgr.session.reps[-1].counted, "RepResult in session.reps must have counted=False")
        self.assertEqual(mgr.session.reps[-1].quality_status, "REJECTED")
        self.assertTrue(
            any("CROSS_BODY" in f or "EXCESSIVE_LATERAL_WRIST_DISPLACEMENT" in f
                for f in mgr.session.reps[-1].quality_faults),
            f"Expected CROSS_BODY fault in feedback, got: {mgr.session.reps[-1].quality_faults}",
        )

    def test_genuine_curl_increments_right_reps(self) -> None:
        """A genuine sagittal-plane curl DOES increment session.right_reps (use_wave_detector=True)."""
        mgr = _make_manager(use_wave_detector=True)
        pose = _pose()

        # Frame 0: extended rest
        mgr.update(pose, _metrics(
            l_angle=160.0, r_angle=160.0,
            lw=(0.38, 0.75), rw=(0.62, 0.75),
        ), timestamp_sec=0.0)

        # Frames 1-9: right arm curls in the sagittal plane — wrist stays at x=0.62 (no lateral drift)
        genuine_trajectory = [
            (130.0, 0.62, 0.65),
            (100.0, 0.62, 0.55),
            (70.0,  0.62, 0.45),
            (45.0,  0.62, 0.35),
            (45.0,  0.62, 0.35),  # peak hold
            (70.0,  0.62, 0.45),
            (100.0, 0.62, 0.55),
            (130.0, 0.62, 0.65),
            (160.0, 0.62, 0.75),
        ]
        for step, (ang, rx, ry) in enumerate(genuine_trajectory, start=1):
            mgr.update(pose, _metrics(
                l_angle=160.0, r_angle=ang,
                lw=(0.38, 0.75), rw=(rx, ry),
                ls=(0.38, 0.25), rs=(0.62, 0.25),
                le=(0.38, 0.55), re=(0.62, 0.55),
            ), timestamp_sec=step * 0.2)

        self.assertEqual(mgr.session.state, SessionState.ACTIVE)
        self.assertEqual(
            mgr.session.right_reps, 1,
            f"Genuine curl must increment session.right_reps to 1, got {mgr.session.right_reps}",
        )
        self.assertEqual(len(mgr.session.reps), 1)
        self.assertTrue(mgr.session.reps[-1].counted)
        self.assertEqual(mgr.session.reps[-1].quality_status, "VALID")

    def test_cross_body_cheat_left_arm_does_not_increment_left_reps(self) -> None:
        """Cross-body cheat on left arm must not increment session.left_reps (use_wave_detector=True)."""
        mgr = _make_manager(use_wave_detector=True)
        pose = _pose()

        mgr.update(pose, _metrics(
            l_angle=160.0, r_angle=160.0,
            lw=(0.38, 0.75), rw=(0.62, 0.75),
        ), timestamp_sec=0.0)

        # Left arm cross-body: left wrist travels toward right shoulder (0.62, 0.25)
        cb_trajectory = [
            (130.0, 0.42, 0.65),
            (100.0, 0.48, 0.55),
            (70.0,  0.54, 0.42),
            (45.0,  0.58, 0.28),
            (45.0,  0.58, 0.28),
            (70.0,  0.54, 0.42),
            (100.0, 0.48, 0.55),
            (130.0, 0.42, 0.65),
            (160.0, 0.38, 0.75),
        ]
        for step, (ang, lx, ly) in enumerate(cb_trajectory, start=1):
            mgr.update(pose, _metrics(
                l_angle=ang, r_angle=160.0,
                lw=(lx, ly), rw=(0.62, 0.75),
                ls=(0.38, 0.25), rs=(0.62, 0.25),
                le=(0.38, 0.55), re=(0.62, 0.55),
            ), timestamp_sec=step * 0.2)

        self.assertEqual(mgr.session.state, SessionState.ACTIVE)
        self.assertEqual(
            mgr.session.left_reps, 0,
            f"Cross-body cheat must NOT increment session.left_reps, got {mgr.session.left_reps}",
        )
        self.assertEqual(mgr.session.completed_reps, 0)
        self.assertEqual(len(mgr.session.reps), 1)
        self.assertFalse(mgr.session.reps[-1].counted)
        self.assertEqual(mgr.session.reps[-1].quality_status, "REJECTED")
        self.assertTrue(
            any("CROSS_BODY" in f or "EXCESSIVE_LATERAL_WRIST_DISPLACEMENT" in f
                for f in mgr.session.reps[-1].quality_faults),
            f"Expected CROSS_BODY fault in feedback, got: {mgr.session.reps[-1].quality_faults}",
        )


if __name__ == "__main__":
    unittest.main()
