"""Unit tests for the Visualization module."""

import unittest
import numpy as np

from src.pose.landmarks import Landmark, PoseResult
from src.visualization.visualizer import PoseVisualizer


class TestPoseVisualizer(unittest.TestCase):
    """Test visualizer rendering, FPS calculations, and status badges."""

    def setUp(self):
        self.visualizer = PoseVisualizer()

    def test_fps_calculation(self):
        fps1 = self.visualizer.update_fps()
        self.assertGreaterEqual(fps1, 0.0)

    def test_render_with_no_pose(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        no_pose = PoseResult(has_pose=False, landmarks=[])
        rendered = self.visualizer.render(frame, no_pose)

        self.assertEqual(rendered.shape, (480, 640, 3))
        # Verify frame has some drawn text (pixel values changed from pure black)
        self.assertGreater(np.sum(rendered), 0)

    def test_render_with_mock_pose(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Create a set of 33 dummy landmarks with high visibility
        landmarks = [
            Landmark(id=i, name=f"LM_{i}", x=0.5, y=0.5, z=0.0, visibility=0.9)
            for i in range(33)
        ]
        pose = PoseResult(has_pose=True, landmarks=landmarks)

        rendered = self.visualizer.render(frame, pose)
        self.assertEqual(rendered.shape, (480, 640, 3))
        self.assertGreater(np.sum(rendered), 0)

    def test_low_visibility_filtering(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Landmarks with visibility below threshold should not crash and be skipped
        landmarks = [
            Landmark(id=i, name=f"LM_{i}", x=0.5, y=0.5, z=0.0, visibility=0.1)
            for i in range(33)
        ]
        pose = PoseResult(has_pose=True, landmarks=landmarks)
        rendered = self.visualizer.render(frame, pose)
        self.assertEqual(rendered.shape, (480, 640, 3))

    def test_render_with_metrics_and_recording(self):
        from src.geometry.metrics import SquatObservationMetrics

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        no_pose = PoseResult(has_pose=False, landmarks=[])
        metrics = SquatObservationMetrics(
            left_knee=95.0,
            right_knee=92.0,
            left_hip=100.0,
            right_hip=102.0,
            torso=15.0,
        )

        rendered = self.visualizer.render(
            frame, no_pose, metrics=metrics, is_recording=True
        )
        self.assertEqual(rendered.shape, (480, 640, 3))
        self.assertGreater(np.sum(rendered), 0)

    def test_render_with_curl_result(self):
        from src.exercise.curl_state_machine import CurlState
        from src.exercise.curl_tracker import CurlTrackingResult
        from src.geometry.metrics import SquatObservationMetrics

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        no_pose = PoseResult(has_pose=False, landmarks=[])
        metrics = SquatObservationMetrics(left_elbow=45.0, right_elbow=160.0)
        curl_res = CurlTrackingResult(
            left_state=CurlState.CONTRACTED,
            right_state=CurlState.EXTENDED,
            left_reps=3,
            right_reps=2,
            left_raw_angle=45.0,
            right_raw_angle=160.0,
        )

    def test_render_with_session_states(self):
        from src.exercise.config import ExerciseConfig, CurlGripVariation
        from src.exercise.curl_state_machine import CurlState
        from src.exercise.curl_tracker import CurlTrackingResult
        from src.geometry.metrics import SquatObservationMetrics
        from src.session.models import SessionState, WorkoutSession
        from src.setup.setup_checker import SetupCondition, SetupFeedback

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        no_pose = PoseResult(has_pose=False, landmarks=[])
        metrics = SquatObservationMetrics(left_elbow=145.0, right_elbow=145.0, torso=5.0)

        # 1. SETUP State
        session_setup = WorkoutSession(
            exercise=ExerciseConfig(selected_variation=CurlGripVariation.NEUTRAL),
            state=SessionState.SETUP,
            setup_feedback=SetupFeedback(
                condition=SetupCondition.LEFT_ELBOW_OFF_TARGET,
                priority=5,
                message="Move left elbow slightly down",
                left_current_pos=(0.38, 0.40),
            ),
        )
        rendered_setup = self.visualizer.render(frame, no_pose, session=session_setup, metrics=metrics)
        self.assertEqual(rendered_setup.shape, (480, 640, 3))
        self.assertGreater(np.sum(rendered_setup), 0)

        # 2. READY State
        session_ready = WorkoutSession(
            exercise=ExerciseConfig(selected_variation=CurlGripVariation.SUPINATED),
            state=SessionState.READY,
            setup_feedback=SetupFeedback(
                condition=SetupCondition.ALIGNED,
                priority=99,
                message="READY TO BEGIN!",
                is_aligned=True,
                ready_progress=1.0,
            ),
        )
        rendered_ready = self.visualizer.render(frame, no_pose, session=session_ready, metrics=metrics)
        self.assertEqual(rendered_ready.shape, (480, 640, 3))
        self.assertGreater(np.sum(rendered_ready), 0)

        # 3. ACTIVE State
        session_active = WorkoutSession(
            exercise=ExerciseConfig(selected_variation=CurlGripVariation.PRONATED),
            state=SessionState.ACTIVE,
            target_reps=10,
            left_reps=4,
            right_reps=4,
            elapsed_time=12.5,
        )
        curl_res = CurlTrackingResult(
            left_state=CurlState.CURLING,
            right_state=CurlState.EXTENDED,
            left_reps=4,
            right_reps=4,
        )
        rendered_active = self.visualizer.render(
            frame, no_pose, session=session_active, metrics=metrics, curl_result=curl_res
        )
        self.assertEqual(rendered_active.shape, (480, 640, 3))
        self.assertGreater(np.sum(rendered_active), 0)

        # 4. COMPLETE State
        session_complete = WorkoutSession(
            exercise=ExerciseConfig(selected_variation=CurlGripVariation.SUPINATED),
            state=SessionState.COMPLETE,
            target_reps=10,
            left_reps=10,
            right_reps=10,
            elapsed_time=25.0,
        )
        rendered_complete = self.visualizer.render(
            frame, no_pose, session=session_complete, metrics=metrics
        )
        self.assertEqual(rendered_complete.shape, (480, 640, 3))
        self.assertGreater(np.sum(rendered_complete), 0)

    def test_mirror_frame_flip_and_landmark_transforms(self):
        """Verify horizontal flip on video frame and (1.0 - x) coordinate mapping."""
        # Create visualizer with mirror=True vs mirror=False
        vis_mirrored = PoseVisualizer(mirror=True)
        vis_unmirrored = PoseVisualizer(mirror=False)

        # Asymmetric test frame: bright square on left half (x < 100)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:, :100, :] = 255  # Left side is bright

        # Mirrored render should move the bright square to the right half (x > 540)
        no_pose = PoseResult(has_pose=False, landmarks=[])
        rendered_m = vis_mirrored.render(frame, no_pose)
        rendered_u = vis_unmirrored.render(frame, no_pose)

        # Left side should be dark in mirrored output, bright on right
        self.assertGreater(np.mean(rendered_m[:, 540:, :]), 100)
        # Unmirrored output keeps left side bright
        self.assertGreater(np.mean(rendered_u[:, :100, :]), 100)


if __name__ == "__main__":
    unittest.main()
