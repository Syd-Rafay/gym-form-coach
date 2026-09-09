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


    def test_render_setup_guide_with_v4_feedback_and_directional_arrows(self):
        """Regression test for Setup v4 rendering with priority arrows, regional colors, and chips."""
        from src.exercise.config import ExerciseConfig, CurlGripVariation
        from src.session.models import SessionState, WorkoutSession
        from src.setup.alignment_scorer import AlignmentScores, AlignmentState, RegionalAlignment, CheckpointStatus, SetupCheckpoint
        from src.setup.reference_body import AdaptiveReferencePose, BodyProportions
        from src.setup.setup_checker import SetupCondition, SetupFeedback

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        ref_pose = AdaptiveReferencePose(
            head=(0.5, 0.1),
            mid_shoulder=(0.5, 0.25),
            left_shoulder=(0.6, 0.25),
            right_shoulder=(0.4, 0.25),
            left_elbow=(0.62, 0.52),
            right_elbow=(0.38, 0.52),
            left_wrist=(0.62, 0.75),
            right_wrist=(0.38, 0.75),
            left_hip=(0.56, 0.65),
            right_hip=(0.44, 0.65),
            proportions=BodyProportions(shoulder_width=0.2, torso_length=0.4, upper_arm_length=0.27, forearm_length=0.23, hip_width=0.12, center_x=0.5, center_y=0.45),
        )

        regions = {
            "torso": RegionalAlignment(region_id="torso", name="Torso", score=1.0, state=AlignmentState.GREEN, is_required=True, passed=True),
            "shoulders": RegionalAlignment(region_id="shoulders", name="Shoulders", score=1.0, state=AlignmentState.GREEN, is_required=True, passed=True),
            "left_elbow": RegionalAlignment(region_id="left_elbow", name="Left Elbow", score=0.4, state=AlignmentState.RED, is_required=True, passed=False, priority_arrow=((0.75, 0.52), (0.62, 0.52))),
            "right_elbow": RegionalAlignment(region_id="right_elbow", name="Right Elbow", score=0.8, state=AlignmentState.YELLOW, is_required=True, passed=False),
        }

        scores = AlignmentScores(
            torso_score=1.0,
            shoulders_score=1.0,
            left_elbow_score=0.4,
            right_elbow_score=0.8,
            left_wrist_score=1.0,
            right_wrist_score=1.0,
            extension=1.0,
            orientation_score=1.0,
            framing=1.0,
            overall=0.82,
            all_required_green=False,
            regions=regions,
        )

        checkpoints = [
            CheckpointStatus(checkpoint=SetupCheckpoint.PERSON_DETECTED, step_number=1, name="PERSON", passed=True, state=AlignmentState.GREEN),
            CheckpointStatus(checkpoint=SetupCheckpoint.FRAMING, step_number=2, name="FRAME", passed=True, state=AlignmentState.GREEN),
            CheckpointStatus(checkpoint=SetupCheckpoint.BODY_ORIENTATION, step_number=3, name="ORIENTATION", passed=True, state=AlignmentState.GREEN),
            CheckpointStatus(checkpoint=SetupCheckpoint.TORSO_POSTURE, step_number=4, name="TORSO", passed=True, state=AlignmentState.GREEN),
            CheckpointStatus(checkpoint=SetupCheckpoint.SHOULDERS, step_number=5, name="SHOULDERS", passed=True, state=AlignmentState.GREEN),
            CheckpointStatus(checkpoint=SetupCheckpoint.ELBOWS, step_number=6, name="ELBOWS", passed=False, state=AlignmentState.RED, priority_arrow=((0.75, 0.52), (0.62, 0.52))),
            CheckpointStatus(checkpoint=SetupCheckpoint.WRISTS_FOREARMS, step_number=7, name="WRISTS", passed=True, state=AlignmentState.GREEN),
            CheckpointStatus(checkpoint=SetupCheckpoint.STARTING_POSITION, step_number=8, name="START_POS", passed=True, state=AlignmentState.GREEN),
        ]

        feedback = SetupFeedback(
            condition=SetupCondition.LEFT_ELBOW_OFF_TARGET,
            priority=6,
            message="Move left elbow slightly inward",
            is_aligned=False,
            scores=scores,
            reference_pose=ref_pose,
            active_step_index=6,
            total_steps=8,
            current_checkpoint=SetupCheckpoint.ELBOWS,
            checkpoint_statuses=checkpoints,
            priority_arrow=((0.75, 0.52), (0.62, 0.52)),
            highlight_region="left_elbow",
            ready_progress=0.0,
        )

        session = WorkoutSession(
            exercise=ExerciseConfig(selected_variation=CurlGripVariation.SUPINATED),
            state=SessionState.SETUP,
            setup_feedback=feedback,
        )

        no_pose = PoseResult(has_pose=False, landmarks=[])
        rendered = self.visualizer.render(frame, no_pose, session=session)
        self.assertEqual(rendered.shape, (720, 1280, 3))
        self.assertGreater(np.sum(rendered), 0)


class TestBilateralAndUnilateralHUD(unittest.TestCase):
    """Test branching of HUD elements between bilateral and unilateral exercises."""

    def setUp(self):
        self.visualizer = PoseVisualizer()
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)

    def test_render_active_hud_bilateral_squat_branch(self):
        from unittest.mock import patch
        import cv2
        from src.exercise.config import build_squat_config
        from src.exercise.squat_state_machine import SquatState
        from src.exercise.squat_tracker import SquatTrackingResult
        from src.geometry.metrics import SquatObservationMetrics
        from src.session.models import SessionState, WorkoutSession

        config = build_squat_config(target_reps=5)
        session = WorkoutSession(exercise=config, state=SessionState.ACTIVE, target_reps=5)
        metrics = SquatObservationMetrics(left_knee=85.0, right_knee=85.0, torso=15.0)
        squat_res = SquatTrackingResult(
            state=SquatState.DESCENDING,
            reps=2,
            smoothed_angle=85.0,
            phase_duration=1.2,
            tempo_feedback="Good Pace",
            knee_valgus_deviation=2.1,
            torso_deviation=4.5,
        )

        with patch.object(cv2, "putText", wraps=cv2.putText) as mock_putText:
            self.visualizer.draw_active_hud(
                self.frame,
                session=session,
                curl_result=squat_res,
                metrics=metrics,
            )
            drawn_strings = [call.args[1] for call in mock_putText.call_args_list]

        # Exact bilateral string assertions
        self.assertIn("State: DESCENDING", drawn_strings)
        self.assertIn("Tempo: 1.2s  |  Good Pace", drawn_strings)
        self.assertIn("REPS: 0 / 5 (5 remaining)", drawn_strings)
        self.assertIn("Knee:    85.0 deg (Valgus: 2.1d)", drawn_strings)
        self.assertIn("Torso:   15.0 deg (Dev: 4.5d)", drawn_strings)

        # Confirm unilateral L/R arm labels are NOT present
        self.assertFalse(any(s.startswith("L: ") for s in drawn_strings))
        self.assertFalse(any(" | R: " in s for s in drawn_strings))
        self.assertFalse(any("L Elbow:" in s for s in drawn_strings))
        self.assertFalse(any("R Elbow:" in s for s in drawn_strings))

    def test_render_active_hud_unilateral_curl_branch_preserved(self):
        from unittest.mock import patch
        import cv2
        from src.exercise.config import ExerciseConfig
        from src.exercise.curl_state_machine import CurlState
        from src.exercise.curl_tracker import CurlTrackingResult
        from src.geometry.metrics import SquatObservationMetrics
        from src.session.models import SessionState, WorkoutSession

        config = ExerciseConfig()
        session = WorkoutSession(exercise=config, state=SessionState.ACTIVE, target_reps=10)
        session.left_reps = 3
        session.right_reps = 2
        metrics = SquatObservationMetrics(left_elbow=75.0, right_elbow=160.0, torso=5.0)
        curl_res = CurlTrackingResult(
            left_state=CurlState.CURLING,
            right_state=CurlState.EXTENDED,
            left_reps=3,
            right_reps=2,
            left_phase_duration=1.1,
            right_phase_duration=1.5,
            left_smoothed_angle=75.0,
            right_smoothed_angle=160.0,
            left_upper_arm_deviation=3.2,
            right_upper_arm_deviation=1.8,
            left_tempo_status="ON_PACE",
        )

        with patch.object(cv2, "putText", wraps=cv2.putText) as mock_putText:
            self.visualizer.draw_active_hud(
                self.frame,
                session=session,
                curl_result=curl_res,
                metrics=metrics,
            )
            drawn_strings = [call.args[1] for call in mock_putText.call_args_list]

        # Exact unilateral string assertions
        self.assertIn("L: 3 (CURLING) | R: 2 (EXTENDED)", drawn_strings)
        self.assertIn("Tempo: L:1.1s R:1.5s  |  Pace OK", drawn_strings)
        self.assertIn("L Elbow: 75.0 deg (Dev: 3.2d)", drawn_strings)
        self.assertIn("R Elbow: 160.0 deg (Dev: 1.8d)", drawn_strings)
        self.assertIn("Torso:   5.0 deg", drawn_strings)

        # Confirm bilateral State: label is NOT present
        self.assertFalse(any(s.startswith("State: ") for s in drawn_strings))

    def test_render_complete_modal_bilateral(self):
        from unittest.mock import patch
        import cv2
        from src.exercise.config import build_squat_config
        from src.exercise.rep_result import RepResult
        from src.session.models import SessionState, WorkoutSession

        config = build_squat_config(target_reps=5)
        session = WorkoutSession(exercise=config, state=SessionState.COMPLETE, target_reps=5)
        session.reps = [
            RepResult(
                rep_number=i + 1,
                arm="bilateral",
                start_time=0.0,
                end_time=1.0,
                duration=1.0,
                start_angle=160.0,
                minimum_angle=80.0,
                final_angle=160.0,
                range_of_motion=80.0,
            )
            for i in range(5)
        ]

        with patch.object(cv2, "putText", wraps=cv2.putText) as mock_putText:
            self.visualizer.draw_complete_modal(self.frame, session)
            drawn_strings = [call.args[1] for call in mock_putText.call_args_list]

        self.assertIn("Total Rep Records: 5 Reps", drawn_strings)
        self.assertFalse(any("Left=" in s or "Right=" in s for s in drawn_strings))

    def test_render_complete_modal_unilateral_preserved(self):
        from unittest.mock import patch
        import cv2
        from src.exercise.config import ExerciseConfig
        from src.session.models import SessionState, WorkoutSession

        config = ExerciseConfig()
        session = WorkoutSession(exercise=config, state=SessionState.COMPLETE, target_reps=10)
        session.left_reps = 4
        session.right_reps = 5

        with patch.object(cv2, "putText", wraps=cv2.putText) as mock_putText:
            self.visualizer.draw_complete_modal(self.frame, session)
            drawn_strings = [call.args[1] for call in mock_putText.call_args_list]

        self.assertIn("Total Rep Records: Left=4  Right=5", drawn_strings)


if __name__ == "__main__":
    unittest.main()
