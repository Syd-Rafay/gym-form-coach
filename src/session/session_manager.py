"""Session manager orchestrating the exercise lifecycle, calibration, and rep counting."""

from typing import Optional

from ..exercise.config import (
    CurlGripVariation,
    ExerciseConfig,
    GripVerificationResult,
    GripVerificationStatus,
)
from ..exercise.curl_tracker import BicepCurlTracker, CurlTrackingResult
from ..geometry.metrics import SquatObservationMetrics
from ..pose.landmarks import PoseResult
from ..setup.setup_checker import SetupChecker, SetupCondition, SetupFeedback
from ..setup.side_calibration import (
    ProfileOrientation,
    SideCalibrationFeedback,
    SidePostureChecker,
)
from .models import (
    RepCountingMode,
    SessionState,
    SideCalibrationBaseline,
    WorkoutSession,
)


class SessionManager:
    """Coordinates exercise configuration, positioning calibration, active reps, and set completion."""

    def __init__(
        self,
        config: Optional[ExerciseConfig] = None,
        setup_checker: Optional[SetupChecker] = None,
        side_checker: Optional[SidePostureChecker] = None,
        tracker: Optional[BicepCurlTracker] = None,
        invalid_frames_threshold: int = 5,
        recovery_frames_required: int = 8,
        max_invalid_frames: int = 90,
        side_baseline: Optional[SideCalibrationBaseline] = None,
        require_side_calibration: bool = True,
        front_transition_hold_sec: float = 0.4,
        max_front_transition_grace_frames: int = 2,
        max_front_transition_grace_sec: float = 0.3,
    ) -> None:
        """Initialize the session manager.

        Args:
            config: Exercise configuration and thresholds.
            setup_checker: Front positioning guide and readiness evaluator.
            side_checker: Side-view profile detector and sagittal torso posture evaluator.
            tracker: Dual-arm repetition and state tracker.
            invalid_frames_threshold: Consecutive hard-invalid frames before pausing set.
            recovery_frames_required: Consecutive valid frames before resuming paused set.
            max_invalid_frames: Maximum invalid frames (~3.0s at 30fps) before resetting to SETUP.
            side_baseline: Optional pre-existing SideCalibrationBaseline.
            require_side_calibration: Whether to require side calibration on cold start.
            front_transition_hold_sec: Minimum front-facing hold duration (sec) before entering SETUP.
            max_front_transition_grace_frames: Maximum consecutive non-front frames tolerated before hold reset.
            max_front_transition_grace_sec: Maximum continuous grace time in seconds before hold reset.
        """
        self.config: ExerciseConfig = config or ExerciseConfig()
        self.setup_checker: SetupChecker = setup_checker or SetupChecker(
            min_visibility=0.5
        )
        self.side_checker: SidePostureChecker = side_checker or SidePostureChecker()
        self.tracker: BicepCurlTracker = tracker or BicepCurlTracker(
            thresholds=self.config.thresholds
        )

        self.invalid_frames_threshold: int = invalid_frames_threshold
        self.recovery_frames_required: int = recovery_frames_required
        self.max_invalid_frames: int = max_invalid_frames
        self.require_side_calibration: bool = require_side_calibration
        self.front_transition_hold_sec: float = front_transition_hold_sec
        self.max_front_transition_grace_frames: int = max_front_transition_grace_frames
        self.max_front_transition_grace_sec: float = max_front_transition_grace_sec

        self._consecutive_invalid_frames: int = 0
        self._consecutive_recovery_frames: int = 0
        self._total_invalid_frames: int = 0
        self._front_transition_frames: int = 0
        self._front_transition_start_sec: Optional[float] = None
        self._front_transition_grace_frames: int = 0
        self._front_transition_grace_start_sec: Optional[float] = None

        self.side_baseline: Optional[SideCalibrationBaseline] = side_baseline

        if self.side_baseline is not None and self.side_baseline.is_calibrated:
            initial_state = SessionState.SETUP
        elif not self.require_side_calibration:
            initial_state = SessionState.SETUP
        else:
            initial_state = SessionState.SIDE_CALIBRATION

        self.session: WorkoutSession = WorkoutSession(
            exercise=self.config,
            state=initial_state,
            target_reps=self.config.target_reps,
            counting_mode=RepCountingMode.SIMULTANEOUS_PAIRS,
            grip_verification=GripVerificationResult(
                requested_variation=self.config.selected_variation,
                status=GripVerificationStatus.DEFERRED,
            ),
            side_baseline=self.side_baseline,
        )

        self._active_tracking_result: Optional[CurlTrackingResult] = None

    @property
    def state(self) -> SessionState:
        """Current session lifecycle state."""
        return self.session.state

    @property
    def active_tracking_result(self) -> Optional[CurlTrackingResult]:
        """Return the latest tracker evaluation result during ACTIVE mode."""
        return self._active_tracking_result

    @property
    def recovery_progress(self) -> float:
        """Return recovery completion ratio [0.0, 1.0]."""
        return min(1.0, self._consecutive_recovery_frames / max(1, self.recovery_frames_required))

    def select_variation(self, variation: CurlGripVariation) -> None:
        """Change the selected grip variation."""
        self.config.set_variation(variation)
        self.session.exercise = self.config
        self.session.grip_verification = GripVerificationResult(
            requested_variation=variation,
            status=GripVerificationStatus.DEFERRED,
        )

    def set_target_reps(self, target: int) -> None:
        """Update target repetition count."""
        if target < 1:
            raise ValueError(f"Target reps must be at least 1, got {target}")
        self.config.target_reps = target
        self.session.target_reps = target

    def set_counting_mode(self, mode: RepCountingMode) -> None:
        """Update repetition counting aggregation mode."""
        self.session.counting_mode = mode

    def start_active_set(self, timestamp_sec: float = 0.0) -> None:
        """Transition to ACTIVE, starting the repetition countdown.

        Accepts any pre-active state so SPACE bar and --direct-active work
        regardless of which calibration/setup stage the session is in.

        Args:
            timestamp_sec: Session timestamp when the active set began.
        """
        pre_active_states = (
            SessionState.READY,
            SessionState.SETUP,
            SessionState.SIDE_CALIBRATION,
            SessionState.TRANSITION_TO_FRONT,
        )
        if self.session.state in pre_active_states:
            self.session.state = SessionState.ACTIVE
            self.session.start_time = timestamp_sec
            self.session.left_reps = 0
            self.session.right_reps = 0
            self.session.reps.clear()
            self._consecutive_invalid_frames = 0
            self._consecutive_recovery_frames = 0
            self._total_invalid_frames = 0

    def cancel_active_set(self) -> None:
        """Cancel an active workout and return to SETUP."""
        if self.session.state in (
            SessionState.READY,
            SessionState.ACTIVE,
            SessionState.TEMPORARILY_INVALID,
            SessionState.RECOVERY,
        ):
            self.session.state = SessionState.SETUP
            self.session.start_time = None
            self.session.end_time = None
            self.setup_checker.reset()
            self.tracker.reset()
            self._consecutive_invalid_frames = 0
            self._consecutive_recovery_frames = 0
            self._total_invalid_frames = 0

    def update(
        self,
        pose: Optional[PoseResult],
        metrics: Optional[SquatObservationMetrics],
        timestamp_sec: float = 0.0,
    ) -> WorkoutSession:
        """Process a single video frame through the active session state.

        Args:
            pose: Standardized pose detection landmarks.
            metrics: Calculated joint angle metrics.
            timestamp_sec: Frame timestamp in seconds.

        Returns:
            WorkoutSession: Updated session model containing current status.
        """
        # 1. SIDE_CALIBRATION Stage (One-time sagittal torso posture capture)
        if self.session.state == SessionState.SIDE_CALIBRATION:
            side_feedback = self.side_checker.check(pose, metrics, timestamp_sec=timestamp_sec)
            self.session.side_feedback = side_feedback

            if self.side_checker.is_confirmed_ready:
                self.side_baseline = SideCalibrationBaseline(
                    sagittal_torso_angle=side_feedback.sagittal_torso_angle,
                    profile_direction=getattr(side_feedback.orientation, "value", str(side_feedback.orientation)),
                    is_calibrated=True,
                    timestamp_sec=timestamp_sec,
                )
                self.session.side_baseline = self.side_baseline
                self.session.state = SessionState.TRANSITION_TO_FRONT
                self.side_checker.detector.reset()
                self._front_transition_frames = 0
                self._front_transition_start_sec = None
                self._front_transition_grace_frames = 0
                self._front_transition_grace_start_sec = None

        # 2. TRANSITION_TO_FRONT Stage (Prompt user to face camera before front setup)
        elif self.session.state == SessionState.TRANSITION_TO_FRONT:
            orient = self.side_checker.detector.update(pose)
            is_front = orient in (ProfileOrientation.FRONT, ProfileOrientation.FRONT_FACING)

            if is_front:
                self._front_transition_frames += 1
                self._front_transition_grace_frames = 0
                self._front_transition_grace_start_sec = None

                if self._front_transition_start_sec is None:
                    self._front_transition_start_sec = timestamp_sec

                elapsed_front = max(0.0, timestamp_sec - self._front_transition_start_sec)
                if (
                    elapsed_front >= self.front_transition_hold_sec
                    and self._front_transition_frames >= 2
                ):
                    self.session.state = SessionState.SETUP
                    self.setup_checker.reset()
                    self._front_transition_frames = 0
                    self._front_transition_start_sec = None
                    self._front_transition_grace_frames = 0
                    self._front_transition_grace_start_sec = None
            else:
                # If a front-facing hold is in progress, enter grace period
                if self._front_transition_start_sec is not None:
                    self._front_transition_grace_frames += 1
                    if self._front_transition_grace_start_sec is None:
                        self._front_transition_grace_start_sec = timestamp_sec

                    grace_elapsed = max(0.0, timestamp_sec - self._front_transition_grace_start_sec)

                    # Only sustained non-front beyond grace allowance resets accumulated hold
                    if (
                        self._front_transition_grace_frames > self.max_front_transition_grace_frames
                        or grace_elapsed > self.max_front_transition_grace_sec
                    ):
                        self._front_transition_frames = 0
                        self._front_transition_start_sec = None
                        self._front_transition_grace_frames = 0
                        self._front_transition_grace_start_sec = None
                else:
                    self._front_transition_frames = 0
                    self._front_transition_start_sec = None
                    self._front_transition_grace_frames = 0
                    self._front_transition_grace_start_sec = None

        # 3. SETUP Stage (Front-facing sequential checkpoints)
        elif self.session.state == SessionState.SETUP:
            feedback = self.setup_checker.check(pose, metrics)
            self.session.setup_feedback = feedback

            if self.setup_checker.is_confirmed_ready:
                self.session.baseline = self.setup_checker.capture_baseline(pose, metrics)
                self.session.state = SessionState.READY

        # 4. READY Stage (position held; waiting for user curl movement or auto-transition)
        elif self.session.state == SessionState.READY:
            if self.session.baseline is None:
                self.session.baseline = self.setup_checker.capture_baseline(pose, metrics)

            l_angle = metrics.left_elbow if metrics else None
            r_angle = metrics.right_elbow if metrics else None
            curling_thresh = self.config.thresholds.curling_angle

            # Auto-transition into ACTIVE as soon as user begins curling
            if (l_angle is not None and l_angle < curling_thresh) or (
                r_angle is not None and r_angle < curling_thresh
            ):
                self.start_active_set(timestamp_sec)
                return self.update(pose, metrics, timestamp_sec=timestamp_sec)

            feedback = self.setup_checker.check(pose, metrics)
            self.session.setup_feedback = feedback

            # If user stepped away or dropped out of frame while in READY, revert to SETUP
            if not feedback.is_aligned and feedback.is_hard_invalid:
                self.session.state = SessionState.SETUP

        # 5. ACTIVE Stage (live rep counting with continuous position validation)
        elif self.session.state == SessionState.ACTIVE:
            if self.session.start_time is None:
                self.session.start_time = timestamp_sec

            self.session.elapsed_time = max(0.0, timestamp_sec - self.session.start_time)

            # Continuous Active Position Validation
            feedback = self.setup_checker.check_active(
                pose, metrics, baseline=self.session.baseline
            )
            self.session.setup_feedback = feedback

            if feedback.is_hard_invalid:
                self._consecutive_invalid_frames += 1
                if self._consecutive_invalid_frames >= self.invalid_frames_threshold:
                    # Transition to TEMPORARILY_INVALID and discard any uncompleted rep
                    self.session.state = SessionState.TEMPORARILY_INVALID
                    self.tracker.discard_in_progress_reps()
                    self._total_invalid_frames = 0
                    self._consecutive_recovery_frames = 0
                    return self.session
            else:
                self._consecutive_invalid_frames = 0

                # Multi-Signal Exercise Tracking
                l_raw = metrics.left_elbow if metrics else None
                r_raw = metrics.right_elbow if metrics else None
                l_upper = metrics.left_upper_arm if metrics else None
                r_upper = metrics.right_upper_arm if metrics else None
                l_wrist = metrics.left_wrist_pos if metrics else None
                r_wrist = metrics.right_wrist_pos if metrics else None
                l_wrist_3d = metrics.left_wrist_3d if metrics else None
                r_wrist_3d = metrics.right_wrist_3d if metrics else None
                l_sh_pos = metrics.left_shoulder_pos if metrics else None
                r_sh_pos = metrics.right_shoulder_pos if metrics else None
                l_sh_3d_x = metrics.left_shoulder_3d_x if metrics else None
                r_sh_3d_x = metrics.right_shoulder_3d_x if metrics else None
                l_el_pos = metrics.left_elbow_pos if metrics else None
                r_el_pos = metrics.right_elbow_pos if metrics else None
                l_el_3d = metrics.left_elbow_3d if metrics else None
                r_el_3d = metrics.right_elbow_3d if metrics else None
                body_scale = (
                    metrics.body_scale
                    if (metrics and metrics.body_scale is not None)
                    else (
                        self.session.baseline.proportions.scale
                        if (self.session.baseline and self.session.baseline.proportions)
                        else None
                    )
                )
                base_l_upper = self.session.baseline.left_upper_arm_angle if self.session.baseline else None
                base_r_upper = self.session.baseline.right_upper_arm_angle if self.session.baseline else None
                torso_val = metrics.torso if metrics else None
                base_torso = self.session.baseline.torso_angle if (self.session.baseline and hasattr(self.session.baseline, "torso_angle")) else None

                res = self.tracker.update(
                    left_elbow_raw=l_raw,
                    right_elbow_raw=r_raw,
                    timestamp_sec=timestamp_sec,
                    left_upper_arm_angle=l_upper,
                    right_upper_arm_angle=r_upper,
                    left_wrist_pos=l_wrist,
                    right_wrist_pos=r_wrist,
                    baseline_left_upper_arm=base_l_upper,
                    baseline_right_upper_arm=base_r_upper,
                    left_wrist_3d=l_wrist_3d,
                    right_wrist_3d=r_wrist_3d,
                    body_scale=body_scale,
                    left_shoulder_pos=l_sh_pos,
                    right_shoulder_pos=r_sh_pos,
                    left_shoulder_3d_x=l_sh_3d_x,
                    right_shoulder_3d_x=r_sh_3d_x,
                    left_elbow_pos=l_el_pos,
                    right_elbow_pos=r_el_pos,
                    left_elbow_3d=l_el_3d,
                    right_elbow_3d=r_el_3d,
                    torso_angle=torso_val,
                    baseline_torso_angle=base_torso,
                )
                self._active_tracking_result = res

                # Synchronize rep counts
                if res.left_rep_completed and res.latest_left_rep is not None:
                    self.session.left_reps += 1
                    self.session.reps.append(res.latest_left_rep)

                if res.right_rep_completed and res.latest_right_rep is not None:
                    self.session.right_reps += 1
                    self.session.reps.append(res.latest_right_rep)

                # Check set completion
                if self.session.completed_reps >= self.session.target_reps:
                    self.session.state = SessionState.COMPLETE
                    self.session.end_time = timestamp_sec

        # 6. TEMPORARILY_INVALID Stage
        elif self.session.state == SessionState.TEMPORARILY_INVALID:
            self._total_invalid_frames += 1
            if self._total_invalid_frames >= self.max_invalid_frames:
                # User absent for too long; return to front SETUP
                self.reset()
                return self.session

            feedback = self.setup_checker.check_active(
                pose, metrics, baseline=self.session.baseline
            )
            self.session.setup_feedback = feedback

            if not feedback.is_hard_invalid:
                # Posture recovered! Begin recovery hold debouncing
                self.session.state = SessionState.RECOVERY
                self._consecutive_recovery_frames = 1
                self._consecutive_invalid_frames = 0

        # 7. RECOVERY Stage
        elif self.session.state == SessionState.RECOVERY:
            feedback = self.setup_checker.check_active(
                pose, metrics, baseline=self.session.baseline
            )
            self.session.setup_feedback = feedback

            if feedback.is_hard_invalid:
                # Lost tracking again during recovery
                self.session.state = SessionState.TEMPORARILY_INVALID
                self._consecutive_recovery_frames = 0
            else:
                self._consecutive_recovery_frames += 1
                feedback.ready_progress = self.recovery_progress
                feedback.message = "Hold position to resume..."

                if self._consecutive_recovery_frames >= self.recovery_frames_required:
                    # Successfully recovered position! Resume ACTIVE set
                    self.session.state = SessionState.ACTIVE
                    self._consecutive_invalid_frames = 0
                    self._consecutive_recovery_frames = 0
                    feedback.message = "RESUMING SET!"

        # 8. COMPLETE Stage
        elif self.session.state == SessionState.COMPLETE:
            if self.session.end_time is not None and self.session.start_time is not None:
                self.session.elapsed_time = self.session.end_time - self.session.start_time

        return self.session

    def soft_start(
        self,
        pose: Optional[PoseResult],
        metrics: Optional[SquatObservationMetrics],
        timestamp_sec: float = 0.0,
    ) -> None:
        """Start a new set directly if current posture is valid, preserving side baseline.

        Evaluates current posture. If aligned and not hard-invalid, captures fresh baseline
        and transitions directly to READY. Otherwise, falls back to full front SETUP for re-approval.
        In both branches, resets the setup checker's internal readiness counters so state does
        not drift across repeated soft-started sets.

        Args:
            pose: Detected pose landmarks.
            metrics: Calculated joint angle metrics.
            timestamp_sec: Frame timestamp in seconds.
        """
        feedback = self.setup_checker.check(pose, metrics)
        if feedback.is_aligned and not feedback.is_hard_invalid:
            self.session.baseline = self.setup_checker.capture_baseline(pose, metrics)
            self.tracker.reset()
            self._active_tracking_result = None
            self.session.left_reps = 0
            self.session.right_reps = 0
            self.session.reps.clear()
            self.session.start_time = None
            self.session.end_time = None
            self.session.elapsed_time = 0.0
            self._consecutive_invalid_frames = 0
            self._consecutive_recovery_frames = 0
            self._total_invalid_frames = 0
            self.session.state = SessionState.READY
            self.setup_checker.reset()
        else:
            self.reset()

    def reset(self) -> None:
        """Reset the session manager for a new set, skipping side calibration if already calibrated."""
        self.setup_checker.reset()
        self.tracker.reset()
        self._active_tracking_result = None
        self._consecutive_invalid_frames = 0
        self._consecutive_recovery_frames = 0
        self._total_invalid_frames = 0
        self._front_transition_frames = 0
        self._front_transition_start_sec = None
        self._front_transition_grace_frames = 0
        self._front_transition_grace_start_sec = None

        # If side calibration has already been completed in this session run, skip directly to SETUP
        initial_state = (
            SessionState.SETUP
            if (self.side_baseline is not None and self.side_baseline.is_calibrated) or (not self.require_side_calibration)
            else SessionState.SIDE_CALIBRATION
        )

        self.session = WorkoutSession(
            exercise=self.config,
            state=initial_state,
            target_reps=self.config.target_reps,
            counting_mode=(
                self.session.counting_mode
                if hasattr(self, "session")
                else RepCountingMode.SIMULTANEOUS_PAIRS
            ),
            grip_verification=GripVerificationResult(
                requested_variation=self.config.selected_variation,
                status=GripVerificationStatus.DEFERRED,
            ),
            side_baseline=self.side_baseline,
        )

    def recalibrate_side(self) -> None:
        """Manually clear the side posture baseline and trigger side calibration."""
        self.side_baseline = None
        self.side_checker.reset()
        self._front_transition_frames = 0
        self._front_transition_start_sec = None
        self.reset()
        self.session.state = SessionState.SIDE_CALIBRATION
        self.session.side_baseline = None
