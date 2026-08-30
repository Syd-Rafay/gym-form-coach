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
from .models import RepCountingMode, SessionState, WorkoutSession


class SessionManager:
    """Coordinates exercise configuration, positioning calibration, active reps, and set completion."""

    def __init__(
        self,
        config: Optional[ExerciseConfig] = None,
        setup_checker: Optional[SetupChecker] = None,
        tracker: Optional[BicepCurlTracker] = None,
        invalid_frames_threshold: int = 5,
        recovery_frames_required: int = 8,
        max_invalid_frames: int = 90,
    ) -> None:
        """Initialize the session manager.

        Args:
            config: Exercise configuration and thresholds.
            setup_checker: Positioning guide and readiness evaluator.
            tracker: Dual-arm repetition and state tracker.
            invalid_frames_threshold: Consecutive hard-invalid frames before pausing set.
            recovery_frames_required: Consecutive valid frames before resuming paused set.
            max_invalid_frames: Maximum invalid frames (~3.0s at 30fps) before resetting to SETUP.
        """
        self.config: ExerciseConfig = config or ExerciseConfig()
        self.setup_checker: SetupChecker = setup_checker or SetupChecker(
            min_visibility=0.5
        )
        self.tracker: BicepCurlTracker = tracker or BicepCurlTracker(
            thresholds=self.config.thresholds
        )

        self.invalid_frames_threshold: int = invalid_frames_threshold
        self.recovery_frames_required: int = recovery_frames_required
        self.max_invalid_frames: int = max_invalid_frames

        self._consecutive_invalid_frames: int = 0
        self._consecutive_recovery_frames: int = 0
        self._total_invalid_frames: int = 0

        self.session: WorkoutSession = WorkoutSession(
            exercise=self.config,
            state=SessionState.SETUP,
            target_reps=self.config.target_reps,
            counting_mode=RepCountingMode.MAX_EITHER,
            grip_verification=GripVerificationResult(
                requested_variation=self.config.selected_variation,
                status=GripVerificationStatus.DEFERRED,
            ),
        )

        self._active_tracking_result: Optional[CurlTrackingResult] = None

    @property
    def state(self) -> SessionState:
        """Return the current session state."""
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
        """Transition from READY/SETUP into ACTIVE mode and begin counting reps."""
        self.tracker.reset()
        self.session.state = SessionState.ACTIVE
        self.session.start_time = timestamp_sec
        self.session.left_reps = 0
        self.session.right_reps = 0
        self.session.reps.clear()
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
        # 1. SETUP Stage
        if self.session.state == SessionState.SETUP:
            feedback = self.setup_checker.check(pose, metrics)
            self.session.setup_feedback = feedback

            if self.setup_checker.is_confirmed_ready:
                self.session.baseline = self.setup_checker.capture_baseline(pose, metrics)
                self.session.state = SessionState.READY

        # 2. READY Stage (position held; waiting for user curl movement or auto-transition)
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

        # 3. ACTIVE Stage (live rep counting with continuous position validation)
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
                base_l_upper = self.session.baseline.left_upper_arm_angle if self.session.baseline else None
                base_r_upper = self.session.baseline.right_upper_arm_angle if self.session.baseline else None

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
                )
                self._active_tracking_result = res

                # Synchronize rep counts
                if res.left_rep_completed and res.latest_left_rep is not None:
                    self.session.add_rep(res.latest_left_rep)

                if res.right_rep_completed and res.latest_right_rep is not None:
                    self.session.add_rep(res.latest_right_rep)

                # Check if set target reached
                if self.session.is_completed:
                    self.session.state = SessionState.COMPLETE
                    self.session.end_time = timestamp_sec

        # 4. TEMPORARILY_INVALID Stage (paused due to missing landmarks or leaving frame)
        elif self.session.state == SessionState.TEMPORARILY_INVALID:
            self._total_invalid_frames += 1
            if self._total_invalid_frames >= self.max_invalid_frames:
                # Timeout: lost tracking for too long (~3.0s). Full reset to SETUP
                self.reset()
                return self.session

            feedback = self.setup_checker.check_active(
                pose, metrics, baseline=self.session.baseline
            )
            self.session.setup_feedback = feedback

            if not feedback.is_hard_invalid:
                # User returned to frame with usable pose
                self.session.state = SessionState.RECOVERY
                self._consecutive_recovery_frames = 1

        # 5. RECOVERY Stage (debouncing valid position hold before resuming ACTIVE)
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

        # 6. COMPLETE Stage
        elif self.session.state == SessionState.COMPLETE:
            if self.session.end_time is not None and self.session.start_time is not None:
                self.session.elapsed_time = self.session.end_time - self.session.start_time

        return self.session

    def reset(self) -> None:
        """Reset the session manager to clean SETUP state for a new set."""
        self.setup_checker.reset()
        self.tracker.reset()
        self._active_tracking_result = None
        self._consecutive_invalid_frames = 0
        self._consecutive_recovery_frames = 0
        self._total_invalid_frames = 0
        self.session = WorkoutSession(
            exercise=self.config,
            state=SessionState.SETUP,
            target_reps=self.config.target_reps,
            counting_mode=self.session.counting_mode if hasattr(self, "session") else RepCountingMode.MAX_EITHER,
            grip_verification=GripVerificationResult(
                requested_variation=self.config.selected_variation,
                status=GripVerificationStatus.DEFERRED,
            ),
        )

