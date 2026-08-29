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
from ..setup.setup_checker import SetupChecker, SetupFeedback
from .models import SessionState, WorkoutSession


class SessionManager:
    """Coordinates exercise configuration, positioning calibration, active reps, and set completion."""

    def __init__(
        self,
        config: Optional[ExerciseConfig] = None,
        setup_checker: Optional[SetupChecker] = None,
        tracker: Optional[BicepCurlTracker] = None,
    ) -> None:
        """Initialize the session manager.

        Args:
            config: Exercise configuration and thresholds.
            setup_checker: Positioning guide and readiness evaluator.
            tracker: Dual-arm repetition and state tracker.
        """
        self.config: ExerciseConfig = config or ExerciseConfig()
        self.setup_checker: SetupChecker = setup_checker or SetupChecker(
            min_visibility=self.config.thresholds.extension_angle  # uses standard min visibility
        )
        self.tracker: BicepCurlTracker = tracker or BicepCurlTracker(
            thresholds=self.config.thresholds
        )

        self.session: WorkoutSession = WorkoutSession(
            exercise=self.config,
            state=SessionState.SETUP,
            target_reps=self.config.target_reps,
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

    def start_active_set(self, timestamp_sec: float = 0.0) -> None:
        """Transition from READY/SETUP into ACTIVE mode and begin counting reps."""
        self.tracker.reset()
        self.session.state = SessionState.ACTIVE
        self.session.start_time = timestamp_sec
        self.session.left_reps = 0
        self.session.right_reps = 0
        self.session.reps.clear()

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
                self.session.state = SessionState.READY

        # 2. READY Stage (position held; waiting for user curl movement or auto-transition)
        elif self.session.state == SessionState.READY:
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
            if not feedback.is_aligned and feedback.condition in (
                SetupCondition.MISSING_LANDMARKS,
                SetupCondition.OUT_OF_FRAME,
            ):
                self.session.state = SessionState.SETUP

        # 3. ACTIVE Stage (live rep counting)
        elif self.session.state == SessionState.ACTIVE:
            if self.session.start_time is None:
                self.session.start_time = timestamp_sec

            self.session.elapsed_time = max(0.0, timestamp_sec - self.session.start_time)

            l_raw = metrics.left_elbow if metrics else None
            r_raw = metrics.right_elbow if metrics else None

            res = self.tracker.update(l_raw, r_raw, timestamp_sec=timestamp_sec)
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

        # 4. COMPLETE Stage
        elif self.session.state == SessionState.COMPLETE:
            if self.session.end_time is not None and self.session.start_time is not None:
                self.session.elapsed_time = self.session.end_time - self.session.start_time

        return self.session

    def reset(self) -> None:
        """Reset the session manager to clean SETUP state for a new set."""
        self.setup_checker.reset()
        self.tracker.reset()
        self._active_tracking_result = None
        self.session = WorkoutSession(
            exercise=self.config,
            state=SessionState.SETUP,
            target_reps=self.config.target_reps,
            grip_verification=GripVerificationResult(
                requested_variation=self.config.selected_variation,
                status=GripVerificationStatus.DEFERRED,
            ),
        )
