"""Session manager orchestrating the exercise lifecycle, calibration, and rep counting."""

import copy
from typing import TYPE_CHECKING, Any, List, Optional, Tuple, Union

if TYPE_CHECKING:
    from ..recording.recorder import AngleRecorder

from ..exercise.config import (
    CurlGripVariation,
    ExerciseConfig,
    ExerciseType,
    GripVerificationResult,
    GripVerificationStatus,
)
from ..exercise.curl_state_machine import CurlThresholds
from ..exercise.curl_tracker import BicepCurlTracker, CurlTrackingResult
from ..exercise.rep_result import RepResult
from ..exercise.squat_state_machine import SquatThresholds
from ..exercise.squat_tracker import SquatTracker, SquatTrackingResult
from ..exercise.tempo import TempoTarget
from ..geometry.metrics import SquatObservationMetrics
from ..pose.landmarks import PoseResult
from ..setup.setup_checker import SetupChecker, SetupCondition, SetupFeedback
from ..setup.side_calibration import (
    ProfileOrientation,
    SideCalibrationFeedback,
    SidePostureChecker,
)
from .models import (
    PostRepFeedback,
    PracticeRepCalibration,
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
        tracker: Optional[Union[BicepCurlTracker, SquatTracker]] = None,
        invalid_frames_threshold: int = 5,
        recovery_frames_required: int = 8,
        max_invalid_frames: int = 90,
        side_baseline: Optional[SideCalibrationBaseline] = None,
        require_side_calibration: bool = True,
        front_transition_hold_sec: float = 0.4,
        max_front_transition_grace_frames: int = 2,
        max_front_transition_grace_sec: float = 0.3,
        require_practice_calibration: bool = False,
        target_practice_reps: int = 3,
        max_practice_attempts: int = 8,
    ) -> None:
        """Initialize the session manager.

        Args:
            config: Exercise configuration and thresholds.
            setup_checker: Front positioning guide and readiness evaluator.
            side_checker: Side-view profile detector and sagittal torso posture evaluator.
            tracker: Repetition and state tracker (BicepCurlTracker or SquatTracker).
            invalid_frames_threshold: Consecutive hard-invalid frames before pausing set.
            recovery_frames_required: Consecutive valid frames before resuming paused set.
            max_invalid_frames: Maximum invalid frames (~3.0s at 30fps) before resetting to SETUP.
            side_baseline: Optional pre-existing SideCalibrationBaseline.
            require_side_calibration: Whether to require side calibration on cold start.
            front_transition_hold_sec: Minimum front-facing hold duration (sec) before entering SETUP.
            max_front_transition_grace_frames: Maximum consecutive non-front frames tolerated before hold reset.
            max_front_transition_grace_sec: Maximum continuous grace time in seconds before hold reset.
            require_practice_calibration: Whether to require practice-rep calibration before active set.
            target_practice_reps: Number of valid practice reps required to set thresholds.
            max_practice_attempts: Maximum practice attempts before falling back to nominal defaults.
        """
        self.config: ExerciseConfig = config or ExerciseConfig()
        self.setup_checker: SetupChecker = setup_checker or SetupChecker(
            min_visibility=0.5
        )
        self.side_checker: SidePostureChecker = side_checker or SidePostureChecker()
        self.tracker: Union[BicepCurlTracker, SquatTracker] = tracker or self._initialize_tracker()

        self.invalid_frames_threshold: int = invalid_frames_threshold
        self.recovery_frames_required: int = recovery_frames_required
        self.max_invalid_frames: int = max_invalid_frames
        self.require_side_calibration: bool = require_side_calibration
        self.front_transition_hold_sec: float = front_transition_hold_sec
        self.max_front_transition_grace_frames: int = max_front_transition_grace_frames
        self.max_front_transition_grace_sec: float = max_front_transition_grace_sec
        self.require_practice_calibration: bool = require_practice_calibration
        self.target_practice_reps: int = target_practice_reps
        self.max_practice_attempts: int = max_practice_attempts

        self._consecutive_invalid_frames: int = 0
        self._consecutive_recovery_frames: int = 0
        self._total_invalid_frames: int = 0
        self._front_transition_frames: int = 0
        self._front_transition_start_sec: Optional[float] = None
        self._front_transition_grace_frames: int = 0
        self._front_transition_grace_start_sec: Optional[float] = None

        self.side_baseline: Optional[SideCalibrationBaseline] = side_baseline
        self.practice_calibration: Optional[PracticeRepCalibration] = None
        self._practice_attempts: int = 0
        self._calibration_valid_reps: List[RepResult] = []
        self._calibration_rejected_reps: List[RepResult] = []
        self._pre_invalid_state: Optional[SessionState] = None
        self._nominal_thresholds: Optional[Any] = (
            copy.deepcopy(self.tracker.thresholds)
            if hasattr(self.tracker, "thresholds")
            else None
        )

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
            practice_calibration=self.practice_calibration,
        )

        self._active_tracking_result: Optional[Union[CurlTrackingResult, SquatTrackingResult]] = None

        # Stage 2: optional recorder integration (attach via attach_recorder())
        self._recorder: Optional["AngleRecorder"] = None
        self._current_frame_idx: int = 0

    def _initialize_tracker(self) -> Union[BicepCurlTracker, SquatTracker]:
        """Construct the appropriate exercise tracker based on bilateral configuration."""
        if self.config.is_bilateral:
            return SquatTracker(
                config=self.config,
                thresholds=self.config.thresholds,
            )
        return BicepCurlTracker(thresholds=self.config.thresholds)

    def _discard_in_progress_reps(self) -> None:
        """Safely discard partial in-progress repetition across tracker types."""
        if hasattr(self.tracker, "discard_in_progress_reps"):
            self.tracker.discard_in_progress_reps()
        elif hasattr(self.tracker, "discard_in_progress_rep"):
            self.tracker.discard_in_progress_rep()

    @staticmethod
    def _extract_joint_midpoint(
        pose: Optional[PoseResult],
        joint: str,
        min_visibility: float = 0.5,
    ) -> Optional[Tuple[float, float]]:
        """Extract midpoint (x, y) coordinates for a bilateral joint pair if visible."""
        if pose is None or not pose.has_pose:
            return None
        lm_l = pose.get_landmark_by_name(f"LEFT_{joint}")
        lm_r = pose.get_landmark_by_name(f"RIGHT_{joint}")
        l_vis = lm_l is not None and getattr(lm_l, "visibility", 1.0) >= min_visibility
        r_vis = lm_r is not None and getattr(lm_r, "visibility", 1.0) >= min_visibility
        if l_vis and r_vis:
            return ((lm_l.x + lm_r.x) / 2.0, (lm_l.y + lm_r.y) / 2.0)
        elif l_vis:
            return (lm_l.x, lm_l.y)
        elif r_vis:
            return (lm_r.x, lm_r.y)
        return None

    @staticmethod
    def _reduce_bilateral_angle(
        left_angle: Optional[float],
        right_angle: Optional[float],
    ) -> Optional[float]:
        """Reduce bilateral angle pair to single scalar: mean if both visible, or fallback."""
        if left_angle is not None and right_angle is not None:
            return (left_angle + right_angle) / 2.0
        if left_angle is not None:
            return left_angle
        if right_angle is not None:
            return right_angle
        return None

    def _compute_bilateral_tracking_result(
        self,
        pose: Optional[PoseResult],
        metrics: Optional[SquatObservationMetrics],
        timestamp_sec: float,
    ) -> SquatTrackingResult:
        """Compute tracking evaluation for bilateral squat movement."""
        knee_val = self._reduce_bilateral_angle(
            metrics.left_knee if metrics else None,
            metrics.right_knee if metrics else None,
        )
        hip_val = self._reduce_bilateral_angle(
            metrics.left_hip if metrics else None,
            metrics.right_hip if metrics else None,
        )
        torso_val = metrics.torso if metrics else None
        hip_pos = self._extract_joint_midpoint(pose, "HIP")
        knee_pos = self._extract_joint_midpoint(pose, "KNEE")
        ankle_pos = self._extract_joint_midpoint(pose, "ANKLE")
        body_scale = (
            metrics.body_scale
            if (metrics and metrics.body_scale is not None)
            else (
                self.session.baseline.proportions.scale
                if (self.session.baseline and self.session.baseline.proportions)
                else None
            )
        )

        res = self.tracker.update(
            knee_angle=knee_val,
            timestamp_sec=timestamp_sec,
            hip_angle=hip_val,
            hip_pos=hip_pos,
            torso_angle=torso_val,
            knee_pos=knee_pos,
            ankle_pos=ankle_pos,
            body_scale=body_scale,
        )
        self._active_tracking_result = res
        return res

    @property
    def state(self) -> SessionState:
        """Current session lifecycle state."""
        return self.session.state

    @property
    def active_tracking_result(self) -> Optional[Union[CurlTrackingResult, SquatTrackingResult]]:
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

    def attach_recorder(self, recorder: "AngleRecorder") -> None:
        """Attach an AngleRecorder for auto start/stop and per-frame recording.

        Args:
            recorder: AngleRecorder instance to attach.
        """
        self._recorder = recorder

    @property
    def current_rep_number(self) -> Optional[int]:
        """Return the 1-based rep number currently in progress, or None if between reps.

        During an ACTIVE curl set the 'in-progress rep' is whichever arm (left/right)
        is NOT in the EXTENDED resting state.  We use the tracker's own arm state
        rather than session.completed_reps so the rep number reflects the frame's true
        position within the movement cycle.
        """
        if self.session.state != SessionState.ACTIVE:
            return None
        if not hasattr(self.tracker, "left_state") or not hasattr(self.tracker, "right_state"):
            return None
        from ..exercise.curl_state_machine import CurlState
        l_state = self.tracker.left_state
        r_state = self.tracker.right_state
        if l_state != CurlState.EXTENDED or r_state != CurlState.EXTENDED:
            # At least one arm is mid-rep; the rep number is completed_reps + 1
            return self.session.completed_reps + 1
        return None

    def start_active_set(self, timestamp_sec: float = 0.0) -> None:
        """Transition to ACTIVE, starting the repetition countdown.

        Accepts any pre-active state so SPACE bar and --direct-active work
        regardless of which calibration/setup stage the session is in.

        Args:
            timestamp_sec: Session timestamp when the active set began.
        """
        pre_active_states = (
            SessionState.READY,
            SessionState.CALIBRATION,
            SessionState.SETUP,
            SessionState.SIDE_CALIBRATION,
            SessionState.TRANSITION_TO_FRONT,
        )
        if self.session.state in pre_active_states:
            if (
                self.practice_calibration is None
                or not self.practice_calibration.calibrated
            ) and self._nominal_thresholds is not None:
                self._apply_thresholds(self._nominal_thresholds)
            self.session.state = SessionState.ACTIVE
            self.session.start_time = timestamp_sec
            self.session.left_reps = 0
            self.session.right_reps = 0
            self.session.reps.clear()
            self._consecutive_invalid_frames = 0
            self._consecutive_recovery_frames = 0
            self._total_invalid_frames = 0
            # Stage 2: auto-start recorder on ACTIVE transition
            if self._recorder is not None and not self._recorder.is_recording:
                self._recorder.start()

    def start_calibration_set(self, timestamp_sec: float = 0.0) -> None:
        """Transition to CALIBRATION stage for practice reps."""
        self.session.state = SessionState.CALIBRATION
        self.session.start_time = timestamp_sec
        self._consecutive_invalid_frames = 0
        self._consecutive_recovery_frames = 0
        self._total_invalid_frames = 0
        self._calibration_valid_reps.clear()
        self._calibration_rejected_reps.clear()
        self._practice_attempts = 0
        self.tracker.reset()

        # Set relaxed practice thresholds during calibration so any typical bend can be detected
        calib_t = copy.deepcopy(self.tracker.thresholds)
        calib_t.contraction_angle = 105.0
        calib_t.uncurling_angle = 115.0
        calib_t.curling_angle = 125.0
        calib_t.extension_angle = 140.0
        calib_t.wave_peak_angle = 105.0
        calib_t.wave_rest_angle = 135.0
        self._apply_thresholds(calib_t)

    def skip_calibration(self, timestamp_sec: float = 0.0) -> None:
        """Escape hatch: skip practice-rep calibration and start active set with nominal thresholds."""
        if self._nominal_thresholds is not None:
            self._apply_thresholds(self._nominal_thresholds)
        self.practice_calibration = PracticeRepCalibration(
            calibrated=True,
            fallback_used=True,
            calibrated_thresholds=copy.deepcopy(self.tracker.thresholds),
        )
        self.session.practice_calibration = self.practice_calibration
        self.start_active_set(timestamp_sec)

    def recalibrate_practice(self) -> None:
        """Clear cached practice calibration and trigger practice calibration."""
        self.practice_calibration = None
        self.session.practice_calibration = None
        if self._nominal_thresholds is not None:
            self._apply_thresholds(self._nominal_thresholds)
        self.reset()

    def _apply_thresholds(self, thresholds: Any) -> None:
        """Apply thresholds to both tracker and exercise config."""
        self.tracker.apply_thresholds(thresholds)
        self.config.thresholds = thresholds

    def _validate_practice_rep(self, rep: RepResult) -> Tuple[bool, List[str]]:
        """Validate a practice rep against the quality gate and tempo criteria."""
        reject_reasons: List[str] = []

        # 1. Genuine curl movement gate
        if rep.quality_status != "VALID" or not rep.counted:
            reject_reasons.append("INVALID_MOVEMENT")

        # 2. Upper arm and elbow stability (reuse existing faults)
        for fault in rep.quality_faults:
            if "ELBOW_DRIFT" in fault:
                reject_reasons.append("EXCESSIVE_ELBOW_DRIFT")
            elif "SWING" in fault:
                reject_reasons.append("EXCESSIVE_UPPER_ARM_SWING")
            elif "TORSO" in fault:
                reject_reasons.append("TORSO_COMPENSATION")
            elif "LATERAL_WRIST" in fault:
                reject_reasons.append("LATERAL_WRIST_FLARE")

        # 3. Did the rep bend enough? (Shallow check: must reach <= 100 deg minimum angle)
        if rep.minimum_angle > 100.0:
            reject_reasons.append(f"INCOMPLETE_ROM ({rep.minimum_angle:.1f}deg > 100deg)")

        # 4. Concentric (lifting) duration
        if rep.concentric_duration < 0.5 or any(
            "FAST_CONCENTRIC" in f or "REP_TOO_FAST" in f for f in rep.quality_faults
        ):
            reject_reasons.append("LIFT_TOO_FAST")

        # 5. Eccentric (lowering) duration
        if rep.eccentric_duration < 0.5 or any(
            "FAST_ECCENTRIC" in f for f in rep.quality_faults
        ):
            reject_reasons.append("DESCENT_TOO_FAST")

        # 6. Peak hold pause
        if rep.peak_duration < 0.1 or any(
            "BRIEF_PEAK_HOLD" in f or "NO_PEAK_HOLD" in f for f in rep.quality_faults
        ):
            reject_reasons.append("NO_PEAK_HOLD")

        # Deduplicate reasons
        unique_reasons = list(dict.fromkeys(reject_reasons))
        return len(unique_reasons) == 0, unique_reasons

    def _finalize_practice_calibration(self, timestamp_sec: float) -> None:
        """Average valid practice reps and set personal user thresholds.

        Falls back to nominal default thresholds if the computed angles fail
        the CurlThresholds ordering invariant (contraction < uncurling < curling
        < extension). This protects against very-small-ROM users whose averaged
        numbers could produce an invalid threshold set.
        """
        MIN_CALIB_RANGE_DEG = 20.0  # Minimum sensible ROM gap for calibration

        valid = self._calibration_valid_reps
        n = len(valid)
        if n == 0:
            self.skip_calibration(timestamp_sec)
            return

        mean_peak = sum(r.minimum_angle for r in valid) / n
        mean_ext = sum(max(r.start_angle, r.final_angle) for r in valid) / n
        mean_con = sum(r.concentric_duration for r in valid) / n
        mean_peak_dur = sum(r.peak_duration for r in valid) / n
        mean_ecc = sum(r.eccentric_duration for r in valid) / n

        # Guard: measured ROM is too small to produce a valid threshold set
        measured_range = mean_ext - mean_peak
        if measured_range < MIN_CALIB_RANGE_DEG:
            print(
                f"[CALIBRATION] Measured ROM too small ({measured_range:.1f}° < {MIN_CALIB_RANGE_DEG}°). "
                "Falling back to nominal thresholds."
            )
            self.skip_calibration(timestamp_sec)
            return

        # Derive personal thresholds
        contraction_angle = round(mean_peak, 1)
        extension_angle = round(max(130.0, mean_ext - 5.0), 1)
        if extension_angle <= contraction_angle + 20.0:
            extension_angle = round(contraction_angle + 25.0, 1)

        range_deg = extension_angle - contraction_angle
        uncurling_angle = round(contraction_angle + 0.25 * range_deg, 1)
        curling_angle = round(extension_angle - 0.25 * range_deg, 1)
        wave_peak = contraction_angle
        wave_rest = round(extension_angle - 5.0, 1)

        new_tempo = TempoTarget(
            concentric_sec=round(max(0.5, mean_con), 2),
            peak_hold_sec=round(max(0.2, mean_peak_dur), 2),
            eccentric_sec=round(max(0.5, mean_ecc), 2),
        )

        calib_thresholds = copy.deepcopy(self.tracker.thresholds)
        calib_thresholds.contraction_angle = contraction_angle
        calib_thresholds.extension_angle = extension_angle
        calib_thresholds.uncurling_angle = uncurling_angle
        calib_thresholds.curling_angle = curling_angle
        calib_thresholds.wave_peak_angle = wave_peak
        calib_thresholds.wave_rest_angle = wave_rest
        calib_thresholds.tempo_target = new_tempo

        # Safety net: catch any threshold ordering violation and fall back gracefully
        try:
            # Trigger __post_init__ validation by constructing a temporary instance
            from src.exercise.curl_state_machine import CurlThresholds as _CT
            _CT(
                contraction_angle=contraction_angle,
                uncurling_angle=uncurling_angle,
                curling_angle=curling_angle,
                extension_angle=extension_angle,
            )
        except ValueError as exc:
            print(
                f"[CALIBRATION] Computed thresholds failed validation ({exc}). "
                "Falling back to nominal thresholds."
            )
            self.skip_calibration(timestamp_sec)
            return

        self._apply_thresholds(calib_thresholds)

        self.practice_calibration = PracticeRepCalibration(
            calibrated=True,
            valid_reps_count=n,
            total_attempts=self._practice_attempts,
            mean_peak_angle=round(mean_peak, 1),
            mean_extension_angle=round(mean_ext, 1),
            mean_concentric_duration=round(mean_con, 2),
            mean_peak_duration=round(mean_peak_dur, 2),
            mean_eccentric_duration=round(mean_ecc, 2),
            calibrated_thresholds=calib_thresholds,
            valid_reps=list(self._calibration_valid_reps),
            rejected_reps=list(self._calibration_rejected_reps),
        )
        self.session.practice_calibration = self.practice_calibration

        # Transition directly to ACTIVE set
        self.start_active_set(timestamp_sec)

    def cancel_active_set(self) -> None:
        """Cancel an active workout and return to SETUP."""
        if self.session.state in (
            SessionState.READY,
            SessionState.CALIBRATION,
            SessionState.ACTIVE,
            SessionState.TEMPORARILY_INVALID,
            SessionState.RECOVERY,
        ):
            if (
                self.practice_calibration is None
                or not self.practice_calibration.calibrated
            ) and self._nominal_thresholds is not None:
                self._apply_thresholds(self._nominal_thresholds)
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
        frame_idx: Optional[int] = None,
    ) -> WorkoutSession:
        """Process a single video frame through the active session state.

        Args:
            pose: Standardized pose detection landmarks.
            metrics: Calculated joint angle metrics.
            timestamp_sec: Frame timestamp in seconds.
            frame_idx: Optional frame index for recording. If None, uses internal counter.

        Returns:
            WorkoutSession: Updated session model containing current status.
        """
        # Resolve frame index
        if frame_idx is None:
            self._current_frame_idx += 1
            effective_frame_idx = self._current_frame_idx
        else:
            self._current_frame_idx = frame_idx
            effective_frame_idx = frame_idx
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
                self.setup_checker.auto_calibrate(pose, metrics)
                self.session.baseline = self.setup_checker.capture_baseline(pose, metrics)
                self.session.state = SessionState.READY

        # 4. READY Stage (position held; waiting for user curl movement or auto-transition)
        elif self.session.state == SessionState.READY:
            if self.session.baseline is None:
                self.session.baseline = self.setup_checker.capture_baseline(pose, metrics)

            if self.config.is_bilateral:
                l_knee = metrics.left_knee if metrics else None
                r_knee = metrics.right_knee if metrics else None
                descending_thresh = self.config.phase_boundary_angles.entering_movement
                knee_val = self._reduce_bilateral_angle(l_knee, r_knee)
                movement_detected = knee_val is not None and knee_val < descending_thresh
            else:
                l_angle = metrics.left_elbow if metrics else None
                r_angle = metrics.right_elbow if metrics else None
                curling_thresh = self.config.thresholds.curling_angle
                movement_detected = (
                    (l_angle is not None and l_angle < curling_thresh)
                    or (r_angle is not None and r_angle < curling_thresh)
                )

            # Single auto-transition trigger: redirects to CALIBRATION if required & not done, else ACTIVE
            if movement_detected:
                if self.require_practice_calibration and (
                    self.practice_calibration is None or not self.practice_calibration.calibrated
                ):
                    self.start_calibration_set(timestamp_sec)
                else:
                    self.start_active_set(timestamp_sec)
                return self.update(pose, metrics, timestamp_sec=timestamp_sec)

            feedback = self.setup_checker.check(pose, metrics)
            self.session.setup_feedback = feedback

            # If user stepped away or dropped out of frame while in READY, revert to SETUP
            if not feedback.is_aligned and feedback.is_hard_invalid:
                self.session.state = SessionState.SETUP

        # 4.5. CALIBRATION Stage (practice reps to determine personal thresholds)
        elif self.session.state == SessionState.CALIBRATION:
            if self.session.start_time is None:
                self.session.start_time = timestamp_sec

            self.session.elapsed_time = max(0.0, timestamp_sec - self.session.start_time)

            # Continuous Position Validation (same safety check as ACTIVE)
            feedback = self.setup_checker.check_active(
                pose, metrics, baseline=self.session.baseline
            )
            self.session.setup_feedback = feedback

            if feedback.is_hard_invalid:
                self._consecutive_invalid_frames += 1
                if self._consecutive_invalid_frames >= self.invalid_frames_threshold:
                    self._pre_invalid_state = SessionState.CALIBRATION
                    self.session.state = SessionState.TEMPORARILY_INVALID
                    self._discard_in_progress_reps()
                    self._total_invalid_frames = 0
                    self._consecutive_recovery_frames = 0
                    return self.session
            else:
                self._consecutive_invalid_frames = 0

                # Multi-Signal Exercise Tracking
                if self.config.is_bilateral:
                    res = self._compute_bilateral_tracking_result(
                        pose, metrics, timestamp_sec
                    )

                    # Check for completed practice reps
                    completed_practice_reps = []
                    if res.rep_completed and res.latest_rep is not None:
                        completed_practice_reps.append(res.latest_rep)
                else:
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

                    # Check for completed practice reps
                    completed_practice_reps = []
                    if res.left_rep_completed and res.latest_left_rep is not None:
                        completed_practice_reps.append(res.latest_left_rep)
                    if res.right_rep_completed and res.latest_right_rep is not None:
                        completed_practice_reps.append(res.latest_right_rep)

                for rep in completed_practice_reps:
                    self._practice_attempts += 1
                    is_valid, faults = self._validate_practice_rep(rep)
                    if is_valid:
                        self._calibration_valid_reps.append(rep)
                        self.session.latest_post_rep_feedback = PostRepFeedback(
                            rep_number=len(self._calibration_valid_reps),
                            arm=rep.arm,
                            quality="GOOD",
                            quality_faults=[],
                            completion_timestamp_sec=timestamp_sec,
                            message=f"PRACTICE REP {len(self._calibration_valid_reps)}/{self.target_practice_reps} ACCEPTED!",
                            is_practice=True,
                        )
                        if len(self._calibration_valid_reps) >= self.target_practice_reps:
                            self._finalize_practice_calibration(timestamp_sec)
                            break
                    else:
                        self._calibration_rejected_reps.append(rep)
                        self.session.latest_post_rep_feedback = PostRepFeedback(
                            rep_number=len(self._calibration_valid_reps) + 1,
                            arm=rep.arm,
                            quality="BAD",
                            quality_faults=faults,
                            completion_timestamp_sec=timestamp_sec,
                            message="PRACTICE REP REJECTED — Please redo!",
                            is_practice=True,
                        )
                        if self._practice_attempts >= self.max_practice_attempts:
                            self.skip_calibration(timestamp_sec)
                            break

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
                    self._pre_invalid_state = SessionState.ACTIVE
                    self.session.state = SessionState.TEMPORARILY_INVALID
                    self._discard_in_progress_reps()
                    self._total_invalid_frames = 0
                    self._consecutive_recovery_frames = 0
                    return self.session
            else:
                self._consecutive_invalid_frames = 0

                # Multi-Signal Exercise Tracking
                if self.config.is_bilateral:
                    res = self._compute_bilateral_tracking_result(
                        pose, metrics, timestamp_sec
                    )

                    # Rep completion handling for bilateral exercise
                    if res.rep_completed and res.latest_rep is not None:
                        self.session.reps.append(res.latest_rep)
                        self.session.latest_post_rep_feedback = PostRepFeedback(
                            rep_number=self.session.completed_reps,
                            arm="bilateral",
                            quality=res.latest_rep.quality,
                            quality_faults=list(res.latest_rep.quality_faults),
                            completion_timestamp_sec=timestamp_sec,
                            is_practice=False,
                        )
                else:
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

                    # Synchronize rep counts and generate post-rep feedback popup
                    if res.left_rep_completed and res.latest_left_rep is not None:
                        if res.left_counted:
                            self.session.left_reps += 1
                        self.session.reps.append(res.latest_left_rep)
                        self.session.latest_post_rep_feedback = PostRepFeedback(
                            rep_number=self.session.completed_reps,
                            arm="left",
                            quality=res.latest_left_rep.quality,
                            quality_faults=list(res.latest_left_rep.quality_faults),
                            completion_timestamp_sec=timestamp_sec,
                            is_practice=False,
                        )
                        # Stage 2: record rep boundary for completed left rep
                        if self._recorder is not None and self._recorder.is_recording:
                            left_rep = res.latest_left_rep
                            boundary_rep_num = left_rep.rep_number
                            # Use the RepResult's own start_time to find the closest
                            # recorded frame for this arm's rep — avoids the arm-agnostic
                            # _rep_start_frames[rep_number] key collision bug where left
                            # and right arms share the same integer rep_number values.
                            start_f = (
                                self._recorder.find_frame_for_timestamp(left_rep.start_time)
                                or effective_frame_idx
                            )
                            self._recorder.record_rep_boundary(
                                rep_number=boundary_rep_num,
                                start_frame=start_f,
                                end_frame=effective_frame_idx,
                                start_time_sec=left_rep.start_time if hasattr(left_rep, "start_time") else timestamp_sec,
                                end_time_sec=left_rep.end_time if hasattr(left_rep, "end_time") else timestamp_sec,
                                duration_sec=left_rep.duration if hasattr(left_rep, "duration") else None,
                                arm="left",
                                quality=left_rep.quality,
                                quality_status=left_rep.quality_status,
                                quality_faults=list(left_rep.quality_faults),
                                discard_reason=getattr(left_rep, "discard_reason", ""),
                            )

                    if res.right_rep_completed and res.latest_right_rep is not None:
                        if res.right_counted:
                            self.session.right_reps += 1
                        self.session.reps.append(res.latest_right_rep)
                        self.session.latest_post_rep_feedback = PostRepFeedback(
                            rep_number=self.session.completed_reps,
                            arm="right",
                            quality=res.latest_right_rep.quality,
                            quality_faults=list(res.latest_right_rep.quality_faults),
                            completion_timestamp_sec=timestamp_sec,
                            is_practice=False,
                        )
                        # Stage 2: record rep boundary for completed right rep
                        if self._recorder is not None and self._recorder.is_recording:
                            right_rep = res.latest_right_rep
                            boundary_rep_num = right_rep.rep_number
                            # Use the RepResult's own start_time to find the closest
                            # recorded frame for this arm's rep — avoids the arm-agnostic
                            # _rep_start_frames[rep_number] key collision bug.
                            start_f = (
                                self._recorder.find_frame_for_timestamp(right_rep.start_time)
                                or effective_frame_idx
                            )
                            self._recorder.record_rep_boundary(
                                rep_number=boundary_rep_num,
                                start_frame=start_f,
                                end_frame=effective_frame_idx,
                                start_time_sec=right_rep.start_time if hasattr(right_rep, "start_time") else timestamp_sec,
                                end_time_sec=right_rep.end_time if hasattr(right_rep, "end_time") else timestamp_sec,
                                duration_sec=right_rep.duration if hasattr(right_rep, "duration") else None,
                                arm="right",
                                quality=right_rep.quality,
                                quality_status=right_rep.quality_status,
                                quality_faults=list(right_rep.quality_faults),
                                discard_reason=getattr(right_rep, "discard_reason", ""),
                            )

                # Check set completion
                if self.session.completed_reps >= self.session.target_reps:
                    self.session.state = SessionState.COMPLETE
                    self.session.end_time = timestamp_sec
                    # Stage 2: auto-stop recorder on COMPLETE transition
                    if self._recorder is not None and self._recorder.is_recording:
                        self._recorder.stop()

                # Stage 2: record current frame if actively recording
                elif self._recorder is not None and self._recorder.is_recording and metrics is not None:
                    exercise_name = self.config.exercise_name if hasattr(self.config, "exercise_name") else "bicep_curl"
                    variation_str = ""
                    if hasattr(self.config, "selected_variation") and self.config.selected_variation is not None:
                        variation_str = self.config.selected_variation.value if hasattr(self.config.selected_variation, "value") else str(self.config.selected_variation)
                    self._recorder.record_frame(
                        frame_idx=effective_frame_idx,
                        timestamp_sec=timestamp_sec,
                        metrics=metrics,
                        exercise=exercise_name,
                        session_id=self.session.session_id,
                        rep_number=self.current_rep_number,
                        arm_variation=variation_str,
                    )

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
                    # Successfully recovered position! Resume prior state
                    self.session.state = self._pre_invalid_state or SessionState.ACTIVE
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
            practice_calibration=self.practice_calibration,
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
