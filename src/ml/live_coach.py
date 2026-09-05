"""Live In-Rep Coach (Architecture 3) evaluating frame-by-frame biomechanics in real-time.

Analyzes instantaneous motion velocity, elbow drift, and torso lean to provide
immediate visual cues (arrows, highlights, cadence warnings) during the exercise movement.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

from ..geometry.metrics import SquatObservationMetrics
from ..pose.landmarks import PoseResult


@dataclass
class LiveCoachingCue:
    """Represents an active in-rep visual correction cue."""

    category: str              # "elbow_flare", "torso_lean", "speed_warning"
    severity: str              # "caution" (yellow) or "warning" (red)
    message: str               # Human-readable cue (e.g. "PIN ELBOW TO SIDE")
    side: Optional[str] = None # "left", "right", or None
    target_landmark_id: Optional[int] = None


@dataclass
class LiveCoachState:
    """Frame-by-frame diagnostic status produced by the LiveFormCoach."""

    cues: List[LiveCoachingCue] = field(default_factory=list)
    is_elbow_flaring_left: bool = False
    is_elbow_flaring_right: bool = False
    is_torso_leaning: bool = False
    is_dropping_too_fast: bool = False
    left_descent_velocity_deg_s: float = 0.0
    right_descent_velocity_deg_s: float = 0.0


class LiveFormCoach:
    """Real-time frame-by-frame exercise feedback engine."""

    def __init__(
        self,
        elbow_flare_threshold_deg: float = 16.0,
        severe_elbow_flare_deg: float = 26.0,
        torso_lean_threshold_deg: float = 11.0,
        severe_torso_lean_deg: float = 18.0,
        max_safe_descent_velocity_deg_s: float = 135.0,
        history_window_frames: int = 15,
    ) -> None:
        """Initialize detection thresholds and rolling temporal buffers."""
        self.elbow_flare_threshold_deg = elbow_flare_threshold_deg
        self.severe_elbow_flare_deg = severe_elbow_flare_deg
        self.torso_lean_threshold_deg = torso_lean_threshold_deg
        self.severe_torso_lean_deg = severe_torso_lean_deg
        self.max_safe_descent_velocity_deg_s = max_safe_descent_velocity_deg_s

        # Rolling history buffer storing (timestamp_sec, left_elbow, right_elbow, torso)
        self._history: Deque[Tuple[float, Optional[float], Optional[float], Optional[float]]] = deque(
            maxlen=history_window_frames
        )

    def reset(self) -> None:
        """Clear temporal history buffer."""
        self._history.clear()

    def evaluate_frame(
        self,
        metrics: Optional[SquatObservationMetrics],
        timestamp_sec: float,
        left_arm_state: str = "EXTENDED",
        right_arm_state: str = "EXTENDED",
    ) -> LiveCoachState:
        """Analyze a single video frame and return real-time visual coaching cues.

        Args:
            metrics: Current frame joint angles and deviations.
            timestamp_sec: Frame time in seconds.
            left_arm_state: State machine phase of left arm ("CURLING", "CONTRACTED", "UNCURLING", etc.)
            right_arm_state: State machine phase of right arm.

        Returns:
            LiveCoachState containing any active cues and diagnostic flags.
        """
        if metrics is None:
            return LiveCoachState()

        # Update rolling buffer
        self._history.append((
            timestamp_sec,
            metrics.left_elbow,
            metrics.right_elbow,
            metrics.torso,
        ))

        state = LiveCoachState()
        cues: List[LiveCoachingCue] = []

        # -------------------------------------------------------------
        # 1. Real-time Elbow Flare / Upper Arm Swing Detection
        # -------------------------------------------------------------
        # Left Arm
        if left_arm_state in ("CURLING", "CONTRACTED", "UNCURLING"):
            l_dev = metrics.left_upper_arm or 0.0
            if l_dev >= self.severe_elbow_flare_deg:
                state.is_elbow_flaring_left = True
                cues.append(LiveCoachingCue(
                    category="elbow_flare",
                    severity="warning",
                    message="KEEP LEFT ELBOW PINNED!",
                    side="left",
                    target_landmark_id=13,  # MediaPipe LEFT_ELBOW
                ))
            elif l_dev >= self.elbow_flare_threshold_deg:
                state.is_elbow_flaring_left = True
                cues.append(LiveCoachingCue(
                    category="elbow_flare",
                    severity="caution",
                    message="Elbow flaring out",
                    side="left",
                    target_landmark_id=13,
                ))

        # Right Arm
        if right_arm_state in ("CURLING", "CONTRACTED", "UNCURLING"):
            r_dev = metrics.right_upper_arm or 0.0
            if r_dev >= self.severe_elbow_flare_deg:
                state.is_elbow_flaring_right = True
                cues.append(LiveCoachingCue(
                    category="elbow_flare",
                    severity="warning",
                    message="KEEP RIGHT ELBOW PINNED!",
                    side="right",
                    target_landmark_id=14,  # MediaPipe RIGHT_ELBOW
                ))
            elif r_dev >= self.elbow_flare_threshold_deg:
                state.is_elbow_flaring_right = True
                cues.append(LiveCoachingCue(
                    category="elbow_flare",
                    severity="caution",
                    message="Elbow flaring out",
                    side="right",
                    target_landmark_id=14,
                ))

        # -------------------------------------------------------------
        # 2. Real-time Torso Sway / Momentum Compensation Detection
        # -------------------------------------------------------------
        torso_angle = metrics.torso or 0.0
        if torso_angle >= self.severe_torso_lean_deg:
            state.is_torso_leaning = True
            cues.append(LiveCoachingCue(
                category="torso_lean",
                severity="warning",
                message="DO NOT HEAVE BACKWARD!",
                target_landmark_id=11,  # LEFT_SHOULDER reference
            ))
        elif torso_angle >= self.torso_lean_threshold_deg:
            state.is_torso_leaning = True
            cues.append(LiveCoachingCue(
                category="torso_lean",
                severity="caution",
                message="Brace core, stand upright",
                target_landmark_id=11,
            ))

        # -------------------------------------------------------------
        # 3. Real-time Descent Velocity (Dropping Dumbbell Too Fast)
        # -------------------------------------------------------------
        if len(self._history) >= 4:
            # Measure angular velocity over the last ~4-6 frames (~0.15s)
            old_t, old_l, old_r, _ = self._history[0]
            dt = timestamp_sec - old_t

            if dt > 0.08:
                # Left Arm lowering rate
                if left_arm_state == "UNCURLING" and metrics.left_elbow is not None and old_l is not None:
                    # Uncurling means elbow angle is increasing (e.g. from 50 to 140)
                    vel_l = (metrics.left_elbow - old_l) / dt
                    state.left_descent_velocity_deg_s = vel_l
                    if vel_l > self.max_safe_descent_velocity_deg_s:
                        state.is_dropping_too_fast = True
                        cues.append(LiveCoachingCue(
                            category="speed_warning",
                            severity="warning",
                            message="SLOW DOWN ON THE WAY DOWN!",
                            side="left",
                            target_landmark_id=15,  # LEFT_WRIST
                        ))

                # Right Arm lowering rate
                if right_arm_state == "UNCURLING" and metrics.right_elbow is not None and old_r is not None:
                    vel_r = (metrics.right_elbow - old_r) / dt
                    state.right_descent_velocity_deg_s = vel_r
                    if vel_r > self.max_safe_descent_velocity_deg_s:
                        state.is_dropping_too_fast = True
                        cues.append(LiveCoachingCue(
                            category="speed_warning",
                            severity="warning",
                            message="SLOW DOWN ON THE WAY DOWN!",
                            side="right",
                            target_landmark_id=16,  # RIGHT_WRIST
                        ))

        state.cues = cues
        return state
