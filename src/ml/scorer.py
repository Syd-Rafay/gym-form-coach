"""Form Scorer module defining the Ground Truth Coaching Rubric for exercise evaluation.

Translates raw kinematic signals into a continuous 0-100 quality score and categorical tiers
(Excellent, Good, Fair, Poor, Invalid).
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Tuple


class RepTier(str, Enum):
    """Categorical performance tiers mapped from the continuous 0-100 score."""

    EXCELLENT = "EXCELLENT"  # 90 - 100: Textbook execution
    GOOD = "GOOD"            # 75 - 89:  Solid form with minor imperfections
    FAIR = "FAIR"            # 55 - 74:  Noticeable form breakdown; coaching cue required
    POOR = "POOR"            # 35 - 54:  Severe form faults, high risk of momentum/cheating
    INVALID = "INVALID"      # 0 - 34:   Failed movement / incomplete or unsafe cycle

    @classmethod
    def from_score(cls, score: float) -> "RepTier":
        """Map a numeric score [0.0, 100.0] into the corresponding tier."""
        if score >= 90.0:
            return cls.EXCELLENT
        elif score >= 75.0:
            return cls.GOOD
        elif score >= 55.0:
            return cls.FAIR
        elif score >= 35.0:
            return cls.POOR
        else:
            return cls.INVALID


@dataclass
class RepEvaluation:
    """Detailed diagnostic breakdown of a repetition's form score."""

    score: float
    tier: RepTier
    deductions: Dict[str, float] = field(default_factory=dict)
    feedback_notes: List[str] = field(default_factory=list)


class FormScorer:
    """Calculates continuous form score [0.0, 100.0] based on biomechanical criteria."""

    @staticmethod
    def score_curl(
        minimum_angle: float,
        range_of_motion: float,
        concentric_duration: float,
        eccentric_duration: float,
        peak_duration: float,
        max_upper_arm_dev: float,
        max_elbow_dev: float,
        max_torso_dev: float,
        max_wrist_lateral_dev: float,
    ) -> RepEvaluation:
        """Evaluate a bicep curl rep and compute a grounded score out of 100.

        Args:
            minimum_angle: Deepest elbow angle reached (degrees; optimal 35-50).
            range_of_motion: Swept arc between extension and contraction (degrees; optimal >110).
            concentric_duration: Lifting phase time in seconds (optimal 1.0-2.0s).
            eccentric_duration: Lowering phase time in seconds (optimal 1.5-3.0s).
            peak_duration: Squeeze hold duration at peak (optimal 0.2-0.6s).
            max_upper_arm_dev: Maximum upper-arm swing from baseline (degrees; optimal <15).
            max_elbow_dev: Maximum elbow pivot drift (normalized units; optimal <0.08).
            max_torso_dev: Maximum backward torso lean (degrees; optimal <8).
            max_wrist_lateral_dev: Maximum lateral wrist flare (normalized units; optimal <0.10).

        Returns:
            RepEvaluation containing final score, tier, and specific deduction details.
        """
        score = 100.0
        deductions: Dict[str, float] = {}
        notes: List[str] = []

        # 1. Upper Arm Swing / Shoulder Assist
        if max_upper_arm_dev > 40.0:
            penalty = 35.0
            score -= penalty
            deductions["wild_shoulder_swing"] = penalty
            notes.append("Severe shoulder swing: keep elbow pinned to your side.")
        elif max_upper_arm_dev > 25.0:
            penalty = 20.0
            score -= penalty
            deductions["excessive_elbow_swing"] = penalty
            notes.append("Elbow flared forward: isolate your bicep without swinging.")
        elif max_upper_arm_dev > 15.0:
            penalty = 8.0
            score -= penalty
            deductions["minor_elbow_swing"] = penalty
            notes.append("Slight elbow drift detected.")

        # 2. Torso Sway / Momentum Leaning
        if max_torso_dev > 20.0:
            penalty = 25.0
            score -= penalty
            deductions["severe_torso_lean"] = penalty
            notes.append("Excessive back sway: do not lean back to heave the weight up.")
        elif max_torso_dev > 12.0:
            penalty = 12.0
            score -= penalty
            deductions["moderate_torso_lean"] = penalty
            notes.append("Brace your core to keep your upper body steady.")

        # 3. Contraction Depth & Range of Motion
        if minimum_angle > 65.0:
            penalty = 25.0
            score -= penalty
            deductions["severe_half_rep"] = penalty
            notes.append("Half rep: curl higher to squeeze the bicep fully.")
        elif minimum_angle > 50.0:
            penalty = 12.0
            score -= penalty
            deductions["incomplete_contraction"] = penalty
            notes.append("Curl slightly higher to complete the top of the contraction.")

        if range_of_motion < 85.0:
            penalty = 18.0
            score -= penalty
            deductions["restricted_rom"] = penalty
            notes.append("Shortened arc of motion: extend your arm fully at the bottom.")
        elif range_of_motion < 105.0:
            penalty = 8.0
            score -= penalty
            deductions["slightly_short_rom"] = penalty

        # 4. Eccentric (Lowering) Control
        if eccentric_duration < 0.6:
            penalty = 20.0
            score -= penalty
            deductions["uncontrolled_drop"] = penalty
            notes.append("Dropped weight too fast: lower slowly under full muscle control.")
        elif eccentric_duration < 1.0:
            penalty = 8.0
            score -= penalty
            deductions["fast_eccentric"] = penalty
            notes.append("Control the descent: aim for at least 1.5 to 2 seconds lowering.")

        # 5. Concentric (Lifting) Tempo
        if concentric_duration < 0.5:
            penalty = 10.0
            score -= penalty
            deductions["ballistic_yank"] = penalty
            notes.append("Too fast on the way up: lift smoothly with strength, not momentum.")

        # 6. Elbow Anchor Drift
        if max_elbow_dev > 0.16:
            penalty = 15.0
            score -= penalty
            deductions["excessive_elbow_drift"] = penalty
            notes.append("Elbow drifted forward out of position.")
        elif max_elbow_dev > 0.10:
            penalty = 6.0
            score -= penalty
            deductions["minor_elbow_drift"] = penalty

        # 7. Wrist Lateral Flare / Cross-body Reach
        if max_wrist_lateral_dev > 0.18:
            penalty = 15.0
            score -= penalty
            deductions["wrist_lateral_flare"] = penalty
            notes.append("Hand drifted sideways: keep wrist tracking straight up and down.")

        final_score = max(0.0, min(100.0, score))
        tier = RepTier.from_score(final_score)

        return RepEvaluation(
            score=round(final_score, 1),
            tier=tier,
            deductions=deductions,
            feedback_notes=notes,
        )
