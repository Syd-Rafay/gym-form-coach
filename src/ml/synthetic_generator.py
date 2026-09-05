"""Synthetic Repetition Generator creating diverse biomechanical movement scenarios."""

from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from .scorer import FormScorer, RepTier


class SyntheticRepGenerator:
    """Generates synthetic bicep curl repetitions across varying quality profiles."""

    def __init__(self, seed: Optional[int] = 42) -> None:
        """Initialize the synthetic generator with a reproducible random seed."""
        if seed is not None:
            np.random.seed(seed)

    def generate_rep(self, archetype: str) -> Dict[str, float]:
        """Generate a single repetition with randomized biometric parameters for a given archetype."""
        if archetype == "textbook":
            # Clean, controlled, full range of motion
            min_angle = np.random.normal(40.0, 3.0)
            rom = np.random.normal(122.0, 4.0)
            concentric = np.random.normal(1.35, 0.18)
            eccentric = np.random.normal(1.9, 0.25)
            peak = np.random.normal(0.40, 0.10)
            upper_arm_dev = np.random.normal(6.5, 2.0)
            elbow_dev = np.random.normal(0.04, 0.012)
            torso_dev = np.random.normal(4.2, 1.5)
            wrist_lat_dev = np.random.normal(0.045, 0.015)

        elif archetype == "minor_imperfections":
            # Solid form, but slightly fast eccentric or small elbow wobble
            min_angle = np.random.normal(48.0, 4.0)
            rom = np.random.normal(114.0, 5.0)
            concentric = np.random.normal(1.15, 0.15)
            eccentric = np.random.normal(1.25, 0.20)
            peak = np.random.normal(0.25, 0.08)
            upper_arm_dev = np.random.normal(17.5, 3.0)
            elbow_dev = np.random.normal(0.075, 0.018)
            torso_dev = np.random.normal(7.5, 2.0)
            wrist_lat_dev = np.random.normal(0.075, 0.02)

        elif archetype == "half_rep":
            # Incomplete contraction (doesn't curl high enough) or doesn't lock out bottom
            min_angle = np.random.normal(64.0, 5.0)
            rom = np.random.normal(88.0, 6.0)
            concentric = np.random.normal(1.0, 0.15)
            eccentric = np.random.normal(1.2, 0.20)
            peak = np.random.normal(0.15, 0.06)
            upper_arm_dev = np.random.normal(12.0, 3.5)
            elbow_dev = np.random.normal(0.06, 0.02)
            torso_dev = np.random.normal(6.0, 2.0)
            wrist_lat_dev = np.random.normal(0.06, 0.02)

        elif archetype == "rushed_drop":
            # Fast drop without eccentric tension (danger to tendons/biceps)
            min_angle = np.random.normal(42.0, 4.0)
            rom = np.random.normal(118.0, 5.0)
            concentric = np.random.normal(0.75, 0.12)
            eccentric = np.random.normal(0.45, 0.10)
            peak = np.random.normal(0.12, 0.05)
            upper_arm_dev = np.random.normal(14.0, 4.0)
            elbow_dev = np.random.normal(0.065, 0.02)
            torso_dev = np.random.normal(8.5, 2.5)
            wrist_lat_dev = np.random.normal(0.065, 0.02)

        elif archetype == "elbow_flare_swing":
            # Significant upper-arm swing / shoulder momentum
            min_angle = np.random.normal(44.0, 4.5)
            rom = np.random.normal(116.0, 6.0)
            concentric = np.random.normal(0.9, 0.15)
            eccentric = np.random.normal(1.1, 0.20)
            peak = np.random.normal(0.20, 0.08)
            upper_arm_dev = np.random.normal(32.0, 4.5)
            elbow_dev = np.random.normal(0.15, 0.025)
            torso_dev = np.random.normal(11.0, 2.5)
            wrist_lat_dev = np.random.normal(0.12, 0.03)

        elif archetype == "back_sway":
            # Severe torso lean (heaving body backward to hoist dumbbell)
            min_angle = np.random.normal(46.0, 5.0)
            rom = np.random.normal(115.0, 6.0)
            concentric = np.random.normal(0.65, 0.12)
            eccentric = np.random.normal(1.0, 0.20)
            peak = np.random.normal(0.18, 0.08)
            upper_arm_dev = np.random.normal(24.0, 4.5)
            elbow_dev = np.random.normal(0.12, 0.025)
            torso_dev = np.random.normal(23.0, 4.0)
            wrist_lat_dev = np.random.normal(0.09, 0.025)

        elif archetype == "wild_cheat":
            # Severe composite breakdown: swinging back, flaring elbow, dropping weight
            min_angle = np.random.normal(58.0, 6.0)
            rom = np.random.normal(82.0, 8.0)
            concentric = np.random.normal(0.40, 0.08)
            eccentric = np.random.normal(0.38, 0.08)
            peak = np.random.normal(0.08, 0.04)
            upper_arm_dev = np.random.normal(44.0, 5.0)
            elbow_dev = np.random.normal(0.20, 0.035)
            torso_dev = np.random.normal(27.0, 4.5)
            wrist_lat_dev = np.random.normal(0.19, 0.04)

        else:
            raise ValueError(f"Unknown movement archetype: {archetype}")

        # Clamping realistic physiological bounds
        return {
            "minimum_angle": float(np.clip(min_angle, 25.0, 110.0)),
            "range_of_motion": float(np.clip(rom, 40.0, 145.0)),
            "concentric_duration": float(np.clip(concentric, 0.2, 3.5)),
            "eccentric_duration": float(np.clip(eccentric, 0.2, 4.0)),
            "peak_duration": float(np.clip(peak, 0.0, 1.5)),
            "max_upper_arm_dev": float(np.clip(upper_arm_dev, 0.0, 65.0)),
            "max_elbow_dev": float(np.clip(elbow_dev, 0.0, 0.35)),
            "max_torso_dev": float(np.clip(torso_dev, 0.0, 45.0)),
            "max_wrist_lateral_dev": float(np.clip(wrist_lat_dev, 0.0, 0.35)),
        }

    def generate_dataset(self, num_samples: int = 2000) -> pd.DataFrame:
        """Generate a balanced, diverse dataset of simulated repetitions with computed ground truth labels.

        Args:
            num_samples: Total repetitions to synthesize.

        Returns:
            pd.DataFrame with kinematic feature columns and ground truth score & tier labels.
        """
        archetypes = [
            ("textbook", 0.30),
            ("minor_imperfections", 0.25),
            ("half_rep", 0.15),
            ("rushed_drop", 0.12),
            ("elbow_flare_swing", 0.10),
            ("back_sway", 0.05),
            ("wild_cheat", 0.03),
        ]

        rows: List[Dict] = []
        scorer = FormScorer()

        for name, proportion in archetypes:
            count = int(round(num_samples * proportion))
            for _ in range(count):
                features = self.generate_rep(name)
                eval_res = scorer.score_curl(
                    minimum_angle=features["minimum_angle"],
                    range_of_motion=features["range_of_motion"],
                    concentric_duration=features["concentric_duration"],
                    eccentric_duration=features["eccentric_duration"],
                    peak_duration=features["peak_duration"],
                    max_upper_arm_dev=features["max_upper_arm_dev"],
                    max_elbow_dev=features["max_elbow_dev"],
                    max_torso_dev=features["max_torso_dev"],
                    max_wrist_lateral_dev=features["max_wrist_lateral_dev"],
                )
                row = dict(features)
                row["archetype"] = name
                row["quality_score"] = eval_res.score
                row["tier"] = eval_res.tier.value
                rows.append(row)

        df = pd.DataFrame(rows)
        # Shuffle dataset cleanly
        df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
        return df
