"""Quantitative evaluation and adversarial benchmark harness for repetition counting.

Compares Baseline (elbow-angle-only) vs Robust (multi-signal validity gate)
repetition counting across clean curls and adversarial non-curl motions.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .curl_state_machine import CurlStateMachine, CurlThresholds


@dataclass
class MotionFrame:
    """Represents a single frame of motion telemetry."""

    elbow_angle: float
    upper_arm_angle: float = 0.0
    wrist_y: float = 0.75
    wrist_x: float = 0.62
    timestamp_sec: float = 0.0


@dataclass
class MotionScenario:
    """A defined movement scenario with ground truth expected repetitions."""

    name: str
    description: str
    is_valid_curl: bool
    expected_reps: int
    frames: List[MotionFrame]
    baseline_upper_arm_angle: float = 0.0


@dataclass
class ScenarioEvaluationResult:
    """Result of running a single scenario through a tracker configuration."""

    scenario_name: str
    is_valid_curl: bool
    expected_reps: int
    counted_reps: int
    reps_correct: bool
    false_positives: int
    false_negatives: int
    final_quality_status: str


@dataclass
class BenchmarkReport:
    """Comparative summary report across a test dataset."""

    mode_name: str
    total_scenarios: int
    valid_scenarios: int
    adversarial_scenarios: int
    scenario_accuracy: float
    total_expected_reps: int
    total_counted_reps: int
    total_false_positives: int
    total_false_negatives: int
    adversarial_rejection_rate: float
    scenario_results: List[ScenarioEvaluationResult] = field(default_factory=list)

    def print_summary(self) -> None:
        """Print clean formatted summary table to stdout."""
        print(f"\n=======================================================")
        print(f" BENCHMARK REPORT: {self.mode_name}")
        print(f"=======================================================")
        print(f" Total Scenarios Tested:        {self.total_scenarios}")
        print(f" Valid Curl Scenarios:          {self.valid_scenarios}")
        print(f" Adversarial Invalid Scenarios: {self.adversarial_scenarios}")
        print(f" Scenario Accuracy:             {self.scenario_accuracy * 100:.1f}%")
        print(f" Adversarial Rejection Rate:    {self.adversarial_rejection_rate * 100:.1f}%")
        print(f" Total False Positives:         {self.total_false_positives}")
        print(f" Total False Negatives:         {self.total_false_negatives}")
        print(f" Total Counted / Expected Reps: {self.total_counted_reps} / {self.total_expected_reps}")
        print(f"-------------------------------------------------------")
        for r in self.scenario_results:
            status = "PASS" if r.reps_correct else "FAIL"
            print(f" [{status}] {r.scenario_name:<35} | Expected: {r.expected_reps} | Counted: {r.counted_reps} | Quality: {r.final_quality_status}")
        print(f"=======================================================\n")


def generate_clean_curl_scenario(num_reps: int = 1, fps: float = 30.0) -> MotionScenario:
    """Generate synthetic telemetry for clean, textbook bicep curls."""
    frames: List[MotionFrame] = []
    t = 0.0
    dt = 1.0 / fps

    for rep_i in range(num_reps):
        # 1. Starting extension hold (5 frames)
        for _ in range(5):
            frames.append(MotionFrame(elbow_angle=160.0, upper_arm_angle=5.0, wrist_y=0.75, timestamp_sec=t))
            t += dt

        # 2. Flexion (160 -> 40 deg, wrist travels 0.75 -> 0.35 upward) (12 frames)
        for step in range(12):
            progress = step / 11.0
            angle = 160.0 - progress * (160.0 - 40.0)
            wy = 0.75 - progress * (0.75 - 0.35)
            # Upper arm stays very stable (5 deg -> 8 deg)
            ua = 5.0 + progress * 3.0
            frames.append(MotionFrame(elbow_angle=angle, upper_arm_angle=ua, wrist_y=wy, timestamp_sec=t))
            t += dt

        # 3. Peak contraction hold (3 frames)
        for _ in range(3):
            frames.append(MotionFrame(elbow_angle=40.0, upper_arm_angle=8.0, wrist_y=0.35, timestamp_sec=t))
            t += dt

        # 4. Extension / Uncurling (40 -> 160 deg, wrist travels 0.35 -> 0.75 downward) (12 frames)
        for step in range(12):
            progress = step / 11.0
            angle = 40.0 + progress * (160.0 - 40.0)
            wy = 0.35 + progress * (0.75 - 0.35)
            ua = 8.0 - progress * 3.0
            frames.append(MotionFrame(elbow_angle=angle, upper_arm_angle=ua, wrist_y=wy, timestamp_sec=t))
            t += dt

    # Final extension hold
    for _ in range(5):
        frames.append(MotionFrame(elbow_angle=160.0, upper_arm_angle=5.0, wrist_y=0.75, timestamp_sec=t))
        t += dt

    return MotionScenario(
        name=f"clean_curl_{num_reps}_reps",
        description=f"Standard biomechanically clean curl ({num_reps} reps)",
        is_valid_curl=True,
        expected_reps=num_reps,
        frames=frames,
        baseline_upper_arm_angle=5.0,
    )


def generate_shoulder_swing_scenario(fps: float = 30.0) -> MotionScenario:
    """Generate adversarial scenario: Elbow angle bends, but upper arm swings excessively (> 45 deg)."""
    frames: List[MotionFrame] = []
    t = 0.0
    dt = 1.0 / fps

    # Extension
    for _ in range(5):
        frames.append(MotionFrame(elbow_angle=160.0, upper_arm_angle=5.0, wrist_y=0.75, timestamp_sec=t))
        t += dt

    # Swings elbow forward/upward (elbow bends to 42 deg, but upper arm tilts 55 deg!)
    for step in range(12):
        progress = step / 11.0
        angle = 160.0 - progress * (160.0 - 42.0)
        wy = 0.75 - progress * (0.75 - 0.40)
        ua = 5.0 + progress * 50.0  # Upper arm flails to 55 deg!
        frames.append(MotionFrame(elbow_angle=angle, upper_arm_angle=ua, wrist_y=wy, timestamp_sec=t))
        t += dt

    # Peak hold
    for _ in range(3):
        frames.append(MotionFrame(elbow_angle=42.0, upper_arm_angle=55.0, wrist_y=0.40, timestamp_sec=t))
        t += dt

    # Uncurling
    for step in range(12):
        progress = step / 11.0
        angle = 42.0 + progress * (160.0 - 42.0)
        wy = 0.40 + progress * (0.75 - 0.40)
        ua = 55.0 - progress * 50.0
        frames.append(MotionFrame(elbow_angle=angle, upper_arm_angle=ua, wrist_y=wy, timestamp_sec=t))
        t += dt

    for _ in range(5):
        frames.append(MotionFrame(elbow_angle=160.0, upper_arm_angle=5.0, wrist_y=0.75, timestamp_sec=t))
        t += dt

    return MotionScenario(
        name="adversarial_shoulder_swing",
        description="Elbow flexes while shoulder/upper arm swings wildly (>50 deg deviation)",
        is_valid_curl=False,
        expected_reps=0,
        frames=frames,
        baseline_upper_arm_angle=5.0,
    )


def generate_lateral_arm_sweep_scenario(fps: float = 30.0) -> MotionScenario:
    """Generate adversarial scenario: Arm flails sideways without upward wrist travel."""
    frames: List[MotionFrame] = []
    t = 0.0
    dt = 1.0 / fps

    for _ in range(5):
        frames.append(MotionFrame(elbow_angle=160.0, upper_arm_angle=5.0, wrist_y=0.75, wrist_x=0.62, timestamp_sec=t))
        t += dt

    # Arm swept purely horizontally outward (elbow angle decreases to 45 deg, but wrist_y barely changes: 0.75 -> 0.73)
    for step in range(12):
        progress = step / 11.0
        angle = 160.0 - progress * (160.0 - 45.0)
        wy = 0.75 - progress * 0.02  # Only 0.02 upward displacement (fails min 0.08)
        wx = 0.62 + progress * 0.30  # Moving purely sideways
        frames.append(MotionFrame(elbow_angle=angle, upper_arm_angle=5.0, wrist_y=wy, wrist_x=wx, timestamp_sec=t))
        t += dt

    for _ in range(3):
        frames.append(MotionFrame(elbow_angle=45.0, upper_arm_angle=5.0, wrist_y=0.73, wrist_x=0.92, timestamp_sec=t))
        t += dt

    for step in range(12):
        progress = step / 11.0
        angle = 45.0 + progress * (160.0 - 45.0)
        wy = 0.73 + progress * 0.02
        wx = 0.92 - progress * 0.30
        frames.append(MotionFrame(elbow_angle=angle, upper_arm_angle=5.0, wrist_y=wy, wrist_x=wx, timestamp_sec=t))
        t += dt

    for _ in range(5):
        frames.append(MotionFrame(elbow_angle=160.0, upper_arm_angle=5.0, wrist_y=0.75, wrist_x=0.62, timestamp_sec=t))
        t += dt

    return MotionScenario(
        name="adversarial_lateral_arm_sweep",
        description="Arm swept horizontally outwards without significant vertical wrist travel",
        is_valid_curl=False,
        expected_reps=0,
        frames=frames,
        baseline_upper_arm_angle=5.0,
    )


def generate_cross_body_reach_scenario(fps: float = 30.0) -> MotionScenario:
    """Generate adversarial scenario: Diagonal cross-body reach with substantial vertical rise."""
    frames: List[MotionFrame] = []
    t = 0.0
    dt = 1.0 / fps

    # 1. Starting extension hold (5 frames)
    for _ in range(5):
        frames.append(MotionFrame(elbow_angle=160.0, upper_arm_angle=5.0, wrist_y=0.75, wrist_x=0.62, timestamp_sec=t))
        t += dt

    # 2. Diagonal cross-body reach:
    # Elbow angle decreases to 42 deg (simulating flexion).
    # Wrist_y travels upward to 0.38 (substantial vertical travel = 0.37, satisfying min 0.08 vertical gate).
    # Upper arm stays vertical at 5 -> 7 deg (satisfying max 25 deg upper arm deviation gate).
    # BUT wrist_x displaces across the body: 0.62 -> 0.38 (lateral travel = 0.24, failing lateral gate).
    for step in range(12):
        progress = step / 11.0
        angle = 160.0 - progress * (160.0 - 42.0)
        wy = 0.75 - progress * (0.75 - 0.38)
        wx = 0.62 - progress * (0.62 - 0.38)
        ua = 5.0 + progress * 2.0  # Upper arm stays steady (~7 deg)
        frames.append(MotionFrame(elbow_angle=angle, upper_arm_angle=ua, wrist_y=wy, wrist_x=wx, timestamp_sec=t))
        t += dt

    # 3. Peak contraction hold at opposite chest/shoulder (3 frames)
    for _ in range(3):
        frames.append(MotionFrame(elbow_angle=42.0, upper_arm_angle=7.0, wrist_y=0.38, wrist_x=0.38, timestamp_sec=t))
        t += dt

    # 4. Return diagonal reach to resting extension (12 frames)
    for step in range(12):
        progress = step / 11.0
        angle = 42.0 + progress * (160.0 - 42.0)
        wy = 0.38 + progress * (0.75 - 0.38)
        wx = 0.38 + progress * (0.62 - 0.38)
        ua = 7.0 - progress * 2.0
        frames.append(MotionFrame(elbow_angle=angle, upper_arm_angle=ua, wrist_y=wy, wrist_x=wx, timestamp_sec=t))
        t += dt

    # 5. Final extension hold (5 frames)
    for _ in range(5):
        frames.append(MotionFrame(elbow_angle=160.0, upper_arm_angle=5.0, wrist_y=0.75, wrist_x=0.62, timestamp_sec=t))
        t += dt

    return MotionScenario(
        name="adversarial_cross_body_reach",
        description="Diagonal reach across the body to chest height with substantial vertical rise",
        is_valid_curl=False,
        expected_reps=0,
        frames=frames,
        baseline_upper_arm_angle=5.0,
    )


def generate_natural_curl_with_noise(fps: float = 30.0) -> MotionScenario:
    """Generate scenario: Real curl with minor noise/wobble that should STILL be accepted."""
    import math

    frames: List[MotionFrame] = []
    t = 0.0
    dt = 1.0 / fps

    for step in range(35):
        if step < 5:
            angle = 158.0 + math.sin(step) * 2.0
            ua = 5.0
            wy = 0.75
        elif step < 18:
            p = (step - 5) / 12.0
            angle = 158.0 - p * (158.0 - 44.0) + math.sin(step * 2.0) * 1.5
            ua = 5.0 + p * 8.0  # 8 deg deviation (well within 25 deg tolerance)
            wy = 0.75 - p * 0.38
        elif step < 22:
            angle = 44.0
            ua = 13.0
            wy = 0.37
        else:
            p = (step - 22) / 12.0
            angle = 44.0 + p * (158.0 - 44.0) + math.cos(step * 2.0) * 1.5
            ua = 13.0 - p * 8.0
            wy = 0.37 + p * 0.38

        frames.append(MotionFrame(elbow_angle=angle, upper_arm_angle=ua, wrist_y=wy, timestamp_sec=t))
        t += dt

    return MotionScenario(
        name="clean_curl_natural_variation",
        description="Valid curl with small natural posture variation and sensor noise",
        is_valid_curl=True,
        expected_reps=1,
        frames=frames,
        baseline_upper_arm_angle=5.0,
    )


def evaluate_scenario(
    scenario: MotionScenario,
    thresholds: CurlThresholds,
) -> ScenarioEvaluationResult:
    """Run a scenario through a state machine configured with the given thresholds."""
    sm = CurlStateMachine(thresholds=thresholds, side="test")

    for f in scenario.frames:
        sm.update(
            angle=f.elbow_angle,
            timestamp_sec=f.timestamp_sec,
            upper_arm_angle=f.upper_arm_angle,
            wrist_pos=(f.wrist_x, f.wrist_y),
            baseline_upper_arm_angle=scenario.baseline_upper_arm_angle,
        )

    counted = sm.rep_count
    correct = (counted == scenario.expected_reps)
    fp = max(0, counted - scenario.expected_reps)
    fn = max(0, scenario.expected_reps - counted)

    quality = "VALID"
    if sm.last_rep_result:
        quality = sm.last_rep_result.quality_status
    elif counted == 0 and not scenario.is_valid_curl:
        quality = "REJECTED (CORRECT)"

    return ScenarioEvaluationResult(
        scenario_name=scenario.name,
        is_valid_curl=scenario.is_valid_curl,
        expected_reps=scenario.expected_reps,
        counted_reps=counted,
        reps_correct=correct,
        false_positives=fp,
        false_negatives=fn,
        final_quality_status=quality,
    )


def run_benchmark_suite() -> Tuple[BenchmarkReport, BenchmarkReport]:
    """Run standard benchmark suite comparing Baseline vs Robust tracking."""
    scenarios = [
        generate_clean_curl_scenario(num_reps=1),
        generate_clean_curl_scenario(num_reps=3),
        generate_natural_curl_with_noise(),
        generate_shoulder_swing_scenario(),
        generate_lateral_arm_sweep_scenario(),
        generate_cross_body_reach_scenario(),
    ]

    # Baseline: No movement gate (pure angle only)
    baseline_thresholds = CurlThresholds(enable_movement_gate=False)
    # Robust: Multi-signal validity gate enabled
    robust_thresholds = CurlThresholds(enable_movement_gate=True)

    def evaluate_all(thresh: CurlThresholds, mode_name: str) -> BenchmarkReport:
        results = [evaluate_scenario(s, thresh) for s in scenarios]
        total_scenarios = len(results)
        valid_scenarios = sum(1 for s in scenarios if s.is_valid_curl)
        adv_scenarios = sum(1 for s in scenarios if not s.is_valid_curl)

        correct_count = sum(1 for r in results if r.reps_correct)
        accuracy = correct_count / total_scenarios if total_scenarios > 0 else 0.0

        total_exp = sum(s.expected_reps for s in scenarios)
        total_counted = sum(r.counted_reps for r in results)
        total_fp = sum(r.false_positives for r in results)
        total_fn = sum(r.false_negatives for r in results)

        adv_rejected = sum(1 for r in results if not r.is_valid_curl and r.counted_reps == 0)
        adv_rejection_rate = adv_rejected / adv_scenarios if adv_scenarios > 0 else 1.0

        return BenchmarkReport(
            mode_name=mode_name,
            total_scenarios=total_scenarios,
            valid_scenarios=valid_scenarios,
            adversarial_scenarios=adv_scenarios,
            scenario_accuracy=accuracy,
            total_expected_reps=total_exp,
            total_counted_reps=total_counted,
            total_false_positives=total_fp,
            total_false_negatives=total_fn,
            adversarial_rejection_rate=adv_rejection_rate,
            scenario_results=results,
        )

    baseline_report = evaluate_all(baseline_thresholds, "Baseline (Angle-Only)")
    robust_report = evaluate_all(robust_thresholds, "Robust (Multi-Signal Validity Gate)")

    return baseline_report, robust_report


if __name__ == "__main__":
    b_report, r_report = run_benchmark_suite()
    b_report.print_summary()
    r_report.print_summary()
