# Gym Form Coach - Computer Vision Exercise Coach FYP

Gym Form Coach is an undergraduate Electrical Engineering Final Year Project (FYP).

The system implements a modular computer vision pipeline providing a guided exercise-session experience:
**Webcam Capture (OpenCV) → MediaPipe Pose Estimation → Standardized Landmark Representation → Geometry & Joint-Angle Extraction → Setup/Calibration Positioning Guide → Session Lifecycle Management → Temporal Smoothing & Multi-Signal Repetition Gate → Context-Aware Visualizer & CSV Recorder**

---

## User Flow & Session Lifecycle

The application operates as a stateful, guided workout session with continuous active-set position validation and recovery:

```
    ┌──────────────┐
    │     IDLE     │
    └──────┬───────┘
           │
           ▼
    ┌──────────────┐       User selects Grip (Supinated, Hammer, Reverse)
    │ CONFIGURING  │ ────► and Target Reps (e.g. 10 reps)
    └──────┬───────┘
           │
           ▼
    ┌──────────────┐       Normalized target layout overlays camera feed;
    │    SETUP     │ ────► checks landmark visibility, framing, upright posture,
    └──────┬───────┘       and elbow spatial zones with directional guidance.
           │ Position held continuously (15 frames / ~0.5s)
           ▼
    ┌──────────────┐       Green readiness banner; anchors user posture baseline.
    │    READY     │ ────► Rep counter is armed; transitions upon first curl motion.
    └──────┬───────┘
           │ Initial flexion detected (< 125°) or SPACE pressed
           ▼
    ┌──────────────┐ ◄─── Held steady (8 frames) ───┐
    │              │                                 │
    │    ACTIVE    │ ──── Hard dropout (5 frames) ──►│ ┌─────────────────────┐
    │              │                                 │ │ TEMPORARILY_INVALID │
    └──────┬───────┘                                 │ └──────────┬──────────┘
           │                                 ┌───────┴────────┐   │
           │                                 │    RECOVERY    │   │ Timeout (90 frames)
           │                                 └────────────────┘   ▼
           │                                                ┌──────────┐
           │                                                │  SETUP   │
           │ Completed reps >= Target reps                  └──────────┘
           ▼
    ┌──────────────┐       Modal summary with completion time and rep stats.
    │   COMPLETE   │ ────► Press 's' to reset for a new set, or 'q' to quit.
    └──────────────┘
```

---

## Multi-Signal Repetition Validity Gate

Elbow-angle excursions alone can produce false repetitions if a user swings their shoulder or sweeps their arm sideways. Gym Form Coach employs a multi-signal validity gate:

1. **Elbow Joint Angle Excursion**:
   - Confirms full extension ($\ge 140^\circ$), flexion entry ($\le 125^\circ$), peak contraction ($\le 50^\circ$), and uncurling ($\ge 65^\circ$).
2. **Upper-Arm Stability Monitoring**:
   - Computes shoulder-to-elbow vector relative to downward vertical and anchored posture baseline.
   - Rejects repetitions if peak deviation exceeds tolerance ($25.0^\circ$) due to elbow flare or shoulder swinging.
3. **Wrist Vertical Trajectory Consistency**:
   - Measures normalized vertical displacement ($\Delta Y_{\text{start}} - Y_{\text{peak}} \ge 0.08$) during the flexion phase.
   - Rejects horizontal swings or lateral sweeps lacking upward forearm travel.
4. **Active Set Invalidation & In-Flight Discard**:
   - If the user steps away or loses tracking during `ACTIVE` mode ($\ge 5$ frames), set enters `TEMPORARILY_INVALID` and in-flight reps are cleanly discarded.
   - Returning to position transitions to `RECOVERY`, resuming `ACTIVE` once held for 8 frames (~0.27s).

---

## Supported Exercise & Grip Variations

The bicep curl module supports three distinct grip variations:

1. **Standard / Supinated Curl**: Underhand grip with palms facing upward.
2. **Hammer / Neutral Curl**: Neutral grip with palms facing inward toward the torso.
3. **Reverse / Pronated Curl**: Overhand grip with palms facing downward.

### Repetition Counting Modes

Configurable counting aggregation via `RepCountingMode`:
- `MAX_EITHER` (Default): Set progress tracks the arm with the higher completed count.
- `SUM_TOTAL`: Completed count is the sum of both arms ($L + R$).
- `LEFT_ONLY` / `RIGHT_ONLY`: Tracks only the designated arm.
- `SIMULTANEOUS_PAIRS`: Requires completed reps on both arms ($\min(L, R)$).

---

## Architecture & Module Structure

```
gym-form-coach/
├── src/
│   ├── camera/
│   │   ├── __init__.py
│   │   └── camera.py          # OpenCV webcam capture & device lifecycle
│   ├── pose/
│   │   ├── __init__.py
│   │   ├── landmarks.py       # Decoupled Landmark & PoseResult representations
│   │   └── estimator.py       # MediaPipe Pose detection wrapper
│   ├── geometry/
│   │   ├── __init__.py
│   │   ├── angle.py           # Pure 2D angle math & numerical safety
│   │   ├── joint_angles.py    # Joint & upper-arm angle extraction (knee, hip, torso, elbow, upper arm)
│   │   └── metrics.py         # SquatObservationMetrics container with upper-arm & wrist telemetry
│   ├── exercise/
│   │   ├── __init__.py
│   │   ├── config.py          # ExerciseConfig, CurlGripVariation, GripVerificationResult
│   │   ├── rep_result.py      # Structured RepResult (ROM, timestamps, durations, quality_status)
│   │   ├── smoothing.py       # Exponential Moving Average angle smoothing
│   │   ├── curl_state_machine.py # Single-arm state machine with multi-signal movement validity gate
│   │   ├── curl_tracker.py    # Dual-arm BicepCurlTracker coordinator
│   │   └── eval_harness.py    # Quantitative benchmark harness (Baseline vs Robust)
│   ├── setup/
│   │   ├── __init__.py
│   │   └── setup_checker.py   # Normalized positioning guide, target zones, active checking & posture baseline
│   ├── session/
│   │   ├── __init__.py
│   │   ├── models.py          # SessionState & WorkoutSession data models (including TEMPORARILY_INVALID, RECOVERY)
│   │   └── session_manager.py # Session lifecycle orchestrator & recovery debouncing
│   ├── recording/
│   │   ├── __init__.py
│   │   └── recorder.py        # CSV angle recorder with start/stop/toggle
│   ├── visualization/
│   │   ├── __init__.py
│   │   └── visualizer.py      # Context-aware rendering: Setup guide, Ready banner, Active HUD, Invalid/Recovery banners, Complete modal
│   ├── __init__.py
│   └── main.py                # Live application pipeline & keyboard navigation
├── tests/                     # 106 comprehensive automated unit, integration, and adversarial tests
├── requirements.txt
├── README.md
└── LICENSE
```

---

## Installation & Setup

1. **Clone or navigate to the repository**:
   ```bash
   cd gym-form-coach
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## Running the Application

### 1. Launch Guided Exercise Session

```bash
python -m src.main
```

### 2. Launch with Preset Variation & Target Reps

```bash
# Example: 8 reps of Hammer / Neutral Curls
python -m src.main --variation neutral --target-reps 8

# Example: 12 reps of Reverse / Pronated Curls with auto CSV recording
python -m src.main --variation pronated --target-reps 12 --auto-record
```

---

## Quantitative Evaluation & Benchmark Harness

Run the evaluation harness comparing baseline (elbow-angle-only) vs robust (multi-signal validity gate) counting:

```bash
python -m src.exercise.eval_harness
```

---

## Running Automated Tests

Run the complete test suite (106 tests covering geometry, state machines, setup positioning, session lifecycle, recovery debouncing, adversarial motion rejection, and visual rendering):

```bash
python -m unittest discover -v -s tests
```