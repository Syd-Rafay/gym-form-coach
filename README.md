# Gym Form Coach - Computer Vision Exercise Coach FYP

Gym Form Coach is an undergraduate Electrical Engineering Final Year Project (FYP).

The system implements a modular computer vision pipeline providing a guided exercise-session experience:
**Webcam Capture (OpenCV) → MediaPipe Pose Estimation → Standardized Landmark Representation → Geometry & Joint-Angle Extraction → Setup/Calibration Positioning Guide → Session Lifecycle Management → Temporal Smoothing & Repetition Tracking → Context-Aware Visualizer & CSV Recorder**

---

## User Flow & Session Lifecycle

The application operates as a stateful, guided workout session with an explicit lifecycle:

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
    ┌──────────────┐       Green readiness banner; rep counter is armed
    │    READY     │ ────► but reps only begin when first curl motion initiates.
    └──────┬───────┘
           │ Initial flexion detected (< 125°) or SPACE pressed
           ▼
    ┌──────────────┐       Dual-arm EMA smoothing & state machine track
    │    ACTIVE    │ ────► valid full-ROM reps (isolated from setup movements).
    └──────┬───────┘
           │ Completed reps >= Target reps
           ▼
    ┌──────────────┐       Modal summary with completion time and rep stats.
    │   COMPLETE   │ ────► Press 's' to reset for a new set, or 'q' to quit.
    └──────────────┘
```

---

## Supported Exercise & Grip Variations

The bicep curl module supports three distinct grip variations:

1. **Standard / Supinated Curl**: Underhand grip with palms facing upward.
2. **Hammer / Neutral Curl**: Neutral grip with palms facing inward toward the torso.
3. **Reverse / Pronated Curl**: Overhand grip with palms facing downward.

### Important Scope & Current Limitations

- **Automatic Grip Recognition (Deferred)**:
  Automatic hand/palm orientation classification is **intentionally deferred** until fine-grained hand landmark or orientation analysis is integrated. The session executes with the user-selected variation configuration, exposing a structured `GripVerificationResult` hook for future vision models.
- **Medical & Safety Disclaimer**:
  The system provides exercise-quality posture and range-of-motion guidance (e.g. target ROM, starting position, posture alignment). It does **not** make clinical safety claims, injury diagnosis, or individualized biomechanical load certifications.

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
│   │   ├── joint_angles.py    # Joint angle extraction (knee, hip, torso, elbow)
│   │   └── metrics.py         # SquatObservationMetrics container
│   ├── exercise/
│   │   ├── __init__.py
│   │   ├── config.py          # ExerciseConfig, CurlGripVariation, GripVerificationResult
│   │   ├── rep_result.py      # Structured RepResult (ROM, timestamps, durations)
│   │   ├── smoothing.py       # Exponential Moving Average angle smoothing
│   │   ├── curl_state_machine.py # Single-arm state machine (excursion & baseline verification)
│   │   └── curl_tracker.py    # Dual-arm BicepCurlTracker coordinator
│   ├── setup/
│   │   ├── __init__.py
│   │   └── setup_checker.py   # Normalized positioning guide, target zones & debounced readiness
│   ├── session/
│   │   ├── __init__.py
│   │   ├── models.py          # SessionState & WorkoutSession data models
│   │   └── session_manager.py # Session lifecycle orchestrator
│   ├── recording/
│   │   ├── __init__.py
│   │   └── recorder.py        # CSV angle recorder with start/stop/toggle
│   ├── visualization/
│   │   ├── __init__.py
│   │   └── visualizer.py      # Context-aware rendering: Setup guide, Ready banner, Active HUD, Complete modal
│   ├── __init__.py
│   └── main.py                # Live application pipeline & keyboard navigation
├── tests/                     # 93 comprehensive automated unit & integration tests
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

## Interactive Runtime Controls

| Key | Action |
|---|---|
| `1` | Select **Supinated / Standard Curl** variation |
| `2` | Select **Neutral / Hammer Curl** variation |
| `3` | Select **Pronated / Reverse Curl** variation |
| `+` / `=` | Increase Target Repetitions (+1) |
| `-` / `_` | Decrease Target Repetitions (-1) |
| `SPACE` | Force start active set immediately from SETUP/READY |
| `s` | **Reset / Start New Set** (clears reps, timers, and returns to setup) |
| `r` | Toggle CSV Angle Recording on / off |
| `q` / `ESC` | Quit application cleanly |

---

## Running Automated Tests

Run the complete test suite (93 tests covering geometry, state machines, setup positioning, session lifecycle, and visual rendering):

```bash
python -m unittest discover -v -s tests
```