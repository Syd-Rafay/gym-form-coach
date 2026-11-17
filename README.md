# Gym Form Coach - Computer Vision Exercise Coach FYP

Gym Form Coach is an undergraduate Electrical Engineering Final Year Project (FYP).

The system implements a modular computer vision pipeline providing a guided exercise-session experience:
**Webcam Capture (OpenCV) → MediaPipe Pose Estimation → Standardized Landmark Representation → Geometry & Joint-Angle Extraction → Adaptive Reference Setup & Alignment Scoring → Session Lifecycle Management → Temporal Smoothing & Multi-Signal Repetition Gate → Context-Aware Visualizer & CSV Recorder**

### Curl measurement note

Elbow flexion for curl counting is calculated from MediaPipe's 3D world landmarks when they are available, and falls back to the 2D image landmarks only when necessary. This avoids treating a forearm moving toward or away from the camera as a false change in elbow angle. New recordings are named `curl_angles_*.csv`; older `squat_angles_*.csv` files use the legacy recorder name and can still be read.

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
    ┌──────────────┐       Adaptive semi-transparent ghost body overlays camera feed;
    │    SETUP     │ ────► estimates body proportions and calculates real-time
    └──────┬───────┘       Setup Alignment Score (0%–100%) with dynamic directional guidance.
           │ Position held continuously (Score >= 85% for 15 frames / ~0.5s)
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

## Multi-View Posture Calibration v3: Full-Body Profile Acquisition & Stability

To resolve 2D monocular perspective ambiguity without being fooled by walking or motion, Gym Form Coach incorporates **Multi-View Posture Calibration v3 (Full-Body Profile & Stability Architecture)**:

```
                         SESSION START
                               ↓
                 ┌───────────────────────────┐
                 │ Has side calibration been │
                 │ completed this runtime?   │
                 └─────────────┬─────────────┘
                               │
                ┌──────────────┴──────────────┐
             NO │                             │ YES (or after set reset)
                ▼                             ▼
   ┌─────────────────────────┐   ┌─────────────────────────┐
   │ SIDE CALIBRATION (v3)   │   │ FRONT SETUP             │
   │ 1. Full-Body Visibility │   │ Sequential Checkpoints: │
   │ 2. Bilateral Overlap    │   │ - Bilateral Symmetry    │
   │ 3. Kinetic & Scale Stab.│   │ - Shoulder Level        │
   │ 4. Sagittal Torso Angle │   │ - Elbow & Arm Placement │
   │ 5. Wall-Clock Hold 1.5s │   │ - Wrist/Forearm Target  │
   └────────────┬────────────┘   └────────────┬────────────┘
                │                             │
                ▼                             │
   ┌─────────────────────────┐                │
   │ TRANSITION TO FRONT     │                ▼
   │ - "Now face the camera" │   ┌─────────────────────────┐
   │ - ~0.4s front hold      │   │ READY & ACTIVE WORKOUT  │
   └────────────┬────────────┘   └─────────────────────────┘
                │                             ▲
                └─────────────────────────────┘
```

### 1. View Responsibilities & Design Principle
Each camera perspective is leveraged exclusively for the spatial geometry it can reliably measure:
- **Side Profile View**:
  - **Full-Body Visibility & Bilateral Overlap**: Validates 2D horizontal contraction across shoulders, hips, arms (elbows/wrists), and legs (knees/ankles).
  - **Kinetic Motion & Scale Stability Tracker**: Tracks torso scale rate-of-change ($\Delta \text{scale} / \Delta t$) and multi-joint displacement velocity to immediately reject walking away, walking toward, or stepping during calibration.
  - **Sagittal Torso Inclination**: Evaluates shoulder midpoint $\to$ hip midpoint vector relative to upward vertical.
  - **Ear/Shoulder Alignment Proxy**: Monitors near-side ear and shoulder position as a non-blocking posture advisory.
  - **Deliberate Wall-Clock Hold (1.5s)**: Requires the user to remain completely stationary in an upright side profile for $1.5\text{s}$.
  - **One-Time Baseline Capture**: Stored in session memory (`SideCalibrationBaseline`).
- **Front View**:
  - **Bilateral Posture**: Level shoulders, bilateral symmetry, elbow placement, forearm extension, and camera framing.
  - **Live Movement & Curls**: Continuous active-set repetition tracking and form validity.

### 2. Side-View Profile Detection, Stability & Posture Evaluation
- **Profile Detection**: Evaluates scale-normalized bilateral width ($d / L_{\text{torso}}$) and nose orientation relative to shoulders.
- **Kinetic Motion & Scale Stability**:
  - Volatility check: $\frac{|\Delta L_{\text{torso}}|}{\text{scale} \cdot \Delta t} \le 0.35/\text{s}$ (rejects walking away/closer).
  - Velocity check: Center velocity $\le 0.65/\text{s}$, Kinetic displacement $\le 1.00/\text{s}$ (rejects stepping/moving).
- **Sagittal Torso Inclination**:
  - **`GREEN` (Acceptably Upright & Stationary)**: $|\theta_{\text{sagittal}}| \le 10.0^\circ$.
  - **`YELLOW` (Mild Lean / Limb Separation)**: $10.0^\circ < |\theta_{\text{sagittal}}| \le 16.0^\circ$ or separated limbs.
  - **`RED` (Clearly Leaning / Motion / Non-Profile)**: $|\theta_{\text{sagittal}}| > 16.0^\circ$ or moving.
- **Hierarchical Feedback**: Displays prioritized cues (e.g. `"Hold still — stop moving"`, `"Keep your arms together"`, `"Bring your legs together"`, `"Stand upright"`).

### 3. Transition to Front & Session Lifecycle
- **Transition Prompt**: On side calibration confirmation, prompts `"Side posture confirmed. Now face the camera."`.
- **Time-Debounced Front Entry**: Requires $\ge 0.4\text{s}$ of stable front-facing orientation before entering front `SETUP`.
- **Set Reset Immunity**: Resetting the session (`[s]` key) preserves the side baseline and starts directly in front `SETUP`.
- **Manual Recalibration**: Pressing `[c]` manually clears the baseline and triggers side calibration.

### 3. Transition to Front & Session Lifecycle
- **Transition Prompt**: On side calibration confirmation, prompts `"Side posture confirmed. Now face the camera."`.
- **Time-Debounced Front Entry**: Requires $\ge 0.4\text{s}$ of stable front-facing orientation before entering front `SETUP`.
- **Set Reset Immunity**: Resetting the session (`[s]` key) preserves the side baseline and starts directly in front `SETUP`.
- **Manual Recalibration**: Pressing `[c]` manually clears the baseline and triggers side calibration.

---

## Setup v5: Two-Layer Architecture, Standing Axis & Progressive Guidance

To ensure setup feels natural while enforcing genuine exercise posture standards, Gym Form Coach employs **Setup v5 (Strict-but-Natural Multi-Signal Setup)**:

```
                          USER CAMERA FRAME
                                  ↓
                  ┌───────────────────────────────┐
                  │ Layer 1: Adaptive Placement   │
                  │ - Center (cx, cy)             │
                  │ - Scale & Measured Dimensions │
                  └───────────────┬───────────────┘
                                  │ (Translation & Scale ONLY)
                                  ▼
                  ┌───────────────────────────────┐
                  │ Layer 2: Invariant Ideal Pose │
                  │ - Vertical Torso (0° tilt)    │
                  │ - Level Shoulders (0° tilt)   │
                  │ - Side Elbows & Hanging Arms  │
                  │ - Explicit Wrist Target Rings │
                  └───────────────┬───────────────┘
                                  │
                                  ▼
                  ┌───────────────────────────────┐
                  │ Regional Alignment Scorer     │
                  │ Evaluates each body part:     │
                  │  - Torso & Hips:[R/Y/G]       │
                  │  - Shoulders:   [R/Y/G]       │
                  │  - Left Elbow:  [R/Y/G]       │
                  │  - Right Elbow: [R/Y/G]       │
                  │  - Left Wrist:  [R/Y/G]       │
                  │  - Right Wrist: [R/Y/G]       │
                  │  - Extension:   [R/Y/G]       │
                  └───────────────┬───────────────┘
                                  │
                 ┌────────────────┴────────────────┐
                 ▼                                 ▼
    ┌───────────────────────────┐    ┌───────────────────────────┐
    │ Constraint Readiness Gate │    │ Progressive Guidance HUD  │
    │ ALL required regions == G │    │  - Error-proportional cue │
    │ for 12 frames -> READY    │    │  - Subtle green lock ring │
    └───────────────────────────┘    └───────────────────────────┘
```

### 1. The Two Layers: Placement vs Posture
- **Layer 1 (Adaptive Placement & Scale)**: Smoothly tracks the user's position in camera $(c_x, c_y)$, camera distance/scale, and measured body proportions. When the user moves slightly left/right or steps closer/farther, the guide follows naturally.
- **Layer 2 (Invariant Ideal Exercise Guide)**: Represents the biomechanically ideal standing bicep curl starting stance (upright vertical torso, level horizontal shoulders, upper arms hanging naturally by sides, forearms extended downwards). The ideal posture relationships **never warp or absorb bad user postures** (such as shrugging or elbow flare).

### 2. Hip + Torso Standing Validation
- **Primary Signals**:
  - Shoulder midpoint $\to$ Hip midpoint torso axis vector angle relative to upward vertical ($\le 12.0^\circ$ for `GREEN`, $12.0^\circ - 18.0^\circ$ for `YELLOW`, $> 18.0^\circ$ for `RED`).
  - Lateral center offset $|\text{mid\_shoulder}_x - \text{mid\_hip}_x|$ ($\le 0.050$ for `GREEN`, $\le 0.085$ for `YELLOW`, $> 0.085$ for `RED`).
- **Secondary Supporting Signal**:
  - Projected 2D torso-length / shoulder-width aspect ratio. Mild foreshortening ($< 1.15$) triggers a forward-lean `YELLOW` advisory (`"Stand upright — avoid leaning forward"`). Multiple signal agreement ($< 0.95$ with elevated tilt) triggers `RED`.

### 3. Progressive Directional Guidance
Visual cues scale dynamically with error magnitude:
- **`RED` (Large Error, $> 35\text{ px}$)**: Prominent red/coral arrow ($42 - 70\text{ px}$, thickness 3).
- **`YELLOW` (Moderate Error, $8 - 35\text{ px}$)**: Moderate amber arrow ($18 - 40\text{ px}$, thickness 2).
- **`GREEN` (Small Error / Aligned, $\le 8\text{ px}$)**: No distracting arrow. Replaced with a subtle green target lock ring (`(0, 255, 120)`).

### 4. Wrist & Forearm Setup Visibility
- **Explicit Target Rings**: Concentric target circles with crosshair markers highlight ideal starting hand positions.
- **Detected User Forearm Overlay**: User's detected wrist points are visible during setup, colorized by their regional alignment status.
- **Directional Hints**: Specific directional feedback (`"Lower left hand down naturally by side"`, `"Move left hand slightly inward"`).

### 5. Strict Constraint Readiness Gate & Temporal Hysteresis
- **Constraint Gate**: An overall composite percentage alone cannot trigger `READY`. Advancing to `READY` strictly requires **every required body region to reach `GREEN` simultaneously**.
- **Temporal Hysteresis**:
  - `GREEN` across all regions: Increments debounced hold counter (target: 12 frames / ~0.4s).
  - `Brief YELLOW` (1–2 frames of webcam noise): Hold counter is preserved without immediate wipeout.
  - `Sustained YELLOW` (> 2 frames): Resets hold counter to 0.
  - `RED` on any required region: Resets hold counter immediately.

### 6. Active Posture Monitoring
- During `ACTIVE` mode, background checkpoints monitor torso lean and shoulder tilt:
  - **Soft Advisory**: Minor sway ($18^\circ - 32^\circ$ torso tilt) triggers a visual advisory banner (`"Keep torso upright and steady"`) without interrupting rep counting.
  - **Hard Invalidation**: Severe form breakdown ($> 32^\circ$ torso tilt) or tracking dropout ($\ge 5$ frames) triggers `TEMPORARILY_INVALID`, cancels in-progress reps, and enters debounced `RECOVERY`.

> [!NOTE]
> **Prototype Guidance Disclaimer**:
> Setup Alignment, Side Calibration, and Active Posture monitoring are internal computer-vision guidance heuristics designed to assist webcam positioning. They are **not** clinical diagnostics or medical injury-prevention guarantees.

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
- `SIMULTANEOUS_PAIRS` (Default): Requires completed reps on both arms concurrently ($\min(L, R)$).
- `MAX_EITHER`: Set progress tracks the arm with the higher completed count ($\max(L, R)$).
- `SUM_TOTAL`: Completed count is the sum of both arms ($L + R$).
- `LEFT_ONLY` / `RIGHT_ONLY`: Tracks only the designated arm.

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
│   │   ├── reference_body.py  # BodyProportionsEstimator & AdaptiveReferencePose generator
│   │   ├── alignment_scorer.py# Multi-signal Setup Alignment Scorer & priority correction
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
│   │   └── visualizer.py      # Context-aware rendering: Adaptive ghost body, Setup guide, Ready banner, Active HUD, Invalid/Recovery banners, Complete modal
│   ├── __init__.py
│   └── main.py                # Live application pipeline & keyboard navigation
├── tests/                     # 119 comprehensive automated unit, integration, and adversarial tests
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

### 0. Run the Web Application (Video Review Mode)

> **Validated Operational Scope:**
> - **Exercise:** Bicep curls only (supinated grip).
> - **Condition:** **Unweighted bodyweight curls only** (no dumbbells or external resistance).
> - **Camera Orientation:** **Face-on (frontal) camera only**.
> - **Mode:** **Offline video review mode**.
> - **In-Scope Evaluation Videos:** `without_weights.mov` (Test 4) and `without_weights2.mov` (Test 5). Tests 1–3 and 6–8 used dumbbells and are out of scope. No claims are made for weighted curls.

The web interface connects the React + Vite frontend to the FastAPI review backend, enabling drag-and-drop video uploads, real-time Server-Sent Events (SSE) stage tracking, and per-repetition form breakdown reports.

1. **Start the FastAPI Backend** (from the repository root):
   ```bash
   source .venv/bin/activate
   uvicorn src.api.server:app --port 8000
   ```
   *Verify API health:* `curl http://localhost:8000/api/health` returns `{"status":"ok"}`.

2. **Start the Frontend Dev Server**:
   ```bash
   cd frontend
   pnpm dev
   ```
   *The Vite dev server will start at:* `http://localhost:8443/`

3. **Open the Application**:
   Navigate to [http://localhost:8443/](http://localhost:8443/) in Google Chrome or your modern web browser.

4. **Upload and Review a Video**:
   - On the **Exercise Selection** screen, select **Bicep Curl** and click **Continue to Upload** under **Video Review Mode**.
   - Drag and drop (or browse for) an unweighted curl video (e.g., `data/testing/test5/testing_curl_input5/without_weights2.mov`).
   - Click **Analyze Video**.
   - Observe the 4-stage checklist (**Started → Extraction → Filtering → Predicting → Done**) advancing in real time.
   - Review the final repetition breakdown with classification labels, model confidence, and start/end timestamps.

5. **Per-Rep CSV Upload (Optional — instant, no video extraction)**:
   - On the **Upload** screen select the **Per-Rep CSV (.csv)** tab.
   - Upload the `curls_dataset_reps.csv` already produced by the pipeline (e.g., `data/testing/test4/testing_curl_output4/curls_dataset_reps.csv`).
   - Predictions appear in &lt;100 ms. The run is saved to History with a **CSV** source tag and can be downloaded or re-scored later.

### 1. Launch Guided Exercise Session (CLI)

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

### 3. Process Pre-Recorded Phone Videos

You can record exercises on your phone camera (e.g. `.mp4`, `.mov`) and run the coach on the recorded video for analysis and dataset collection:

```bash
# Process video with real-time HUD preview:
python -m src.main --video data/phone_curls.mp4

# Immediately track reps and save CSV angles:
python -m src.main --video data/phone_curls.mp4 --direct-active --auto-record

# Fast processing with no playback delay (max CPU speed):
python -m src.main --video data/phone_curls.mp4 --direct-active --auto-record --playback-speed 0
```

---

## Quantitative Evaluation & Benchmark Harness

Run the evaluation harness comparing baseline (elbow-angle-only) vs robust (multi-signal validity gate) counting:

```bash
python -m src.exercise.eval_harness
```

---

## Running Automated Tests

Run the complete test suite (228 tests covering Multi-View Posture Calibration v3 full-body profile validation, kinetic motion and scale stability tracking, walking-away rejection, Setup v5 standing axis validation, progressive guidance, wrist targets, two-layer reference architecture, sequential checkpoints, geometry, state machines, session lifecycle, recovery debouncing, adversarial motion rejection, and visual rendering):

```bash
python -m unittest discover -v -s tests
```
