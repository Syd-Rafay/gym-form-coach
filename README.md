# Gym Form Coach - Computer Vision & Squat Angle Observation Pipeline

Gym Form Coach Final Year Project (FYP).

The project implements a modular computer vision pipeline:
**Webcam Capture (OpenCV) → MediaPipe Pose Estimation → Standardized Landmark Representation → Geometry & Joint-Angle Extraction → Live Observation HUD & CSV Data Collection**

---

## Features

### Milestone 1: Computer Vision Prototype
- **Decoupled Camera Capture**: Robust webcam frame acquisition with automatic cleanup and device error handling.
- **MediaPipe Pose Integration**: Lightweight real-time 33-point body landmark extraction.
- **Internal Landmark Representation**: Isolates domain code from raw MediaPipe data structures (`Landmark`, `PoseResult`).
- **Minimal HUD & Skeleton Visualizer**: Real-time skeletal overlay, smoothed FPS counter, and human detection status indicator.
- **Clean Resource Lifecycle**: Graceful shutdown on user quit command (`q` / `ESC`) or window closure.

### Milestone 2: Landmark Geometry & Joint-Angle Extraction
- **Pure 2D Geometry Engine**: Mathematically correct, numerically safe calculation of 2D interior angles between three points ($A, B, C$) with vertex at $B$.
- **Robust Edge Case Handling**: Safe handling of coincident points, zero-length vectors, missing landmarks, and low-visibility points (returns `None` without crashing).
- **Vertical Orientation Calculation**: Computes segment inclination angles relative to vertical reference vectors (e.g. torso inclination).
- **Domain Decoupling**: Geometry functions operate purely on normalized 2D coordinates and internal `Landmark`/`PoseResult` containers with **zero MediaPipe dependency**.
- **Standardized Angle Helpers**: `get_knee_angle`, `get_hip_angle`, `get_torso_angle`.

### Milestone 3A: Live Angle Observation & Data Collection (Squats & Upper-Body Curls)
- **Real-Time Diagnostic HUD**: Displays live calculated values for:
  - **Left / Right Knee Angle** (Hip $\to$ Knee $\to$ Ankle)
  - **Left / Right Hip Angle** (Shoulder $\to$ Hip $\to$ Knee)
  - **Torso Angle** (Hip $\to$ Shoulder vs Vertical)
  - **Left / Right Elbow Angle** (Shoulder $\to$ Elbow $\to$ Wrist) for upper-body movement experiments (e.g. bicep curls)
- **Safe Fallback**: Displays `"N/A"` gracefully whenever landmarks are occluded or below the confidence threshold.
- **Interactive CSV Recording**: Toggleable recording of angle time-series to CSV files via keypress (`r`) or CLI flags.
- **Visual Recording Status**: Live `[● REC]` indicator displayed on feed when recording.

> **Note**: Exercise state machines (descending/ascending phases), rep counting, and form correction feedback will be implemented in subsequent milestones.

---

## Coordinate System & Joint Angle Representation

- **Coordinate Space**: Normalized $[0.0, 1.0]$ coordinate space independent of screen resolution ($X$ extends rightward $[0, 1]$, $Y$ extends downward $[0, 1]$).
- **Interior Angle $\angle ABC$**: Formed by vectors $\vec{BA}$ and $\vec{BC}$ with vertex at $B$:
  $$\theta = \arccos\left(\text{clamp}\left(\frac{\vec{BA} \cdot \vec{BC}}{\|\vec{BA}\| \|\vec{BC}\|}, -1.0, 1.0\right)\right) \times \frac{180^\circ}{\pi}$$
  Values range from $0.0^\circ$ (completely flexed / folded) to $180.0^\circ$ (straight line).
- **Landmark Indices Used**:
  - **Left Knee**: Left Hip (`23`) $\to$ Left Knee (`25`) $\to$ Left Ankle (`27`)
  - **Right Knee**: Right Hip (`24`) $\to$ Right Knee (`26`) $\to$ Right Ankle (`28`)
  - **Left Hip**: Left Shoulder (`11`) $\to$ Left Hip (`23`) $\to$ Left Knee (`25`)
  - **Right Hip**: Right Shoulder (`12`) $\to$ Right Hip (`24`) $\to$ Right Knee (`26`)
  - **Torso**: Hip $\to$ Shoulder vector relative to upward vertical $(0.0, -1.0)$
  - **Left Elbow**: Left Shoulder (`11`) $\to$ Left Elbow (`13`) $\to$ Left Wrist (`15`)
  - **Right Elbow**: Right Shoulder (`12`) $\to$ Right Elbow (`14`) $\to$ Right Wrist (`16`)

---

## Requirements

- **Python Version**: Python 3.10 or Python 3.11 (tested on 3.11)
- **Core Dependencies**:
  - `opencv-python>=4.8.0`
  - `mediapipe>=0.10.0`
  - `numpy>=1.24.0`

---

## Project Structure

```
gym-form-coach/
├── src/
│   ├── camera/
│   │   ├── __init__.py
│   │   └── camera.py          # OpenCV webcam handling & lifecycle
│   ├── pose/
│   │   ├── __init__.py
│   │   ├── landmarks.py       # Custom landmark & connection representations
│   │   └── estimator.py       # MediaPipe Pose detection wrapper
│   ├── geometry/
│   │   ├── __init__.py
│   │   ├── angle.py           # Pure 2D angle math & edge case handling
│   │   ├── joint_angles.py    # Joint angle extraction helpers (knee, hip, torso)
│   │   └── metrics.py         # SquatObservationMetrics & extraction
│   ├── recording/
│   │   ├── __init__.py
│   │   └── recorder.py        # CSV angle recorder with start/stop/toggle support
│   ├── visualization/
│   │   ├── __init__.py
│   │   └── visualizer.py      # Skeleton, HUD, angle diagnostic overlay, [REC] indicator
│   ├── __init__.py
│   └── main.py                # Pipeline orchestrator & CLI entrypoint
├── tests/
│   ├── test_camera.py         # Camera capture unit tests
│   ├── test_pose.py           # Pose estimator & landmark unit tests
│   ├── test_geometry.py       # 2D angle math & joint angle extraction unit tests
│   ├── test_metrics.py        # SquatObservationMetrics extraction unit tests
│   ├── test_recorder.py       # AngleRecorder CSV unit tests
│   ├── test_visualization.py  # Visualizer unit tests
│   └── test_pipeline.py       # End-to-end data pipeline integration tests
├── data/                      # Output directory for recorded CSV angle datasets
├── requirements.txt           # Minimal dependencies
├── README.md                  # Documentation
├── .gitignore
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

### 1. Live Angle Observation Mode

Launch the live webcam observation prototype:

```bash
python -m src.main
```

### 2. Live Observation with Auto-Recording

Start the application with CSV recording active immediately:

```bash
python -m src.main --auto-record
```

Or specify a custom CSV output file:

```bash
python -m src.main --record-csv data/my_squat_session.csv --auto-record
```

### Optional Command-Line Arguments

```bash
python -m src.main --help

Options:
  --camera-id CAMERA_ID
                        Webcam device index (default: 0)
  --width WIDTH         Capture frame width (default: 1280)
  --height HEIGHT       Capture frame height (default: 720)
  --min-detection-confidence MIN_DETECTION_CONFIDENCE
                        Minimum confidence for pose detection (default: 0.5)
  --min-tracking-confidence MIN_TRACKING_CONFIDENCE
                        Minimum confidence for pose tracking (default: 0.5)
  --record-csv RECORD_CSV
                        Optional custom CSV output path for recorded joint angles
  --auto-record         Automatically begin CSV recording upon application start
```

---

## Controls

| Key / Action | Description |
|---|---|
| `r` | Toggle CSV recording on / off (saves to `data/squat_angles_YYYYMMDD_HHMMSS.csv`) |
| `q` | Quit application and finalize recordings |
| `ESC` | Quit application and finalize recordings |
| Window Close (`X`) | Exit application cleanly |

---

## Recorded CSV Format

When recording is active, row data is written to a CSV file structured as follows:

| timestamp_sec | frame_index | left_knee | right_knee | left_hip | right_hip | torso | left_elbow | right_elbow |
|---|---|---|---|---|---|---|---|---|
| 0.033 | 1 | 175.20 | 174.80 | 170.10 | 169.50 | 5.40 | 170.50 | 168.20 |
| 0.067 | 2 | 160.10 | 158.90 | 155.30 | 154.20 | 12.80 | 120.40 | 118.90 |
| 0.100 | 3 | 92.40 | 91.80 | 100.20 | 99.60 | 25.10 | 45.30 | 44.80 |

---

## Running Tests

Run the full automated test suite:

```bash
python -m unittest discover -s tests
```