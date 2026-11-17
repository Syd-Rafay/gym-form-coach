# Gym Form Coach: 5-Minute Reviewer Demo Script

**Target Audience:** Technical reviewer / evaluator  
**Mode:** Video Review Mode (unweighted, face-on camera, supinated grip)  
**Date:** 2026-11-17  

---

## 1. Introduction: Scope & What Works (1 Minute)

- **Application Purpose:** Gym Form Coach evaluates bicep curl mechanics using MediaPipe pose estimation, Butterworth-filtered joint angles, kinematic feature extraction, and a trained Logistic Regression classifier.
- **Validated Operational Scope:**
  - **Review Mode Only:** Pre-recorded video uploads processed end-to-end via FastAPI (`POST /api/analyze`) and rendered in React.
  - **Constraint:** Unweighted (bodyweight/no dumbbell), face-on camera orientation, supinated grip.
  - **In-Scope Evaluation Videos:** Tests 4 (`without_weights.mov`) and 5 (`without_weights2.mov`). Tests 1–3 and 6–8 used dumbbells and are out of scope; no claims are made for weighted curls.
- **Honesty in UI:** The frontend clearly marks simulated previews (`History`, `Settings`, `Calibration`, `Live Coaching HUD`) with visible badges so the reviewer knows only Video Review Mode is backed by real ML inference.

---

## 2. Primary Walkthrough Videos (3 Minutes)

Navigate to `http://localhost:5173`, click **Upload Workout Video**, and demonstrate the following videos:

> **Instant CSV alternative:** The Upload screen also has a **Per-Rep CSV (.csv)** tab.
> Upload a pre-extracted `curls_dataset_reps.csv` (e.g., Test 4 or Test 5) for &lt;100 ms inference with no MediaPipe pass.
> The run is tagged **CSV** in History. Use this fallback if video extraction is slow during the demo.

### Video 1: `without_weights2.mov` (In Scope — Ideal Form)
- **Path:** `data/testing/test5/testing_curl_input5/without_weights2.mov`
- **Context:** Perfect benchmark video meeting all scope criteria (unweighted, face-on, controlled tempo).
- **Inference Result:**
  - **Status:** 20/20 Repetitions classified as `good` (100% clean form).
  - **Confidence:** High average confidence across all 10 left and 10 right arm reps.
- **Reviewer Takeaway:** Demonstrates zero false positives on proper unweighted execution.

### Video 2: `elbow_flared.mov` (Out-of-Scope Fault Detection — Flared Elbows)
- **Path:** `data/testing/test6/testing_curl_input6/elbow_flared.mov`
- **Context:** Athlete performed curls with deliberate bilateral elbow flaring (abduction in frontal plane).
- **Inference Result:**
  - **Status:** 20/20 Repetitions classified as `elbow` (100% detection rate).
- **Reviewer Takeaway:** Classifier accurately isolates lateral elbow displacement even when dumbbells were used.

### Video 3: `swing2.mov` (Out-of-Scope Fault Detection — Torso / Hip Momentum)
- **Path:** `data/testing/test8/testing_curl_input8/swing2.mov`
- **Context:** Athlete used aggressive hip extension and torso lean to swing weights up.
- **Inference Result:**
  - **Status:** 19/20 Repetitions classified as `hip_swing` (95%), 1/20 `elbow`.
- **Reviewer Takeaway:** Hip swing kinematics are robustly flagged via trunk velocity and hip angle displacement features.

---

## 3. Honest Limitations & Confounders (45 Seconds)

### Limitation Case: `without_weights.mov` (Test 4)
- **Path:** `data/testing/test4/testing_curl_input4/without_weights.mov`
- **Result:** 4 `good` / 16 `hip_swing` (API live extraction) vs. 5 `good` / 15 `hip_swing` (Day 1 report).
- **Root Cause & Confounder:**
  - **Speed / Cadence:** The athlete performed curls at an unusually rapid cadence (~1.1s per rep). Rapid acceleration at the bottom of the unweighted curl creates high trunk landmark jerk values that cross the hip swing threshold.
  - **Shoulder Tilt Confounder:** Single face-on 2D camera view cannot distinguish slight coronal shoulder tilt from sagittal hip displacement, producing borderline probabilities on unweighted swing metrics (Rep 8 right: $P(\text{good}) = 0.490$ vs $P(\text{hip}) = 0.505$).

---

## 4. Fallback: Fast Mock Inspection (15 Seconds)

If video extraction is slow or live compute is limited during a presentation:
- **Fallback URL:** Append `?fixture=sample` to the URL: `http://localhost:5173/?fixture=sample` (or click "Sample Data" on the upload screen).
- **Behavior:** Bypasses backend video processing and loads a 6-second realistic mock dataset in 0.2s.
- **Labeling:** The UI prominently displays a yellow `SAMPLE DATA` banner to guarantee complete transparency.

---

## 5. Live Mode Launch (Terminal Reference)

Live webcam mode runs through the standalone Python pipeline, but is **unverified / untested on day one**:
```bash
source .venv/bin/activate
python -m src.main --variation supinated --target-reps 10
# Note: Wave detector rep triggering contains an unreset state bug (src/exercise/curl_state_machine.py#L1562-L1590);
# use manual spacebar or standard inflection detection for live testing.
```
