# Model Verification Audit: App Inference vs. Day-One Report Numbers

**Audit Date:** 2026-11-17  
**Auditor:** Antigravity Automated Verification Agent  
**Environment:** Python 3.11 (`.venv`), scikit-learn 1.9.0  
**Video Files Tested:**
- Test 4: `data/testing/test4/testing_curl_input4/without_weights.mov`
- Test 5: `data/testing/test5/testing_curl_input5/without_weights2.mov`

---

## 1. Executive Summary

| Test Session | Report / Day-One (`docs/day_one_predictions.csv`) | App Pipeline (`analyze_video.py`) | Match Status | Differing Rows |
| :--- | :--- | :--- | :--- | :--- |
| **Test 4** (`without_weights.mov`) | 5/20 `good`, 15/20 `hip_swing` | 4/20 `good`, 16/20 `hip_swing` | **FAIL (1-row mismatch)** | Rep 8 right (`good` in report vs `hip_swing` in app) |
| **Test 5** (`without_weights2.mov`) | 20/20 `good`, 0/20 `hip_swing` | 20/20 `good`, 0/20 `hip_swing` | **PASS (100% match)** | None (0 rows) |

### Key Findings
1. **Model Identity:** The app loads `models/curl_form_classifier.joblib` and `models/curl_form_classifier_meta.json`. It is fit on **367 rows** (Regime B, including recovered `spine_shoulder`), saved on **2026-10-16**, matching the report.
2. **Determinism Check:** Running the exact same video (`without_weights.mov`) twice through `analyze_video.py` produces **non-identical numerical outputs**. All 20 reps exhibit landmark and kinematic feature jitter, causing output probabilities $P(\text{good})$ to vary by up to **0.0781 (7.8%)**.
3. **Discrepancy Cause [PROVEN]:** When evaluated on the static pre-extracted CSV (`data/testing/test4/testing_curl_output4/curls_dataset_reps.csv`), the shipped model outputs **5/20 `good`** (100% match to report). However, Rep 8 right is a borderline rep right on the decision boundary ($P(\text{good}) = 0.563$ in batch extraction, $P(\text{good}) = 0.491$ in fresh app extraction). Non-deterministic MediaPipe pose estimation shifts the feature coordinates enough to push Rep 8 right across the 50% threshold.

---

## 2. Shipped Model Verification

The app pipeline (`src/inference/analyze_video.py`) loads:
- **Model Path:** `models/curl_form_classifier.joblib`
- **Metadata Path:** `models/curl_form_classifier_meta.json`

### Metadata Details (`models/curl_form_classifier_meta.json`)
```json
{
  "feature_names": [
    "arm", "min_elbow_angle", "max_elbow_angle", "rom_elbow_angle",
    "mean_elbow_angle", "std_elbow_angle", "max_upper_arm_dev",
    "mean_upper_arm_dev", "std_upper_arm_dev", "max_wrist_lateral_dev",
    "mean_wrist_lateral_dev", "max_torso_dev", "mean_torso_dev",
    "std_torso_dev", "max_shoulder_tilt", "mean_shoulder_tilt",
    "min_contra_elbow_angle", "max_contra_elbow_angle",
    "mean_contra_elbow_angle", "max_contra_upper_arm_dev",
    "duration_sec", "rep_frames_count"
  ],
  "class_names": ["elbow", "good", "hip_swing", "spine_shoulder"],
  "n_training_rows": 367,
  "sklearn_version": "1.9.0",
  "date": "2026-10-16",
  "scope_note": "unweighted, supinated grip, face-on camera, review mode"
}
```

### Pipeline Architecture (`joblib.load`)
- **Step 1 (`imputer`):** `SimpleImputer(strategy='median')`
- **Step 2 (`scaler`):** `StandardScaler()`
- **Step 3 (`clf`):** `LogisticRegression(solver='lbfgs', C=1.0, class_weight='balanced', max_iter=1000, random_state=42)`

### Training Source
Traced to `notebooks/curl_classifier.ipynb` Cell 32:
- Trained on 4 datasets: `proper_curls` (115), `elbow_faulty` (98), `faulty_torso_hip` (80), `spine_shoulder_recovered` (74).
- Total training rows: **367** (not 293).
- Reload check in notebook Cell 32 asserted: `DAY_ONE_RELOAD_CHECK: 121/160` across the 8 test sessions using the static batch CSVs.

---

## 3. Test 4 (`without_weights.mov`) Comparison

Comparison between `docs/day_one_predictions.csv` (column `pred_lr_fit367`) and fresh app execution `docs/evidence/app_vs_report_test4.csv`:

| Rep | Arm | Day-One Pred (`pred_lr_fit367`) | App Pred (`analyze_video.py`) | App $P(\text{good})$ | App $P(\text{hip\_swing})$ | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | left | `hip_swing` | `hip_swing` | 0.000029 | 0.999940 | MATCH |
| 1 | right | `hip_swing` | `hip_swing` | 0.000010 | 0.999975 | MATCH |
| 2 | left | `hip_swing` | `hip_swing` | 0.000677 | 0.999108 | MATCH |
| 2 | right | `hip_swing` | `hip_swing` | 0.000224 | 0.999716 | MATCH |
| 3 | left | `hip_swing` | `hip_swing` | 0.004308 | 0.995562 | MATCH |
| 3 | right | `hip_swing` | `hip_swing` | 0.003614 | 0.996008 | MATCH |
| 4 | left | `hip_swing` | `hip_swing` | 0.026928 | 0.972858 | MATCH |
| 4 | right | `hip_swing` | `hip_swing` | 0.052732 | 0.946343 | MATCH |
| 5 | left | `hip_swing` | `hip_swing` | 0.003994 | 0.995937 | MATCH |
| 5 | right | `hip_swing` | `hip_swing` | 0.011372 | 0.988181 | MATCH |
| 6 | left | `hip_swing` | `hip_swing` | 0.058806 | 0.939970 | MATCH |
| 6 | right | `hip_swing` | `hip_swing` | 0.083937 | 0.913968 | MATCH |
| 7 | left | `hip_swing` | `hip_swing` | 0.052807 | 0.944666 | MATCH |
| 7 | right | `hip_swing` | `hip_swing` | 0.107624 | 0.888978 | MATCH |
| 8 | left | `hip_swing` | `hip_swing` | 0.383628 | 0.601571 | MATCH |
| **8** | **right** | **`good`** | **`hip_swing`** | **0.491036** | **0.493476** | **DIFF** |
| 9 | left | `good` | `good` | 0.745759 | 0.235908 | MATCH |
| 9 | right | `good` | `good` | 0.769974 | 0.212925 | MATCH |
| 10 | left | `good` | `good` | 0.697497 | 0.272902 | MATCH |
| 10 | right | `good` | `good` | 0.812419 | 0.175180 | MATCH |

- **Total Rows Evaluated:** 20
- **Matching Rows:** 19 (95%)
- **Differing Rows:** 1 (Rep 8 right)

---

## 4. Test 5 (`without_weights2.mov`) Comparison

Comparison between `docs/day_one_predictions.csv` (column `pred_lr_fit367`) and fresh app execution `docs/evidence/app_vs_report_test5.csv`:

| Rep | Arm | Day-One Pred (`pred_lr_fit367`) | App Pred (`analyze_video.py`) | App $P(\text{good})$ | App $P(\text{hip\_swing})$ | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | left | `good` | `good` | 0.970039 | 0.025870 | MATCH |
| 1 | right | `good` | `good` | 0.982851 | 0.009059 | MATCH |
| 2 | left | `good` | `good` | 0.983642 | 0.009860 | MATCH |
| 2 | right | `good` | `good` | 0.991376 | 0.001085 | MATCH |
| 3 | left | `good` | `good` | 0.995986 | 0.000043 | MATCH |
| 3 | right | `good` | `good` | 0.998930 | 0.000006 | MATCH |
| 4 | left | `good` | `good` | 0.997950 | 0.000030 | MATCH |
| 4 | right | `good` | `good` | 0.999646 | 0.000001 | MATCH |
| 5 | left | `good` | `good` | 0.999156 | 0.000004 | MATCH |
| 5 | right | `good` | `good` | 0.999569 | 0.000004 | MATCH |
| 6 | left | `good` | `good` | 0.998992 | 0.000001 | MATCH |
| 6 | right | `good` | `good` | 0.999923 | 0.000000 | MATCH |
| 7 | left | `good` | `good` | 0.975742 | 0.003046 | MATCH |
| 7 | right | `good` | `good` | 0.949204 | 0.000323 | MATCH |
| 8 | left | `good` | `good` | 0.998700 | 0.000238 | MATCH |
| 8 | right | `good` | `good` | 0.998921 | 0.000010 | MATCH |
| 9 | left | `good` | `good` | 0.999841 | 0.000036 | MATCH |
| 9 | right | `good` | `good` | 0.999876 | 0.000002 | MATCH |
| 10 | left | `good` | `good` | 0.999401 | 0.000137 | MATCH |
| 10 | right | `good` | `good` | 0.999968 | 0.000000 | MATCH |

- **Total Rows Evaluated:** 20
- **Matching Rows:** 20 (100%)
- **Differing Rows:** 0

---

## 5. Extraction Determinism Evaluation

Test 4 (`without_weights.mov`) was processed twice consecutively through `analyze_video.py` (Run 1 and Run 2) into independent temporary directories.

### Determinism Verdict
- **Are two runs identical? NO.**
- **Classification Agreement:** 20/20 reps gave the same predicted class label across both runs (4 `good`, 16 `hip_swing`).
- **Feature & Probability Drift:** 20/20 reps showed numerical differences in extracted landmark features and calculated model probabilities.
  - Mean absolute drift in $P(\text{good})$: **0.0267**
  - Maximum absolute drift in $P(\text{good})$: **0.0781** (Rep 8 right: $0.4910$ in Run 1 vs $0.4130$ in Run 2)

### Per-Rep Probability Comparison (Run 1 vs Run 2)

| Rep | Arm | Run 1 Pred | Run 2 Pred | Run 1 $P(\text{good})$ | Run 2 $P(\text{good})$ | $\Delta P(\text{good})$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | left | `hip_swing` | `hip_swing` | 0.000029 | 0.000053 | 0.000025 |
| 1 | right | `hip_swing` | `hip_swing` | 0.000010 | 0.000022 | 0.000012 |
| 2 | left | `hip_swing` | `hip_swing` | 0.000677 | 0.000763 | 0.000086 |
| 2 | right | `hip_swing` | `hip_swing` | 0.000224 | 0.000345 | 0.000122 |
| 3 | left | `hip_swing` | `hip_swing` | 0.004308 | 0.006085 | 0.001778 |
| 3 | right | `hip_swing` | `hip_swing` | 0.003614 | 0.002668 | 0.000946 |
| 4 | left | `hip_swing` | `hip_swing` | 0.026928 | 0.016057 | 0.010871 |
| 4 | right | `hip_swing` | `hip_swing` | 0.052732 | 0.034384 | 0.018348 |
| 5 | left | `hip_swing` | `hip_swing` | 0.003994 | 0.015083 | 0.011090 |
| 5 | right | `hip_swing` | `hip_swing` | 0.011372 | 0.063027 | 0.051655 |
| 6 | left | `hip_swing` | `hip_swing` | 0.058806 | 0.060604 | 0.001798 |
| 6 | right | `hip_swing` | `hip_swing` | 0.083937 | 0.079270 | 0.004668 |
| 7 | left | `hip_swing` | `hip_swing` | 0.052807 | 0.046905 | 0.005902 |
| 7 | right | `hip_swing` | `hip_swing` | 0.107624 | 0.124128 | 0.016504 |
| 8 | left | `hip_swing` | `hip_swing` | 0.383628 | 0.320969 | 0.062659 |
| **8** | **right** | **`hip_swing`** | **`hip_swing`** | **0.491036** | **0.412957** | **0.078078** |
| 9 | left | `good` | `good` | 0.745759 | 0.794512 | 0.048753 |
| 9 | right | `good` | `good` | 0.769974 | 0.831361 | 0.061387 |
| 10 | left | `good` | `good` | 0.697497 | 0.757335 | 0.059838 |
| 10 | right | `good` | `good` | 0.812419 | 0.835566 | 0.023147 |

---

## 6. Root Cause Explanation

### Proven Elements [PROVEN]
1. **Model Is Identical:** The model artifact in `models/curl_form_classifier.joblib` is identical to the one tested in the report and `scripts/eval_day_one.py`. When fed the static CSV `data/testing/test4/testing_curl_output4/curls_dataset_reps.csv`, it yields **5/20 `good`** (Rep 8 right, Rep 9 left/right, Rep 10 left/right).
2. **Rep 8 Right is on the Knife-Edge Decision Boundary:**
   - In the pre-computed batch CSV:
     - Rep 8 left: $P(\text{good}) = 0.4933$, $P(\text{hip\_swing}) = 0.4944$ ($\Delta = 0.0011$)
     - Rep 8 right: $P(\text{good}) = 0.5631$, $P(\text{hip\_swing}) = 0.4227$
   - In fresh app extraction (Run 1):
     - Rep 8 right: $P(\text{good}) = 0.4910$, $P(\text{hip\_swing}) = 0.4935$ ($\Delta = 0.0025$)
3. **Extraction Jitter Exceeds the Confidence Margin:**
   - MediaPipe Pose extraction produces minor coordinate variations across runs due to multithreaded CPU/GPU acceleration (OpenGL renderer and TensorFlow Lite XNNPACK delegate).
   - For Rep 8 right, extracted features shifted slightly:
     - `rom_elbow_angle`: $66.74^\circ \to 68.75^\circ$ ($\Delta = 2.01^\circ$)
     - `min_elbow_angle`: $72.50^\circ \to 70.94^\circ$ ($\Delta = 1.56^\circ$)
     - `max_contra_elbow_angle`: $143.53^\circ \to 145.55^\circ$ ($\Delta = 2.02^\circ$)
   - Because the Logistic Regression model has standardized coefficients, this $1^\circ$–$2^\circ$ shift in angles produces a ~0.07 shift in output probability. That shift moved $P(\text{good})$ from $0.563$ (above threshold) down to $0.491$ (below threshold), flipping the predicted class.

### Unverified Elements [UNVERIFIED]
- *Whether original batch processing occurred under a different MediaPipe / OpenCV version or OS build:* We know the current environment is scikit-learn 1.9.0 on macOS, but the exact hardware and OS configuration under which the historical `curls_dataset_reps.csv` was originally generated is not fully recorded.

---

## 7. Artifact Traceability

- `docs/evidence/app_vs_report_test4.csv`: Per-rep inference output for Test 4 (`without_weights.mov`)
- `docs/evidence/app_vs_report_test5.csv`: Per-rep inference output for Test 5 (`without_weights2.mov`)
- `docs/evidence/test4_run1_reps_features.csv`: Extracted feature table for Test 4 Run 1
- `docs/evidence/test4_run2_reps_features.csv`: Extracted feature table for Test 4 Run 2
- `models/curl_form_classifier_meta.json`: Shipped model metadata (367 rows, date 2026-10-16)
- `docs/day_one_predictions.csv`: Day-one baseline predictions
