# Step-by-Step Plan: Bicep Curl Form Classifier Notebook

This document provides the complete, educational, step-by-step implementation plan for building and running [`notebooks/curl_classifier.ipynb`](file:///Users/drsyed/Downloads/CPP_file/AI/gym-form-coach/notebooks/curl_classifier.ipynb) locally inside the `gym-form-coach` repository using the project `.venv`.

---

## 1. Prerequisites & Environment Setup (GUI Steps)

### Kernel Prerequisite
The project virtual environment (`.venv/bin/python`, Python 3.11.10) currently has `pandas`, `scikit-learn`, and `matplotlib` installed, but does **not** have `ipykernel` installed.

Before running Jupyter notebooks locally in Antigravity / VS Code:
1. When opening any `.ipynb` file in Antigravity, the IDE will show a prompt in the bottom right: *"IPyKernel not installed. Install ipykernel into .venv?"* -> Click **Install**.
2. Alternatively, if prompted in terminal, run once:
   ```bash
   .venv/bin/pip install ipykernel
   ```

### GUI Steps to Launch and Select Kernel in Antigravity
1. **Open File**: In the Antigravity File Explorer (left sidebar), navigate to `notebooks/` and double-click `curl_classifier.ipynb` (or create it via `File > New File > Jupyter Notebook`).
2. **Select Kernel**: Look at the top right of the notebook editor window. Click on the kernel button (it will display **"Select Kernel"** or a default Python version).
3. **Choose Python Environment**: In the dropdown menu that appears at the top:
   - Click **"Python Environments..."**
   - Select the project's virtual environment: **`.venv (Python 3.11.10)`** located at `/Users/drsyed/Downloads/CPP_file/AI/gym-form-coach/.venv/bin/python`.
4. **Verify**: The top right indicator will now show `.venv (Python 3.11.10)`. All cells will execute in your local activated project environment.

---

## 2. Key Architectural Decisions (Pre-Decided)

1. **Dataset Consolidation**: Merge 4 extraction CSVs (`proper_curls`, `elbow_faulty`, `faulty_torso_hip`, `spine_shoulder_recovered`) without modifying source files. Relabel `unlabeled` to `good` only in the merged in-memory DataFrame.
2. **Data Cleaning**: Filter out the 6 `ABORTED_RETURNED_TO_REST` rows (corrupted by tracking gaps). Keep all `recovered_occlusion` rows.
3. **Feature Selection**: Drop administrative and ground-truth metadata columns (`quality_status`, `quality`, `quality_faults`, `discard_reason`, `source_video`, `session_id`, `rep_number`, `start_frame`, `end_frame`, `start_time_sec`, `end_time_sec`). Also explicitly drop `exercise` and `arm_variation` — both are **constant across every row** (`'bicep_curl'` and `'supinated'` respectively); retaining them would be dead weight and could confuse feature importance analysis. Keep kinematic duration and frame metrics (`duration_sec`, `rep_frames_count`) and all 19 biomechanical angle and deviation metrics.
4. **Leakage-Free Grouped Split**: Left and right arms from the same physical repetition must never be split across train and test folds. Group them using **interval-overlap pairing**: within each `source_video`, a left rep and a right rep are considered the same physical repetition if their time intervals overlap — i.e., `left.start ≤ right.end AND right.start ≤ left.end`. Each pair gets a unique `group_id`; unmatched reps get a singleton `group_id`.
5. **Validation Strategy**: Use 5-fold Stratified Group K-Fold Cross-Validation on the training set, holding out a 20% test set touched strictly once at the end.
6. **Models**: 
   - Majority-Class Baseline (`DummyClassifier`)
   - Multinomial Logistic Regression (with `StandardScaler` inside a scikit-learn `Pipeline`, `class_weight='balanced'`)
   - Decision Tree Classifier (`class_weight='balanced'`, tuned max depth)
7. **Metrics**: Primary metric is **Macro-F1**, accompanied by per-class Precision/Recall and confusion matrices.
8. **Real-World Limitation**: Explicitly document that because each form flaw comes from a single video recording, within-video splits only prove intra-session consistency, not cross-subject invariance.

---

## 3. Detailed Step-by-Step Notebook Execution Plan

The notebook is structured into clear, sequential stages. Every code cell is paired with an educational markdown cell explaining the underlying machine learning concepts.

```mermaid
flowchart TD
    A["Cell 1-2: Environment & Data Loading"] --> B["Cell 3-4: Filtering & Label Relabeling"]
    B --> C["Cell 5-6: Temporal Rep Pairing (group_id)"]
    C --> D["Cell 7-8: Leakage Verification & Feature Matrix"]
    D --> E["Cell 9-10: Stratified Group Train/Test Split"]
    E --> F["Cell 11-12: 5-Fold Stratified Group CV on Train"]
    F --> G["Cell 13-14: Model Training (LogReg & Decision Tree)"]
    G --> H["Cell 15-16: Held-Out Test Evaluation & Metrics"]
    H --> I["Cell 17-18: Confusion Matrices & Feature Importance"]
    I --> J["Cell 19: Limitations & Takeaways"]
```

---

### Step 1: Environment Imports & Setup
* **Cell 1 [Code]**: Import standard libraries (`pandas`, `numpy`, `matplotlib.pyplot`, `seaborn`) and scikit-learn modules (`Pipeline`, `StandardScaler`, `LogisticRegression`, `DecisionTreeClassifier`, `DummyClassifier`, `StratifiedGroupKFold`, `cross_val_score`, `classification_report`, `confusion_matrix`, `ConfusionMatrixDisplay`).
* **Cell 2 [Markdown - ML Concept: Reproducibility & Pipeline Encapsulation]**:
  > *Machine Learning Concept*: Random seeds (`random_state=42`) ensure deterministic data splitting and model initialization so that performance differences reflect true algorithmic variance rather than random splits. We import `Pipeline` to enforce strict encapsulation, ensuring preprocessing steps like scaling are fit strictly on training splits.

---

### Step 2: Ingest & Inspect the Four Datasets
* **Cell 3 [Code]**: Load the 4 CSV files into separate DataFrames, display their row counts, and concatenate them with `pd.concat(ignore_index=True)`.
* **Cell 4 [Markdown - ML Concept: Multi-Source Data Harmonization]**:
  > *Machine Learning Concept*: In real-world data pipelines, training datasets frequently arrive from disjoint recording sessions. Ingesting them into a single memory structure requires verifying schema alignment (e.g. handling missing columns like `discard_reason` in earlier export iterations) without modifying the raw source files on disk.

---

### Step 3: Relabeling & Anomaly Filtering
* **Cell 5 [Code]**: Relabel `video_label == "unlabeled"` to `"good"`. Inspect `discard_reason` value counts, filter out rows where `discard_reason == "ABORTED_RETURNED_TO_REST"`, and confirm final row count is 367.
* **Cell 6 [Markdown - ML Concept: Data Cleaning vs. Data Loss]**:
  > *Machine Learning Concept*: Not all recorded samples provide valid signal. The 6 aborted reps suffered severe tracking dropouts mid-excursion, leaving corrupted partial kinematics. Dropping them removes pure measurement noise, whereas retaining `recovered_occlusion` preserves genuine reps whose motion was completed.

---

### Step 4: Physical Rep Pairing (`group_id`)
* **Cell 7 [Code]**: Implement **interval-overlap pairing**: for each `source_video`, iterate over all left reps and right reps. Two reps are considered the same physical repetition if their `[start_time_sec, end_time_sec]` windows overlap — formally: `left.start_time_sec ≤ right.end_time_sec AND right.start_time_sec ≤ left.end_time_sec`. Use greedy matching (pair each left rep with its first overlapping right rep; mark both as used). Assign a unique `group_id` (e.g. `proper_curls_pair_1`) to each matched pair; assign a distinct singleton `group_id` (e.g. `proper_curls_single_L11`) to unmatched reps. Display group count, pair count, singleton count, and group size distribution.

  > **Why interval-overlap instead of a start-time threshold?** Analysis of the 29 singletons produced by the 0.8s threshold revealed that 14 of them have nearest-opposite-arm gaps of 0.88–1.07s — just outside the cutoff — yet every one of those reps has a confirmed interval overlap with its partner. The start-time gap varies with filming cadence (alternating vs. simultaneous arm pacing) and is therefore an unreliable proxy. Interval overlap is a semantically correct, parameter-free criterion: if the two reps were physically happening at the same time in the video, they should share a group. The 4 `spine_shoulder` reps with 5–7s gaps (aborted reps, no real partner) correctly remain singletons under this strategy too.
* **Cell 8 [Markdown - ML Concept: Group Leakage & Pseudo-Replication]**:
  > *Machine Learning Concept*: When two records describe the same physical event (e.g., left and right arms during simultaneous curling), placing one in the training set and the other in the test set causes **group leakage** (pseudo-replication). The model would appear artificially accurate by memorizing the subject's exact posture in that specific second.

---

### Step 5: Leakage Verification Protocol
* **Cell 9 [Code]**: Assert that no group contains more than 1 left and 1 right row. Compute pairwise group boundaries and print a verification report proving zero cross-arm ID collision.
* **Cell 10 [Markdown - ML Concept: Unit Testing in Data Science]**:
  > *Machine Learning Concept*: Machine learning models rarely throw syntax errors when fed leaked data; they simply overfit silently. Explicit unit assertions validating group integrity act as guardrails against optimistic validation bias before any model is trained.

---

### Step 6: Feature Matrix Definition & Target Encoding
* **Cell 11 [Code]**: Drop the following columns before constructing $X$:
  - **Administrative/metadata**: `quality_status`, `quality`, `quality_faults`, `discard_reason`, `source_video`, `session_id`, `rep_number`, `start_frame`, `end_frame`, `start_time_sec`, `end_time_sec`, `group_id`, `video_label`
  - **Constant-value columns** (explicitly named, not silently absent): `exercise` (all rows = `'bicep_curl'`) and `arm_variation` (all rows = `'supinated'`). These carry zero variance and therefore zero predictive signal; including them would inflate feature counts and clutter feature importance plots without benefit.

  Encode `arm` as binary `0`/`1` (left=0, right=1). Define feature matrix $X$, target vector $y$ (from `video_label`), and group array $groups$ (from `group_id`). Print `X.shape`, the complete feature list, and assert that neither `exercise` nor `arm_variation` appears in `X.columns`.
* **Cell 12 [Markdown - ML Concept: Target Leakage & Feature Selection]**:
  > *Machine Learning Concept*: Dropping rule-based heuristic outputs (`quality_status`, `quality_faults`) is mandatory to prevent **target leakage**—features that directly encode or leak the answer. The classifier must learn exclusively from raw kinematic signals (joint angles, limb deviations, velocities, duration).

---

### Step 7: Class Distribution & Majority Baseline
* **Cell 13 [Code]**: Plot class distribution bar chart. Instantiate and evaluate `DummyClassifier(strategy="most_frequent")` using cross-validation to establish the baseline macro-F1 and accuracy.
* **Cell 14 [Markdown - ML Concept: Class Imbalance & Baseline Heuristics]**:
  > *Machine Learning Concept*: The dataset is unbalanced: `good` comprises ~54.5% of samples, while `elbow`, `hip_swing`, and `spine_shoulder` comprise ~14–16% each. A trivial model predicting `good` 100% of the time achieves ~54% accuracy but a **Macro-F1 of ~0.18**. Macro-F1 averages performance equally across classes, exposing naive majority guessing.

---

### Step 8: Stratified Group Train/Test Split
* **Cell 15 [Code]**: Use `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` to carve out a clean 20% held-out test set ($X_{test}, y_{test}$) and 80% train set ($X_{train}, y_{train}$). Verify that `set(groups_train) & set(groups_test) == set()`.
* **Cell 16 [Markdown - ML Concept: The Golden Rule of Test Sets]**:
  > *Machine Learning Concept*: The test set must be placed in a "vault" and touched strictly once at the end. Stratified group splitting ensures both that class proportions remain uniform across splits and that all observations belonging to the same physical repetition stay together.

---

### Step 9: 5-Fold Stratified Group Cross-Validation on Training Split
* **Cell 17 [Code]**: Define the 5-fold CV strategy on $(X_{train}, y_{train})$. Evaluate Logistic Regression Pipeline (`StandardScaler` + `LogisticRegression(class_weight='balanced')`) and Decision Tree (`DecisionTreeClassifier(class_weight='balanced')`). Print mean and std Macro-F1 scores across folds.
* **Cell 18 [Markdown - ML Concept: Preprocessing Leakage & Cross-Validation]**:
  > *Machine Learning Concept*: Feature scalers (mean and variance) must be calculated *only* on the training folds. If you scale the entire dataset before splitting, information from validation folds bleeds into training. Using scikit-learn `Pipeline` guarantees scaling is computed strictly fold-by-fold.

---

### Step 10: Model Training & Hyperparameter Inspection
* **Cell 19 [Code]**: Fit both models on the full $X_{train}$. Compare Decision Tree with depth tuning (`max_depth=3`, `max_depth=5`) vs. L2-regularized Multinomial Logistic Regression (`C=1.0`).
* **Cell 20 [Markdown - ML Concept: Linear Models vs. Tree Inductive Bias]**:
  > *Machine Learning Concept*: Multinomial Logistic Regression finds optimal linear decision hyperplanes using log-odds, requiring feature standardization. Decision Trees use axis-aligned orthogonal cuts, are scale-invariant, and naturally handle non-linear interactions, but risk overfitting without depth constraints. Both use `class_weight='balanced'` to inversely scale loss penalties by class frequency.

---

### Step 11: Held-Out Test Evaluation & Classification Reports
* **Cell 21 [Code]**: Generate predictions on $X_{test}$ for both models and the baseline. Display `classification_report` showing per-class precision, recall, and F1-scores alongside overall Macro-F1 and accuracy.
* **Cell 22 [Markdown - ML Concept: Precision, Recall, and the Macro-F1 Objective]**:
  > *Machine Learning Concept*: In exercise coaching, high recall ensures dangerous form flaws (like excessive lumbar sway or spinal twist) are not missed, while high precision prevents irritating false alarms. Macro-F1 equally weights small flaw classes with the large `good` class.

---

### Step 12: Confusion Matrix Visualization
* **Cell 23 [Code]**: Plot side-by-side normalized confusion matrices for Logistic Regression and Decision Tree using `ConfusionMatrixDisplay`.
* **Cell 24 [Markdown - ML Concept: Error Analysis & Misclassification Patterns]**:
  > *Machine Learning Concept*: Confusion matrices reveal *where* models make mistakes. For instance, distinguishing `hip_swing` from `spine_shoulder` depends heavily on whether torso sway is isolated to sagittal pitch vs. lateral shoulder tilt.

---

### Step 13: Feature Importance Analysis
* **Cell 25 [Code]**: Extract and bar-plot top feature importances from the Decision Tree (`feature_importances_`) and top positive/negative coefficients per class from Logistic Regression (`coef_`).
* **Cell 26 [Markdown - ML Concept: Model Interpretability & Biomechanical Validation]**:
  > *Machine Learning Concept*: Inspecting feature weights validates whether the model learned genuine biomechanical rules (e.g. `max_torso_dev` driving `hip_swing`, `max_shoulder_tilt` driving `spine_shoulder`, `max_wrist_lateral_dev` driving `elbow`) or exploited spurious artifacts.

---

### Step 14: Final Summary & Critical Limitations
* **Cell 27 [Markdown - ML Concept: Out-of-Distribution Generalization & Confounding]**:
  > *Machine Learning Concept & Project Limitation*:
  > - **The Single-Video Confounder**: Each form category in this initial dataset is represented by a single video session. Although group splitting prevents intra-rep leakage, a within-video split cannot prove the model is invariant to subject body geometry, clothing, lighting, or camera placement.
  > - **The Real-World Test**: A truly robust model requires evaluating on an entirely separate recording session (unseen subject or separate test set video). This limitation is standard in early-stage ML prototypes and must be documented prominently in academic and engineering reports.

---

## 4. Verification Checklist Before Execution

- [x] All 4 source CSV paths verified and read-only.
- [x] `df.dtypes` and columns confirmed.
- [x] Unlabeled rows mapped to `good` in memory only.
- [x] 6 corrupted `ABORTED_RETURNED_TO_REST` rows dropped; 11 `recovered_occlusion` rows preserved.
- [x] Exact 367-sample dataset size confirmed.
- [x] Group pairing algorithm updated to **interval-overlap** strategy; verified: **176 pairs + 15 singletons = 191 groups** (vs. 169 pairs + 29 singletons = 198 groups under 0.8s threshold). Zero-collision guarantee confirmed.
- [x] Zero-leakage verification test defined.
- [x] GUI instructions for kernel selection provided.
