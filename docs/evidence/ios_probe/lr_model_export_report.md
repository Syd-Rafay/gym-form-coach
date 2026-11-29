# Shipped LR JSON export and Swift-math parity

Read-only model reuse check. No video files were opened or decoded; no pose inference, training, source edits, or model edits were performed.

## Model export

- Shipped model: [`models/curl_form_classifier.joblib`](../../../models/curl_form_classifier.joblib)
- SHA-256: `fdeb6c5ef0d138db5c6d3474ac9f5c2a4d247519f6fcb161146d059fffc627a4`
- Full executable export (ordered pipeline, parameters, fitted preprocessing arrays, coefficient/intercept arrays, feature order, class order, and formula): [`lr_model_export.json`](./lr_model_export.json)
- Pipeline order: `imputer → scaler → clf`.
- Ordered features: `arm`, `min_elbow_angle`, `max_elbow_angle`, `rom_elbow_angle`, `mean_elbow_angle`, `std_elbow_angle`, `max_upper_arm_dev`, `mean_upper_arm_dev`, `std_upper_arm_dev`, `max_wrist_lateral_dev`, `mean_wrist_lateral_dev`, `max_torso_dev`, `mean_torso_dev`, `std_torso_dev`, `max_shoulder_tilt`, `mean_shoulder_tilt`, `min_contra_elbow_angle`, `max_contra_elbow_angle`, `mean_contra_elbow_angle`, `max_contra_upper_arm_dev`, `duration_sec`, `rep_frames_count`.
- Class order: `elbow`, `good`, `hip_swing`, `spine_shoulder`.
- Fitted preprocessing: `SimpleImputer(strategy="median")` using the 22 exported `statistics_` values, then `StandardScaler(with_mean=true, with_std=true)` using exported `mean_`, `var_`, `scale_`, and `n_samples_seen_`.
- Classifier: multiclass `LogisticRegression` with exported `coef_`, `intercept_`, classes and fitted iteration count. All constructor parameters are in the JSON.
- Probability formula as used by sklearn multiclass `predict_proba`: `z_k = b_k + Σ_j w[k,j] * ((imputed_x[j] - μ[j]) / scale[j])`; `P_k = exp(z_k - max(z)) / Σ_c exp(z_c - max(z))`; return classes in `classes_` order. This matches the installed sklearn `LogisticRegression.predict_proba` multiclass branch, which calls `softmax(decision_function(X))`.

## Pure-Python math comparison

- [`check_lr_json_math.py`](../../../scripts/ios_probe/check_lr_json_math.py) evaluates imputation, scaling, linear scores and stable softmax using Python standard-library `math` only; no sklearn or numpy imports.
- Direct shipped-model sklearn references were generated for every row in 20 saved feature CSVs. The checker compared **735/735 classes**; class mismatches: 0.
- Largest absolute probability difference over all class probabilities and rows: **4.4408920985006262e-16**.
- Per-row results: [`lr_math_check.csv`](./lr_math_check.csv); sklearn reference probabilities: [`lr_sklearn_reference.csv`](./lr_sklearn_reference.csv); machine-readable summary: [`lr_math_check_summary.json`](./lr_math_check_summary.json).

### Saved feature CSV inventory

| Path | Rows |
|---|---:|
| `data/elbow_faulty_output/curls_dataset_reps.csv` | 60 |
| `data/faulty_torso_hip_output/curls_dataset_reps.csv` | 57 |
| `data/proper_curls_output/curls_dataset_reps.csv` | 200 |
| `data/spine_shoulder_output/curls_dataset_reps.csv` | 40 |
| `data/spine_shoulder_output_new/curls_dataset_reps.csv` | 54 |
| `data/spine_shoulder_output_recovered/curls_dataset_reps.csv` | 56 |
| `data/testing/test1/testing_curl_output/curls_dataset_reps.csv` | 20 |
| `data/testing/test2/testing_curl_output2/curls_dataset_reps.csv` | 20 |
| `data/testing/test3/testing_curl_output3/curls_dataset_reps.csv` | 20 |
| `data/testing/test4/testing_curl_output4/curls_dataset_reps.csv` | 20 |
| `data/testing/test5/testing_curl_output5/curls_dataset_reps.csv` | 20 |
| `data/testing/test6/testing_curl_output6/curls_dataset_reps.csv` | 20 |
| `data/testing/test7/testing_curl_output7/curls_dataset_reps.csv` | 20 |
| `data/testing/test7/testing_curl_output8/curls_dataset_reps.csv` | 20 |
| `data/trial_output/curls_dataset_reps.csv` | 20 |
| `docs/evidence/ios_probe/approved_tasks_only_20261129/proper_curls/new_rep_features.csv` | 8 |
| `docs/evidence/ios_probe/approved_tasks_only_20261129/swing1/new_rep_features.csv` | 20 |
| `docs/evidence/test4_run1_reps_features.csv` | 20 |
| `docs/evidence/test4_run2_reps_features.csv` | 20 |
| `docs/evidence/test5_run1_reps_features.csv` | 20 |

The inventory scans `data/` and `docs/evidence/` for CSV headers containing the complete 22-feature vector; every such row was evaluated, including rows that normal inference may filter as aborted. Feature column order is the metadata order recorded above.

## swing1 documented label and predictions

> Test 7 | `swing1.mov` | `hip_swing` (low torso, arm momentum)

Source: [`docs/instructor_report.md`](../../instructor_report.md), section 5.1, Test 7 row (the document describes this as the **intended condition**; it is not an independent ground-truth relabeling).

- Existing/old features: **3/20 correct** against the documented intended label `hip_swing`.
- Tasks/new features: **5/20 correct** against the same documented intended label.
- Full paired rows and all class probabilities: [`lr_swing1_comparison.csv`](./lr_swing1_comparison.csv).

| Rep | Arm | True label | Old class (probability) | New class (probability) |
|---:|---|---|---|---|
| 7 | right | `hip_swing` | `elbow` (0.366387) | `hip_swing` (0.313462) |
| 8 | right | `hip_swing` | `spine_shoulder` (0.615954) | `hip_swing` (0.446128) |
| 9 | right | `hip_swing` | `spine_shoulder` (0.451969) | `elbow` (0.692874) |

Detailed probability vectors for each class on the disagreeing reps:

- Rep 7 (right), true label `hip_swing`:
  - old: predicted `elbow`; elbow=0.366387450, good=0.335780878, hip_swing=0.238347579, spine_shoulder=0.059484093.
  - new: predicted `hip_swing`; elbow=0.309955628, good=0.200202391, hip_swing=0.313461945, spine_shoulder=0.176380036.
- Rep 8 (right), true label `hip_swing`:
  - old: predicted `spine_shoulder`; elbow=0.134945621, good=0.084083039, hip_swing=0.165017611, spine_shoulder=0.615953729.
  - new: predicted `hip_swing`; elbow=0.147245684, good=0.019155650, hip_swing=0.446127827, spine_shoulder=0.387470840.
- Rep 9 (right), true label `hip_swing`:
  - old: predicted `spine_shoulder`; elbow=0.363018842, good=0.083303437, hip_swing=0.101708437, spine_shoulder=0.451969285.
  - new: predicted `elbow`; elbow=0.692873642, good=0.092680753, hip_swing=0.149468575, spine_shoulder=0.064977030.

## MediaPipe iOS package requirements

Latest release observed: `google-ai-edge/mediapipe` tag `v1.2.3` (latest release endpoint: https://github.com/google-ai-edge/mediapipe/releases/latest).
Official [`Package.swift` at v1.2.3](https://github.com/google-ai-edge/mediapipe/blob/v1.2.3/Package.swift):

> `// swift-tools-version: 5.8`
> `.iOS(.v15)`

Xcode 15.2 with Swift 5.9 meets these manifest requirements: Swift 5.9 supports the Swift tools 5.8 manifest version, and the package deployment target is iOS 15. The Xcode 15.2 release notes identify its iOS 17.2 SDK; this is compatible with the iOS 15 deployment target. Source: https://developer.apple.com/documentation/xcode-release-notes/xcode-15_2-release-notes.

## Verification

- The pure-Python checker passed all saved feature rows with exact class agreement (no class differences).
- Evidence concerns model reuse only; native Swift runtime parity and performance remain unverified.
