# Exploratory 30 fps Training Experiment — Stage 1 Results

> **Exploratory Notice:** Tests 1–5 and 8 were already scored previously (`docs/fps_60_vs_30_results.md`, commit `ff69e73`), and the doubled-`rep_frames_count` result (`98/121`) was already known. **No model is adopted or wired into any app.** Stage 2 (`B2`, re-running MediaPipe on training videos at 30 fps) was **not run** because no video-processing approval was provided.

## Rule & Provenance
- **Pre-registered rule:** [fps_30_training_rule.md](./fps_30_training_rule.md) (commit `91177c1`).
- **Frozen models commit:** `0a7c584` (`scripts/run_fps_30_training_stage1.py`, `experiments/fps_30_training/`). Note: `.joblib` artifacts are git-ignored; their SHA-256 checksums and metadata JSONs are committed.
- **scikit-learn version:** `1.9.0`.
- **Thresholds (from A at 60 fps):** `min_correct_rows = 93`, `A_60fps_Test8 = 19/20`, `min_test8_correct = 15`. Model `C` must pass at **both** 60 fps and 30 fps.
- **Saved scores JSON:** `experiments/fps_30_training/stage1_scores.json` (on local branch `docker`).

## SHA-256 Checksums
- **A** (`models/curl_form_classifier.joblib`, 22 features): `fdeb6c5ef0d138db5c6d3474ac9f5c2a4d247519f6fcb161146d059fffc627a4`
- **B1** (`experiments/fps_30_training/model_b1_30fps_subsampled.joblib`, 22 features, `n=367`): `1e356facfe9be3cd01a0ff17a66db7d94bfc1973581a8fbc3458356b4725e14c`
- **C** (`experiments/fps_30_training/model_c_no_rep_frames.joblib`, 21 features, `n=367`): `f17d8f6610e5c2f3a4afa7f7e68fcca02cf22e1bde66d7b41d53299b40eb863d`

## Controls
- **Control 1 (rebuild full 60 fps training rows):** **PASS** — `367` rows, `0/8074` differing cells, `max_abs = 0.0`.
- **Control 2 (retrain on rebuilt 60 fps rows vs A predictions):** **PASS** — `0` mismatches across both 60 fps (`120/120`) and 30 fps (`121/121`) test sets.

## Per-Model Score Tables

### Model A (Frozen Original, 22 features, 60 fps) — **FAIL** at 30 fps
| FPS | Total | Test 1 (`good`) | Test 2 (`good`) | Test 3 (`good`) | Test 4 (`good`) | Test 5 (`good`) | Test 8 (`hip_swing`) | Pass? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 60 fps | 97/120 | 14/20 | 20/20 | 20/20 | 4/20 | 20/20 | 19/20 | PASS (ref) |
| 30 fps | 66/121 | 7/20 | 2/20 | 21/21 | 0/20 | 16/20 | 20/20 | **FAIL** |

### Model B1 (30 fps Subsampled Training, 22 features) — **PASS** at 30 fps *(exploratory)*
| FPS | Total | Test 1 (`good`) | Test 2 (`good`) | Test 3 (`good`) | Test 4 (`good`) | Test 5 (`good`) | Test 8 (`hip_swing`) | Pass? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 60 fps | 114/120 | 20/20 | 20/20 | 20/20 | 16/20 | 20/20 | 18/20 | PASS |
| 30 fps | 98/121 | 14/20 | 19/20 | 21/21 | 4/20 | 20/20 | 20/20 | **PASS** |

### Model C (60 fps Training Without `rep_frames_count`, 21 features) — **FAIL** (60 & 30 fps)
| FPS | Total | Test 1 (`good`) | Test 2 (`good`) | Test 3 (`good`) | Test 4 (`good`) | Test 5 (`good`) | Test 8 (`hip_swing`) | Pass? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 60 fps | 19/120 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 19/20 | **FAIL** |
| 30 fps | 20/121 | 0/20 | 0/20 | 0/21 | 0/20 | 0/20 | 20/20 | **FAIL** |

### Model B2 (30 fps MediaPipe Re-Run Training) — **Not Run**
Video processing approval line was blank; Stage 2 skipped.

## Key Caveats / `UNVERIFIED`
- **B1** is evaluated on the same 6 already-seen recordings (5 `good`, 1 `hip_swing`, single person, no `elbow` flare or `spine_shoulder`). It is **not** a validated result and **not** adopted.
- **B1** trains on subsampled 60 fps angles (`iloc[::2]`), not MediaPipe run natively at 30 fps (`B2` is `UNVERIFIED`).
- Notice **B1** scored `114/120` at 60 fps and `98/121` at 30 fps — the exact same pattern as doubling `rep_frames_count`, because halving `rep_frames_count` in training shifts its standardized scale by ~2× (`INFERENCE`).
- **C** scored `0/100` on `good` at 60 fps and `0/101` on `good` at 30 fps due to a **label bug** in `scripts/run_fps_30_training_stage1.py` (see Diagnosis below).
- `.joblib` binaries for B1/C are git-ignored; reproducibility is anchored by `0a7c584` and their SHA-256 checksums above.

---

## Read-Only Diagnosis (Post-Scoring — No New Model Saved, No Re-Scoring for Adoption)

### 1. Median `rep_frames_count`, `duration_sec`, and Ratio (`frames/sec`) — `OBSERVED`
| Video / Set | n | Median `rep_frames_count` | Median `duration_sec` | Median Ratio (`f/s`) |
|---|---:|---:|---:|---:|
| Train: `proper_curls` (`good`) | 200 | 126.0 | 2.087 s | 60.37 |
| Train: `elbow_faulty` (`elbow`) | 60 | 95.0 | 1.568 s | 60.59 |
| Train: `faulty_torso_hip` (`hip_swing`) | 57 | 79.0 | 1.305 s | 60.51 |
| Train: `spine_shoulder` (`spine_shoulder`) | 50 | 83.0 | 1.369 s | 60.63 |
| Test 1 (`good`) [60 / 30] | 20 / 20 | 129.5 / 66.0 | 2.157 s / 2.182 s | 60.03 / 30.25 |
| Test 2 (`good`) [60 / 30] | 20 / 20 | 117.5 / 63.0 | 1.960 s / 2.085 s | 59.97 / 30.21 |
| Test 3 (`good`) [60 / 30] | 20 / 21 | 119.5 / 61.0 | 1.990 s / 2.015 s | 60.04 / 30.27 |
| Test 4 (`good`) [60 / 30] | 20 / 20 | 98.0 / 49.5 | 1.625 s / 1.625 s | 60.31 / 30.45 |
| Test 5 (`good`) [60 / 30] | 20 / 20 | 185.5 / 94.0 | 3.101 s / 3.125 s | 59.83 / 30.08 |
| Test 8 (`hip_swing`) [60 / 30] | 20 / 20 | 89.5 / 50.0 | 1.490 s / 1.650 s | 60.07 / 30.30 |

### 2. Model Coefficients (Sorted by `|coef|` Descending) — `OBSERVED`
- **Model A (22 features)** — `classes=['elbow', 'good', 'hip_swing', 'spine_shoulder']`:
  - `elbow` (`b=-0.581`): `max_contra_upper_arm_dev:+1.042, max_upper_arm_dev:+0.762, mean_upper_arm_dev:+0.742, mean_torso_dev:-0.661, max_shoulder_tilt:-0.462, mean_contra_elbow_angle:-0.422, max_wrist_lateral_dev:+0.422, std_torso_dev:+0.384, mean_wrist_lateral_dev:+0.305, mean_elbow_angle:-0.303, max_torso_dev:-0.293, rom_elbow_angle:+0.268, min_contra_elbow_angle:-0.255, min_elbow_angle:-0.250, mean_shoulder_tilt:-0.214, std_upper_arm_dev:+0.148, duration_sec:-0.143, rep_frames_count:-0.140, arm:-0.137, std_elbow_angle:+0.110, max_contra_elbow_angle:-0.023, max_elbow_angle:-0.004`
  - `good` (`b=+2.137`): `std_torso_dev:-1.271, rep_frames_count:+1.055, duration_sec:+1.047, max_torso_dev:-0.783, std_elbow_angle:-0.621, min_contra_elbow_angle:+0.540, max_shoulder_tilt:+0.533, mean_wrist_lateral_dev:-0.412, arm:-0.279, mean_shoulder_tilt:-0.227, max_upper_arm_dev:+0.211, max_contra_upper_arm_dev:+0.164, max_wrist_lateral_dev:-0.146, mean_torso_dev:+0.088, max_contra_elbow_angle:-0.088, mean_elbow_angle:-0.088, max_elbow_angle:+0.071, rom_elbow_angle:+0.059, std_upper_arm_dev:-0.036, mean_upper_arm_dev:+0.010, min_elbow_angle:+0.006, mean_contra_elbow_angle:-0.005`
  - `hip_swing` (`b=-0.516`): `max_wrist_lateral_dev:-1.148, arm:+0.832, std_elbow_angle:+0.784, rep_frames_count:-0.695, min_contra_elbow_angle:-0.676, duration_sec:-0.668, max_upper_arm_dev:-0.504, mean_upper_arm_dev:-0.482, mean_shoulder_tilt:+0.476, std_upper_arm_dev:+0.468, mean_wrist_lateral_dev:-0.436, mean_elbow_angle:-0.427, std_torso_dev:+0.409, max_contra_upper_arm_dev:-0.327, max_shoulder_tilt:+0.291, mean_torso_dev:+0.279, mean_contra_elbow_angle:-0.243, max_torso_dev:+0.142, min_elbow_angle:+0.049, rom_elbow_angle:-0.030, max_contra_elbow_angle:-0.028, max_elbow_angle:+0.025`
  - `spine_shoulder` (`b=-1.040`): `max_torso_dev:+0.935, max_contra_upper_arm_dev:-0.878, max_wrist_lateral_dev:+0.872, mean_elbow_angle:+0.818, mean_contra_elbow_angle:+0.670, std_upper_arm_dev:-0.580, mean_wrist_lateral_dev:+0.543, std_torso_dev:+0.477, max_upper_arm_dev:-0.469, arm:-0.416, min_contra_elbow_angle:+0.391, max_shoulder_tilt:-0.362, rom_elbow_angle:-0.297, mean_torso_dev:+0.294, std_elbow_angle:-0.273, mean_upper_arm_dev:-0.271, duration_sec:-0.236, rep_frames_count:-0.220, min_elbow_angle:+0.195, max_contra_elbow_angle:+0.139, max_elbow_angle:-0.092, mean_shoulder_tilt:-0.035`
- **Model C (21 features)** — `classes=['elbow', 'hip_swing', 'spine_shoulder', 'unlabeled']`:
  - `elbow` (`b=-0.644`): `max_contra_upper_arm_dev:+1.074, max_upper_arm_dev:+0.783, mean_upper_arm_dev:+0.765, mean_torso_dev:-0.651, max_shoulder_tilt:-0.482, max_wrist_lateral_dev:+0.430, mean_contra_elbow_angle:-0.428, std_torso_dev:+0.368, mean_wrist_lateral_dev:+0.309, mean_elbow_angle:-0.308, max_torso_dev:-0.289, rom_elbow_angle:+0.267, min_contra_elbow_angle:-0.257, min_elbow_angle:-0.253, mean_shoulder_tilt:-0.220, duration_sec:-0.199, std_upper_arm_dev:+0.164, arm:-0.141, std_elbow_angle:+0.100, max_contra_elbow_angle:-0.038, max_elbow_angle:-0.008`
  - `hip_swing` (`b=-0.502`): `max_wrist_lateral_dev:-1.203, duration_sec:-1.150, arm:+0.836, std_elbow_angle:+0.759, min_contra_elbow_angle:-0.665, max_upper_arm_dev:-0.536, mean_shoulder_tilt:+0.496, mean_upper_arm_dev:-0.484, mean_elbow_angle:-0.457, mean_wrist_lateral_dev:-0.431, std_torso_dev:+0.423, std_upper_arm_dev:+0.409, max_contra_upper_arm_dev:-0.355, mean_torso_dev:+0.308, max_shoulder_tilt:+0.267, mean_contra_elbow_angle:-0.263, max_torso_dev:+0.178, max_contra_elbow_angle:-0.066, rom_elbow_angle:-0.043, min_elbow_angle:+0.036, max_elbow_angle:-0.004`
  - `spine_shoulder` (`b=-1.055`): `max_torso_dev:+0.953, max_contra_upper_arm_dev:-0.893, max_wrist_lateral_dev:+0.884, mean_elbow_angle:+0.812, mean_contra_elbow_angle:+0.661, std_upper_arm_dev:-0.589, mean_wrist_lateral_dev:+0.524, std_torso_dev:+0.505, max_upper_arm_dev:-0.491, arm:-0.425, min_contra_elbow_angle:+0.389, max_shoulder_tilt:-0.367, duration_sec:-0.310, rom_elbow_angle:-0.305, std_elbow_angle:-0.290, mean_upper_arm_dev:-0.287, mean_torso_dev:+0.286, min_elbow_angle:+0.176, max_elbow_angle:-0.122, max_contra_elbow_angle:+0.121, mean_shoulder_tilt:-0.027`
  - `unlabeled` (`b=+2.200`): `duration_sec:+1.659, std_torso_dev:-1.297, max_torso_dev:-0.841, max_shoulder_tilt:+0.583, std_elbow_angle:-0.568, min_contra_elbow_angle:+0.533, mean_wrist_lateral_dev:-0.401, arm:-0.270, mean_shoulder_tilt:-0.250, max_upper_arm_dev:+0.245, max_contra_upper_arm_dev:+0.174, max_elbow_angle:+0.135, max_wrist_lateral_dev:-0.111, rom_elbow_angle:+0.080, mean_torso_dev:+0.057, mean_elbow_angle:-0.047, min_elbow_angle:+0.041, mean_contra_elbow_angle:+0.030, std_upper_arm_dev:+0.017, max_contra_elbow_angle:-0.017, mean_upper_arm_dev:+0.006`

### 3. Model C Feature Order & Grouped CV — `OBSERVED`
- Feature order matches at training and scoring: `mC.feature_names_in_ == meta_c feature_names` (`True`), scoring `test_comb[fC].columns == fC` (`True`).
- 5-fold `StratifiedGroupKFold` (grouped by `source_video + rep_number` so left/right arm pairs stay together; note `C3` still applies because there is 1 video per class) using true `'good'` labels:
  - `elbow`: `60/60` (`1.000`)
  - `good`: `199/200` (`0.995`)
  - `hip_swing`: `55/57` (`0.965`)
  - `spine_shoulder`: `45/50` (`0.900`)
  - Overall: `359/367` (`0.978`).

### 4. Bug vs Real & Separation Check
- **C's `0/100` on `good` rows is a confirmed BUG** (`OBSERVED`): `data/proper_curls_output/curls_dataset_reps.csv` stores `video_label == 'unlabeled'` for all `200` rows. `scripts/run_fps_30_training_stage1.py` fit Model C on `df_orig` without overriding `video_label` to `'good'`, so `mC.classes_` became `['elbow', 'hip_swing', 'spine_shoulder', 'unlabeled']`. (`B1` and Control 2 were NOT affected because `rebuild_training_features()` sets `video_label=lbl`.) Read-only diagnostic mapping `'unlabeled' → 'good'`: `97/120` at 60 fps and `97/121` at 30 fps (no model saved or re-scored for adoption).
- **Ratio (`rep_frames_count / duration_sec`) does NOT separate the training classes by video** (`OBSERVED`): all four training videos are `60.37–60.63` f/s.
- **`rep_frames_count` (and `duration_sec`) DOES separate `good` from the fault classes by video** (`OBSERVED`): `proper_curls` (`good`) median is `126.0` frames / `2.087 s` vs `95.0` / `1.568 s` (`elbow`), `79.0` / `1.305 s` (`hip_swing`), and `83.0` / `1.369 s` (`spine_shoulder`).
- In Model A, `rep_frames_count` (`+1.055`) and `duration_sec` (`+1.047`) share weight for `good`; in Model C, `duration_sec` absorbs both into `+1.659` (`INFERENCE`).
