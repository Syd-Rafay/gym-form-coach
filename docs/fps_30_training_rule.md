# Exploratory Frame-Rate Training Experiment — Pre-Registered Rule

> **Exploratory Notice:** Tests 1–5 and 8 were already scored in the earlier 60 vs 30 fps experiment (`docs/fps_60_vs_30_results.md`, commit `ff69e73`), and the post-hoc doubled-`rep_frames_count` result (`98/121`) was already seen before this rule was written. This experiment is **exploratory only**; **no model will be adopted** or copied into any app.

## Question
Does training at 30 fps, or removing `rep_frames_count`, recover the accuracy loss observed at 30 fps?

## Models
All models use the same 4 training videos (`proper_curls`, `elbow_faulty`, `faulty_torso_hip`, `spine_shoulder_recovered`), the same preprocessing and hyperparameters as the frozen original (`SimpleImputer(strategy='median')` → `StandardScaler()` → `LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)`), and the same `scikit-learn` version (`1.9.0`):

- **A:** Frozen original model (`models/curl_form_classifier.joblib`, 22 features, 60 fps).
- **B1:** Features rebuilt from every 2nd row (`iloc[::2]`) of the saved 60 fps training `angles.csv` files, re-filtered with `filter_csv(cutoff_hz=6.0, order=4)`, using the saved 60 fps rep boundaries (`angles_reps.csv`), dropping `ABORTED_RETURNED_TO_REST` (22 features).
- **B2:** Training videos re-run through MediaPipe on every 2nd frame with real timestamps (*Stage 2 — only run if explicit `VIDEO PROCESSING APPROVED` is provided*).
- **C:** Original 60 fps training rows without `rep_frames_count` (21 features).

## Test Set
Saved 60 fps and 30 fps feature CSVs from `data/fps_60_vs_30_output/<video_stem>/{fps60_all_frames,fps30_every_2nd}/curls_dataset_reps.csv` for Tests 1–5 (`good`) and Test 8 (`hip_swing`), excluding rows with `discard_reason == "ABORTED_RETURNED_TO_REST"` (120 rows at 60 fps; 121 rows at 30 fps due to Test 3's duplicate `right #4`).

## Controls (Must Pass Before Scoring Stage 1)
1. Rebuilding features from the full 60 fps `angles.csv` files reproduces the `367` training rows.
2. Retraining on those rebuilt rows reproduces **A**'s predictions.

If either control fails, stop and report.

## Pass Rule
- A model **passes at 30 fps** only if:
  1. It gets **at least 93 rows correct** at 30 fps, **AND**
  2. Its **Test 8 (`hip_swing`)** correct count at 30 fps is **no more than 4 below A's Test 8 correct count at 60 fps**.
- Model **C** must **also pass both conditions at 60 fps**.

No tuning, re-scoring, or rule changes after seeing results.
