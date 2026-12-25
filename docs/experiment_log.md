# Experiment Log

Chronological log (oldest first) of experiments, evaluations, and diagnostic runs across all local branches (`docker`, `main`, `retrain-sessions`, `demo-final`). Only saved evidence is cited; anything without a saved artifact is marked `UNVERIFIED`.

---

## 1. Original 22-Feature Curl Form Classifier Training
- **Date:** 2026-10-16
- **Question:** Can a Logistic Regression pipeline classify 4 curl form classes (`elbow`, `good`, `hip_swing`, `spine_shoulder`) from per-rep MediaPipe kinematic aggregates?
- **What was tried:** Trained `SimpleImputer(strategy='median')` → `StandardScaler()` → `LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)` on 367 rows (4 single-class videos: `proper_curls` 200, `elbow_faulty` 60, `faulty_torso_hip` 57, `spine_shoulder_recovered` 56; 6 `ABORTED_RETURNED_TO_REST` rows dropped).
- **Result:** Saved `models/curl_form_classifier.joblib` (22 features, `sklearn 1.9.0`, SHA-256 `fdeb6c5ef0d138db5c6d3474ac9f5c2a4d247519f6fcb161146d059fffc627a4`). Exact training-notebook CV numbers not duplicated here (`UNVERIFIED` without re-reading notebook outputs).
- **Decision:** Adopted as the frozen original (`v1`) classifier.
- **Evidence:** branch `docker` / `main`, path `models/curl_form_classifier.joblib`, `models/curl_form_classifier_meta.json`, `notebooks/curl_classifier.ipynb`.

## 2. Day-One Offline Evaluation (Tests 1–8)
- **Date:** 2026-11-17 (documented in report claims check & edits)
- **Question:** How well does the frozen original classifier generalize to 8 unseen day-one recordings?
- **What was tried:** Evaluated frozen `models/curl_form_classifier.joblib` on Tests 1–8 (`160` rows: `100` `good`, `20` `elbow`, `40` `hip_swing`; `0` `spine_shoulder`).
- **Result:** `121/160` (`75.6%`) correct vs `100/160` (`62.5%`) always-good baseline. By class: `good` `79/100`, `elbow` `20/20` (precision `20/36 = 0.56`), `hip_swing` `22/40`.
- **Decision:** Reported with limitations (`D1`–`D10`); kept original model.
- **Evidence:** branch `docker` / `main`, paths `scripts/eval_day_one.py`, `docs/evidence/report_claims_check.md` (line 70), `docs/instructor_report.md` (line 305).

## 3. E2E App Upload Re-Extraction Check (Test 1)
- **Date:** 2026-11-17
- **Question:** Does uploading Test 1 (`testing_curls2.mov`) through `POST /api/analyze` match saved day-one offline predictions?
- **What was tried:** Uploaded Test 1 through the FastAPI endpoint (`269.76 s`, 20 rows).
- **Result:** `16/20` (`80.0%`) rows matched saved day-one predictions (`4` differed).
- **Decision:** Documented as limitation 11 (`D11`); cause `UNCERTAIN`.
- **Evidence:** branch `docker` / `main`, path `docs/evidence/e2e/e2e_vs_day_one.md`, `docs/known_issues_and_decisions.md` (`D11`).

## 4. Mac Native vs Docker Container Parity Check (`swing1.mov`)
- **Date:** 2026-11-28
- **Question:** Are video extraction and predictions deterministic and identical between macOS native and Docker Linux?
- **What was tried:** Ran `swing1.mov` twice natively (`native1`, `native2`) and twice in Docker (`container1`, `container2`) with identical `ideal_curl_profile.json`.
- **Result:** Within each platform: `0/420` differing numeric cells, `0` prediction mismatches. Cross-platform (`native1` vs `container1`): `295/420` differing numeric cells (max abs diff `8.44`), `1` prediction mismatch (`spine_shoulder` vs `elbow` at row 18).
- **Decision:** Documented; not fixed (cause `UNCERTAIN`).
- **Evidence:** branch `docker`, commit `ec2b2a6`, path `docs/evidence/docker_parity.txt`.

## 5. CSV-Only Leave-One-Session-Out Retraining (`retrain_dec7`)
- **Date:** 2026-12-07
- **Question:** Does adding 3 phone-exported sessions (`suffix_1`, `IMG_0740`, `IMG_0733`) improve LOSO generalization over the 22-feature recipe?
- **What was tried:** Combined `original` (`367`) + `suffix_1` (`66`) + `IMG_0740` (`39`) + `IMG_0733` (`20`) = `492` rows (`combined_sessions_dec7.csv`). Ran leave-one-session-out CV.
- **Result:** Held-out `IMG_0740` accuracy `0.487` (`C=0.05`) / `0.513` (`C=1.0`). Full breakdown in `results_report.json`.
- **Decision:** Report-only; `curl_form_classifier_retrained_dec7.joblib` has no independent test score of its own.
- **Evidence:** branch `retrain-sessions`, commit `d849947`, paths `experiments/retrain_dec7/retrain_experiment.py`, `experiments/retrain_dec7/results_report.json`, `experiments/retrain_dec7/README.md`.

## 6. TASK 13 — Feature Ablation Study (Variants A/B/C/D)
- **Date:** 2026-12-07
- **Question:** How does dropping torso, duration/frame-count, and shoulder-tilt features affect 4-session LOSO CV?
- **What was tried:** Compared Variant A (22 feats), B (19, −torso), C (17, −duration/rep_frames), D (15, −shoulder_tilt) with inner-LOGO `C` tuning.
- **Result:** Variant D (15 features) performed best on pooled phone sessions (see Task 14 below).
- **Decision:** Report-only; no final model picked from Task 13 alone.
- **Evidence:** branch `retrain-sessions`, commit `0e02d29`, paths `experiments/retrain_dec7/TASK13_REPORT.md`, `experiments/retrain_dec7/task13_ablation_report.json`.

## 7. TASK 16 — Variant E (`class_weight=None` vs `'balanced'`)
- **Date:** 2026-12-07
- **Question:** Does removing class balancing (`class_weight=None`) change Variant D's 15-feature LOSO results?
- **What was tried:** Re-ran Variant D recipe with `class_weight=None`.
- **Result:** Saved in `TASK16_REPORT.md` / `task16_variant_e_report.json`.
- **Decision:** Report-only; no model selected.
- **Evidence:** branch `retrain-sessions`, commit `1d5a8a6`, paths `experiments/retrain_dec7/TASK16_REPORT.md`, `experiments/retrain_dec7/task16_variant_e_report.json`.

## 8. TASK 17 — Variant F (Variant D + `torso_dev`, 18 features)
- **Date:** 2026-12-07
- **Question:** Does adding back the 3 `torso_dev` features improve Variant D on phone sessions?
- **What was tried:** Re-ran 18-feature LOSO comparison vs Variant D.
- **Result:** Pooled 3 phone sessions: accuracy `0.640` (`balanced_acc = 0.632`), pooled all 4: `0.587`.
- **Decision:** Report-only; did not replace Variant D.
- **Evidence:** branch `retrain-sessions`, commit `0cc3ff7`, paths `experiments/retrain_dec7/TASK17_REPORT.md`, `experiments/retrain_dec7/task17_variant_f_report.json`.

## 9. TASK 14 & 18 — Variant D Bootstrap Uncertainty & Per-Arm Breakdown
- **Date:** 2026-12-07
- **Question:** What is the rep-clustered confidence interval and per-arm error pattern of Variant D?
- **What was tried:** 2000 rep-clustered bootstrap resamples on `variant_d_per_row_predictions.csv`.
- **Result:** Pooled phone accuracy `0.712` (`95% CI [0.625, 0.794]`), balanced acc `0.701` (`[0.635, 0.761]`), `good` recall `0.500` (every physical `good` rep had 1 arm right and 1 wrong).
- **Decision:** Diagnostic only; documented in README.
- **Evidence:** branch `retrain-sessions`, commits `c41a67d` & `d7f73e9`, paths `experiments/retrain_dec7/task14_variant_d_uncertainty.json`, `experiments/retrain_dec7/README.md`.

## 10. TASK 21 — Freeze `candidate_d15` (15-feature Variant D)
- **Date:** 2026-12-07
- **Question:** Freeze a 15-feature Variant D candidate fitted on all 4 sessions (`n=492`, `C=0.1`).
- **What was tried:** Fit and saved `candidate_d15.joblib` (SHA-256 `72fc314743d6d30d3d564b69ca044a08d8b6fd8353e2983f7361787758ff96ba`).
- **Result:** Saved model + metadata; LOSO 4-class macro-F1 at `C=0.1` was `0.522`.
- **Decision:** Frozen for later evaluation; not wired into any app.
- **Evidence:** branch `retrain-sessions`, commit `df8cada`, paths `experiments/retrain_dec7/candidate_d15.joblib`, `experiments/retrain_dec7/candidate_d15_meta.json`.

## 11. TASK 23 & 25 — `fresh_1` Diagnostic & 5-Session Elbow-Weight Grid
- **Date:** 2026-12-07
- **Question:** Why did both original v1 and `candidate_d15` over-predict `elbow` on `fresh_1` (`39` rows), and how does down-weighting `elbow` affect 5-session LOSO?
- **What was tried:** Combined 5 sessions (`531` rows). Ran `elbow` class-weight grid at `C=0.1` (15 features).
- **Result:** Original v1 predicted `elbow` on `29/39` (`29` confident `>0.80`); `candidate_d15` predicted `elbow` on `26/39` (`16` confident `>0.80`). `fresh_1` accuracy at `elbow factor=1.0` was `0.538` (`21/39`).
- **Decision:** Report-only; `fresh_1` is no longer an untouched test set.
- **Evidence:** branch `retrain-sessions`, commits `a9fdc3f` & `b20d0e2`, paths `experiments/retrain_dec7/TASK23_REPORT.md`, `experiments/retrain_dec7/task23_report.json`.

## 12. TASK 26–28 — Score `candidate_d15_elbow025` vs `candidate_d15_all5`
- **Date:** 2026-12-07
- **Question:** Does down-weighting `elbow` (`elbow025`, less weight on `elbow`) beat `candidate_d15_all5` on a new 40-row CSV (`curlcoach_results_1796662621.csv`)?
- **What was tried:** Froze `candidate_d15_elbow025` (`1a68d7c`) and `candidate_d15_all5` (`b55332a`), scored once (`c5d490c`). Rule: `PASS` iff `(elbow025 − all5) >= 4` AND `elbow025 elbow recall >= 8/10` (whether rule was written before scoring is `UNVERIFIED`).
- **Result:** `FAIL` — `elbow025` `34/40` (`elbow` recall `10/10`) vs `all5` `32/40` (`+2` rows < required `+4`). Reference in same report: original `17/40`, `candidate_d15` `30/40`.
- **Decision:** User overrode the `FAIL` and shipped `candidate_d15_elbow025` in the app as `"Retrained (experimental)"`, with original still selectable (branch `demo-final`, commit `ff03e2f`). **Not a validated result.**
- **Evidence:** branch `retrain-sessions`, commits `1a68d7c`, `b55332a`, `c5d490c`, `844f170`, paths `experiments/retrain_dec7/task27_report.json`, `experiments/retrain_dec7/task27_score_once.py`.

## 13. `IMG_0740` Phone-App Run (User-Reported)
- **Date:** `UNVERIFIED`
- **Question:** How did the phone app score `IMG_0740` (`39` rows)?
- **What was tried:** Phone-app run on `IMG_0740`.
- **Result:** Reported as `1` `good` and `38` `elbow` of `39` rows — exact phone-app output file is `UNVERIFIED`. *(Note: `IMG_0740` was later used to train `candidate_d15`.)*
- **Decision:** Open; artifact `UNVERIFIED`.
- **Evidence:** `UNVERIFIED` (no phone-app output file saved in this repo).

## 14. Live Laptop Webcam Predictions (Qualitative Report)
- **Date:** `UNVERIFIED`
- **Question:** How accurate is live laptop webcam scoring?
- **What was tried:** Live webcam curl recordings.
- **Result:** Reported qualitatively as poor; exact counts and CSVs are `UNVERIFIED`.
- **Decision:** Open; `UNVERIFIED` numbers.
- **Evidence:** `UNVERIFIED` (no saved evaluation file in this repo).

## 15. `candidate_d15` Scored on Six Day-One Recordings
- **Date:** 2026-12-24
- **Question:** How does frozen `candidate_d15` score on saved day-one CSVs for Tests 1–5 (`good`) and Test 8 (`hip_swing`)?
- **What was tried:** Scored `candidate_d15` (15 features) vs frozen original (22 features) on 120 day-one rows (no pre-registered pass rule).
- **Result:** `candidate_d15`: `38/120` (Test 1 `4`, Test 2 `2`, Test 3 `10`, Test 4 `3`, Test 5 `3`, Test 8 `16`). Original: `98/120`. Always-good baseline: `100/120`.
- **Decision:** Open; `candidate_d15` not wired into any app. Cause `UNCERTAIN`.
- **Evidence:** branch `docker`, commit `ff69e73`, path `docs/fps_60_vs_30_results.md`, day-one CSVs under `data/testing/`.

## 16. 60 fps vs 30 fps Offline Pipeline Comparison
- **Date:** 2026-12-24
- **Question:** Does running MediaPipe Pose (`model_complexity=2`) at 30 fps (every 2nd frame, real timestamps preserved) preserve rep counts and classifier accuracy vs 60 fps?
- **What was tried:** Ran both passes on Tests 1–5 and 8 (`45m 55s` total: `1782.6 s` 60 fps, `963.6 s` 30 fps). Rule (`821167c`): exact rep count match on every video AND correct-row drop `<= 4` for each model.
- **Result:** **`FAIL`** — Test 3 rep count `20` vs `21` (`right #4` duplicated `right #3`); original model fell from `97/120` to `66/121` (drop `31`); `candidate_d15` moved `35/120` → `44/121`. Post-hoc: doubling `rep_frames_count` gave `98/121`; subsampling 60 fps angles + re-filtering shifted peak elbow angle by `0.031°–0.342°` mean vs `0.988°–6.114°` when running MediaPipe at 30 fps.
- **Decision:** Do not adopt 30 fps drop-in for frozen original model.
- **Evidence:** branch `docker`, commits `821167c` (rule) & `ff69e73` (results), paths `docs/fps_60_vs_30_pass_rule.md`, `docs/fps_60_vs_30_results.md`, `data/fps_60_vs_30_output/comparison_report.json`.

## 17. Exploratory 30 fps Training Experiment — Stage 1 (`A`, `B1`, `C`)
- **Date:** 2026-12-25
- **Question:** Does training at 30 fps (`B1`, subsampled `angles.csv`) or dropping `rep_frames_count` (`C`, 21 features) recover the 30 fps loss?
- **What was tried:** Rule committed first (`91177c1`). Controls 1 & 2 passed (`367` rows, `0/8074` diffs; `0` mismatches vs A). Froze `B1` and `C` (`0a7c584`), scored once (`ad268a9`). `B2` (MediaPipe re-run) not run (no video approval).
- **Result:** **A:** `97/120` (60 fps) → `66/121` (30 fps), `FAIL`. **B1:** `114/120` (60 fps) → `98/121` (30 fps), `PASS` (exploratory). **C:** `19/120` (60 fps) → `20/121` (30 fps), `FAIL` due to labelling bug (see #18).
- **Decision:** Exploratory only; no model adopted.
- **Evidence:** branch `docker`, commits `91177c1`, `0a7c584`, `ad268a9`, paths `docs/fps_30_training_rule.md`, `docs/fps_30_training_results.md`, `experiments/fps_30_training/stage1_scores.json`.

## 18. Read-Only Diagnosis of Model A & C (`unlabeled` Bug & FPS Ratios)
- **Date:** 2026-12-25
- **Question:** Why did Model C score `0/100` on `good`, and does frame count or `frames/sec` ratio separate the training videos?
- **What was tried:** Inspected median `rep_frames_count`, `duration_sec`, ratio, coefficients of A and C, C's feature order, and 5-fold `StratifiedGroupKFold` on C's 21 features with true `'good'` labels.
- **Result:** Confirmed bug: `data/proper_curls_output/curls_dataset_reps.csv` has `video_label == 'unlabeled'` for all `200` rows, so Model C learned `'unlabeled'` instead of `'good'` (diagnostic mapping `'unlabeled' → 'good'` gave `97/120` 60 fps and `97/121` 30 fps; grouped CV `359/367`). `frames/sec` ratio (`60.37–60.63` f/s) does **not** separate training classes; raw `rep_frames_count` (`126` vs `79–95`) and `duration_sec` (`2.087` vs `1.305–1.568` s) **do**.
- **Decision:** Documented as bug in `docs/failures_log.md`; no model saved or re-scored for adoption. That the model partly learned speed is `INFERENCE`, not proven.
- **Evidence:** branch `docker`, commit `959bb86`, paths `docs/fps_30_training_results.md`, `docs/failures_log.md`.

---

## Future Work
- Keep **form** and **tempo** separate (do not let rep speed/duration confound form classification).
- Show **seconds per rep** in the UI/summary instead of raw frame counts.
- Record **every form type** (`good`, `elbow`, `hip_swing`, `spine_shoulder`) at both **slow and fast speeds**.
