# Failures Log

Central log of failed tests, experiments, regressions, and bugs. Numbers are taken only from saved files or commits; anything without a saved artifact is marked `UNVERIFIED`.

---

## 1. 60 fps vs 30 fps Offline Comparison — FAIL
- **Date:** 2026-12-24
- **What was tried:** Ran the offline pipeline (`MediaPipe Pose model_complexity=2`) twice per video on day-one Tests 1–5 and 8 (full frames vs every 2nd frame with real timestamps preserved). Scored both with the frozen original classifier (22 features) and `candidate_d15` (15 features).
- **Expected (pass rule `821167c`):** Exact same rep count on every video, and total correct rows falling by no more than 4 for each model.
- **Observed:** `FAIL` on both criteria:
  - Test 3 (`my_curls.mov`) rep count: `20` (60 fps) vs `21` (30 fps) — extra `right #4` (`14.645–16.996 s`) overlapped `right #3` (`15.115–16.962 s`), counting one curl twice.
  - Original model (as-is): `97/120` correct (60 fps) → `66/121` correct (30 fps), drop `31` (limit `4`).
  - `candidate_d15`: `35/120` → `44/121` (drop `−9`).
  - Post-hoc diagnostic: doubling `rep_frames_count` at 30 fps restored original model to `98/121` correct (drop `−1`); subsampling 60 fps angles + re-filtering shifted peak elbow angle by only `0.031°–0.342°` mean vs `0.988°–6.114°` mean when running MediaPipe at 30 fps.
- **Evidence:** [docs/fps_60_vs_30_pass_rule.md](./fps_60_vs_30_pass_rule.md) (commit `821167c`), [docs/fps_60_vs_30_results.md](./fps_60_vs_30_results.md) & [data/fps_60_vs_30_output/comparison_report.json](../data/fps_60_vs_30_output/comparison_report.json) (commit `ff69e73`).
- **Cause:** `INFERENCE` — original model accuracy drop driven by `rep_frames_count` halving at 30 fps; larger peak-angle drift occurs when MediaPipe runs on 30 fps frames. That the model partly learned speed is `INFERENCE`, not proven. Exact trigger of Test 3 duplicate rep `UNCERTAIN` (related to parked `P1`).
- **Status:** Open / documented (`FAIL`).

## 2. `candidate_d15_elbow025` — +2 rows vs Required +4
- **Date:** 2026-12-07
- **What was tried:** Scored frozen `candidate_d15_elbow025` against `candidate_d15_all5` on `curlcoach_results_1796662621.csv` (40 rows, 10 per class).
- **Expected (rule recorded in script/JSON):** `PASS` iff `(elbow025_correct − all5_correct) >= 4` AND `elbow025_elbow_recall >= 8/10`. Whether the rule was committed before scoring is `UNVERIFIED`.
- **Observed:** `FAIL` — `candidate_d15_elbow025` scored `34/40` (`0.85`, elbow recall `10/10`) vs `candidate_d15_all5` `32/40` (`0.80`), a gain of `+2` rows (below required `+4`). (In the same report: original `17/40`, `candidate_d15` `30/40`.)
- **Evidence:** branch `retrain-sessions`, commit `c5d490c`, paths `experiments/retrain_dec7/task27_report.json` and `experiments/retrain_dec7/task27_score_once.py`.
- **Cause:** `OBSERVED` — gain was `+2` rows, short of threshold. Underlying reason not proven (`UNCERTAIN`). Note: `candidate_d15_elbow025` gives the `elbow` class **less** weight.
- **Status:** `FAIL` by the recorded rule. The user overrode the `FAIL` and chose `candidate_d15_elbow025` for the app as `"Retrained (experimental)"`, with the original model still selectable (branch `demo-final`, commit `ff03e2f`). It is **not a validated result**.

## 3. `candidate_d15` — 38/120 on Six Day-One Recordings (vs Original 98, Always-Good 100)
- **Date:** 2026-12-24 (re-scored from saved day-one CSVs)
- **What was tried:** Scored `candidate_d15` (15 features, trained on 4 sessions `original`, `suffix_1`, `IMG_0740`, `IMG_0733`) on saved day-one CSVs for Tests 1–5 (`good`, 100 rows) and Test 8 (`hip_swing`, 20 rows).
- **Expected:** No pre-registered rule existed.
- **Observed:** `candidate_d15`: `38/120` (Test 1: `4/20`, Test 2: `2/20`, Test 3: `10/20`, Test 4: `3/20`, Test 5: `3/20`, Test 8: `16/20`). Original frozen model: `98/120`. Always-good baseline: `100/120`. *(On the fresh 60 fps re-run in `ff69e73`: `candidate_d15` `35/120`, original `97/120`.)*
- **Evidence:** Day-one CSVs `data/testing/test1..5/testing_curl_output*/curls_dataset_reps.csv` and `data/testing/test7/testing_curl_output8/curls_dataset_reps.csv`; branch `retrain-sessions`, commit `844f170`, path `experiments/retrain_dec7/candidate_d15.joblib` (SHA-256 `72fc3147...`); [docs/fps_60_vs_30_results.md](./fps_60_vs_30_results.md) (commit `ff69e73`).
- **Cause:** `UNCERTAIN`.
- **Status:** Open; `candidate_d15` is not wired into any app.

## 4. Original Model — 22/40 on the Two Hip-Swing Recordings
- **Date:** 2026-11-17 (documented in report edits / claims check)
- **What was tried:** Evaluated the frozen original classifier (22 features) on day-one Test 7 (`swing1.mov`) and Test 8 (`swing2.mov`), 20 rows each (`40` `hip_swing` rows total).
- **Expected:** High recall on `hip_swing`.
- **Observed:** `22/40` (`0.55`) correct on `hip_swing` (for comparison: `good` `79/100`, `elbow` `20/20`, precision on `elbow` `20/36 = 0.56`).
- **Evidence:** [docs/evidence/report_claims_check.md](./evidence/report_claims_check.md#L70), [docs/evidence/report_edits_round1.md](./evidence/report_edits_round1.md#L13), [docs/instructor_report.md](./instructor_report.md#L305).
- **Cause:** `UNCERTAIN` — note `C1`: only Test 7 has ~2.2× training `hip_swing` wrist drift (`D1`, `D3`).
- **Status:** Open / documented limitation.

## 5. Poor Predictions on Laptop Webcam Recordings
- **Date:** `UNVERIFIED`
- **What was tried:** Live laptop webcam curl recordings scored by the classifier.
- **Expected:** Accurate form classification on live webcam input.
- **Observed:** Reported qualitatively as poor predictions. Exact counts, confusion matrix, and saved CSVs are `UNVERIFIED` (no saved file found in this repo).
- **Evidence:** No saved laptop-webcam evaluation artifact found in repo (`UNVERIFIED`).
- **Cause:** `UNCERTAIN` (live path uses `model_complexity=1`, EMA smoothing, and webcam frame rates vs offline `model_complexity=2`, Butterworth filtering, and ~60 fps — see [docs/instructor_report.md](./instructor_report.md#L379)).
- **Status:** Open / `UNVERIFIED` numbers.

## 6. `IMG_0740` on the Phone App — 1 `good` and 38 `elbow` of 39 Rows
- **Date:** `UNVERIFIED` (phone-app run not saved in this repo; offline CSV documented 2026-12-07)
- **What was tried:** Scoring `IMG_0740` (39 rows across 4 intended classes) in the phone app.
- **Expected:** Predictions matching intended labels (`10` `good`, `10` `elbow`, `9` `hip_swing`, `10` `spine_shoulder`).
- **Observed:** User-reported phone app output: `1` `good` and `38` `elbow` of `39` rows — exact phone-app output file is `UNVERIFIED` (not present in this repo). *(Note: `IMG_0740` was later used to train `candidate_d15`. In the separate offline LOSO experiment recorded on branch `retrain-sessions`, commit `844f170`, path `experiments/retrain_dec7/README.md`, `IMG_0740` had mean `max_upper_arm_dev` for `good` reps of `28.09` vs `19.19` in `original`, and held-out `IMG_0740` accuracy `0.487`–`0.513`.)*
- **Evidence:** Phone-app run output `UNVERIFIED`. Related offline data: branch `retrain-sessions`, commit `844f170`, path `experiments/retrain_dec7/README.md` (lines 13, 43, 62, 106).
- **Cause:** `UNCERTAIN` (higher baseline `max_upper_arm_dev` on `IMG_0740` `good` reps is `OBSERVED` in the offline CSV, which may bias predictions toward `elbow`, but phone-app root cause is `UNCERTAIN`).
- **Status:** Open / phone-app artifact `UNVERIFIED`.

## 7. Mac vs Container Video Parity Mismatch
- **Date:** 2026-11-28
- **What was tried:** Ran `swing1.mov` twice natively on macOS (`native1`, `native2`) and twice in Docker (`container1`, `container2`) with identical `ideal_curl_profile.json` and input SHA-256 `dc003b3293d3d6201d1d903edafcf9b45f33cd0a334c8793197af89162279676`.
- **Expected:** Identical features and predictions between Mac native and Docker container.
- **Observed:**
  - `native1` vs `native2`: `0/420` differing numeric cells, `0` prediction mismatches.
  - `container1` vs `container2`: `0/420` differing numeric cells, `0` prediction mismatches.
  - `native1` vs `container1`: **`295/420` differing numeric cells**, max abs diff **`8.44`** at `(row 7, max_contra_elbow_angle, 161.8 vs 153.36)`, **`1` prediction mismatch** at row 18 (`spine_shoulder` vs `elbow`).
- **Evidence:** [docs/evidence/docker_parity.txt](./evidence/docker_parity.txt) (commit `ec2b2a6`).
- **Cause:** `UNCERTAIN` (platform/runtime difference between macOS and Linux container; each platform was internally deterministic across two runs).
- **Status:** Known / documented.

## 8. Other Failures Recorded in the Repo

### 8a. Test 1 App Re-Extraction Drift (16/20 Match) — `D11`
- **Date:** 2026-11-17
- **What was tried:** Uploaded Test 1 (`testing_curls2.mov`) through `POST /api/analyze` and compared to saved day-one offline predictions.
- **Expected:** 20/20 matching predictions.
- **Observed:** `16/20` rows matched (`4` differed: Rep 1 Left `hip_swing`→`elbow`, Rep 2 Right `spine_shoulder`→`hip_swing`, Rep 6 Left `good`→`elbow`, Rep 7 Left `good`→`elbow`).
- **Evidence:** [docs/evidence/e2e/e2e_vs_day_one.md](./evidence/e2e/e2e_vs_day_one.md), [docs/known_issues_and_decisions.md](./known_issues_and_decisions.md) (`D11`).
- **Cause:** `UNCERTAIN` (same as `D11`).
- **Status:** DECIDED / documented (`D11`, limitation 11).

### 8b. 0.167 s `spine_shoulder` Outlier Row — `D5`
- **Date:** `UNVERIFIED`
- **What was tried:** Training extraction on `spine_shoulder.mov`.
- **Expected:** Physically plausible full-rep durations.
- **Observed:** One `0.167 s` `spine_shoulder` row present in training data.
- **Evidence:** [docs/known_issues_and_decisions.md](./known_issues_and_decisions.md) (`D5`).
- **Cause:** `UNCERTAIN`.
- **Status:** DECIDED / documented only (`D5`).

### 8c. Parity Probe Overrun (>2 h Projected)
- **Date:** 2026-11-29
- **What was tried:** Started a parity probe on full-length clips.
- **Expected:** Quick diagnostic run.
- **Observed:** Projected >2 hours; repeated 300 s waits wasted time and credits.
- **Evidence:** [docs/agent_rule_no_video_reprocessing.md](./agent_rule_no_video_reprocessing.md#L8).
- **Cause:** `OBSERVED` — CPU-bound MediaPipe Pose extraction on full-length clips without a short-range time check.
- **Status:** Closed via standing rule `D12` (`agent_rule_no_video_reprocessing.md`).

### 8d. Parked / Known Bugs (cited by ID, not reopened)
- `P1`: Live-mode wave-detector state bug ([docs/known_issues_and_decisions.md](./known_issues_and_decisions.md#L18)).
- `P2`: `spine_shoulder` CSV shows 50 of 56 rows in the app ([docs/known_issues_and_decisions.md](./known_issues_and_decisions.md#L19)).
- `P3`: Processing progress bar does not stream live ([docs/known_issues_and_decisions.md](./known_issues_and_decisions.md#L20)).
- `P7`: `src/main.py` lines 851–854 always use hardcoded fallback values because `RepResult` lacks those attributes ([docs/known_issues_and_decisions.md](./known_issues_and_decisions.md#L24)).

## 9. Exploratory 30 fps Training Experiment — Model C (`no rep_frames_count`) FAIL
- **Date:** 2026-12-25
- **What was tried:** Trained Model C (same 367 original 60 fps rows, same `SimpleImputer → StandardScaler → LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)`, `sklearn 1.9.0`) without `rep_frames_count` (21 features), and scored once on Tests 1–5 (`good`) and Test 8 (`hip_swing`) at 60 fps and 30 fps.
- **Expected (exploratory rule `91177c1`):** At least `93` correct rows AND Test 8 `>= 15/20` at **both** 60 fps and 30 fps.
- **Observed:** `FAIL` at both frame rates:
  - 60 fps: `19/120` (`0/100` on `good`, `19/20` on Test 8).
  - 30 fps: `20/121` (`0/101` on `good`, `20/20` on Test 8).
- **Evidence:** [docs/fps_30_training_rule.md](./fps_30_training_rule.md) (commit `91177c1`), [docs/fps_30_training_results.md](./fps_30_training_results.md), [experiments/fps_30_training/stage1_scores.json](../experiments/fps_30_training/stage1_scores.json). Model C SHA-256: `f17d8f6610e5c2f3a4afa7f7e68fcca02cf22e1bde66d7b41d53299b40eb863d`.
- **Cause:** `OBSERVED` — **bug in `scripts/run_fps_30_training_stage1.py`** (diagnosed in commit `959bb86`): `data/proper_curls_output/curls_dataset_reps.csv` has `video_label == 'unlabeled'` for all `200` rows. Model C was fit on `df_orig` without overriding `video_label` to `'good'`, so `classes_` became `['elbow', 'hip_swing', 'spine_shoulder', 'unlabeled']`. (`B1` and Control 2 used `rebuild_training_features()`, which passed `video_label='good'`, so neither was affected.) Read-only diagnostic mapping `'unlabeled' → 'good'` gave `97/120` (60 fps) and `97/121` (30 fps). That the model partly learned speed is `INFERENCE`, not proven.
- **Status:** Bug documented; no new model saved or re-scored for adoption.

---

## Open Question: Frame Rate

1. **Do the training CSVs hold one row per rep-arm, or per frame?**
   - **One row per rep-arm** (each physical curl creates separate `left` and `right` rows).
   - Evidence: [src/batch/aggregation.py:L3-L6](../src/batch/aggregation.py#L3-L6), [L199-L336](../src/batch/aggregation.py#L199-L336); [notebooks/curl_classifier.ipynb:L105](../notebooks/curl_classifier.ipynb#L105). Data row counts (excluding header): `proper_curls_output/curls_dataset_reps.csv` = 200, `elbow_faulty_output/curls_dataset_reps.csv` = 60, `faulty_torso_hip_output/curls_dataset_reps.csv` = 57, `spine_shoulder_output_recovered/curls_dataset_reps.csv` = 56 (total raw = `373`; `spine_shoulder_output/curls_dataset_reps.csv` = 40). Dropping the `6` `ABORTED_RETURNED_TO_REST` rows (`spine_shoulder.mov`, `right` reps `#3`, `#4`, `#9`, `#10`, `#11`, `#12`) yields `367` training rows:
     - [notebooks/curl_classifier.ipynb:L190](../notebooks/curl_classifier.ipynb#L190): `df = raw[raw['discard_reason'] != 'ABORTED_RETURNED_TO_REST'].copy()`
     - [notebooks/curl_classifier.ipynb:L1062](../notebooks/curl_classifier.ipynb#L1062): `df_export = df_export[df_export['discard_reason'] != 'ABORTED_RETURNED_TO_REST'].copy().reset_index(drop=True)`
     - (Inference equivalent: [src/inference/analyze_video.py:L106-L107](../src/inference/analyze_video.py#L106-L107).) — `OBSERVED`

2. **Are per-frame angles saved for the four training videos?**
   - **Yes.** All four training videos have saved per-frame `angles.csv` files (dated Oct 16 19:20):
     - `data/proper_curls_output/intermediate/proper_curls/angles.csv` (3,854,260 bytes)
     - `data/elbow_faulty_output/intermediate/elbow_faulty/angles.csv` (857,928 bytes)
     - `data/faulty_torso_hip_output/intermediate/faulty_torso_hip/angles.csv` (909,324 bytes)
     - `data/spine_shoulder_output/intermediate/spine_shoulder/angles.csv` (828,302 bytes) and `data/spine_shoulder_output_recovered/intermediate/spine_shoulder/angles.csv` (828,283 bytes)
   - — `OBSERVED`

3. **Does the model pipeline standardize features?**
   - **Yes.** Both `models/curl_form_classifier.joblib` and `candidate_d15.joblib` wrap `LogisticRegression` in an `sklearn.pipeline.Pipeline` with `SimpleImputer(strategy='median')` and `StandardScaler()`.
   - Evidence: [notebooks/curl_classifier.ipynb:L561](../notebooks/curl_classifier.ipynb#L561), [L600](../notebooks/curl_classifier.ipynb#L600), [L1091](../notebooks/curl_classifier.ipynb#L1091); verified directly by inspecting the loaded `.steps` of both joblib files. — `OBSERVED`

4. **Is the duration feature in seconds, independent of frame rate?**
   - **Yes, computed in seconds from timestamps** (not from frame count divided by a hardcoded fps):
     - [src/exercise/curl_state_machine.py:L1238](../src/exercise/curl_state_machine.py#L1238), [L1658](../src/exercise/curl_state_machine.py#L1658), [L1742](../src/exercise/curl_state_machine.py#L1742): `rep_duration = max(0.0, rep_end_t - rep_start_t)` / `max(0.0, timestamp_sec - self._rep_start_time)`.
     - [src/recording/recorder.py:L191](../src/recording/recorder.py#L191): `dur = duration_sec if duration_sec is not None else max(0.0, end_time_sec - start_time_sec)`.
     - [src/batch/aggregation.py:L207](../src/batch/aggregation.py#L207): `dur = float(boundary.get("duration_sec", max(0.0, end_time - start_time)))`.
   - *(Note: start/end timestamps remain quantized to frame intervals and depend on when MediaPipe/state-machine transitions fire.)* — `OBSERVED`
