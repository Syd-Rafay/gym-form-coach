# Separate CSV-Only Retraining Experiment (`retrain_dec7`)

> **Important:** The final model saved in `curl_form_classifier_retrained_dec7.joblib` (fitted on all 4 sessions) has **no independent test accuracy of its own**. The **leave-one-session-out (LOSO)** numbers reported below are the only validation evidence. Ground-truth labels for the phone-exported clips (`suffix_1`, `IMG_0740`, `IMG_0733`) are user-intended labels and remain `UNVERIFIED` against independent video review.

## 1. Original Recipe & Data Setup

- **Features (`22`):** `arm`, `min_elbow_angle`, `max_elbow_angle`, `rom_elbow_angle`, `mean_elbow_angle`, `std_elbow_angle`, `max_upper_arm_dev`, `mean_upper_arm_dev`, `std_upper_arm_dev`, `max_wrist_lateral_dev`, `mean_wrist_lateral_dev`, `max_torso_dev`, `mean_torso_dev`, `std_torso_dev`, `max_shoulder_tilt`, `mean_shoulder_tilt`, `min_contra_elbow_angle`, `max_contra_elbow_angle`, `mean_contra_elbow_angle`, `max_contra_upper_arm_dev`, `duration_sec`, `rep_frames_count`.
- **Excluded columns:** `predicted_class`, `display_class`, `unsure`, `top_probability`, `prob_*`, `top_reason_*`, `discard_reason`, `start_time_sec`, `end_time_sec`, `rep_number`, and duplicate `arm` (`arm.1`, verified 100% identical to `arm`).
- **Pipeline:** `SimpleImputer(strategy='median')` → `StandardScaler()` → `LogisticRegression(solver='lbfgs', C=..., class_weight='balanced', max_iter=1000, random_state=42)` fitted inside each fold only.
- **Sessions (`492` total rows):**
  - `original` (`laptop_export`): `367` rows (`200` good, `60` elbow, `57` hip_swing, `50` spine_shoulder; `6` `ABORTED_RETURNED_TO_REST` dropped, `11` `recovered_occlusion` kept; `3` `spine_shoulder` rows have NaNs in all 4 contralateral features).
  - `suffix_1` (`phone_export`): `66` rows (`10` good, `20` elbow, `20` hip_swing, `16` spine_shoulder; `0` non-empty `discard_reason`; `4` `spine_shoulder` rows have NaNs in all 4 contralateral features: reps 5, 6, 7, 9 left arm).
  - `IMG_0740` (`phone_export`, suffix 2): `39` rows (`10` good, `10` elbow, `9` hip_swing, `10` spine_shoulder; `0` NaNs, `0` non-empty `discard_reason`).
  - `IMG_0733` (`phone_export`, suffix 3): `20` rows (`0` good, `0` elbow, `10` hip_swing, `10` spine_shoulder; `0` NaNs, `0` non-empty `discard_reason`).

## 2. FPS, Resolution, and Laptop-vs-Phone Differences

- **Estimated FPS** via `(rep_frames_count - 1) / duration_sec`:
  - `original` (laptop): median `59.88` fps (`59.73–59.95`)
  - `suffix_1` (phone): median `60.00` fps (`59.92–60.03`)
  - `IMG_0740` (phone): median `59.99` fps (`59.91–60.02`)
  - `IMG_0733` (phone): median `60.00` fps (`59.95–60.03`)
- **Resolution:** Original laptop videos were downscaled from 1080p to 720p (`D8` in `docs/known_issues_and_decisions.md`). Phone CSVs do not store video resolution (`UNVERIFIED`).
- **Systematic `duration_sec` and `rep_frames_count` differences by session:**
  - `good`: `original` `2.109±0.281 s` (`127.3±16.8` frames), `suffix_1` `1.680±0.174 s` (`101.8±10.4`), `IMG_0740` `2.194±0.484 s` (`132.6±29.1`).
  - `elbow`: `original` `1.619±0.343 s` (`98.0±20.5`), `suffix_1` `1.646±0.235 s` (`99.8±14.1`), `IMG_0740` `2.447±0.645 s` (`147.8±38.7`).
  - `hip_swing`: `original` `1.384±0.277 s` (`83.7±16.6`), `suffix_1` `1.287±0.110 s` (`78.2±6.6`), `IMG_0740` `1.858±0.514 s` (`112.4±30.9`), `IMG_0733` `1.834±0.341 s` (`111.0±20.4`).
  - `spine_shoulder`: `original` `1.440±0.363 s` (`87.2±21.7`), `suffix_1` `1.481±0.216 s` (`89.9±13.0`), `IMG_0740` `2.550±0.391 s` (`154.0±23.4`), `IMG_0733` `2.332±0.590 s` (`140.9±35.4`).
- **Laptop vs phone export effects:** Even for the same intended class, `mean_torso_dev` and `max_torso_dev` are consistently lower by `-3.2` to `-10.4 SD` on phone exports (`good`: `10.50°` vs `13.60°`; `elbow`: `8.94°` vs `12.51°`; `hip_swing`: `10.92°` vs `13.88°`; `spine_shoulder`: `11.14°` vs `15.17°`), while `mean_shoulder_tilt` / `max_shoulder_tilt` (`elbow`: `+12.6 SD` / `+7.1 SD`), `rom_elbow_angle` (`+1.7` to `+2.6 SD`), `min_elbow_angle` (`-3.0` to `-3.3 SD`), `max_upper_arm_dev`, `std_torso_dev`, and cadence (`duration_sec`, `rep_frames_count`) also shift strongly across camera setups / MediaPipe pipelines (`laptop` vs `iOS`).

## 3. Step 2 — Leave-One-Session-Out (22 Features)

Regularisation `C` tuned via inner 3-session LOSO (`LeaveOneGroupOut`, macro-F1 across 4 classes) inside training folds only. Confusion matrix order: `[good, elbow, hip_swing, spine_shoulder]` (rows=true, cols=pred).

- **Held-out `original`** (`367` rows, `189` unique `rep_number`s; tuned `C=0.01`):
  - Retrained (tuned `C=0.01`): **acc = 0.561**, CM = `[[200,0,0,0],[53,1,6,0],[54,0,3,0],[47,0,1,2]]` (recall: good `1.000`, elbow `0.017`, hip_swing `0.053`, spine_shoulder `0.040`)
  - Retrained (`C=1.0`): **acc = 0.594**, CM = `[[200,0,0,0],[19,0,41,0],[39,0,18,0],[45,0,5,0]]` (recall: good `1.000`, elbow `0.000`, hip_swing `0.316`, spine_shoulder `0.000`)
  - Original v1: *skipped (trained on `original`)*
- **Held-out `suffix_1`** (`66` rows, `35` unique `rep_number`s; tuned `C=50.0`):
  - Retrained (tuned `C=50.0`): **acc = 0.545**, CM = `[[1,0,9,0],[0,15,5,0],[0,1,19,0],[0,0,15,1]]` (recall: good `0.100`, elbow `0.750`, hip_swing `0.950`, spine_shoulder `0.062`)
  - Retrained (`C=1.0`): **acc = 0.485**, CM = `[[1,0,9,0],[0,11,9,0],[0,0,20,0],[0,0,16,0]]` (recall: good `0.100`, elbow `0.550`, hip_swing `1.000`, spine_shoulder `0.000`)
  - Original v1: **acc = 0.576**, CM = `[[2,3,5,0],[0,20,0,0],[0,4,16,0],[0,3,13,0]]` (recall: good `0.200`, elbow `1.000`, hip_swing `0.800`, spine_shoulder `0.000`)
- **Held-out `IMG_0740`** (`39` rows, `20` unique `rep_number`s; tuned `C=0.5`):
  - Retrained (tuned `C=0.5`): **acc = 0.359**, CM = `[[3,7,0,0],[0,10,0,0],[0,9,0,0],[0,7,2,1]]` (recall: good `0.300`, elbow `1.000`, hip_swing `0.000`, spine_shoulder `0.100`)
  - Retrained (`C=1.0`): **acc = 0.359**, CM = `[[3,7,0,0],[0,10,0,0],[0,9,0,0],[0,7,2,1]]`
  - Original v1: **acc = 0.282**, CM = `[[1,9,0,0],[0,10,0,0],[0,8,0,1],[0,10,0,0]]` (recall: good `0.100`, elbow `1.000`, hip_swing `0.000`, spine_shoulder `0.000`)
- **Held-out `IMG_0733`** (`20` rows, `10` unique `rep_number`s; tuned `C=0.01`):
  - Retrained (tuned `C=0.01`): **acc = 0.400**, CM = `[[0,0,0,0],[0,0,0,0],[5,3,2,0],[4,0,0,6]]` (recall: hip_swing `0.200`, spine_shoulder `0.600`)
  - Retrained (`C=1.0`): **acc = 0.450**, CM = `[[0,0,0,0],[0,0,0,0],[4,3,2,1],[3,0,0,7]]` (recall: hip_swing `0.200`, spine_shoulder `0.700`)
  - Original v1: **acc = 0.000**, CM = `[[0,0,0,0],[0,0,0,0],[0,10,0,0],[6,4,0,0]]` (recall: hip_swing `0.000`, spine_shoulder `0.000`)
- **Pooled across all 3 phone sessions (`125` rows):**
  - Retrained (tuned): **acc = 0.464**, macro-F1 = **0.419**
  - Retrained (`C=1.0`): **acc = 0.440**, macro-F1 = **0.403**
  - Original v1: **acc = 0.392**, macro-F1 = **0.296**

## 4. Step 3 — Report-Only Variant (19 Features, Torso-Lean Removed)

Removed `max_torso_dev`, `mean_torso_dev`, `std_torso_dev` (report only; not used for model selection):

- `original` (`367` rows, tuned `C=2.0`): **acc = 0.559** (`C=1.0`: `0.559`), CM = `[[200,0,0,0],[38,3,19,0],[55,0,2,0],[47,0,3,0]]`
- `suffix_1` (`66` rows, tuned `C=50.0`): **acc = 0.621** (`C=1.0`: `0.606`), CM = `[[0,0,10,0],[0,20,0,0],[0,1,19,0],[0,0,14,2]]`
- `IMG_0740` (`39` rows, tuned `C=0.05`): **acc = 0.487** (`C=1.0`: `0.513`), CM = `[[3,7,0,0],[0,10,0,0],[1,2,5,1],[1,4,4,1]]`
- `IMG_0733` (`20` rows, tuned `C=0.5`): **acc = 0.600** (`C=1.0`: `0.650`), CM = `[[0,0,0,0],[0,0,0,0],[7,1,2,0],[0,0,0,10]]`
- **Pooled 3 phone sessions (`125` rows, tuned):** **acc = 0.576**, macro-F1 = **0.517**.

## 5. Step 4 — Final Model on All Sessions

- Selected `C = 50.0` via 4-session LOSO macro-F1 (`0.4595`) on the 22-feature recipe only (ignoring Step 3).
- Fitted on all `492` rows and saved to `experiments/retrain_dec7/curl_form_classifier_retrained_dec7.joblib` (with `curl_form_classifier_retrained_dec7_meta.json`).
- **This saved model has no independent accuracy of its own; the LOSO numbers above are the only evidence.**

## Cross-session result (leave-one-session-out)

- **Scope & caveats:** Evaluation covers 4 sessions (`original` laptop export, `367` rows; phone exports `suffix_1` `66`, `IMG_0740` `39`, `IMG_0733` `20`), all from one person, with intended class labels (`UNVERIFIED` against independent video review). Each phone session has `5–10` physical reps per present class (`9–20` rows), with left and right arms stored as separate rows. **`IMG_0733` contains only `hip_swing` and `spine_shoulder` (`good` and `elbow` absent).**
- **Pooled 3 phone sessions (`125` rows, `65` physical reps) — sources: `task13_ablation_report.json`, `task16_variant_e_report.json`, `task17_variant_f_report.json`:**

| Variant | Features (`n`) | `class_weight` | Acc | Bal. Acc | `good` recall | `elbow` recall | `hip_swing` recall | `spine_shoulder` recall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | All 22 | `'balanced'` | 0.464 | 0.449 | 0.200 | 0.833 | 0.538 | 0.222 |
| B | 19 (drop `*_torso_dev`) | `'balanced'` | 0.576 | 0.544 | 0.150 | 1.000 | 0.667 | 0.361 |
| C | 17 (B minus `duration_sec`, `rep_frames_count`) | `'balanced'` | 0.616 | 0.606 | 0.400 | 1.000 | 0.718 | 0.306 |
| **D** | **15** (C minus `*_shoulder_tilt`) | `'balanced'` | **0.712** | **0.701** | 0.500 | 1.000 | 0.692 | 0.611 |
| E | 15 (same as D) | `None` | 0.696 | 0.693 | 0.550 | 1.000 | 0.667 | 0.556 |
| F | 18 (D + `*_torso_dev`) | `'balanced'` | 0.640 | 0.632 | 0.400 | 1.000 | 0.487 | 0.639 |

- **Best-performing variant tested & uncertainty (`task14_variant_d_uncertainty.json`, 2000 rep-clustered resamples):** Variant D (`15` features; drops `torso_dev`, `duration_sec`, `rep_frames_count`, `shoulder_tilt`) reached pooled phone accuracy **0.712** (`95% CI [0.625, 0.794]`), balanced accuracy **0.701** (`[0.635, 0.761]`), `good` recall **0.500** (`[0.500, 0.500]` — every one of the 10 physical `good` reps had 1 arm right and 1 wrong), and `hip_swing` recall **0.692** (`[0.538, 0.841]`). By phone fold (`task13_ablation_report.json`): `suffix_1` `0.833`, `IMG_0740` `0.513`, `IMG_0733` `0.700` (2 classes only). **Variant D was not frozen or wired into the app.**
- **Separate `original`-session fold caveat (`task14_variant_d_uncertainty.json`):** Holding out `original` (`367` rows) gave accuracy `0.572` (`bal_acc = 0.295`), only `+0.027` above the `"always good"` majority baseline (`0.545`).
- **Control tests & open limitations:** Switching `class_weight='balanced'` to `None` (Variant E, `task16_variant_e_report.json`) made no meaningful difference to `good` recall (`50%` vs `55%`, within noise on `20` rows). Adding `*_torso_dev` back into Variant D (Variant F, `task17_variant_f_report.json`) worsened phone `hip_swing` recall (`0.692 → 0.487`) and pooled accuracy (`0.712 → 0.640`), so torso lean as currently computed (angle from camera vertical) is not treated as a reliable cross-session hip-sway signal; recalibrating it (e.g., against a per-clip stand-still baseline) is unimplemented future work, not evaluated here. Across every variant tested, **`good` remains the weakest class** (never exceeding `55%` on phone sessions) and is an open limitation. No accuracy figure is claimed for any model; the app uses the original model.

### Per-arm 'good' result (Task 18)

From `variant_d_per_row_predictions.csv` across the phone sessions (`10` physical `good` reps: `5` in `suffix_1`, `5` in `IMG_0740`; none in `IMG_0733`), each physical rep had one arm predicted as `good` and the other arm misclassified:
- **Wrong arm side:** `right` in `7/10` reps and `left` in `3/10` reps (`suffix_1`: `4` right, `1` left; `IMG_0740`: `3` right, `2` left). This is not a consistent side, and the sample (`10` reps) is too small to call it a trend.
- **Wrong-arm predicted label:** `hip_swing` in `5/5` `suffix_1` reps, and `elbow` in `5/5` `IMG_0740` reps.
- **Cause:** `UNVERIFIED`; labels were not checked against video frames.

## Fresh-clip result and upper-arm shift (Tasks 22b-24)

- **Fresh phone clip (`fresh_1`, `39` rows; `10` good, `10` elbow, `9` hip_swing, `10` spine_shoulder; labels unverified against video):**
  - **Original model (`models/curl_form_classifier.joblib`, 22 features):** **46.2%** accuracy (`18/39`), `good` **0/10**, `hip_swing` **0/9**, `elbow` **10/10**, `spine_shoulder` **8/10**.
  - **`candidate_d15` (`experiments/retrain_dec7/candidate_d15.joblib`, 15 features):** **53.8%** accuracy (`21/39`), `good` **1/10**, `hip_swing` **0/9**, `elbow` **10/10**, `spine_shoulder` **10/10**.
- **Elbow-weight LOSO grid (`combined_5sessions.csv`, `531` rows, `C=0.1`, `class_weight='balanced'` × `elbow` factor `1.0 → 0.25`; `task23_report.json`):**
  - Lowering the `elbow` factor from `1.0` to `0.25` raised `fresh_1` fold accuracy from **53.8%** (`21/39`) to **74.4%** (`29/39`; intermediate steps: `0.75` → `59.0%` [`23/39`], `0.5` → `66.7%` [`26/39`]), while changing accuracy on the other three phone sessions (`125` rows) by one row (`95/125` = `76.0%` at `1.0`/`0.75`/`0.5` vs `96/125` = `76.8%` at `0.25`; 4-phone pooled accuracy `70.7%` → `76.2%`).
  - Because the `elbow` factor grid was proposed after seeing `fresh_1` results, **`fresh_1` is no longer an untouched test set**. **No model was saved or wired in.**
- **Upper-arm deviation shift across sessions (`combined_5sessions.csv`):**
  - Mean `max_upper_arm_dev` for `good` reps is about **19** in `original` (`19.19`, `n=200`) and `suffix_1` (`18.99`, `n=10`), vs. about **28** in `IMG_0740` (`28.09`, `n=10`) and `fresh_1` (`28.06`, `n=10`).
  - Mean `max_upper_arm_dev` for phone `elbow` reps is about **55–60** (`IMG_0740`: `54.63`, `n=10`; `suffix_1`: `57.07`, `n=20`; `fresh_1`: `59.54`, `n=10`).
  - **User video check:** `good` reps showed the elbow near the torso (user observation, not verified by code).
- **Interpretation:** Cause of the shift is `UNVERIFIED`. The **71.2%** Variant D figure above is selection-optimistic across the tested phone sessions; the fresh-clip result (`53.8%` for `candidate_d15`, `46.2%` for the original model) is the honest one.

## Frozen-model test on a second same-setup clip (Tasks 26-27)

- **Clip & labels:** New phone CSV `curlcoach_results_1796662621.csv`, `40` rows (`10` per class), recorded in the same place and distance as `fresh_1` (user statement). Labels by rep (`1–5` `good`, `6–10` `elbow`, `11–15` `spine_shoulder`, `16–20` `hip_swing`) were not checked against video (`UNVERIFIED`).
- **Results (`task27_report.json`, `task27_predictions.csv`):**
  - `original` (`models/curl_form_classifier.joblib`, 22 features): **17/40** (`42.5%`) — recall: `good` `5/10`, `elbow` `10/10`, `hip_swing` `1/10`, `spine_shoulder` `1/10`.
  - `candidate_d15` (`15` features, trained on 4 sessions): **30/40** (`75.0%`) — recall: `good` `5/10`, `elbow` `10/10`, `hip_swing` `6/10`, `spine_shoulder` `9/10`.
  - `candidate_d15_all5` (`15` features, trained on 5 sessions, factor `1.0`): **32/40** (`80.0%`) — recall: `good` `6/10`, `elbow` `10/10`, `hip_swing` `7/10`, `spine_shoulder` `9/10`.
  - `candidate_d15_elbow025` (`15` features, trained on 5 sessions, factor `0.25`): **34/40** (`85.0%`) — recall: `good` `6/10`, `elbow` `10/10`, `hip_swing` `9/10`, `spine_shoulder` `9/10`.
- **Pre-registered rule (`candidate_d15_elbow025` beats `candidate_d15_all5` by `>= 4` rows AND `elbow` recall `>= 8/10`):** **`+2` rows** (`34` vs `32`, `elbow` recall `10/10`) → **`FAIL`**. The `0.25` elbow penalty is **not adopted**.
- **Training exposure & failure pattern:** `original` and `candidate_d15` did not train on `fresh_1` or this clip; `candidate_d15_all5` and `candidate_d15_elbow025` did train on `fresh_1`, so their scores here are optimistic. In both `candidate_d15_all5` and `candidate_d15_elbow025`, **4 of 4** missed `good` rows were predicted as `hip_swing`.
- **Limitations:** Same-setup clips from one person are not independent. There is no laptop test on new clips and no different-setup phone test. Nothing has been wired into the app.
