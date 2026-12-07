# TASK 23 — Fresh-Clip Elbow Diagnostic & 5-Session LOSO Elbow-Weight Grid

> **Warning:** After being included and evaluated inside this 5-session leave-one-session-out grid, **`fresh_1` is no longer an untouched test set.** No model was saved or selected in this task.

## 1. Read-Only Diagnostic on `fresh_1` (`39` rows)

- **Original v1 (`models/curl_form_classifier.joblib`, 22 features):** `29` rows predicted `"elbow"` — **`29` confident (`> 0.80`)**, `0` marginal (`< 0.60`), `0` in `[0.60, 0.80]`. All `10` misclassified `good` rows had `P(elbow) = 0.9594–0.9998`, and all `9` misclassified `hip_swing` rows had `P(elbow) = 0.9417–1.0000`.
- **Candidate `d15` (`experiments/retrain_dec7/candidate_d15.joblib`, 15 features):** `26` rows predicted `"elbow"` — **`16` confident (`> 0.80`)**, **`6` marginal (`< 0.60`)**, `4` in `[0.60, 0.80]`.
  - True `elbow` (`10` rows): all `10` have `P(elbow) >= 0.9986`.
  - Misclassified `good` (`8` rows): `P(elbow) = 0.3134–0.7869` (`5` `< 0.60`, `3` in `[0.60, 0.80]`, `0` `> 0.80`).
  - Misclassified `hip_swing` (`8` rows): `P(elbow) = 0.4203–0.9929` (`6` `> 0.80`, `1` in `[0.60, 0.80]`, `1` `< 0.60`).

*(Full 29-row and 26-row probability/margin lists are stored in `task23_report.json`.)*

## 2. Combined 5-Session Dataset

- `experiments/retrain_dec7/combined_5sessions.csv`: `531` rows (`combined_sessions_dec7.csv` `492` rows + `fresh_1` `39` rows using Task 22b labels).

## 3. 5-Session LOSO Grid (`C = 0.1`, Variant D 15 features, `class_weight='balanced'` × `elbow` factor)

Confusion matrix order: `[good, elbow, hip_swing, spine_shoulder]`. No factor is selected from `fresh_1` alone; all 4 grid rows are shown:

| `elbow` factor | 4-Phone Pool Acc (`n=164`) | 4-Phone `pred_elbow` | 4-Phone Recall (`good / elbow / hip / spine`) | `fresh_1` Acc (`n=39`) | `fresh_1` `pred_elbow` | `fresh_1` Recall (`good / elbow / hip / spine`) | `fresh_1` CM |
| ---: | ---: | ---: | --- | ---: | ---: | --- | --- |
| `1.0` | 0.707 | 65 | `0.433 / 1.000 / 0.625 / 0.717` | 0.538 | 26 | `0.100 / 1.000 / 0.000 / 1.000` | `[[1,8,1,0],[0,10,0,0],[0,8,0,1],[0,0,0,10]]` |
| `0.75` | 0.720 | 59 | `0.500 / 1.000 / 0.625 / 0.717` | 0.590 | 22 | `0.300 / 1.000 / 0.000 / 1.000` | `[[3,4,3,0],[0,10,0,0],[0,8,0,1],[0,0,0,10]]` |
| `0.5` | 0.738 | 56 | `0.533 / 1.000 / 0.667 / 0.717` | 0.667 | 19 | `0.400 / 1.000 / 0.222 / 1.000` | `[[4,3,3,0],[0,10,0,0],[0,6,2,1],[0,0,0,10]]` |
| `0.25` | 0.762 | 49 | `0.700 / 1.000 / 0.667 / 0.696` | 0.744 | 16 | `0.600 / 1.000 / 0.333 / 1.000` | `[[6,1,3,0],[0,10,0,0],[0,5,3,1],[0,0,0,10]]` |
