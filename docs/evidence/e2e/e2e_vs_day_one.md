# End-to-End App Upload vs. Day-One Predictions Comparison

**Date:** 2026-11-17  
**Execution Context:** Real video upload through FastAPI endpoint (`POST /api/analyze`) with SSE event streaming.  
**Classifier:** Logistic Regression fit on 367 training rows (`models/curl_form_classifier.joblib`).  

---

## 1. Test 1 (`testing_curls2.mov`) Real Upload Comparison

- **Video Path:** `data/testing/test1/testing_curl_input/testing_curls2.mov`
- **Processing Time:** 269.76s (SSE stages: `started` -> `extraction_done` (50%) -> `filtering_done` (75%) -> `predicting` (90%) -> `done` (100%))
- **Status:** HTTP 200 / `status: "ok"`, exactly 20 repetition rows extracted (10 left arm, 10 right arm).

### Per-Class Counts Comparison

| Class | App Upload Output (`testing_curls2_result.json`) | Day-One Offline CSV (`day_one_predictions.csv`) | Delta |
| :--- | :---: | :---: | :---: |
| **`good`** | 12 (60%) | 14 (70%) | -2 |
| **`elbow`** | 5 (25%) | 2 (10%) | +3 |
| **`hip_swing`** | 3 (15%) | 3 (15%) | 0 |
| **`spine_shoulder`** | 0 (0%) | 1 (5%) | -1 |
| **Total Rows** | **20** | **20** | **0** |

### Row-by-Row Differences (4 / 20 rows differ)

Matching keys on `(rep_number, arm)`:

1. **Rep 1 Left:**
   - Day-One Prediction: `hip_swing`
   - App Upload Prediction: `elbow` ($P(\text{elbow})=0.4901$, $P(\text{hip})=0.4881$, $P(\text{good})=0.0168$)
   - *Note:* Extremely close tie between `elbow` and `hip_swing` ($\Delta P = 0.002$).
2. **Rep 2 Right:**
   - Day-One Prediction: `spine_shoulder`
   - App Upload Prediction: `hip_swing` ($P(\text{hip})=0.4883$, $P(\text{spine})=0.4121$, $P(\text{good})=0.0736$)
   - *Note:* Borderline probabilities between secondary fault classes.
3. **Rep 6 Left:**
   - Day-One Prediction: `good`
   - App Upload Prediction: `elbow` ($P(\text{elbow})=0.5756$, $P(\text{good})=0.3843$)
4. **Rep 7 Left:**
   - Day-One Prediction: `good`
   - App Upload Prediction: `elbow` ($P(\text{elbow})=0.5746$, $P(\text{good})=0.3270$)

**Matching Rows:** 16 / 20 rows (80.0%) perfectly match between real-time app extraction and the static day-one offline run.

---

## 2. Tests 2 through 8 Status

Per instructions (to avoid prolonged CPU/GPU heating and redundant MediaPipe passes):
- **Tests 2–8 were not re-run through video upload, scored from saved CSVs instead.**
- Ground-truth saved CSV features from `data/testing/` were verified directly via `scripts/eval_day_one.py` (see `docs/evidence/e2e/csv_rescore.txt`).
