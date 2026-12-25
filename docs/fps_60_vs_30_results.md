# 60 fps vs 30 fps Comparison — Results

## 1. Question, Method & Setup

**Question:** Does processing recorded bicep-curl videos at 30 fps (every second frame, real timestamps preserved) preserve rep counts and classifier accuracy relative to 60 fps (all frames)?

- **Pre-registered pass rule:** [fps_60_vs_30_pass_rule.md](./fps_60_vs_30_pass_rule.md), committed at `821167c` on branch `docker` before any video was processed. — `OBSERVED`
- **Engine:** MediaPipe Pose (`mp.solutions.pose.Pose`), `model_complexity=2`, `static_image_mode=False`, `smooth_landmarks=True`, `min_detection_confidence=0.7`, `min_tracking_confidence=0.7` (existing offline pipeline via `src/main.py` + `src/batch/aggregation.py`). — `OBSERVED`
- **Method:** Same machine, identical flags (`--direct-active`, `--skip-practice-calibration`, `--target-reps 999`, `--playback-speed 0.0`, `--filter-cutoff 6.0`, `--filter-order 4`, `--batch-mode`, `--max-missing-frames 180`, `--max-missing-duration 3.0`, `--headless`).
  - **60 fps pass (`step=1`):** every frame, native timestamps.
  - **30 fps pass (`step=2`):** `EverySecondFrameCamera` skips every intervening frame with `grab_frame()` and reports `fps = source_fps / 2.0`, preserving real source timestamps (`0, 2/fps, 4/fps, ...`). `src/recording/filter.py` infers the effective sample rate (`~30 Hz`) from `timestamp_sec`. — `OBSERVED`
- **Videos** (day-one Tests 1–5 and 8; originals untouched):
  - Test 1: `data/testing/test1/testing_curl_input/testing_curls2.mov` (`good`)
  - Test 2: `data/testing/test2/testing_curl_input2/testing_curls.mov` (`good`)
  - Test 3: `data/testing/test3/testing_curl_input3/my_curls.mov` (`good`)
  - Test 4: `data/testing/test4/testing_curl_input4/without_weights.mov` (`good`)
  - Test 5: `data/testing/test5/testing_curl_input5/without_weights2.mov` (`good`)
  - Test 8: `data/testing/test8/testing_curl_input8/swing2.mov` (`hip_swing`)
- **Model SHA-256 checksums** (frozen, no retraining, no threshold changes):
  - Original classifier (`models/curl_form_classifier.joblib`, 22 features):
    `fdeb6c5ef0d138db5c6d3474ac9f5c2a4d247519f6fcb161146d059fffc627a4`
  - `candidate_d15` (`../gym-form-coach-retrain-sessions/experiments/retrain_dec7/candidate_d15.joblib`, 15 features):
    `72fc314743d6d30d3d564b69ca044a08d8b6fd8353e2983f7361787758ff96ba`
- **Command used:**
  ```bash
  mkdir -p data/fps_60_vs_30_output && .venv/bin/python -u scripts/compare_fps_60_vs_30.py 2>&1 | tee data/fps_60_vs_30_output/run.log
  ```
- **Saved machine-readable report:** `data/fps_60_vs_30_output/comparison_report.json` (on local branch `docker`, commit `ff69e73`; wall-clock run duration: 45m 55s, exit code `0`). — `OBSERVED`

---

## 2. Verdict: **FAIL**

Under the committed rule (`821167c`), **30 fps fails** both criteria: — `OBSERVED`
1. **Rep count match (all videos):** **Failed** — **Test 3** (`my_curls.mov`) produced **20** reps at 60 fps vs **21** reps at 30 fps.
2. **Correct-row drop ≤ 4 per model:** **Failed** — the frozen original model (as-is) fell from **97** of 120 correct at 60 fps to **66** correct at 30 fps (**drop = 31**). *(Nuance: at 30 fps there were 121 total rows because of Test 3's extra rep, so 66 of 121 rows were correct; the drop in correct-row count is `97 - 66 = 31`.)*

---

## 3. Primary Results

- **`candidate_d15`:** **35** correct at 60 fps → **44** correct at 30 fps (**drop = −9**, i.e., +9 higher). — `OBSERVED`
- **Total wall-clock processing time:** **1782.6 s** (60 fps) → **963.6 s** (30 fps) — exact sums: `1782.568 s` and `963.590 s`. — `OBSERVED`
- **No discrepancy** with the summary numbers requested (`FAIL`, Test 3 `20` vs `21`, original `97` → `66`, `candidate_d15` `35` → `44`, total time `1782.6 s` → `963.6 s`). — `OBSERVED`

### Per-Video Table — `OBSERVED`

| Video (Label) | Reps (60 / 30) | Total Time (60 / 30) | Pose Time/Frame (60 / 30) | Peak Elbow \|30−60\| Mean / Max (deg) | Orig As-Is Correct (60→30, chg) | `candidate_d15` Correct (60→30, chg) |
|---|---|---|---|---|---|---|
| **Test 1** `testing_curls2.mov` (`good`) | 20 / 20 | 370.321s / 209.647s | 115.368 ms / 132.952 ms | 1.002° / 2.500° | 14→7 (chg 9) | 4→4 (chg 0) |
| **Test 2** `testing_curls.mov` (`good`) | 20 / 20 | 324.882s / 144.120s | 101.233 ms / 89.168 ms | 1.851° / 5.200° | 20→2 (chg 18) | 2→7 (chg 12) |
| **Test 3** `my_curls.mov` (`good`) | **20 / 21** | 290.782s / 174.090s | 91.084 ms / 110.113 ms | 6.238° / 37.730° | 20→21 (chg 0*) | 10→10 (chg 5*) |
| **Test 4** `without_weights.mov` (`good`) | 20 / 20 | 243.205s / 130.165s | 101.398 ms / 107.517 ms | 2.111° / 9.930° | 4→0 (chg 4) | 0→2 (chg 2) |
| **Test 5** `without_weights2.mov` (`good`) | 20 / 20 | 340.928s / 197.697s | 88.470 ms / 102.920 ms | 6.016° / 12.570° | 20→16 (chg 4) | 1→4 (chg 3) |
| **Test 8** `swing2.mov` (`hip_swing`) | 20 / 20 | 212.450s / 107.871s | 89.535 ms / 90.164 ms | 5.317° / 12.530° | 19→20 (chg 1) | 18→17 (chg 1) |
| **TOTAL** | **120 / 121** | **1782.6s / 963.6s** | — | — | **97→66 (drop 31)** | **35→44 (drop −9)** |

*\*Test 3 `chg` counts are over the 20 inner-joined `(arm, rep_number)` pairs; the 21st rep at 30 fps is unpaired.*

### 60 fps Re-Run vs Saved Day-One CSVs — `OBSERVED`

| Video (Label) | Reps (Day-1 / 60 fps) | Orig Correct (Day-1 / 60 fps, diff preds) | `candidate_d15` Correct (Day-1 / 60 fps, diff preds) |
|---|---|---|---|
| **Test 1** (`good`) | 20 / 20 | 14 / 14 (0) | 4 / 4 (0) |
| **Test 2** (`good`) | 20 / 20 | 20 / 20 (0) | 2 / 2 (0) |
| **Test 3** (`good`) | 20 / 20 | 20 / 20 (0) | 10 / 10 (0) |
| **Test 4** (`good`) | 20 / 20 | 5 / 4 (1) | 3 / 0 (3) |
| **Test 5** (`good`) | 20 / 20 | 20 / 20 (0) | 3 / 1 (2) |
| **Test 8** (`hip_swing`) | 20 / 20 | 19 / 19 (2) | 16 / 18 (2) |
| **TOTAL** | **120 / 120** | **98 / 97** | **38 / 35** |

---

## 4. Post-Hoc Findings (Diagnostic Only — Do Not Change Verdict)

- **Doubling `rep_frames_count` for the frozen original model at 30 fps:** restores total correct rows from `66/121` to **`98/121`** (`drop = −1`, i.e., +1 vs `97/120` at 60 fps; per video: Test 1 `14→14`, Test 2 `20→19`, Test 3 `20→21`, Test 4 `4→4`, Test 5 `20→20`, Test 8 `19→20`; only 3 changed predictions across paired rows). This indicates that the 31-row drop in the original model is driven primarily by `rep_frames_count` halving at 30 fps. — `OBSERVED` (count) / `INFERENCE` (cause)
- **Subsampling 60 fps angles + re-filtering at 30 Hz (`sub60 − full60`, same 60 fps rep boundaries):** changes peak elbow angle (`min_elbow_angle`) by only **0.031° to 0.342° mean** (`0.03` to `0.34` degrees):
  - Test 1: mean `0.031°`, max `0.094°`
  - Test 2: mean `0.131°`, max `0.719°`
  - Test 3: mean `0.342°`, max `3.752°`
  - Test 4: mean `0.101°`, max `0.771°`
  - Test 5: mean `0.148°`, max `1.097°`
  - Test 8: mean `0.239°`, max `1.392°`
  — `OBSERVED`
- **Actual MediaPipe 30 fps run vs subsampled 60 fps (`run30 − sub60`, same 60 fps rep boundaries):**
  - Test 1: mean `0.988°`, max `2.507°`
  - Test 2: mean `1.831°`, max `5.050°`
  - Test 3: mean `3.571°`, max `35.216°`
  - Test 4: mean `2.179°`, max `10.702°`
  - Test 5: mean `6.114°`, max `13.075°`
  - Test 8: mean `5.466°`, max `13.770°`
  The larger peak-angle differences appear when **MediaPipe itself runs on 30 fps frames**, not from frame subsampling or the Butterworth filter. — `INFERENCE`

---

## 5. Test 3 Extra Rep

- The extra 21st rep at 30 fps is **`right #4`** (`14.645 – 16.996 s`, `duration = 2.35 s`, `min_elbow_angle = 90.03°`, `rom_elbow_angle = 70.34°`, `quality_status = VALID`). — `OBSERVED`
- It completely overlaps **`right #3`** (`15.115 – 16.962 s`, `duration = 1.85 s`, `min_elbow_angle = 90.03°`, `rom_elbow_angle = 67.60°`, `quality_status = VALID`): **one physical curl was counted twice**. — `OBSERVED`
- After re-pairing by timestamp (setting aside extra `right #4`):
  - Left arm (10/10): mean `|Δ| = 1.015°`, max `2.070°`.
  - Right arm (10/10): midpoint alignment `0.000–0.109 s`; the `−37.73°` and `+21.19°` naive-join spikes disappear. Only two genuine angle differences remain: `60#3` vs `30#3` (`125.46°` vs `90.03°`, `−35.43°`) and `60#7` vs `30#8` (`116.63°` vs `103.17°`, `−13.46°`, `recovered_occlusion`). — `OBSERVED`

---

## 6. Limits

1. **One person** in all six recordings (consistent with `D10`). — `OBSERVED`
2. **Class imbalance in this test set:** five `good` recordings and one `hip_swing` recording; **no `elbow` flare** recording and no `spine_shoulder` recording. — `OBSERVED`
3. **60 fps re-runs did not exactly match saved day-one results** on Tests 4, 5, and 8 (1–3 changed predictions per video; `98` vs `97` for original, `38` vs `35` for `candidate_d15`; rep counts all matched 20/20). Cause is unknown (`UNCERTAIN`; consistent with documented re-extraction drift `D11`). — `OBSERVED`
4. **No video ground-truth check of angles:** neither 60 fps nor 30 fps elbow angles were verified against manual frame inspection or external motion capture, so larger peak-angle deltas (e.g., Test 3 `right #3` and `right #7`) do not prove which frame rate is closer to true anatomy. — `OBSERVED`

---

## 7. Open Questions & Next Steps

- **Open:** What triggered the duplicate `VALID` rep (`right #4` overlapping `right #3`) in Test 3 at 30 fps? (Related to parked `P1`.) — `UNCERTAIN`
- **Open:** Why did MediaPipe Pose (`model_complexity=2`, `smooth_landmarks=True`) diverge by 5–13° peak angle on Tests 5 and 8 when fed 30 fps instead of 60 fps? — `UNCERTAIN`
- **Next steps (not executed):**
  - Do not adopt 30 fps as a drop-in replacement for the frozen original model without addressing `rep_frames_count` frame-rate dependence (`D3`/`D4`).
  - If 30 fps is revisited, test on a broader multi-subject set including `elbow` and `spine_shoulder` faults, and manually inspect the Test 3 `right #3` / `right #7` frames to establish ground-truth angles.
