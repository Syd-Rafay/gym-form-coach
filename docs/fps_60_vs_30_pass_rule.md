# 60 fps vs 30 fps Comparison — Pre-Registered Pass Rule

## Scope
- **Videos**: day-one Tests 1–5 and 8 (`data/testing/test1..5,8`), original files untouched:
  - Test 1: `testing_curls2.mov` (`good`)
  - Test 2: `testing_curls.mov` (`good`)
  - Test 3: `my_curls.mov` (`good`)
  - Test 4: `without_weights.mov` (`good`)
  - Test 5: `without_weights2.mov` (`good`)
  - Test 8: `swing2.mov` (`hip_swing`)
- **Pipeline**: existing offline pipeline (`src/main.py` via `parse_args` + `run_pipeline` + `src/batch/aggregation.py:extract_rep_features_from_csvs`), run twice per video on the same machine and identical settings:
  1. `all_frames` (every frame, native timestamps)
  2. `every_second_frame` (every 2nd frame, real source timestamps preserved via `fps = source_fps / 2`)
- **Models** (no retraining, no threshold changes):
  1. Frozen original classifier: `models/curl_form_classifier.joblib` (22 features) — scored at 60 fps, at 30 fps as-is, and at 30 fps with `rep_frames_count` doubled (`× 2`).
  2. `candidate_d15`: `../gym-form-coach-retrain-sessions/experiments/retrain_dec7/candidate_d15.joblib` (15 features) — scored at 60 fps and 30 fps.
- **Row filter**: exclude rows with `discard_reason == "ABORTED_RETURNED_TO_REST"`, matching `src/inference/analyze_video.py`.

## Pass Rule
**30 fps passes (`PASS`) if and only if:**
1. Every video (Tests 1–5 and 8) has the **exact same rep count** (kept rows) at 30 fps as at 60 fps.
2. For **each** model (`original` as-is and `candidate_d15`), total correct rows across all 6 videos fall by **no more than 4** (`correct_60 - correct_30 <= 4`).

Otherwise the verdict is **`FAIL`**.
`original` at 30 fps with `rep_frames_count × 2` is reported alongside as-is for diagnostic comparison.

## Reported Metrics (per video and model)
- Rep count (60 vs 30)
- Correct rows (60 vs 30, delta)
- Predictions that changed (paired by `(arm, rep_number)`)
- Difference in peak elbow angle (`min_elbow_angle`) per rep (30 fps minus 60 fps)
- Total processing time (seconds)
- Pose time per frame (ms/frame)
- Overall `PASS` or `FAIL` verdict

## Execution Guard
Do **not** run `scripts/compare_fps_60_vs_30.py` on any video until the user prompt explicitly includes `VIDEO PROCESSING APPROVED` with clip names, engine, frame/time range, and time limit (see `docs/agent_rule_no_video_reprocessing.md`).

## Results
See [fps_60_vs_30_results.md](./fps_60_vs_30_results.md).
