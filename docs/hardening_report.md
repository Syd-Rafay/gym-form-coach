# Hardening report

## Stage 1 — fresh-clone reproduction check

Base: `docker` at `bf812dc589d2a65150d09edb6a4d1f9087f8c5b7`.

Fresh clone: a temporary clone under `$TMPDIR`.

### Passed

- Cloned the repository branch and created a new Python 3.11.9 virtual environment.
- Node.js was available (`v24.18.0`).

### Failed in the original README check

- README backend start command: `.venv/bin/uvicorn src.api.server:app --port 8000` exited 127 because `uvicorn` was not installed in the new environment.
- README frontend start command: `pnpm --prefix frontend dev` exited 1 because Corepack could not read its cache's `lastKnownGood.json` (`EPERM`).
- README evaluation command: `.venv/bin/python scripts/eval_day_one.py` failed with `ModuleNotFoundError: No module named 'numpy'`.

At that time the README assumed the virtual environment was already set up, without a dependency-install step.

### Resolution check

- The README now creates `.venv`, installs `requirements.txt`, and launches Uvicorn through `.venv/bin/python -m uvicorn`. The pinned runtime requirements include `uvicorn==0.54.0` and `numpy==1.26.4`; in the fresh validation environment, `python -m uvicorn --version` and `import numpy` both succeeded. The saved-data test suite and `pip check` also passed. The server was not launched.
- The README now includes `pnpm --dir frontend install --frozen-lockfile` before `pnpm --dir frontend dev`. Corepack failed before pnpm could process the original command, so the updated frontend commands remain unverified in this sandbox.
- The evaluation command was not rerun because it refits the evaluation model; its missing package is supplied by the README's runtime install step.

### UNVERIFIED

- Whether frontend installation/startup succeeds outside the sandbox or whether the Corepack permission error reproduces there.

## Commit hashes

- Docker base: `bf812dc589d2a65150d09edb6a4d1f9087f8c5b7`
- Stage 1 fresh-clone findings: `ad84bc3efdfb0c7bc0801945818885a8e7ca1c7b`

## Stage 2 — dependency pins

### Passed

- Confirmed every package in `requirements.txt` uses an exact `==` pin, including `scikit-learn==1.9.0`.
- Added exact pins for pytest and its test-only dependencies in `requirements-dev.txt`; it includes the pinned runtime requirements.
- Confirmed the frontend has both npm and pnpm lockfiles with resolved package versions.

### UNVERIFIED

- A clean full dependency installation was not run during this stage.

### Commit

- Stage 2 dependency pins: `e39c45d92c2ce4d7ad8cfdd11039766a6bcd2bc5`

## Stage 3 — saved-file regression tests

### Passed

- Installed the pinned runtime and development requirements in a fresh temporary Python 3.11 environment; `pip check` reported no broken requirements.
- Rebuilt the four training feature sources from their saved `angles.csv` files: 367 rows and exact equality across the 22 model features.
- Verified both saved model SHA-256 hashes and recomputed predictions against `docs/day_one_predictions.csv` for all saved test sessions; predictions matched.
- Verified the metadata feature order matches the saved training table's feature order.
- Uploaded the saved Test 4 CSV through the FastAPI endpoint and verified the returned 20 rows and byte-identical persisted CSV in a temporary test directory.
- Rep-counter unit tests passed, including rest, partial, missing-frame, and consecutive-curl cases.
- Saved Test 3 evidence confirms 20 original rep boundaries (10 per arm); the results report documents 20 vs 21 at 30 fps.

### Expected failure

- `test_unlabeled_saved_video_row_is_rejected_from_training` is `XFAIL`: the training evaluation helper currently maps a saved `"unlabeled"` row to `"good"`. This known issue is recorded in this report; no behavior was changed.

### UNVERIFIED

- The 30 fps Test 3 extra rep could not be exercised directly: its 30 fps boundary CSV is not saved in this branch. The test only checks the saved 60 fps boundaries and the recorded 20/21 result; no video was processed.

### Validation

- `pip check`: passed.
- `pytest -q tests/test_hardening_saved_artifacts.py tests/test_curl_state_machine.py`: 24 passed, 1 expected-fail.

### Commit

- Stage 3 saved-file tests: `118bae3b4868202c483919a3f640cdd1b8598345`

## Stage 4 — GitHub Actions

### Passed

- Added a push/pull-request workflow that installs `requirements-dev.txt` and runs only the saved-artifact tests and rep-counter unit tests.
- YAML syntax validation passed; the exact test command passed locally in Stage 3 with 24 passed and 1 expected-fail. The selected tests read saved CSVs and do not process videos.

### UNVERIFIED

- The hosted GitHub Actions job has not run; this branch is local-only and was not pushed.

### Commit

- Stage 4 CI workflow: `86570d6a701f6b54a0a42b979021a4b58428bee2`

## Stage 5 — laptop/iPhone feature-code comparison

Compared the laptop app's `analyze_video -> batch_process_videos -> src.main` path with the iPhone implementation at [`ios-port`, commit `ec065c2657c86d028b2356382e0d0e92cd9b379c`](https://github.com/Syd-Rafay/gym-form-coach/tree/ec065c2657c86d028b2356382e0d0e92cd9b379c/ios). This was a source comparison only; no videos were processed.

### Differences observed

- **Pose runtime and gating:** Python uses MediaPipe Solutions `Pose`, with offline `model_complexity=2`, detection/tracking confidence `0.7`, and `smooth_landmarks=True` ([`estimator.py`](../src/pose/estimator.py#L17-L40), [`main.py`](../src/main.py#L316-L323)). iOS uses MediaPipe Tasks with `pose_landmarker_heavy.task`, one pose, video mode, and detection, presence, and tracking confidence all `0.7`; Python's constructor has no pose-presence option, and the iOS options expose no equivalent `smooth_landmarks` setting ([`PoseLandmarkerRunner.swift`](https://github.com/Syd-Rafay/gym-form-coach/blob/ec065c2657c86d028b2356382e0d0e92cd9b379c/ios/CurlCoach/CurlCoach/PoseLandmarkerRunner.swift#L40-L54)). **Prediction impact:** Could alter landmarks and model features, so it could change predictions. Exact asset equivalence and smoothing/output parity are **UNVERIFIED**.
- **Frame input:** Both paths target an aspect-preserving maximum of 1280x720, but Python resizes decoded OpenCV frames with `INTER_AREA`; iOS reads BGRA samples through `AVAssetReader` and scales through Core Image/Lanczos ([`main.py`](../src/main.py#L95-L110), [`camera.py`](../src/camera/camera.py#L148-L162), [`VideoFileAnalyzer.swift`](https://github.com/Syd-Rafay/gym-form-coach/blob/ec065c2657c86d028b2356382e0d0e92cd9b379c/ios/CurlCoach/CurlCoach/VideoFileAnalyzer.swift#L387-L405), [resize path](https://github.com/Syd-Rafay/gym-form-coach/blob/ec065c2657c86d028b2356382e0d0e92cd9b379c/ios/CurlCoach/CurlCoach/VideoFileAnalyzer.swift#L663-L676), [Core Image scaling](https://github.com/Syd-Rafay/gym-form-coach/blob/ec065c2657c86d028b2356382e0d0e92cd9b379c/ios/CurlCoach/CurlCoach/VideoFileAnalyzer.swift#L718-L753)). Python rotates using OpenCV capture rotation and converts BGR to RGB; iOS reads track orientation transforms and passes processed BGRA pixel buffers to `MPImage` ([`camera.py`](../src/camera/camera.py#L97-L121), [`estimator.py`](../src/pose/estimator.py#L58-L66), [`VideoFileAnalyzer.swift`](https://github.com/Syd-Rafay/gym-form-coach/blob/ec065c2657c86d028b2356382e0d0e92cd9b379c/ios/CurlCoach/CurlCoach/VideoFileAnalyzer.swift#L387-L395), [MPImage conversion](https://github.com/Syd-Rafay/gym-form-coach/blob/ec065c2657c86d028b2356382e0d0e92cd9b379c/ios/CurlCoach/CurlCoach/VideoFileAnalyzer.swift#L469-L477)). Python uses `CAP_PROP_POS_MSEC` with an FPS/frame-index fallback, while iOS uses presentation timestamps and passes millisecond timestamps to MediaPipe ([`camera.py`](../src/camera/camera.py#L164-L179), [`VideoFileAnalyzer.swift`](https://github.com/Syd-Rafay/gym-form-coach/blob/ec065c2657c86d028b2356382e0d0e92cd9b379c/ios/CurlCoach/CurlCoach/VideoFileAnalyzer.swift#L439-L477)). **Prediction impact:** Could change pose output, timing, filtering, or rep segmentation and thus predictions; this was not measured end to end.
- **Geometry:** The 2D/3D angle, vertical-angle, torso, shoulder-tilt, and lateral-distance formulas are algebraically equivalent in the inspected code ([`angle.py`](../src/geometry/angle.py#L15-L140), [`metrics.py`](../src/geometry/metrics.py#L98-L230), [`Geometry.swift`](https://github.com/Syd-Rafay/gym-form-coach/blob/ec065c2657c86d028b2356382e0d0e92cd9b379c/ios/CurlCore/Sources/CurlCore/Geometry.swift#L70-L124), [angle helpers](https://github.com/Syd-Rafay/gym-form-coach/blob/ec065c2657c86d028b2356382e0d0e92cd9b379c/ios/CurlCore/Sources/CurlCore/Geometry.swift#L230-L263)). Both use a `0.7` image-landmark threshold in the offline paths. For elbow 3D angles, Python validates image-landmark visibility, then reads world coordinates without a world-visibility threshold; iOS also requires each world landmark to pass `0.7` ([`joint_angles.py`](../src/geometry/joint_angles.py#L104-L127), [`Geometry.swift`](https://github.com/Syd-Rafay/gym-form-coach/blob/ec065c2657c86d028b2356382e0d0e92cd9b379c/ios/CurlCore/Sources/CurlCore/Geometry.swift#L177-L210)). `body_scale` also has different guards: Python requires valid geometry and shoulder width over `0.05`; iOS only rejects width over `0.85` before clamping ([`metrics.py`](../src/geometry/metrics.py#L157-L164), [`Geometry.swift`](https://github.com/Syd-Rafay/gym-form-coach/blob/ec065c2657c86d028b2356382e0d0e92cd9b379c/ios/CurlCore/Sources/CurlCore/Geometry.swift#L119-L125)). **Prediction impact:** The shared formulas themselves should not diverge; the visibility and scale-guard differences could change values or row eligibility and therefore a prediction on affected inputs.
- **Filtering:** Both use a fourth-order, 6 Hz, zero-phase Butterworth filter, infer the sampling rate, interpolate missing samples, restore missing values, and bypass series with fewer than 30 valid samples ([`filter.py`](../src/recording/filter.py#L65-L70), [`filter.py`](../src/recording/filter.py#L126-L143), [`AngleFilter.swift`](https://github.com/Syd-Rafay/gym-form-coach/blob/ec065c2657c86d028b2356382e0d0e92cd9b379c/ios/CurlCore/Sources/CurlCore/AngleFilter.swift#L34-L123)). Python delegates SOS design and filtering to SciPy; iOS independently implements the SOS coefficients, padding, and forward/reverse passes ([`filter.py`](../src/recording/filter.py#L80-L106), [`AngleFilter.swift`](https://github.com/Syd-Rafay/gym-form-coach/blob/ec065c2657c86d028b2356382e0d0e92cd9b379c/ios/CurlCore/Sources/CurlCore/AngleFilter.swift#L91-L123), [SOS implementation](https://github.com/Syd-Rafay/gym-form-coach/blob/ec065c2657c86d028b2356382e0d0e92cd9b379c/ios/CurlCore/Sources/CurlCore/AngleFilter.swift#L177-L223)). **Prediction impact:** Numerical differences could change an input near a classifier boundary; measured parity is **UNVERIFIED**.
- **Rep boundaries and quality metadata:** The checked-in Python profile sets wave peak/rest/minimum-duration values to `100`/`135`/`1.0`, matching iOS constants ([`ideal_curl_profile.json`](../data/ideal_curl_profile.json#L266-L274), [`main.py`](../src/main.py#L517-L554), [`RepDetection.swift`](https://github.com/Syd-Rafay/gym-form-coach/blob/ec065c2657c86d028b2356382e0d0e92cd9b379c/ios/CurlCore/Sources/CurlCore/RepDetection.swift#L38-L45)). However, Python's batch recorder replaces a same-arm boundary whose start is within `0.2` seconds, while the inspected iOS tracker appends each emitted event ([`recorder.py`](../src/recording/recorder.py#L206-L226), [`RepDetection.swift`](https://github.com/Syd-Rafay/gym-form-coach/blob/ec065c2657c86d028b2356382e0d0e92cd9b379c/ios/CurlCore/Sources/CurlCore/RepDetection.swift#L391-L410)). Python's rep-validation path records multiple movement/validity faults in batch mode; iOS's boundary builder assigns a rejection status only for wrist-to-shoulder distance, although it adds a too-fast fault to quality metadata ([`curl_state_machine.py`](../src/exercise/curl_state_machine.py#L1229-L1375), [`RepDetection.swift`](https://github.com/Syd-Rafay/gym-form-coach/blob/ec065c2657c86d028b2356382e0d0e92cd9b379c/ios/CurlCoach/CurlCoach/RepDetection.swift#L434-L476)). **Prediction impact:** These differences could change boundaries, retained rows, or features and therefore predictions; actual prediction changes were not measured.
- **Aggregation edge cases and metadata:** For valid, finite series, both compute the same selected-frame min/max/range, mean, population standard deviation, and two-/three-decimal formatting ([`aggregation.py`](../src/batch/aggregation.py#L199-L330), [`FeatureAggregation.swift`](https://github.com/Syd-Rafay/gym-form-coach/blob/ec065c2657c86d028b2356382e0d0e92cd9b379c/ios/CurlCore/Sources/CurlCore/FeatureAggregation.swift#L38-L153)). Python's parser accepts infinities while Swift explicitly drops non-finite values; Python defaults missing boundary fields to zero and can fall back to a raw CSV, while Swift drops boundaries missing required fields and aggregates the pipeline's filtered rows only ([`aggregation.py`](../src/batch/aggregation.py#L126-L176), [`aggregation.py`](../src/batch/aggregation.py#L199-L250), [`FeatureAggregation.swift`](https://github.com/Syd-Rafay/gym-form-coach/blob/ec065c2657c86d028b2356382e0d0e92cd9b379c/ios/CurlCore/Sources/CurlCore/FeatureAggregation.swift#L40-L70), [finite-value handling](https://github.com/Syd-Rafay/gym-form-coach/blob/ec065c2657c86d028b2356382e0d0e92cd9b379c/ios/CurlCore/Sources/CurlCore/FeatureAggregation.swift#L78-L103)). Python accepts a caller-provided `video_label`; the iOS aggregator writes `"unlabeled"` ([`aggregation.py`](../src/batch/aggregation.py#L139-L145), [`FeatureAggregation.swift`](https://github.com/Syd-Rafay/gym-form-coach/blob/ec065c2657c86d028b2356382e0d0e92cd9b379c/ios/CurlCore/Sources/CurlCore/FeatureAggregation.swift#L148-L153)). **Prediction impact:** Non-finite/missing-boundary differences could change features or row inclusion and thus predictions for those edge cases. The `video_label` metadata difference alone is not an inference feature, though it can change later training labels.
- **Classifier application:** Python runs the saved scikit-learn/joblib pipeline using metadata-ordered columns; iOS applies exported coefficients, imputation, and scaling in Swift ([`analyze_video.py`](../src/inference/analyze_video.py#L71-L123), [`LogisticRegression.swift`](https://github.com/Syd-Rafay/gym-form-coach/blob/ec065c2657c86d028b2356382e0d0e92cd9b379c/ios/CurlCore/Sources/CurlCore/LogisticRegression.swift#L13-L87)). The two saved feature-name lists and class lists were compared and matched. **Prediction impact:** Independent numerical implementations could disagree near a class boundary; actual prediction parity is **UNVERIFIED**.

### UNVERIFIED

- No real or synthetic video was processed for this comparison. The pixel-resampling, timestamp, pose-runtime, rep-boundary, filter, and classifier differences above were not measured end to end.
- The prior hardening run reported an extra Test 3 boundary at 30 fps. Its comparison output is not included on `release-readme`, so that result is **UNVERIFIED** from this branch; this source comparison does not establish its cause.

## Stage 6 — README and final validation

### Passed

- Rewrote the README to describe the offline review app, setup and run commands, evidence-backed results and limits, known failures, saved-data tests, and the project layout. It makes no live-coaching or "replaced the rules" claim.
- Created a fresh Python 3.11.9 virtual environment and installed `requirements-dev.txt`; `pip check` reported no broken requirements.
- Re-ran the saved-data and rep-counter suite: **24 passed, 1 expected-fail** in 241.68 seconds. The expected-fail remains the documented `unlabeled` training-row issue; no app behavior changed.
- Recorded the frontend installation failure in the README: Corepack hit sandbox `EPERM` reading `lastKnownGood.json`. The test run also warned that Joblib's multiprocessing probe was denied in the sandbox and fell back to serial mode.

### Failed

- The expected-fail `unlabeled`-row test remains an existing failure, and the saved Test 3 report still records 20 vs. 21 rep boundaries at 60 vs. 30 fps. Neither issue was changed.

### UNVERIFIED

- Frontend dependency installation outside this sandbox, hosted GitHub Actions, Python versions other than 3.11.9, and numerical laptop/iPhone parity remain unverified.
- No video was processed during this hardening task.

## Final status

- **Passed:** exact dependency pins (including `scikit-learn==1.9.0`); saved-file artifact, API CSV, feature-order, and rep-counter tests; no-video CI workflow syntax; README rewrite with sourced results; source-level laptop/iPhone comparison.
- **Failed:** the expected-fail unlabeled training-label case; the already-recorded Test 3 30-fps extra rep.
- **UNVERIFIED:** hosted CI execution, frontend install outside the sandbox, other Python versions, video behavior, and runtime numerical parity between laptop and iPhone.

## Commit hashes

- Docker base: `bf812dc589d2a65150d09edb6a4d1f9087f8c5b7`
- Stage 1 fresh-clone findings: `ad84bc3efdfb0c7bc0801945818885a8e7ca1c7b`
- Stage 2 dependency pins: `e39c45d92c2ce4d7ad8cfdd11039766a6bcd2bc5`
- Stage 3 saved-file tests: `118bae3b4868202c483919a3f640cdd1b8598345`
- Stage 3 test report: `481fb0cd65b9f957ef3d0c6b9ccec19c51852d00`
- Stage 4 no-video CI: `86570d6a701f6b54a0a42b979021a4b58428bee2`
- Stage 4 workflow report: `efe42e033e4a5a31f5bdae3e15f844e4f6853454`
- Stage 5 laptop/iPhone comparison: `d62573b60bf34f389dbce5da7f30b8dbf1782a05`
- Stage 6 README and final report: `44bb6d2`

## Follow-up verification — 2026-12-25

The original hardening verification pass changed only `README.md` and this report; it performed no video processing, model fitting/retraining, merge, or push. The later release-readme work added test-only skip guards but did not change application behavior.

### README audit

- **PASS:** README states that the project is an offline review demo, says it is not validated live coaching, and identifies the Live Coaching screen as a simulated preview. It does not say the app "replaced the rules."
- **Number inventory:** Every quantitative claim is traceable to a saved source or checked-in configuration. No README numbers were removed.

| README number or identifier | Saved source and check |
|---|---|
| Python `3.11.9` | This report records the clean-venv runs at Stage 1 and Stage 6; the Stage 6 validation executable reported CPython 3.11.9. |
| Backend port `8000` | [`server.py`](../src/api/server.py#L331) and the README's explicit Uvicorn `--port 8000`; [`vite.config.ts`](../frontend/vite.config.ts#L39) targets that backend port. |
| `.mp4` | [`server.py`](../src/api/server.py#L255) accepts `.mp4` and `.mov`. |
| `367`, `121/160`, `75.6%`, `8` sessions | [`csv_rescore.txt`](../docs/evidence/e2e/csv_rescore.txt#L14) records 367 clean rows; lines 83 and 106 record 121/160 (75.6%) across 8 sessions. |
| Historical Test 3 at `60` vs `30` fps, `20` vs `21` reps | The previous hardening run recorded these values; its comparison output was not copied to this branch, so the 30-fps result is **UNVERIFIED here**. |
| Test 1, `16/20` predictions | [`known_issues_and_decisions.md`](./known_issues_and_decisions.md) records this as D11; [`e2e_vs_day_one.md`](../docs/evidence/e2e/e2e_vs_day_one.md#L44) provides the saved detail. |
| Test 1/Test 3 and decisions D1/D10/D11 | These are saved test/decision identifiers, not measurements; see [`csv_rescore.txt`](../docs/evidence/e2e/csv_rescore.txt) and [`known_issues_and_decisions.md`](./known_issues_and_decisions.md). |

The `python3` spelling is the executable name in the setup command, not a version claim.

### Fresh-clone failures

| Original failure | README-instruction fix / current status |
|---|---|
| Backend start failed because Uvicorn was absent. | README now installs `requirements.txt` before starting and invokes `.venv/bin/python -m uvicorn`. The runtime pin includes Uvicorn; the fresh validation environment successfully ran `python -m uvicorn --version`. Failure addressed. |
| Evaluation command lacked NumPy. | README now installs the runtime requirements, which pin NumPy. The clean install and `pip check` passed; the evaluation was not rerun because it refits the evaluation model. Failure addressed by setup instructions. |
| Frontend command was blocked while Corepack read `lastKnownGood.json` (`EPERM`). | README now includes frozen pnpm installation and uses `pnpm --dir`. Corepack failed before pnpm processed the old command, so the updated frontend commands remain unverified. **This is the only fresh-clone blocker left; outside-sandbox behavior is UNVERIFIED.** |

### Prediction impact assessment of the laptop/iPhone differences

No measured end-to-end prediction change is asserted; the source differences below **could** change one:

| Difference | Could change a prediction? | Evidence-based judgment |
|---|---|---|
| Pose runtime/model asset, visibility gates, and smoothing | **Yes, potentially.** | Could change landmarks and therefore feature values. Asset equivalence and output parity are UNVERIFIED. |
| Frame resize/resampling, orientation/color representation, and timestamps | **Yes, potentially.** | Could alter pose results, timing, filtering, or rep segmentation and hence model inputs. No end-to-end comparison was run. |
| Geometry | **Yes, for the gating differences.** | Shared angle/torso formulas are algebraically equivalent; world-landmark visibility and `body_scale` guard differences can change feature values or row eligibility. |
| Filtering implementation | **Yes, potentially.** | Independent SciPy/SOS implementations may produce different values near a classifier boundary; numerical parity is UNVERIFIED. |
| Rep boundary deduplication and validity/quality handling | **Yes.** | Different boundaries or retained rows change which examples receive predictions. Actual impact on saved clips was not measured. |
| Aggregation/parser edge cases and `video_label` | **Yes for non-finite/missing-boundary cases; no direct inference effect from `video_label` alone.** | Edge-case handling can change a feature row or its inclusion. The label field is metadata for inference but can affect subsequent training labels. |
| Classifier implementation | **Yes, potentially.** | The saved feature-name and class order match, but separate Python/Swift numerical implementations could disagree near a class boundary; parity is UNVERIFIED. |

### Follow-up audit commit

- README verification, fresh-clone resolution, and prediction-impact assessment: `41eb53d7efe0a678fcf0430b8e5eb17b05037995`

## Release-readme public-branch validation

- **Base:** latest `origin/main`, `5417d2f88fcde18834f13601bc91a118e340f209`.
- **Scope copied from `hardening`:** `README.md`, `requirements-dev.txt`, `tests/test_hardening_saved_artifacts.py`, `.github/workflows/saved-data-tests.yml`, and this report. `requirements.txt` is byte-identical to both `hardening` and `origin/main`; no other paths were copied.
- **README:** states laptop/iPhone prediction parity is unverified. Every internal README link/path was checked on this branch: **0 broken links**.
- **Fresh-clone tests:** installed `requirements-dev.txt`; `pip check` found no broken requirements. `pytest -q tests/test_hardening_saved_artifacts.py tests/test_curl_state_machine.py`: **22 passed, 3 skipped**. No video processing or model fitting/retraining occurred.
- **Warnings:** Joblib's multiprocessing probe was denied by the sandbox and fell back to serial mode; FastAPI telemetry and Starlette TestClient emitted deprecation warnings.
- **Skipped tests and reasons:**
  - `test_saved_training_angles_rebuild_367_feature_rows`: helper `scripts/run_fps_30_training_stage1.py` is outside the requested copy scope.
  - `test_test3_saved_baseline_and_recorded_30fps_double_count`: its saved comparison report `docs/fps_60_vs_30_results.md` is outside the requested copy scope; the 30-fps result remains unverified on this branch.
  - `test_unlabeled_saved_video_row_is_rejected_from_training`: `prepare_training_labels` is in the modified `scripts/eval_day_one.py`, which was not copied.
- **Public data/model check:** test CSVs and model artifacts they use were already tracked on public `origin/main`; no data, model, or video files were added to this branch.
- **Secret/personal-path scan:** no credential/token/private-key/email or personal home-path matches in the release files. The prior Corepack home path was generalized in this report.
- **Initial release commit:** `728096f5fa7470217d0cd2ef2c194ac9c0be0909`.
