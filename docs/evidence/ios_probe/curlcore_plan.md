# CurlCore Swift package plan

## Problem and approach

Build `ios/CurlCore` as a dependency-free Swift package that mirrors the existing Python curl pipeline after pose estimation. Do not modify `src/` or the shipped model. Do not read, decode, or process videos; do not run pose inference or training; do not install packages. Work only in the `ios-port` worktree, save new expected-value evidence under `docs/evidence/ios_probe/`, make one verified commit per implementation stage, and never push.

The confirmed parity order is:

1. Convert pose landmarks into angle/position metrics.
2. Pass the raw per-frame elbow angles and supporting metrics through `BicepCurlTracker`'s median/EMA smoothing and the curl state machine; record rep boundaries during the live stream.
3. After recording stops, apply the zero-phase Butterworth filter to the angle CSV.
4. Aggregate each saved boundary over filtered rows into the 22 model features.
5. Apply the exported imputer, scaler, and multiclass LR model.

The user confirmed that filtering before rep detection would be an unintended behavior change. The existing code supports this order: `main.py` extracts metrics and calls `SessionManager.update`; the session path calls `BicepCurlTracker.update`; the recorder writes boundaries during the active session; `AngleRecorder.stop` then filters; `batch_processor.py` invokes feature aggregation from filtered angles and saved boundaries. Therefore the training feature CSVs are confirmed to use detector-before-filter order.

## Environment and preflight findings

- `swift --version`: `Apple Swift version 5.8.1 (swiftlang-5.8.0.124.5 clang-1403.0.22.11.100)`, target `x86_64-apple-darwin22.6.0`.
- `xcode-select -p`: `/Library/Developer/CommandLineTools`. Swift Package Manager 5.8.1 is present; `/Applications/Xcode.app` is absent.
- A host-macOS Swift package can be built and tested with the installed command-line toolchain. An iOS SDK/device-target build and Xcode validation cannot be run on this Mac as currently configured; this is a validation limitation, not a reason to install anything.
- Current Python geometry exactly reproduced every metric in the saved Tasks landmark files: 900 `proper_curls` and 894 `swing1` frames, zero differing values, maximum difference 0.
- Current Python filtering exactly reproduced saved serialized output for all 15 existing `data/**/intermediate/**/angles.csv` files plus both probe angle CSVs: 68,365 rows total, exact CSV field values.
- Current feature aggregation reproduced the selected feature/boundary fields for the four saved legacy/Tasks datasets: `proper_curls` legacy (200 rows), `swing1` legacy (20), Tasks `proper_curls` (8), and Tasks `swing1` (20).
- Replaying each saved Tasks landmark stream through the current Python `run_pipeline` with a fake camera and no video I/O exactly reproduced its saved rep rows, boundaries, and quality labels: 8/8 `proper_curls` rows and 20/20 `swing1` rows.
- The committed LR math check matches the shipped sklearn model on 735/735 saved feature rows; largest absolute probability difference is `4.440892098500626e-16`.
- Legacy-engine rep-boundary replay is **UNVERIFIED**. No legacy pose/landmark stream is saved. The legacy `angles.csv` rows do not contain all detector inputs (including wrist Y and world-position signals), so an exact current-detector replay from those CSVs alone cannot be claimed.
- **Approved build-tool adjustment (2026-11-30):** SwiftPM was attempted for stage 2 but blocked before compilation with `/usr/bin/xcrun --sdk macosx --show-sdk-platform-path`: `xcrun: error: unable to lookup item 'PlatformPath' from command line tools installation` and `xcrun: error: unable to lookup item 'PlatformPath' in SDK '/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk'`. Per user approval, compile package sources and small executable checkers directly with the existing `swiftc`; keep `Package.swift` for later Xcode use. Keep binaries and module caches under `ios/CurlCore/.build/` (ignored by Git). Do not install anything, switch toolchains, change `xcode-select`, or simulate `PlatformPath`. Apply direct `swiftc` compilation to later stages too.

## Python behavior to port and source map

### Landmark geometry

- `src/pose/landmarks.py`: `Landmark`, `PoseResult`, name/id lookup, and `has_world_landmarks`.
- `src/geometry/metrics.py:98`: `extract_squat_angles`; preserve `min_visibility`, absent-pose output, torso-side fallback/averaging, absolute deviations, normalized wrist lateral offset, and shoulder tilt.
- `src/geometry/joint_angles.py`: `extract_landmark_point`, `extract_landmark_point_3d`, `calculate_joint_angle_from_landmarks`, `calculate_joint_angle_from_pose`, `get_torso_angle`, `get_elbow_angle`, and `get_upper_arm_angle`; elbow prefers 3D world coordinates only when image-landmark visibility passes, with 2D fallback.
- `src/geometry/angle.py:15`, `:65`, `:99`: `calculate_angle_2d`, `calculate_angle_3d`, `calculate_angle_with_vertical`; preserve epsilon checks, cosine clamping, and degrees conversion.

### Online smoothing and rep detection

- `src/exercise/smoothing.py:5`, `:93`: `AngleSmoothingFilter` and `filter_pair`; port the exact rolling median/missing-value and EMA state behavior and defaults.
- `src/exercise/curl_tracker.py:57`, `:176`: `BicepCurlTracker` and `update`; port both arm paths and pass raw elbow metrics through the tracker filter before the detector.
- `src/exercise/curl_state_machine.py:574`, `:892`: `CurlStateMachine` and `update`; port phase transitions, timestamp monotonicity correction, velocity EMA/hysteresis, missing-frame/duration handling, and rep result semantics. Preserve the configured batch-mode thresholds used by the saved pipeline.
- `src/session/session_manager.py:547` and active update path around `:879-980`: only the active curl lifecycle, inputs, validity/recovery behavior, and rep-boundary registration are in scope; no calibration UI or Swift UI work.
- `src/recording/recorder.py:159`: `record_rep_boundary` boundary representation and frame/time mapping.

### Offline filter, feature aggregation, and LR inference

- `src/recording/filter.py:75`, `:110`, `:147`: `design_butter_lowpass`, `apply_filter_to_series`, `filter_csv`.
- Filter contract: fourth-order Butterworth, `Wn = cutoff / Nyquist`, SOS output; default `sosfiltfilt` behavior is `padtype='odd'`. With the observed SciPy 1.17.1 4th-order low-pass SOS (2 sections), SciPy's default pad length formula yields 15 samples. The source comment describing `3*(2*order+1)=27` as the SciPy pad length is not the actual SOS default and must not be copied as behavior. Preserve the actual library behavior.
- Missing values: blank/`None` angle cells become NaN; fewer than 30 valid samples return the raw series; otherwise `numpy.interp` linearly fills interior gaps and holds the first/last valid value outside the data range, `sosfiltfilt` runs on that completed series, and NaNs are restored at their original indices. `filter_csv` can infer sample rate from positive timestamp differences, rounds inferred FPS to one decimal, and clamps cutoff when it reaches Nyquist.
- Preserve CSV formatting: filtered angle fields are written to four decimal places; non-angle fields are copied. Do not change formatting to satisfy a numeric threshold.
- `src/batch/aggregation.py:126`, `:139`: `_safe_float`, `extract_rep_features_from_csvs`; preserve inclusive frame-boundary slicing, timestamp and rep-number fallbacks, null/invalid parsing, NaN dropping, NumPy population standard deviation (`ddof=0`), and per-feature rounding (two decimal places for aggregated values, three for times).
- `src/inference/analyze_video.py:26`, `:32`, `:56`: `_optional_float`, `_discard_reason`, `classify_dataframe`; preserve pandas arm normalization (`left`/`0` -> 0, `right`/`1` -> 1), exclusion of `ABORTED_RETURNED_TO_REST`, metadata feature order, and prediction output semantics.
- LR coefficients and preprocessing are sourced only from `docs/evidence/ios_probe/lr_model_export.json`; verify its source model SHA-256 against the existing joblib file without editing that model.

## Expected values and reference generation

Create a committed, read-only Python reference generator under `scripts/ios_probe/` that consumes only saved pose/CSV/JSON artifacts. It must not import or call video, OpenCV, or MediaPipe APIs. It will write new expected-value files under `docs/evidence/ios_probe/curlcore_expected/` and an input manifest containing SHA-256 hashes for every source artifact. It must fail rather than overwrite existing evidence.

Use the following saved inputs:

- Tasks geometry and rep-stream replay: `docs/evidence/ios_probe/approved_tasks_only_20261129/proper_curls/tasks_landmarks.jsonl.gz` and `swing1/tasks_landmarks.jsonl.gz`.
- Tasks raw angles, filtered angles, boundaries, and per-rep features: the corresponding `proper_curls/` and `swing1/` subdirectories under `approved_tasks_only_20261129/`.
- Legacy focused comparison: `data/proper_curls_output/intermediate/proper_curls/{angles.csv,angles_filtered.csv,angles_reps.csv}`, `data/proper_curls_output/curls_dataset_reps.csv`; and `data/testing/test7/testing_curl_output7/intermediate/swing1/{angles.csv,angles_filtered.csv,angles_reps.csv}`, `data/testing/test7/testing_curl_output7/curls_dataset_reps.csv`.
- Wider filter and missing-value coverage: all 15 existing `data/**/intermediate/**/angles.csv` files and their sibling `angles_filtered.csv` / `angles_reps.csv` files. They are the paths inventoried before planning; no videos are part of the test set.
- Feature/model expectations: all 20 feature CSVs listed in `docs/evidence/ios_probe/lr_model_export_report.md`, plus `docs/evidence/ios_probe/lr_model_export.json` and the existing model checksum.

Expected files should expose each stage independently (geometry metrics, smoothed detector input and rep boundaries where replayable, full-precision filter series, aggregated features, LR scores/probabilities/classes) as well as end-to-end rows. Include source path, input hash, frame/rep/row key, and output field. For old-engine rep boundaries, record **UNVERIFIED** rather than synthesize missing detector inputs.

## Pass criteria and reporting

- Rep boundaries, rep metadata, class labels, row membership, and formatted outputs must match exactly.
- Each numeric stage must be within absolute difference `1e-6` against the full-precision current-Python reference generated from saved inputs. Also compare serialized CSV output exactly using existing Python rounding. Since current CSVs persist rounded values, the committed reference generator must retain full-precision Python intermediate values as well as the expected serialized representation.
- For any failure, report stage, source file, row/frame/rep key, field, expected value, actual value, and absolute difference. Do not relax tolerances or modify formatting without user approval.
- Geometry, Python filter regeneration, saved feature aggregation, LR probability parity, and Tasks rep replay passed the pre-implementation checks described above. The Swift filter's `1e-6` parity is not yet demonstrated and remains a measured stage gate. Legacy rep-boundary parity from saved artifacts is **UNVERIFIED** due to missing legacy landmarks/detector inputs.

## Stages, checks, and commits

1. **Golden reference generation:** add the Python-only generator and hashed expected data. Check it reads only saved artifacts, produces stable manifests, refuses overwrite, and captures per-stage/full-pipeline outputs.
2. **SwiftPM scaffold and geometry:** add `ios/CurlCore/Package.swift`, public value types, and geometry implementation/checker. Check geometry using direct `swiftc` compilation and require 1e-6 parity on every saved Tasks frame. Package.swift is retained for later Xcode use.
3. **Online smoothing and rep detection:** port the tracker smoothing and curl state machine for the saved batch configuration. Check exact Tasks rep row/boundary/metadata parity from both saved landmark streams. Keep legacy rep boundaries marked UNVERIFIED.
4. **Zero-phase filter:** implement the observed SciPy SOS, odd extension/default padding, initialization, missing-value interpolation/restoration, sample-rate inference, and file formatting. Check each of the 17 saved raw/filter pairs independently; require numeric <=1e-6 and exact formatted output.
5. **22-feature aggregation:** port inclusive frame selection, missing-value semantics, population standard deviation, and field formatting. Check saved legacy and Tasks per-rep rows and the wider existing feature corpus.
6. **LR JSON inference:** load the committed JSON export with Foundation, implement the same imputation/scaling/softmax, and test all saved feature rows. Require exact class agreement and <=1e-6 probability difference.
7. **End-to-end integration:** wire landmark metrics -> online detector -> post-session filtering -> feature aggregation -> LR inference. Check stage boundaries separately and full end-to-end against the same saved examples. Compile and run checks directly with `swiftc`; report that SwiftPM remains blocked by the recorded SDK lookup failure and iOS SDK/Xcode validation remains unavailable unless the environment changes.

Each numbered stage gets its own check and commit on `ios-port`; no commit is amended and nothing is pushed. Stop and report before proceeding if a stage exceeds tolerance, formatted output differs, a required saved input is missing, or a proposed implementation would require modifying `src/` or the model.
