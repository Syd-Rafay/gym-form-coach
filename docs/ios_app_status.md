# CurlCoach iOS App Status (`ios-port`)

Branch: `ios-port` (worktree `/Users/drsyed/Downloads/CPP_file/AI/gym-form-coach-ios-port`).

No videos were decoded or analyzed, and no retraining occurred. Every build check below ran with:

```sh
DEVELOPER_DIR=/Users/drsyed/Documents/Xcode.app/Contents/Developer xcodebuild -project ios/CurlCoach/CurlCoach.xcodeproj -scheme CurlCoach -destination 'generic/platform=iOS' CODE_SIGNING_ALLOWED=NO build
```

All builds compiled the `Debug` configuration (`Build/Products/Debug-iphoneos/CurlCoach.app`).

---

## Stage-by-Stage Changes

| Stage | Commit | Summary | Files Changed |
|---|---|---|---|
| **1. Rejected vs. scored reps** | `655e992` | Aligned iOS rejected vs. scored rep logic and UI wording to the laptop rule: a rep is `"Not scored"` if and only if `discard_reason` is non-empty. `quality_status == "HEURISTIC_REJECT"` alone (when `discard_reason` is empty) stays scored and is no longer listed under rejected reps. Mapped laptop class names (`Good Form`, `Elbow Flare`, `Hip Swing / Momentum`, `Spine / Shoulder Tilt`). | `ios/CurlCoach/CurlCoach/VideoFileAnalyzer.swift`, `ios/CurlCoach/CurlCoach/CurlCoachApp.swift` |
| **2. Resolution & FPS warnings** | `27a05ed` | Added resolution check alongside the existing FPS check inside `Quality Warnings`: warns when source upright size is not 1080p HD (`min == 1080 && max == 1920`) and shows actual source dimensions and measured FPS (settled setting: 1080p HD, 60 fps). Also mirrors laptop warnings (`ABORTED_RETURNED_TO_REST`, `< 3` reps/arm, `recovered_occlusion`). | `ios/CurlCoach/CurlCoach/VideoFileAnalyzer.swift`, `ios/CurlCoach/CurlCoach/CurlCoachApp.swift` |
| **3. Probabilities & "unsure"** | `3f1e252` | Displays all 4 class probabilities per scored rep under `"Model probabilities"` (no calibration or accuracy claim). Added `"Unsure"` state when top probability is below `VideoFileAnalyzer.unsureProbabilityThreshold = 0.60` (matching `src/inference/feedback.py:178` borderline cutoff, not tuned on any video). | `ios/CurlCoach/CurlCoach/VideoFileAnalyzer.swift`, `ios/CurlCoach/CurlCoach/CurlCoachApp.swift` |
| **4. Per-rep "why this label"** | `ecb5a96` | Added `ExportedLRParameters` loader from `lr_model_export.json` and per-rep contribution scoring (`coef[k][j] * ((x_j - mean_j) / scale_j)`). Displays top 3 positive features using plain laptop wording from `src/inference/feedback.py:25-47` (`active arm` added for `"arm"`). Checks `max_k \|recomputed_softmax_k - model_prob_k\|` per rep (`mathVerificationMaxDiff`) and surfaces a warning if `> 1e-6`. | `ios/CurlCoach/CurlCoach/PoseLandmarkerRunner.swift`, `ios/CurlCoach/CurlCoach/VideoFileAnalyzer.swift`, `ios/CurlCoach/CurlCoach/CurlCoachApp.swift` |
| **5. Stage timing & build type** | `90a5548` | Records and renders per-stage wall times (`decode`, `pose`, `features`, `classify`, `total`) and build configuration (`Debug` vs. `Release` via `#if DEBUG`). No real-time claims. | `ios/CurlCoach/CurlCoach/VideoFileAnalyzer.swift`, `ios/CurlCoach/CurlCoach/CurlCoachApp.swift` |
| **6. Set feedback, history, export** | `111af9a` | Matched laptop Set Summary layout order and wording (`Review Complete`, `Evaluation Scope`, `Set Feedback` with `Set Verdict`, `Key Differences vs. Training Good Form`, `Borderline Reps (< 60% confidence)`, `Rejected Reps (Not Scored)`, caveats, `Quality Warnings`, `Form Classification Breakdown`, `Per-Rep Analysis`). Added local-only `VideoHistoryStore` (`Application Support/CurlCoach/history_runs.json`) + `History` tab (no network, no CSV upload, no re-predict) and `Export Results (JSON + CSV)` via `UIActivityViewController`. | `ios/CurlCoach/CurlCoach/VideoFileAnalyzer.swift`, `ios/CurlCoach/CurlCoach/CurlCoachApp.swift` |

---

## Stage 1 Findings (Laptop vs. iOS `HEURISTIC_REJECT` & `discard_reason`)

- **Python / Web (Laptop):**
  - `HEURISTIC_REJECT` originates in `src/exercise/curl_state_machine.py` at line 864 (`_emit_discarded_rep` for `"recovered_occlusion"`, setting `discard_reason="recovered_occlusion"`), line 1353 (`WaveDetector` batch validity failure, leaving `discard_reason=""`), and line 1900 (non-wave batch validity failure, leaving `discard_reason=""`).
  - `src/inference/analyze_video.py:104-108` drops only `ABORTED_RETURNED_TO_REST`; it does not inspect `quality_status`.
  - `src/inference/feedback.py:114-129` and `frontend/src/components/SetSummaryScreen.tsx:282, 310-338` decide `"Not scored"` / `Rejected Reps (Not Scored)` solely by whether `row["discard_reason"]` is non-empty. Reps with `quality_status == "HEURISTIC_REJECT"` and empty `discard_reason` are displayed only as scored.
- **iOS (`CurlCore` + pre-Stage-1 `CurlCoach`):**
  - `ios/CurlCore/Sources/CurlCore/RepDetection.swift:450-476` sets `qualityStatus = "HEURISTIC_REJECT"` when `minShoulderDistance < 0.07 * bodyScale` (`WRIST_TOO_CLOSE_TO_SHOULDER`) while always setting `discardReason: ""`.
  - Pre-Stage-1 `VideoFileAnalyzer.swift:478-530` scored every row in `report.reps` (checking only `ABORTED_RETURNED_TO_REST`) while populating `report.rejectedReps` with `!reason.isEmpty || isHeuristicReject`. Because all 14 reps in `IMG_0715` triggered `WRIST_TOO_CLOSE_TO_SHOULDER` (`curlcoach_diagnostics_1796498269.json`), every rep appeared both as classified and in the rejected list.

---

## Live Camera Screen Known Gaps (Untouched)

`ios/CurlCoach/CurlCoach/WorkoutCapture.swift` and `LiveCameraView` were left untouched and still build:
- Captures at `session.sessionPreset = .hd1280x720` (`WorkoutCapture.swift:130`), not 1080p HD, with no resolution/FPS warning.
- Passes `MPImage(pixelBuffer: pixelBuffer, orientation: .right)` directly to MediaPipe (`WorkoutCapture.swift:164`) without physically rotating pixel buffers upright first (no upright fix).
- Uses plain raw prediction lines (`WorkoutCapture.swift:107-109`), without probabilities, top-3 reasons, set feedback, local history, or JSON/CSV export.

---

## Verification Status

### Verified
- **Protected-path empty diffs:** `git diff` on `ios/CurlCore`, `src/`, `models/`, `data/`, `notebooks/`, `docs/instructor_report.md`, `ios/CurlCoach/CurlCoach/WorkoutCapture.swift`, and `ios/CurlCoach/CurlCoach.xcodeproj/project.pbxproj` is empty across all stages.
- **Compiler build:** `xcodebuild -project ios/CurlCoach/CurlCoach.xcodeproj -scheme CurlCoach -destination 'generic/platform=iOS' CODE_SIGNING_ALLOWED=NO build` (`Debug`) returned `** BUILD SUCCEEDED **` after every stage (`655e992`, `27a05ed`, `3f1e252`, `ecb5a96`, `90a5548`, `111af9a`).
- **Paper LR math check (Stage 4):** Evaluated `intercept_k + sum_j(coef[k][j] * ((x_j - mean_j) / scale_j))` + softmax from `docs/evidence/ios_probe/lr_model_export.json` across all 367 cleaned training rows in Python and compared against `models/curl_form_classifier.joblib` `predict_proba`; maximum absolute probability difference was `4.441e-16`.

### NOT Verified (Requires Device / Video Run)
- End-to-end execution of Stages 1–6 on any video file (`VideoFileAnalyzer.swift` pipeline run, MediaPipe detection, `CurlPipeline.run` on real video frames).
- Visual layout, scrolling, typography, and disclosure interactions on a physical iPhone or simulator (`CurlCoachApp.swift`).
- Actual measured stage timings (`decode`, `pose`, `features`, `classify`, `total`) and `mathVerificationMaxDiff` on a decoded video.
- Local history write/read/delete persistence across app launches (`VideoHistoryStore`) and share-sheet delivery of `curlcoach_results_<stamp>.json` / `.csv`.
- `Release` configuration build (`xcodebuild -configuration Release`).
- `LiveCameraView` / `WorkoutCapture.swift` runtime capture on hardware.

---

## Open Gaps & Inconsistencies

1. **Laptop `class_counts` vs. `feedback.py` when `discard_reason == "recovered_occlusion"`:** In Python, `src/inference/analyze_video.py:146,168-174` includes `recovered_occlusion` rows in `summary.class_counts`, whereas `src/inference/feedback.py:120-128` and `SetSummaryScreen.tsx:282,310-319` treat non-empty `discard_reason` rows as `Not scored`. On iOS, `VideoFileAnalyzer.swift` excludes rejected reps (`!discardReason.isEmpty`) from both `classCounts` and `feedback`. Note `CurlCore` currently emits `discardReason = ""` for all wave reps anyway.
2. **Stage 5 `features` vs. `classify` split method:** `CurlCore.CurlPipeline.run` combines feature extraction and `model.predict` in a single call, and `ios/CurlCore` cannot be modified. `VideoFileAnalyzer.swift` therefore times `CurlPipeline.run` (`pipelineSeconds`), re-times `model.predict` over `keptForTiming` (`classifyOnlySeconds`), and sets `featuresSeconds = max(0, pipelineSeconds - classifyOnlySeconds)`.
3. **Training good reference constants duplication:** To avoid editing `models/` or `ios/CurlCoach/CurlCoach.xcodeproj/project.pbxproj`, the 21 `(feature, mean, std)` constants from `models/curl_good_reference.json` are embedded in `VideoFileAnalyzer.goodReferenceStats`.
4. **Unsure threshold policy:** `unsureProbabilityThreshold = 0.60` is hardcoded as a single named constant mirroring the laptop's `< 0.60` borderline check and has not been validated or tuned on device videos.

## Task 31

Summary of changes on branch `demo-final` (branched from `ios-port` / `ec065c2`). Original bundled model (`docs/evidence/ios_probe/lr_model_export.json`), `models/`, `ios/CurlCore/`, and signing identity (`L2HQMSKB6H` / `com.rafay.CurlCoach`) were kept unmodified.

1. **Experimental model swap (`candidate_d15_elbow025`):**
   - Exported the 15-feature Variant D model (`candidate_d15_elbow025.joblib`, `elbow` weight factor `0.25`, `C = 0.1`, `class_weight="balanced"`) to `ios/CurlCoach/CurlCoach/Resources/candidate_d15_elbow025_export.json` via `ios/CurlCoach/scripts/export_retrained_model.py`.
   - Added a Settings picker (`Model`: `Original` vs. `Retrained (experimental)`, default `Retrained (experimental)`), kept the `0.60` `unsure` probability rule, and recorded active model ID/name on results, history entries, and JSON/CSV exports without modifying `ios/CurlCore`.
   - **Experimental status & caveats:** `Retrained (experimental)` (`candidate_d15_elbow025`) was adopted by explicit user approval even though the earlier pre-registered adoption rule was not met (`+2` rows over the all-5 control vs. the required `+4` rows). It was trained on all 5 sessions (`531` rows) including `fresh_1`, which shares the camera setup of the second 40-row clip used for parity checking, so offline performance on that same-setup clip is optimistic. No laptop-camera or different-setup validation has been performed, and no accuracy figure is claimed or displayed.

2. **CSV import (`Import CSV`):**
   - Added an `Import CSV` button and `.csv` file picker on the main screen (`CurlCoachKit.ImportedCSVParser`). Accepts 38-column phone-export CSVs (handling duplicate `arm` columns), requires all 22 baseline feature columns, ignores any ground-truth label columns, skips and reports rows with missing/non-finite/conflicting values (showing accepted/rejected counts), and scores through the same `CurlCoachKit` classifier path (`Retrained (experimental)` or `Original`).
   - Results display `"Imported from CSV. Not analysed from video."`, and history/CSV/JSON exports record `source = "import"`. CSV import is an offline replay of pre-extracted feature rows, not video analysis or pose extraction.

3. **Extraction skeleton preview (`Show skeleton preview`):**
   - Added a Settings toggle (`Show skeleton preview`, default `true`) and an in-progress preview card below the progress bar and elapsed timer.
   - Reuses the single MediaPipe detection result per frame (no second MediaPipe pass) and downscales the already upright frame buffer (`<= 480 px` wide) into an isolated `CGImage` before releasing frame buffers, throttled to at most `1` update every `0.20s`.
   - Draws only detected `pose.imageLandmarks` with `visibility >= 0.7` on a main-thread SwiftUI `Canvas` with zero extrapolation for missing or lower-body landmarks; display-only, leaving `CurlCore` untouched.

4. **Checks & untested scope:**
   - Pure-Swift `CurlCoachKit` unit tests (`7` tests) and signed `Release` `generic/platform=iOS` Xcode build (`Xcode 15.2`) run without error; exact numerical parity (`max |diff| < 1e-6`) was verified against the offline `sklearn` exports (20-row fixture plus 40-row `task27_predictions.csv` replay check).
   - **Left untested (no video processing approved; no iPhone 8 connected):** end-to-end camera/Photos/Files video extraction and scoring parity with `candidate_d15_elbow025`, extraction timing/memory overhead of `Show skeleton preview` on real video frames, and installation/UI execution on physical iPhone 8 hardware (`xcrun devicectl list devices` returned `No devices found`; existing device install was not deleted or modified).
