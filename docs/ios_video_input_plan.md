# iOS Offline Video Input Plan (`CurlCoach`)

**Scope:** Plan-only design to let `ios/CurlCoach` on branch `ios-port` analyze a saved video (from Photos or Files) offline using the existing pipeline:

`PoseLandmarker` (`.video` mode) -> `CurlCore` (`CurlPipeline.run`) -> per-rep results.

No code, model, or `ios/CurlCore` calculations are modified by this document.

---

## 1. Reading Frames and Feeding `PoseLandmarker` in Video Mode

- **File selection (Photos & Files):**
  - **Photos:** Present `PHPickerViewController` (`PhotosUI`, iOS 14+, compatible with `IPHONEOS_DEPLOYMENT_TARGET = 15.0` in [project.pbxproj](../../ios/CurlCoach/CurlCoach.xcodeproj/project.pbxproj#L176)) filtered to `.videos`, copying the chosen item's movie representation to a temporary local `URL`.
  - **Files:** Present SwiftUI `.fileImporter(isPresented:allowedContentTypes: [.movie, .mpeg4Movie, .quickTimeMovie])` and bracket access with `startAccessingSecurityScopedResource()` / `stopAccessingSecurityScopedResource()`.
- **Frame decoding (Apple `AVFoundation`):**
  - Open `AVURLAsset(url: videoURL)` and load the first `.video` `AVAssetTrack` (`loadTracks(withMediaType: .video)`).
  - Create `AVAssetReader(asset: asset)` and `AVAssetReaderTrackOutput(track: videoTrack, outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelBufferPixelFormatType_32BGRA])`.
  - `kCVPixelBufferPixelFormatType_32BGRA` matches the pixel format already configured in [WorkoutCapture.swift](../../ios/CurlCoach/CurlCoach/WorkoutCapture.swift#L164-L166) and required by `MPPPoseLandmarker.h:94-96` (`"the underlying pixel buffer must use kCVPixelFormatType_32BGRA as its pixel format"`).
  - Call `reader.startReading()` and iterate `while let sampleBuffer = trackOutput.copyNextSampleBuffer()`, wrapping each iteration in `autoreleasepool { ... }`.
- **Timestamps in milliseconds & MediaPipe `.video` mode:**
  - Read `let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)` (`CoreMedia`).
  - Match the relative monotonic millisecond calculation in [WorkoutCapture.swift](../../ios/CurlCoach/CurlCoach/WorkoutCapture.swift#L179-L185):
    - Anchor `firstTimestamp = pts` on the first valid sample buffer.
    - Compute `elapsed = CMTimeSubtract(pts, firstTimestamp)` and `seconds = CMTimeGetSeconds(elapsed)`.
    - Compute `let milliseconds = max(lastTimestampMilliseconds + 1, Int(seconds * 1000))` so timestamps are strictly increasing integers as required by `MPPPoseLandmarker.h:91-92, 103-104` (`"The input timestamps must be monotonically increasing"`).
  - Construct `MPImage(pixelBuffer: pixelBuffer, orientation: imageOrientation)` (`MPPImage.h`) and call `try landmarker.detect(videoFrame: image, timestampInMilliseconds: milliseconds)` on a `PoseLandmarker` configured with `options.runningMode = .video` ([WorkoutCapture.swift](../../ios/CurlCoach/CurlCoach/WorkoutCapture.swift#L142), [WorkoutCapture.swift](../../ios/CurlCoach/CurlCoach/WorkoutCapture.swift#L190)).
  - Construct `CurlCore.Pose(frameIndex: frameIndex, timestampSec: Double(milliseconds) / 1000, ...)` matching [WorkoutCapture.swift](../../ios/CurlCoach/CurlCoach/WorkoutCapture.swift#L193,L227-L233).

---

## 2. Video Rotation (`preferredTransform`)

- **How it is read and applied:**
  - Per Apple documentation, `AVAssetReaderTrackOutput` outputs raw unrotated pixel buffers in the track's native encoded orientation and does **not** apply `AVAssetTrack.preferredTransform` automatically.
  - Read `videoTrack.preferredTransform` (`CGAffineTransform`). Map its rotation angle `atan2(t.b, t.a)` (and determinant `t.a * t.d - t.b * t.c` if mirrored) to the corresponding `UIImage.Orientation` (`.up`, `.right`, `.down`, `.left`, or mirrored variants) and pass that orientation to `MPImage(pixelBuffer: pixelBuffer, orientation: imageOrientation)`.
  - Per MediaPipe `MPPPoseLandmarker.h:87-88` and `MPPImage.h`, MediaPipe automatically rotates the image internally according to `MPImage.orientation` before running inference, avoiding a manual CoreImage/vImage pixel copy (matching how live capture passes `orientation: .right` in [WorkoutCapture.swift](../../ios/CurlCoach/CurlCoach/WorkoutCapture.swift#L189)).
  - *(Comparison with original Python: [camera.py](../../src/camera/camera.py#L107-L122,L148-L152) reads `CAP_PROP_ORIENTATION_META` and rotates frames via `cv2.rotate` before pose estimation.)*
- **What goes wrong in the landmarks if ignored:**
  - [Geometry.swift](../../ios/CurlCore/Sources/CurlCore/Geometry.swift#L110-L117,L213-L228) assumes image coordinates are upright (`+y` downward, `+x` rightward) when computing `torso` (`angleToVertical(hip, shoulder, verticalY: -1)`), `upperArm` (`angleToVertical(shoulder, elbow, verticalY: 1)`), `shoulderTilt` (`atan2(dy, dx)`), and `lateralDifference` (`abs(a.x - b.x)`).
  - If `preferredTransform` is ignored on a rotated phone video (e.g., 90°/270° portrait-in-landscape or 180° inverted):
    1. Pose detection confidence drops or fails because the subject is sideways or upside down.
    2. Image `x` and `y` axes are swapped or inverted, corrupting `torso`, `left_upper_arm`/`right_upper_arm`, `shoulder_tilt`, `wrist_lateral_dev`, and any 2D fallback elbow angles.

---

## 3. Frame Rate Assumptions in `CurlCore`

- **Butterworth filter ([AngleFilter.swift](../../ios/CurlCore/Sources/CurlCore/AngleFilter.swift)):**
  - Defaults to `defaultSampleRateHz: Double = 60` and `cutoffHz: Double = 6` ([AngleFilter.swift:37-38](../../ios/CurlCore/Sources/CurlCore/AngleFilter.swift#L37-L38)).
  - Infers sample rate from `timestamp_sec` via `inferredSampleRate` ([AngleFilter.swift:126-153](../../ios/CurlCore/Sources/CurlCore/AngleFilter.swift#L126-L153)):
    - Requires `rows.count >= 10` (`AngleFilter.swift:131`) and at least 8 `positiveDifferences` `> 0.001` s (`AngleFilter.swift:141-144`).
    - Computes the median `dt` (`> 0.002` s, `AngleFilter.swift:146-150`) and sets `inferred = ((1 / median) * 10).rounded(.toNearestOrEven) / 10` (`AngleFilter.swift:151`).
  - Clamps cutoff if `cutoffHz >= nyquist` (`let effectiveCutoff = cutoffHz >= nyquist ? max(0.1, nyquist * 0.8) : cutoffHz`, `AngleFilter.swift:45-46`).
  - Requires `validCount >= 30` to filter (`AngleFilter.swift:99`); otherwise returns raw values.
- **Rep detection ([RepDetection.swift](../../ios/CurlCore/Sources/CurlCore/RepDetection.swift)):**
  - `WaveDetector` computes angular velocity and `minDuration = 1.0` s using `time - previousTime` and `time - curlStartTime` ([RepDetection.swift:44,74-79,126-138](../../ios/CurlCore/Sources/CurlCore/RepDetection.swift#L44)), and `RepTracker.boundary` enforces `event.duration < 1.64` s ([RepDetection.swift:457-460](../../ios/CurlCore/Sources/CurlCore/RepDetection.swift#L457-L460)).
  - However, frame-count assumptions exist in smoothing, missing-frame resets, and non-monotonic timestamp fallback:
    - `AngleSmoother`: `private let medianWindow = 3` and `if missingCount >= 180` ([RepDetection.swift:6,15](../../ios/CurlCore/Sources/CurlCore/RepDetection.swift#L6-L15)).
    - `CurlProgressTracker`: `if missingFrames >= 180 || (lastValidTime != nil && elapsedMissing >= 3.0)` and `adjustedTime = previousTime + 1.0 / 30.0` (`dt = 1.0 / 30.0` fallback) ([RepDetection.swift:191,208,214](../../ios/CurlCore/Sources/CurlCore/RepDetection.swift#L191-L214)).
    - `RepTracker.detectorInput`: `if missingFrames >= 180 { hasConfirmedExtension = false }` ([RepDetection.swift:420-422](../../ios/CurlCore/Sources/CurlCore/RepDetection.swift#L420-L422)).
- **Feature aggregation & session metadata ([FeatureAggregation.swift](../../ios/CurlCore/Sources/CurlCore/FeatureAggregation.swift), [Pipeline.swift](../../ios/CurlCoach/../CurlCore/Sources/CurlCore/Pipeline.swift)):**
  - `CurlPipeline.run` writes `timestamp_sec`, `frame_index`, `exercise`, `session_id`, `arm_variation`, `rep_number` ([Pipeline.swift:104-111](../../ios/CurlCore/Sources/CurlCore/Pipeline.swift#L104-L111)); no explicit FPS metadata field is passed.
  - `CurlFeatureAggregator.aggregate` records `output["rep_frames_count"] = String(selected.count)` ([FeatureAggregation.swift:147](../../ios/CurlCore/Sources/CurlCore/FeatureAggregation.swift#L147)), which is one of the 22 classifier features (also documented in [known_issues_and_decisions.md](../known_issues_and_decisions.md#L7-L8) D3/D4).
- **30 fps vs. 60 fps and Variable Frame Rate (VFR):**
  - **30 vs 60 fps:** `AngleFilter` automatically infers `30.0` vs `60.0` Hz (both have Nyquist $\ge 15\text{ Hz} > 6\text{ Hz}$, so cutoff stays `6 Hz`). `AngleSmoother`'s 3-frame median window spans ~100 ms at 30 fps vs ~50 ms at 60 fps, 180-frame missing reset spans 6.0 s at 30 fps vs 3.0 s at 60 fps, and `rep_frames_count` is ~2× larger at 60 fps than at 30 fps for the same rep duration.
  - **Variable frame rate (VFR):** `AVAssetReaderTrackOutput` yields each decoded frame with its true `CMSampleBufferGetPresentationTimeStamp` (`pts`), so `WaveDetector` velocities and `duration_sec` track real elapsed time, **but** `AngleFilter.filterSeries` applies a fixed-rate IIR Butterworth filter parameterized by the single median `sampleRateHz`, treating non-uniform sample intervals as uniform.

---

## 4. Resolution and Per-Frame Storage

- **Model resizing:** MediaPipe Pose Landmarker automatically resizes/letterboxes input `MPImage` buffers internally to the model's expected input dimensions (no manual resize is required before calling `PoseLandmarker.detect`). Note that original Python [camera.py](../../src/camera/camera.py#L153-L160) explicitly downscales video files exceeding `1280x720` (`src/main.py:97-105`, D8) before inference; on iOS, decoding very high-resolution (e.g., 4K) video directly to `32BGRA` only affects decode/upload bandwidth unless optionally capped with `AVAssetReaderVideoCompositionOutput`, while `PoseLandmarker` still accepts arbitrary buffer sizes.
- **What is stored per frame:**
  - During capture/decoding, [WorkoutCapture.swift](../../ios/CurlCoach/CurlCoach/WorkoutCapture.swift#L32,L193-L194,L204-L234) stores **only** `[Pose]` (`frameIndex`, `timestampSec`, `hasPose`, 33 `imageLandmarks`, 33 `worldLandmarks`) — **no** `CMSampleBuffer`, `CVPixelBuffer`, `MPImage`, or video frames are retained across frames.
  - Inside `CurlPipeline.run` ([Pipeline.swift:86-165](../../ios/CurlCore/Sources/CurlCore/Pipeline.swift#L86-L165)), per-frame entries are stored in `geometryMetrics`, `rawRows`, `filteredRows`, and `RepTracker`'s internal `frameTimes` / `samples` ([RepDetection.swift:361-362](../../ios/CurlCore/Sources/CurlCore/RepDetection.swift#L361-L362)).

---

## 5. Memory and Speed on an iPhone 8

- **Store all poses vs. stream them:**
  - Frame pixel buffers (`CMSampleBuffer` / `CVPixelBuffer` / `MPImage`) **must be streamed and released every frame** inside an `autoreleasepool` so only ~1 decoded buffer is alive at a time.
  - `[Pose]` must still be retained across the video (or equivalently fed through `CurlPipeline.run`), because `AngleFilter.filterDataset` ([AngleFilter.swift:34-124](../../ios/CurlCore/Sources/CurlCore/AngleFilter.swift#L34-L124)) runs zero-phase forward-and-backward (`sosfiltfilt`) filtering across the entire frame sequence after all frames are collected, before `CurlFeatureAggregator.aggregate` and `CurlLogisticRegression.predict` ([Pipeline.swift:129-165](../../ios/CurlCore/Sources/CurlCore/Pipeline.swift#L129-L165)).
- **Long-video handling:**
  - Run `AVAssetReader` + `PoseLandmarker` on a background serial queue (not the main thread), wrap each frame read + `detect` in `autoreleasepool { ... }`, check cancellation (`reader.cancelReading()`), and publish frame/time progress to the UI (`framesProcessed` and `CMTimeGetSeconds(pts) / CMTimeGetSeconds(assetDuration)`).
  - *iPhone 8 memory/speed numbers:* **UNVERIFIED** (no on-device iPhone 8 timing or peak-memory measurement has been performed; the bundled `pose_landmarker_heavy.task` asset size is 29 MB on disk).

---

## 6. Sharing `CurlCore` Between Live Camera and Saved Video Paths

- **Single shared post-pose path:**
  - Extract a shared helper (e.g., `PoseLandmarkerRunner`) out of [WorkoutCapture.swift](../../ios/CurlCoach/CurlCoach/WorkoutCapture.swift#L132-L150,L204-L234) so both live camera (`AVCaptureSession`) and saved video (`AVAssetReader`) share:
    1. `PoseLandmarker` configuration (`pose_landmarker_heavy.task`, `runningMode = .video`, `numPoses = 1`, `0.7` confidences) and `lr_model_export.json` loading (`CurlLogisticRegression`).
    2. `makePose(_:frameIndex:timestamp:)` converting `PoseLandmarkerResult` to `CurlCore.Pose`.
    3. `CurlPipeline.run(CurlPipelineInput(poses: ..., frameMetadata: ..., sourceVideo: ...), model: model)` ([Pipeline.swift:80-166](../../ios/CurlCore/Sources/CurlCore/Pipeline.swift#L80-L166)).
  - All angle math, smoothing, rep state machine, Butterworth filtering, 22-feature aggregation, and LR classification remain solely in `ios/CurlCore`.
- **Files that would change (none modified now):**
  - [ios/CurlCoach/CurlCoach/WorkoutCapture.swift](../../ios/CurlCoach/CurlCoach/WorkoutCapture.swift) (call shared landmarker/pipeline helper; keep live camera delegate)
  - [ios/CurlCoach/CurlCoach/CurlCoachApp.swift](../../ios/CurlCoach/CurlCoach/CurlCoachApp.swift) (add Photos/Files picker entry, video-analysis progress state, and updated results view)
  - New Swift files under `ios/CurlCoach/CurlCoach/` (e.g., `PoseLandmarkerRunner.swift`, `VideoFileAnalyzer.swift`, `SetSummaryView.swift`)
  - [ios/CurlCoach/CurlCoach.xcodeproj/project.pbxproj](../../ios/CurlCoach/CurlCoach.xcodeproj/project.pbxproj) (add the new Swift files to `CurlCoach` target `Sources`)
  - **No changes** to `ios/CurlCore/`, `src/`, `models/`, or `docs/evidence/ios_probe/lr_model_export.json`.

---

## 7. Data Needed by the Results Screen from `CurlPipelineResult`

From `CurlPipelineResult` ([Pipeline.swift:52-68](../../ios/CurlCore/Sources/CurlCore/Pipeline.swift#L52-L68)), `CurlFeatureRecord` ([FeatureAggregation.swift:21-29](../../ios/CurlCore/Sources/CurlCore/FeatureAggregation.swift#L21-L29)), and `CurlPrediction` ([LogisticRegression.swift:3-11](../../ios/CurlCore/Sources/CurlCore/LogisticRegression.swift#L3-L11)):

| Screen field | Source in `CurlPipelineResult` | Status |
|---|---|---|
| Per-rep `predictedClass` | `result.predictions[i].predictedClass` ([LogisticRegression.swift:4](../../ios/CurlCore/Sources/CurlCore/LogisticRegression.swift#L4)) | Already produced and shown ([WorkoutCapture.swift:118](../../ios/CurlCoach/CurlCoach/WorkoutCapture.swift#L118)) |
| Confidence | `result.predictions[i].probabilities.max()` ([LogisticRegression.swift:5,84](../../ios/CurlCore/Sources/CurlCore/LogisticRegression.swift#L5)) | Already produced; **not yet shown** in UI |
| Start & end time | `result.boundaries[i]["start_time_sec"]`, `["end_time_sec"]` ([Pipeline.swift:136-137](../../ios/CurlCore/Sources/CurlCore/Pipeline.swift#L136-L137)) / `result.features[i].formattedRow` | Already produced; **not yet shown** in UI |
| Rejected reps with `discard_reason` | `result.boundaries` / `result.features` where `discard_reason` is non-empty (`ABORTED_RETURNED_TO_REST` is skipped from `predictions` in [Pipeline.swift:152-157](../../ios/CurlCore/Sources/CurlCore/Pipeline.swift#L152-L157) and [WorkoutCapture.swift:114-116](../../ios/CurlCoach/CurlCoach/WorkoutCapture.swift#L114-L116)) | Already produced in `boundaries`/`features`; **not yet shown** in UI (must read rejected rows from `result.boundaries` or `result.features` before the prediction zip) |
| Class counts | Count `result.predictions` grouped by `predictedClass` (`good`, `elbow`, `hip_swing`, `spine_shoulder`) | **Derived in app UI/view model** from `result.predictions` (not pre-summed in `CurlPipelineResult`) |

---

## 8. Checking Plan (Without Decoding Training Videos on the Mac)

1. **`CurlCore` parity (already done on macOS; repeatable on iOS):**
   - [check_curlcore_pipeline.py](../../scripts/ios_probe/check_curlcore_pipeline.py) already verified that `CurlPipeline.run` on the saved `tasks_landmarks.jsonl.gz` streams matches Python `8/8` (`proper_curls`) and `20/20` (`swing1`) ([curlcore_stage7_pipeline_summary.json](../evidence/ios_probe/curlcore_stage7_pipeline_summary.json)).
   - As an iOS-architecture sanity check, feed those saved `tasks_landmarks.jsonl.gz` files into `CurlPipeline.run` in an iOS unit test / debug harness (no video decoding) and assert exact `8/8` and `20/20` prediction parity on `arm64`.
2. **AVFoundation frame & rotation checks (synthetic/metadata level, no training-video decoding on Mac):**
   - Verify `AVAssetReaderTrackOutput` delivers `kCVPixelBufferPixelFormatType_32BGRA`, monotonically increasing millisecond timestamps, and correct `preferredTransform -> UIImage.Orientation` mapping across 0°/90°/180°/270° test clips on iOS.
3. **End-to-end check against `proper_curls` and `swing1`:**
   - **Constraint:** Confirming the *full* `AVAssetReader -> PoseLandmarker -> CurlPipeline.run` path against `proper_curls` and `swing1` **cannot** be done without actually decoding those video files on an iOS device (or iOS Simulator) via `AVFoundation` + `MediaPipeTasksVision` 1.2.3; per [agent_rule_no_video_reprocessing.md](../agent_rule_no_video_reprocessing.md), we must **not** decode them on the Mac.
   - To check end-to-end on the iPhone 8 (if/when user-approved on device): import copies of `proper_curls` and `swing1` to the iPhone via Files/AirDrop, run the iOS video-input flow on device, and compare `frameCount` (`900` / `894`), `boundaries.count` (`8` / `20`), `rep_number`/`arm`, and `predictedClass` (`8/8` and `20/20`) against the saved `new_rep_features.csv` files under `docs/evidence/ios_probe/approved_tasks_only_20261129/`.
   - Note: `MediaPipeTasksVision` 1.2.3 on iOS `arm64` + `AVAssetReader` may produce slightly different floating-point landmarks than the `x86_64` Mac Python MediaPipe Tasks run that generated `tasks_landmarks.jsonl.gz`, so exact `8/8` / `20/20` agreement on decoded iOS video is **UNVERIFIED** until measured on device.
