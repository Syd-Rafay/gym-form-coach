# MediaPipe Tasks Pose Landmarker parity probe

- Results cover only the approved ranges: all decoded frames of `swing1.mov` and the first 900 frames of `proper_curls.mov`.
- The only new pose engine used was MediaPipe Tasks Pose Landmarker, heavy model, VIDEO mode.
- No frames were skipped or subsampled.
- Input downscale matches the existing pipeline: preserve aspect ratio, maximum 1280x720, `INTER_AREA`.
- Confidence thresholds: detection 0.7, presence 0.7, tracking 0.7; existing geometry visibility threshold 0.7.
- Model file path: `/var/folders/pd/nrn18jhx5215nxqzym3r787m0000gn/T/pose_landmarker_heavy.task`
- Model URL: https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
- Model SHA-256: `64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b`

Official iOS setup guide: https://developers.google.com/edge/mediapipe/solutions/setup_ios

Exact platform requirement lines:

> To create iOS applications with MediaPipe Tasks, your development environment requires the following:
> - macOS Ventura 13.0 or greater.
> - [Xcode](https://developer.apple.com/support/xcode/) 14.3 or greater.
> - iOS device or simulator with at least iOS 15.0. An iOS simulator can run applications that don't require the physical device camera.
> MediaPipe Tasks is distributed through Swift Package Manager (SPM) in Xcode.
> CocoaPods: not found.

## Alignment check

| Clip | Existing angle rows | Existing frame_index range | Compared rows/range | Frames decoded in approved range | Source frames (declared/decoded) | Aligned |
|---|---:|---|---|---:|---|---|
| proper_curls.mov | 21512 | 1-21512 | 900 (1-900) | 900 | 21539/UNVERIFIED (only first 900 frames requested) | True |
| swing1.mov | 894 | 1-894 | 894 (1-894) | 894 | 901/894 | True |

## First-100-frame timing and projection

| Clip | Frames timed | Elapsed (s) | s/frame | Projected frames | Projected clip time (s) |
|---|---:|---:|---:|---:|---:|
| proper_curls.mov | 100 | 13.877 | 0.13877 | 900 | 124.9 |
| swing1.mov | 100 | 11.863 | 0.11863 | 894 | 106.1 |

- Projected total for both approved clips: **4.28 minutes**.

## Per-frame angle differences

| Clip | Angle column | Valid paired frames | Median abs diff | P95 abs diff | Units | Existing CSV no-pose count | Tasks no-pose count |
|---|---|---:|---:|---:|---|---|---:|
| proper_curls.mov | left_elbow | 900 | 2.4046 | 6.7478 | degrees | 0 rows (blank-angle proxy only) | 0 |
| proper_curls.mov | right_elbow | 820 | 2.5247 | 5.2670 | degrees | 0 rows (blank-angle proxy only) | 0 |
| proper_curls.mov | left_upper_arm | 900 | 0.9914 | 2.9574 | degrees | 0 rows (blank-angle proxy only) | 0 |
| proper_curls.mov | right_upper_arm | 820 | 0.7818 | 2.4563 | degrees | 0 rows (blank-angle proxy only) | 0 |
| proper_curls.mov | left_upper_arm_dev | 900 | 0.9914 | 2.9574 | degrees | 0 rows (blank-angle proxy only) | 0 |
| proper_curls.mov | right_upper_arm_dev | 820 | 0.7818 | 2.4563 | degrees | 0 rows (blank-angle proxy only) | 0 |
| proper_curls.mov | left_wrist_lateral_dev | 900 | 0.0032 | 0.0080 | normalized image coordinates | 0 rows (blank-angle proxy only) | 0 |
| proper_curls.mov | right_wrist_lateral_dev | 900 | 0.0028 | 0.0080 | normalized image coordinates | 0 rows (blank-angle proxy only) | 0 |
| proper_curls.mov | torso | 900 | 0.1762 | 0.5620 | degrees | 0 rows (blank-angle proxy only) | 0 |
| proper_curls.mov | torso_dev | 900 | 0.1762 | 0.5620 | degrees | 0 rows (blank-angle proxy only) | 0 |
| proper_curls.mov | shoulder_tilt | 900 | 0.1502 | 0.3958 | degrees | 0 rows (blank-angle proxy only) | 0 |
| swing1.mov | left_elbow | 894 | 1.3975 | 5.3760 | degrees | 0 rows (blank-angle proxy only) | 0 |
| swing1.mov | right_elbow | 894 | 1.4195 | 6.5739 | degrees | 0 rows (blank-angle proxy only) | 0 |
| swing1.mov | left_upper_arm | 894 | 0.8378 | 2.7840 | degrees | 0 rows (blank-angle proxy only) | 0 |
| swing1.mov | right_upper_arm | 894 | 0.8218 | 2.2225 | degrees | 0 rows (blank-angle proxy only) | 0 |
| swing1.mov | left_upper_arm_dev | 894 | 0.8378 | 2.7840 | degrees | 0 rows (blank-angle proxy only) | 0 |
| swing1.mov | right_upper_arm_dev | 894 | 0.8218 | 2.2225 | degrees | 0 rows (blank-angle proxy only) | 0 |
| swing1.mov | left_wrist_lateral_dev | 894 | 0.0028 | 0.0080 | normalized image coordinates | 0 rows (blank-angle proxy only) | 0 |
| swing1.mov | right_wrist_lateral_dev | 894 | 0.0033 | 0.0087 | normalized image coordinates | 0 rows (blank-angle proxy only) | 0 |
| swing1.mov | torso | 894 | 0.2135 | 0.6519 | degrees | 0 rows (blank-angle proxy only) | 0 |
| swing1.mov | torso_dev | 894 | 0.2135 | 0.6519 | degrees | 0 rows (blank-angle proxy only) | 0 |
| swing1.mov | shoulder_tilt | 894 | 0.1699 | 0.6283 | degrees | 0 rows (blank-angle proxy only) | 0 |

The existing angle CSV has no explicit pose-present flag. Its count of rows with all requested angle fields blank is reported as an observable proxy in the CSV; an exact old-engine no-pose count is **UNVERIFIED**.

## Rep counts and prediction agreement

| Clip | Engine | Left reps | Right reps | Total reps |
|---|---|---:|---:|---:|
| proper_curls.mov | existing legacy outputs | 4 | 4 | 8 |
| proper_curls.mov | Tasks | 4 | 4 | 8 |
| swing1.mov | existing legacy outputs | 10 | 10 | 20 |
| swing1.mov | Tasks | 10 | 10 | 20 |
- **proper_curls.mov:** predictions agree **8/8** matched reps. N is small; this is indicative only.
- **swing1.mov:** predictions agree **17/20** matched reps. N is small; this is indicative only.

## Unverified items

- Native iOS runtime behavior and performance: UNVERIFIED; this was a Python Tasks comparison.
- Legacy rep counts and predictions are restricted to reps whose end frame falls within the Tasks comparison range.
- Exact old-engine no-pose count from CSV-only legacy output: UNVERIFIED.
- When an angle had no paired finite values, its absolute-difference statistics are blank.
