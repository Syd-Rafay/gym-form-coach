# Known Issues and Decisions

## DECIDED (do not reopen without new evidence)
- D1 One video per class, one session each: class and session are confounded.
- D2 No in-scope real-world fault test; no spine_shoulder real-world test.
- D3 rep_frames_count and the wrist-drift features depend on capture setup: documented as limitation 10, not fixed.
- D4 Keep duration_sec and rep_frames_count. Removing both lowered LR from 121/160 to 86/160.
- D5 The 0.167 s spine_shoulder row is documented only.
- D6 Any model or feature change must be tested on all 8 evaluation sessions. Never train on them.
- D7 Calibration and Live Coaching are labelled simulated previews. Scope is offline review, unweighted, supinated, face-on.

## PARKED (known, not for the Dec 10 deliverable)
- P1 Live-mode wave-detector state bug.
- P2 spine_shoulder CSV shows 50 of 56 rows in the app.
- P3 Processing progress bar does not stream live.
- P4 Multi-subject data, multi-angle tests, 3D features, temporal models, new filtering.
- P5 Live-mode heuristics and thresholds.

## CORRECTIONS to the Nov 27 audit
- C1 Only Test 7 has about 2.2x the training hip_swing wrist drift. Test 6 is about 1.1x training elbow.
- C2 Comparing Test 3 torso deviation with the spine_shoulder training class does not show session bias.
- C3 Leave-one-session-out on training data is not possible with one video per class.

## OPEN, UNVERIFIED
- U1 1080p input downscaled to 720p before MediaPipe.
- U2 Only elbow angle uses 3D world landmarks.
- U3 All training and test data come from one person.
- U4 Squat is an unvalidated draft, disabled in the UI.
- U5 main.py lines 851-854 pass fallback values to the live score model.
- U6 App re-extraction of Test 1 matched 16/20 day-one calls; cause unknown.
