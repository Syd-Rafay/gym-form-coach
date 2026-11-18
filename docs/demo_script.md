# Demo Script — Gym Form Coach
**3 minutes · first person · review mode · unweighted supinated curls face-on**

---

## Before I start

I have the backend and frontend already running:
```
.venv/bin/uvicorn src.api.server:app --port 8000
pnpm --prefix frontend dev
```

The app is at **http://localhost:8443**.

---

## 1. What this does (30 seconds)

I built a tool that takes a set of bicep curls — either as a pre-extracted CSV or as a video — and tells you, rep by rep, whether the form was good, whether elbows were flaring, or whether the lifter was swinging from the hips. It uses MediaPipe to track joint positions, computes 21 kinematic features per rep, and runs them through a logistic regression classifier trained on labelled curl recordings.

Scope: unweighted curls, supinated grip, single face-on camera, review mode only. The Live Coaching and Calibration screens are UI scaffolding; they carry an amber "Simulated preview" badge to make that clear.

---

## 2. CSV path — hip swing (Test 8) (45 seconds)

I'll start with the fast path. I click **Exercise Selection → Bicep Curl**, then switch to the **Upload CSV** tab on the Upload screen.

I drop:
```
data/testing/test7/testing_curl_output8/curls_dataset_reps.csv
```

Result in about one second:
- **20 reps scored.** 19 classified as hip_swing, 1 as elbow, 0 good.
  *(source: docs/evidence/e2e/csv_rescore.txt — Regime B, Test 8 LR row)*

The Set Summary shows the per-rep cards. I click any red card to see which feature pushed it into hip_swing. The feedback panel says: compared to training good reps, this set's shoulder tilt and torso deviation were elevated.

This run is now saved. I click **View in History** to confirm it's there, labelled "CSV".

---

## 3. CSV path — elbow flare (Test 6) (45 seconds)

Back to Upload, same CSV tab. I drop:
```
data/testing/test6/testing_curl_output6/curls_dataset_reps.csv
```

Result:
- **20 reps scored.** All 20 classified as elbow.
  *(source: docs/evidence/e2e/csv_rescore.txt — Regime B, Test 6 LR row: {'elbow': 20})*

The Set Summary shows every rep flagged. The feedback panel reports that upper-arm lateral deviation was well above the training good mean for this set.

---

## 4. Video path — from History (30 seconds)

I switch to **History** in the left sidebar. I click the run that ends in **4ec015**. This is a video run I uploaded earlier — `without_weights2.mov`, 86 MB, about 54 seconds of curls.

The Set Summary loads from the saved run:
- **20 reps, all classified as good.**
  *(source: docs/evidence/demo_smoke.txt — Step 3)*
- Processing took **341 seconds** end-to-end when the video was first uploaded.
  *(source: docs/evidence/demo_smoke.txt — Step 3: "Completed in 341.75 seconds")*

I am not uploading the video live right now. The progress bar stays at 0 % for most of the extraction — all five SSE stage events arrive at once when MediaPipe finishes — and that would stall the demo for about 6 minutes.

---

## 5. Screen walk (20 seconds)

I briefly open each other screen the examiner will see:

- **History** — both CSV runs and the video run appear, with source badges, newest first.
- **Settings** — three sections: camera calibration, display preferences, account info. Toggles are client-side only. Amber "Simulated preview" badge at the top.
- **Calibration** — step-by-step camera setup guide. Amber "Simulated preview" badge.
- **Live Coaching** — pose overlay UI mockup. Amber "Simulated preview" badge; camera shows "Simulated" status.

---

## 6. If asked about weaknesses

The overall accuracy on 8 real-world test sessions is **121 out of 160 reps (75.6%)**.
*(source: docs/evidence/report_claims_check.md row "5.1 — All 8 sessions: LR 121/160 (75.6%)" → verified PASS against scripts/eval_day_one.py)*

An always-predict-good baseline would score **100 out of 160 reps (62.5%)**, because 100 of the 160 test reps were genuinely good form.
*(source: docs/evidence/report_claims_check.md row "5.1 — Always good baseline: 100/160 (62.5%)" → verified PASS against scripts/report_numbers_check.py Item 2i)*

So the classifier beats the trivial baseline by 13 percentage points. The main limitation is that each fault class was recorded in a single session by one person, so the model hasn't seen inter-subject variation in elbow flare style or hip-swing severity. Performance on a new lifter with a different body proportion or recording angle would need fresh validation.
*(source: docs/evidence/report_claims_check.md — single-session-per-class constraint noted in Section 1.2 PASS row)*

Tests 6 and 7 were recorded at 1280x720 and 30 fps, whether that mattered is untested (Test 6 scored 20/20, Test 7 scored 3/20).
*(source: docs/evidence/capture_setup.txt §3, docs/evidence/e2e/csv_rescore.txt)*
