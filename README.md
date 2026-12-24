# Gym Form Coach (CurlCoach)

Gym Form Coach is a bicep-curl form reviewer built with MediaPipe Pose tracking and a 22-feature multinomial logistic-regression classifier (`good`, `elbow`, `hip_swing`, `spine_shoulder`). Hand-set geometric thresholds remain in `src/exercise/curl_state_machine.py` and `src/ml/live_coach.py` alongside the learned classifier.

---

## Scope and Limits

- **Capture scope:** unweighted barbell curls, supinated (palms-up) grip, face-on camera, one person.
- **Label & split limits:** labels are user-intended session labels not checked against independent frame-by-frame video review; phone clips share one camera setup and are not independent test distributions; pronated clips were never evaluated.
- **App behavior:** CSV import in the app replays exported per-rep features and is **not** video analysis. The iPhone port is in progress and has **no** accuracy figure; phone timings are not saved in the repository and are not evidence.

---

## Branches

| Branch | Purpose |
|---|---|
| [`main`](https://github.com/Syd-Rafay/gym-form-coach/tree/main) | Saved evidence for the claims in the application (`docs/claims_to_evidence.md`) |
| [`ios-port`](https://github.com/Syd-Rafay/gym-form-coach/tree/ios-port) | iPhone port in progress, no accuracy figure |
| [`demo-final`](https://github.com/Syd-Rafay/gym-form-coach/tree/demo-final) | Laptop demo with `"Retrained (experimental)"` (`candidate_d15_elbow025`) next to the original; `candidate_d15_elbow025` failed its written rule and is included as an experimental option with the original selectable |
| [`retrain-sessions`](https://github.com/Syd-Rafay/gym-form-coach/tree/retrain-sessions) | Retraining experiments (`candidate_d15`, `task27_report.json`) |

---

## Results

- **Original 22-feature model (`models/curl_form_classifier.joblib`):** Fitted on `367` rep-arm rows from 4 training recordings (keeping left and right arms of the same rep in the same cross-validation group). Tested across 8 separate recordings (`160` rows): **`121/160` (`75.6%`)** correct vs **`100/160`** for always predicting `good`, with per-recording accuracy ranging from **`15.0%` (`3/20`)** to **`100.0%` (`20/20`)** (`docs/evidence/e2e/csv_rescore.txt`).
- **Second same-setup phone clip (`40` rows, `experiments/retrain_dec7/task27_report.json`):** Original model scored **`17/40` (`42.5%`)**; `candidate_d15` (`experiments/retrain_dec7/candidate_d15.joblib`) scored **`30/40` (`75.0%`)**. `candidate_d15` differs from the original model in three ways: `492` training rows, `15` features, and `C=0.1`.
- **Experimental elbow-weight variant (`candidate_d15_elbow025`, class weight × `0.25` for `elbow`):** Scored `+2` rows (`34` vs `32`) where its written pass rule required `+4`, so it was **not** adopted as an improvement. Because its rule was committed in the same commit as its result (`c5d490c`), it is not an independent prior criterion. It remains selectable on `demo-final` only as `"Retrained (experimental)"` alongside the original model.
- **Timing:** Saved runs took `87` to `126` ms per frame (`126` ms/frame from a Mac batch run on `testing_curls2`; hardware specifications are not recorded in the repo). See [`docs/claims_to_evidence.md`](docs/claims_to_evidence.md).

---

## Reproducing Without Raw Videos

Raw training and test videos are personal recordings and are **not** included in the repository. All evaluation tables can be reproduced directly from the saved per-rep CSVs:

```bash
.venv/bin/python scripts/eval_day_one.py
```

Expected result: `121/160` (`75.6%`) across Tests 1–8 (`docs/evidence/e2e/csv_rescore.txt`). Dependencies are pinned in `requirements.txt` (`scikit-learn==1.9.0`).

### Running the web app locally

```bash
git clone https://github.com/Syd-Rafay/gym-form-coach.git
cd gym-form-coach
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn src.api.server:app --port 8000
```

In a second terminal (Node.js 18+ and `pnpm`):

```bash
pnpm --prefix frontend install && pnpm --prefix frontend dev
```

Open the local URL printed by Vite (`http://localhost:8443` or `http://localhost:5173`). Use **CSV Import** with any saved `curls_dataset_reps.csv` under `data/` to replay exported features, or upload your own `.mp4`/`.mov` clip to run MediaPipe locally.

### Render upload demo

The `render-demo` branch packages the built frontend and FastAPI API in the Docker image. On Render, create a Docker web service from that branch and use the Dockerfile's default command:

```bash
uvicorn src.api.server:app --host 0.0.0.0 --port ${PORT:-10000}
```

Video uploads are limited to 10 seconds and 25 MB. Each clip is staged in a temporary directory for processing and removed afterward; video run artifacts are not saved. The page labels this as an unvalidated demo and displays no accuracy metric. No Render service has been created by this change.

---

## Evidence Index

See [`docs/claims_to_evidence.md`](docs/claims_to_evidence.md) for the full mapping from each claim to its saved file and line numbers.
