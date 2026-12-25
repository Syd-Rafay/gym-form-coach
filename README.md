# Gym Form Coach

Gym Form Coach is a local video-review app for bicep curls. The backend extracts pose and per-repetition features from an uploaded video, applies the saved classifier, and returns rep-level predictions. It can also analyze an existing per-rep CSV.

**Scope:** the documented evaluation covers unweighted, supinated curls filmed face-on. This is an offline review demo, not validated live coaching. Calibration, Live Coaching, and Settings screens are simulated previews.

## Set up

From the repository root, create a Python environment and install the pinned runtime dependencies:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
pnpm --dir frontend install --frozen-lockfile
```

For the saved-data test suite, install the development requirements instead of the runtime requirements:

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
```

The clean dependency install was tested with Python 3.11.9; other Python versions are unverified ([hardening report](./docs/hardening_report.md)). The frontend uses the checked-in pnpm lockfile; the frozen install command is shown above.

The fresh-clone frontend install attempt was blocked by a Corepack `EPERM` reading `lastKnownGood.json` in the sandbox. Whether this reproduces outside the sandbox is unverified ([hardening report](./docs/hardening_report.md)).

## Run locally

Start the backend from the repository root:

```bash
.venv/bin/python -m uvicorn src.api.server:app --port 8000
```

In another terminal, start the frontend:

```bash
pnpm --dir frontend dev
```

The backend command above selects port `8000`, which is also the backend default in [`server.py`](./src/api/server.py#L331); Vite's development port is configured in [`vite.config.ts`](./frontend/vite.config.ts#L35).

On the Upload screen, select a per-rep CSV produced by the extraction pipeline or upload a supported `.mp4`/`.mov` video. The API routes and processing flow are in [`server.py`](./src/api/server.py) and [`analyze_video.py`](./src/inference/analyze_video.py).

## Results and limits

The saved evaluation refits on 367 clean training rows and reports 121 correct predictions out of 160 rows (75.6%) across 8 recorded test sessions. These figures are reproduced by [`eval_day_one.py`](./scripts/eval_day_one.py) and checked in [`report_claims_check.md`](./docs/evidence/report_claims_check.md) and [`csv_rescore.txt`](./docs/evidence/e2e/csv_rescore.txt). They are not an estimate of performance on new people or recording setups: the training data has one video per class, and the saved training and test recordings show the same person ([known-issues decisions D1 and D10](./docs/known_issues_and_decisions.md)).

The saved hardening report records a Test 3 rep-count difference between the 60-fps and 30-fps runs; the cause remains uncertain. Numerical prediction parity between the laptop and iPhone implementations is unverified; the comparison was source-only ([`hardening_report.md`](./docs/hardening_report.md)).

## Known failures and tests

- The `unlabeled` training-label case is a known failure in the hardening report. Its regression test is skipped on this branch because the helper it exercises is not included in the release file scope ([`hardening_report.md`](./docs/hardening_report.md), [`test_hardening_saved_artifacts.py`](./tests/test_hardening_saved_artifacts.py)).
- Re-extracting saved Test 1 had prediction drift; the cause remains unverified (decision D11 in [`known_issues_and_decisions.md`](./docs/known_issues_and_decisions.md) and the [hardening report](./docs/hardening_report.md)).
- Run the saved-data and rep-counter tests with:

  ```bash
  .venv/bin/python -m pytest -q tests/test_hardening_saved_artifacts.py tests/test_curl_state_machine.py
  ```

  These tests use saved artifacts and do not process videos. The documented expected-fail remains intentional; see [`hardening_report.md`](./docs/hardening_report.md) for the test results and other known limitations.

## Project map

- [`src/api/server.py`](./src/api/server.py): FastAPI routes for video/CSV analysis and saved runs.
- [`src/batch/`](./src/batch): video extraction and per-rep feature aggregation.
- [`src/geometry/`](./src/geometry): landmark-to-angle and geometry measurements.
- [`models/`](./models): saved classifier, metadata, and feedback reference data.
- [`data/testing/`](./data/testing): saved test CSVs and source videos.
- [`docs/instructor_report.md`](./docs/instructor_report.md): evaluation details and limitations.
- [`docs/evidence/`](./docs/evidence): saved evaluation outputs and claim checks.
