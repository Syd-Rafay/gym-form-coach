# Gym Form Coach

An AI-powered bicep-curl form reviewer built as a final-year engineering project. It uses MediaPipe Pose to extract joint angles from video, then classifies each rep as good form, elbow flare, hip swing, or spine/shoulder lean with a multinomial logistic-regression model.

**Current scope:** unweighted barbell curls, supinated (palms-up) grip, face-on camera, review mode only. Weighted curls, other exercises, and real-time feedback are not implemented.

---

## Requirements

- Python 3.11+ with the project's `.venv` already set up
- Node.js 18+ and pnpm
- macOS (tested) — MediaPipe's GPU path uses OpenGL

**Video requirements:** face-on camera, 1920x1080, about 60 fps. Other frame rates and resolutions are untested and may be scored less reliably.

---

## Starting the app

**1. Backend** (from repo root):
```bash
.venv/bin/uvicorn src.api.server:app --port 8000
```

**2. Frontend** (new terminal, from repo root):
```bash
pnpm --prefix frontend dev
```

The frontend opens at **http://localhost:8443** (Vite default configured in `frontend/vite.config.ts`, line 35). The backend API runs at **http://localhost:8000**.

---

## Using the app

### CSV upload (fast — seconds)
1. Open http://localhost:8443, click **Exercise Selection → Bicep Curl**.
2. On the Upload screen, choose the **Upload CSV** tab.
3. Drop a `curls_dataset_reps.csv` file produced by the extraction pipeline.
4. The Set Summary appears immediately with per-rep predictions and feedback.

Pre-extracted CSVs for all 8 test sessions live in `data/testing/test*/`.

### Video upload (slow — ~6 minutes for a 54-second clip)
1. Same flow, but keep the default **Upload Video** tab.
2. Drop a `.mov` or `.mp4` file. The progress bar shows five stages: Started → Extracting → Filtering → Predicting → Done.
3. Processing runs MediaPipe on every frame; expect roughly 6× real time on the development machine.

A run uploaded once appears in **History** and can be reopened at any time without re-processing.

### Record and analyze
1. On the Upload screen, choose **Record**, grant camera permission, and check the actual camera resolution and frame rate shown below the preview.
2. Select **Start Recording**, perform the set, then select **Stop and Analyze**. The preview and saved recording use the same horizontally corrected image so the analyzer receives the corrected left/right orientation. The recording is submitted to the same offline analysis flow automatically; this is not live form coaching. Select **Cancel and Discard** to stop the camera, clear the in-memory recording data, and return without creating or analyzing a video file.
3. Recording requests 1920×1080 at 60 fps, but the camera/browser may provide different settings. MP4 is preferred; MOV is used only when the browser reports it can record that accepted format. If neither format is available, recording stops with an explicit error. WebM recording is not supported.

### Recording acceptance gate (QA only)
Use the real app entrypoint above to record two clips with known rep counts: good curls and deliberate hip-swing curls. For each clip, record the displayed actual camera settings, decoded frame count divided by clip duration, detected reps versus reps performed, and predictions per class. **Pass** requires both clips to analyze, exact rep counts, and every prediction matching the clip's intended class; otherwise report **Fail** and the measurements. Keep these QA clips out of training data. Do not change or retrain the model to make this gate pass.

---

## UI demo-only screens

The following screens are scaffolded UI previews. They do not connect to live camera hardware and no model runs behind them:

| Screen | Label shown in UI |
|--------|------------------|
| Calibration | "Simulated preview" (amber badge) |
| Live Coaching | "Simulated preview" (amber badge) |
| Settings | "Simulated preview" (amber badge); toggles are client-only state |

---

## Where things live

| Path | Contents |
|------|----------|
| `src/api/server.py` | FastAPI backend — `/api/analyze` (video), `/api/analyze-csv`, `/api/runs` |
| `src/batch/` | Extraction pipeline and per-rep feature aggregation |
| `src/exercise/` | State machine, pose estimation, heuristic gates |
| `models/curl_form_classifier.joblib` | Trained LR model |
| `models/curl_good_stats.json` | Per-feature mean/std for good reps (feedback reference) |
| `data/testing/` | 8 test-session CSVs and their source videos |
| `docs/instructor_report.md` | Full project report |
| `docs/evidence/` | All reproducibility evidence, screenshots, and claim checks |

---

## Reproducing the evaluation numbers

```bash
.venv/bin/python scripts/eval_day_one.py
```

Expected output: LR total 121/160 (75.6%) across 8 test sessions, fitted on all 367 clean training rows. See `docs/evidence/e2e/csv_rescore.txt` for the saved run.
