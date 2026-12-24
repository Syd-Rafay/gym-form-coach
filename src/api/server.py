"""FastAPI backend server connecting frontend to offline video & CSV analysis."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import io
import json
import math
from pathlib import Path
import queue
import shutil
import tempfile
import threading
from typing import Any, AsyncGenerator, Dict, List
import uuid

import cv2
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import pandas as pd

from src.inference.analyze_video import analyze_video, classify_dataframe

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / "data" / "app_runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)
MAX_VIDEO_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_MULTIPART_OVERHEAD_BYTES = 64 * 1024
MAX_VIDEO_DURATION_SECONDS = 10
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

app = FastAPI(title="Gym Form Coach Review API")

# Enable CORS for local Vite dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def reject_oversized_video_requests(request: Request, call_next):
    if request.url.path == "/api/analyze":
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                request_size = int(content_length)
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={"detail": "Invalid Content-Length header."},
                )
            if request_size > MAX_VIDEO_UPLOAD_BYTES + MAX_MULTIPART_OVERHEAD_BYTES:
                return JSONResponse(
                    status_code=413,
                    content={"detail": "Video uploads must be 25 MB or smaller."},
                )
    return await call_next(request)


def _validate_video_duration(video_path: Path) -> None:
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise HTTPException(
                status_code=400,
                detail="Could not read the uploaded video. Use a valid .mp4 or .mov clip.",
            )
        frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        frames_per_second = float(capture.get(cv2.CAP_PROP_FPS))
        if (
            not math.isfinite(frame_count)
            or not math.isfinite(frames_per_second)
            or frame_count <= 0
            or frames_per_second <= 0
        ):
            raise HTTPException(
                status_code=400,
                detail="Could not verify video duration. Use a standard video up to 10 seconds.",
            )
        if frame_count / frames_per_second > MAX_VIDEO_DURATION_SECONDS:
            raise HTTPException(
                status_code=400,
                detail="Video must be 10 seconds or shorter.",
            )
    finally:
        capture.release()


def save_app_run(
    source: str,
    original_filename: str,
    original_csv_bytes: bytes,
    result: Dict[str, Any],
) -> str:
    """Save an analysis run to data/app_runs/<run_id>/."""
    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Original CSV unchanged
    (run_dir / "original.csv").write_bytes(original_csv_bytes)

    # 2. Predictions JSON
    with (run_dir / "predictions.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    # 3. Small metadata JSON
    rejected_count = len(result.get("feedback", {}).get("rejected_reps", []))
    meta = {
        "id": run_id,
        "source": source,
        "original_filename": original_filename,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_file_name": "curl_form_classifier.joblib",
        "training_row_count": 367,
        "n_reps": result.get("summary", {}).get("n_rows", len(result.get("rows", []))),
        "class_counts": result.get("summary", {}).get("class_counts", {}),
        "rejected_count": rejected_count,
    }
    with (run_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return run_id


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/analyze-csv")
async def analyze_csv_endpoint(file: UploadFile = File(...)) -> JSONResponse:
    """Analyze an uploaded repetitions CSV file and return the classifier predictions.

    Validates columns against the model metadata JSON, runs only the classifier,
    and returns the same response format as /api/analyze.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    suffix = Path(file.filename).suffix.lower()
    if suffix != ".csv":
        raise HTTPException(status_code=400, detail="Only .csv files are supported")

    content = await file.read()
    if not content or not content.strip():
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty")

    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid CSV format: {e}")

    try:
        result = classify_dataframe(
            extracted=df,
            source_filename=file.filename,
            progress_callback=None,
            enforce_unlabeled=False,
        )
    except (ValueError, RuntimeError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Classifier error: {e}")

    # Save to data/app_runs/
    run_id = save_app_run(
        source="csv",
        original_filename=file.filename,
        original_csv_bytes=content,
        result=result,
    )
    result["run_id"] = run_id
    return JSONResponse(content=result)


@app.get("/api/runs")
def list_runs() -> list[dict[str, Any]]:
    """List all saved runs in data/app_runs/ sorted newest first."""
    runs = []
    if RUNS_DIR.is_dir():
        for p in RUNS_DIR.iterdir():
            if p.is_dir() and (p / "meta.json").is_file():
                try:
                    with (p / "meta.json").open("r", encoding="utf-8") as f:
                        meta = json.load(f)
                    if "rejected_count" not in meta:
                        pred_file = p / "predictions.json"
                        if pred_file.is_file():
                            with pred_file.open("r", encoding="utf-8") as pf:
                                pred = json.load(pf)
                            meta["rejected_count"] = len(pred.get("feedback", {}).get("rejected_reps", []))
                        else:
                            meta["rejected_count"] = 0
                    runs.append(meta)
                except Exception:
                    pass
    runs.sort(key=lambda r: r.get("timestamp", ""), reverse=True)
    return runs


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    """Retrieve full analysis result and metadata for a specific run."""
    run_dir = RUNS_DIR / run_id
    meta_path = run_dir / "meta.json"
    pred_path = run_dir / "predictions.json"
    if not run_dir.is_dir() or not meta_path.is_file() or not pred_path.is_file():
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")

    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    with pred_path.open("r", encoding="utf-8") as f:
        result = json.load(f)

    if "feedback" not in result:
        from src.inference.feedback import generate_feedback
        orig_csv = run_dir / "original.csv"
        df = pd.read_csv(orig_csv) if orig_csv.is_file() else None
        result["feedback"] = generate_feedback(result, original_df=df)

    result["run_id"] = run_id
    result["meta"] = meta
    return result


@app.get("/api/runs/{run_id}/csv")
def download_run_csv(run_id: str) -> FileResponse:
    """Download the original unchanged CSV associated with a run."""
    run_dir = RUNS_DIR / run_id
    csv_path = run_dir / "original.csv"
    meta_path = run_dir / "meta.json"
    if not run_dir.is_dir() or not csv_path.is_file():
        raise HTTPException(status_code=404, detail=f"Run CSV not found: {run_id}")

    filename = f"{run_id}_original.csv"
    if meta_path.is_file():
        try:
            with meta_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)
                orig = Path(meta.get("original_filename", "")).stem
                if orig:
                    filename = f"{orig}_original.csv"
        except Exception:
            pass

    return FileResponse(
        csv_path,
        media_type="text/csv",
        filename=filename,
    )


@app.post("/api/runs/{run_id}/repredict")
def repredict_run(run_id: str) -> dict[str, Any]:
    """Re-run the classifier model on the saved run's original CSV."""
    run_dir = RUNS_DIR / run_id
    csv_path = run_dir / "original.csv"
    meta_path = run_dir / "meta.json"
    if not run_dir.is_dir() or not csv_path.is_file() or not meta_path.is_file():
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")

    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    df = pd.read_csv(csv_path)
    result = classify_dataframe(
        extracted=df,
        source_filename=meta.get("original_filename", "repredicted.csv"),
        enforce_unlabeled=False,
    )
    result["run_id"] = run_id
    result["meta"] = meta

    # Update predictions.json
    with (run_dir / "predictions.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    # Update meta.json
    meta["repredicted_at"] = datetime.now(timezone.utc).isoformat()
    meta["class_counts"] = result.get("summary", {}).get("class_counts", {})
    meta["rejected_count"] = len(result.get("feedback", {}).get("rejected_reps", []))
    with (run_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return result


@app.post("/api/analyze")
async def analyze_video_endpoint(file: UploadFile = File(...)) -> StreamingResponse:
    """Analyze an uploaded video file and stream stage progress via Server-Sent Events (SSE).

    Stream event types:
      - data: {"type": "progress", "stage": "...", "percent": ...}
      - data: {"type": "result", "data": {...}}
      - data: {"type": "error", "error": "..."}
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in (".mp4", ".mov"):
        raise HTTPException(status_code=400, detail="Only .mp4 and .mov files are supported")

    temp_dir = tempfile.mkdtemp(prefix="coach-upload-")
    response_created = False
    try:
        temp_video_path = Path(temp_dir) / f"uploaded_clip{suffix}"
        output_dir = Path(temp_dir) / "output"

        uploaded_size = 0
        with temp_video_path.open("wb") as buffer:
            while chunk := file.file.read(64 * 1024):
                uploaded_size += len(chunk)
                if uploaded_size > MAX_VIDEO_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Video uploads must be 25 MB or smaller.",
                    )
                buffer.write(chunk)

        _validate_video_duration(temp_video_path)
        event_queue: queue.Queue[dict[str, Any] | None] = queue.Queue()

        def progress_callback(stage: str, percent: int) -> None:
            event_queue.put({"type": "progress", "stage": stage, "percent": percent})

        def run_worker() -> None:
            try:
                result = analyze_video(
                    video_path=temp_video_path,
                    output_dir=output_dir,
                    progress_callback=progress_callback,
                )
                event_queue.put({"type": "result", "data": result})
            except Exception as exc:
                event_queue.put({"type": "error", "error": str(exc)})
            finally:
                event_queue.put(None)

        worker_thread = threading.Thread(target=run_worker, daemon=True)
        worker_thread.start()

        async def event_generator() -> AsyncGenerator[str, None]:
            try:
                while True:
                    try:
                        event = event_queue.get_nowait()
                    except queue.Empty:
                        await asyncio.sleep(0.1)
                        continue

                    if event is None:
                        break

                    yield f"data: {json.dumps(event)}\n\n"
            finally:
                await asyncio.to_thread(worker_thread.join)
                shutil.rmtree(temp_dir)

        response = StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
        response_created = True
        return response
    finally:
        if not response_created:
            shutil.rmtree(temp_dir)


app.mount(
    "/",
    StaticFiles(directory=str(FRONTEND_DIST), html=True, check_dir=False),
    name="frontend",
)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.api.server:app", host="127.0.0.1", port=8000, reload=True)
