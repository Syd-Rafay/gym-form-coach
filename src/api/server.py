"""FastAPI backend server connecting frontend to offline video analysis."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import queue
import shutil
import tempfile
import threading
from typing import Any, AsyncGenerator

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from src.inference.analyze_video import analyze_video

app = FastAPI(title="Gym Form Coach Review API")

# Enable CORS for local Vite dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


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

    # Create temporary directory for input video and output artifacts
    temp_dir = tempfile.mkdtemp(prefix="coach-upload-")
    temp_video_path = Path(temp_dir) / file.filename
    output_dir = Path(temp_dir) / "output"

    # Save uploaded file content to disk
    with temp_video_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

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
            event_queue.put(None)  # Sentinel to terminate generator

    worker_thread = threading.Thread(target=run_worker, daemon=True)
    worker_thread.start()

    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            while True:
                # Check for queue item without blocking event loop
                try:
                    event = event_queue.get_nowait()
                except queue.Empty:
                    await asyncio.sleep(0.1)
                    continue

                if event is None:
                    break

                yield f"data: {json.dumps(event)}\n\n"
        finally:
            # Clean up temp directory on disk
            shutil.rmtree(temp_dir, ignore_errors=True)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.api.server:app", host="127.0.0.1", port=8000, reload=True)
