# Agent rule: never re-process videos without explicit approval

**Applies to every agent** (GitHub Copilot, Antigravity, any other). Read this before any task that touches videos, pose extraction, or the `data/` and `docs/evidence/` folders.

## Why this rule exists

- Video extraction is CPU-bound and slow. The owner reports about 7 minutes for a 1-minute phone video on a 2017 MacBook Pro.
- On 2026-11-29 a parity probe was started on full-length clips. It projected more than 2 hours, and the agent kept going while repeatedly waiting 300 seconds. That wasted time and credits.
- The training and evaluation CSV files have already been generated. They are the data of record. Re-creating them adds nothing.

## Rules

1. **Look for existing outputs first.** Before any task that involves videos, search the repository and the project folders for existing results: rep CSVs, `data/labels.csv`, `data/` subfolders, `docs/evidence/`, saved app runs. List the paths and column names you found, and use them.
2. **No video processing by default.** Do not run `scripts/batch_process_videos.py`, `analyze_video`, any MediaPipe model, OpenCV frame reading, or any other pose or frame-extraction step on any video file. This includes "just to double check".
3. **The only exception** is a task prompt that contains the exact line `VIDEO PROCESSING APPROVED` together with: the clip names, the engine, the frame or time range, and a time limit. Without all four, do not process.
4. **When approved, keep it small and safe:**

- Process the shortest stretch that answers the question (default: the first 60 seconds). Use the same range for every engine being compared. Do not skip or subsample frames.
- Time the first 100 frames first. Report seconds per frame and the projected total. If the projection is over the time limit, STOP and report. Do not start the full run.
- Run in the background. Print progress every 500 frames (frames done / total, elapsed seconds). Save results to disk after each clip so the run can resume.
- Check the log at most every 5 minutes. Do not use repeated short wait loops.
5. **Never reprocess training or evaluation clips** to regenerate or "verify" a CSV. If a CSV looks wrong, report it with the file path and the evidence. Do not regenerate it.
6. **Never delete, overwrite or move** existing CSVs, evidence files or videos.
7. **Stopping is always allowed.** If a run is slower than projected, stop it and report. Never write "stopping isn't an option".
8. **Report only measured numbers.** Do not invent progress counts, speeds or projected times. If a number was not measured, write UNVERIFIED.
9. **If unsure whether processing is allowed, stop and ask.**

## Where this rule is referenced

- `AGENTS.md` points to this file.
- `docs/known_issues_and_decisions.md` should list it as a standing decision.
