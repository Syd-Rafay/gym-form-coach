"""Unattended batch video processing and dataset consolidation engine.

Iterates over an entire directory of recorded workout videos, runs each through
the offline high-accuracy MediaPipe pass and zero-phase Butterworth filtering
pipeline, extracts per-rep kinematic feature vectors, merges manual ground-truth
labels, and produces a single unified CSV table for training/evaluation in Colab.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

from src.main import parse_args, run_pipeline
from .aggregation import (
    CONSOLIDATED_HEADERS,
    extract_rep_features_from_csvs,
    load_label_mapping,
    save_consolidated_dataset,
)


def find_videos_in_directory(
    video_dir: str,
    extensions: Sequence[str] = (".mp4", ".mov", ".avi", ".mkv"),
) -> List[str]:
    """Discover all supported video files inside a directory.

    Args:
        video_dir: Directory path to scan.
        extensions: Iterable of allowed file extensions.

    Returns:
        List[str]: Alphabetically sorted list of full video file paths.
    """
    if not os.path.isdir(video_dir):
        return []

    valid_exts = {e.lower() for e in extensions}
    found = []
    for root, _, files in os.walk(video_dir):
        for f in files:
            _, ext = os.path.splitext(f)
            if ext.lower() in valid_exts and not f.startswith("."):
                found.append(os.path.join(root, f))

    found.sort()
    return found


def batch_process_videos(
    video_dir: str,
    labels_file: Optional[str] = None,
    output_dir: str = "data/batch_output",
    final_csv_path: Optional[str] = None,
    extensions: Sequence[str] = (".mp4", ".mov", ".avi", ".mkv"),
    headless: bool = True,
    target_reps: int = 999,
    playback_speed: float = 0.0,
    filter_cutoff: float = 6.0,
    filter_order: int = 4,
) -> Dict[str, Any]:
    """Execute batch processing over all videos in video_dir and merge labeled reps into ONE final CSV.

    Args:
        video_dir: Path to directory containing recorded videos.
        labels_file: Path to file mapping video filename to intended label.
        output_dir: Root directory for batch output artifacts.
        final_csv_path: Explicit destination path for consolidated CSV.
                        Defaults to ``<output_dir>/curls_dataset_reps.csv``.
        extensions: Supported video extensions.
        headless: If True, suppress OpenCV GUI windows for unattended execution.
        target_reps: Upper ceiling on reps per video to ensure full playback.
        playback_speed: Playback speed multiplier (0 = maximum throughput / no delay).
        filter_cutoff: Cutoff frequency in Hz for offline Butterworth filter.
        filter_order: Filter order for offline Butterworth filter.

    Returns:
        Dict[str, Any]: Comprehensive summary dictionary of batch processing results.
    """
    start_wall_time = time.perf_counter()
    os.makedirs(output_dir, exist_ok=True)
    intermediate_dir = os.path.join(output_dir, "intermediate")
    os.makedirs(intermediate_dir, exist_ok=True)

    if final_csv_path is None:
        final_csv_path = os.path.join(output_dir, "curls_dataset_reps.csv")

    # 1. Load label mapping
    label_mapping = load_label_mapping(labels_file)
    print(f"[BATCH] Loaded {len(label_mapping)} label mapping entries from '{labels_file}'.")

    # 2. Find video files
    video_paths = find_videos_in_directory(video_dir, extensions=extensions)
    if not video_paths:
        print(f"[BATCH WARNING] No video files found in '{video_dir}' matching {extensions}.")
        # Write empty consolidated dataset with headers
        save_consolidated_dataset([], final_csv_path)
        return {
            "status": "empty",
            "videos_found": 0,
            "videos_processed": 0,
            "total_reps": 0,
            "final_csv": final_csv_path,
        }

    print(f"[BATCH] Found {len(video_paths)} video(s) in '{video_dir}'. Starting batch processing...")

    all_rep_records: List[Dict[str, Any]] = []
    video_summaries: List[Dict[str, Any]] = []

    # 3. Process each video through the full Stage 1-3 pipeline
    for idx, v_path in enumerate(video_paths, start=1):
        v_name = os.path.basename(v_path)
        v_stem, _ = os.path.splitext(v_name)
        v_key = v_name.lower()

        # Resolve ground-truth label
        assigned_label = label_mapping.get(v_key, label_mapping.get(v_stem.lower(), "unlabeled"))

        v_out_dir = os.path.join(intermediate_dir, v_stem)
        os.makedirs(v_out_dir, exist_ok=True)
        raw_csv_path = os.path.join(v_out_dir, "angles.csv")
        filtered_csv_path = os.path.join(v_out_dir, "angles_filtered.csv")
        reps_csv_path = os.path.join(v_out_dir, "angles_reps.csv")

        print(f"\n[BATCH {idx}/{len(video_paths)}] Processing '{v_name}' (Label: '{assigned_label}')...")

        # Construct pipeline invocation args
        pipeline_args = [
            "--video", v_path,
            "--direct-active",
            "--skip-practice-calibration",
            "--target-reps", str(target_reps),
            "--playback-speed", str(playback_speed),
            "--record-csv", raw_csv_path,
            "--filter-cutoff", str(filter_cutoff),
            "--filter-order", str(filter_order),
            "--batch-mode",   # bypass validity-rejection; every detected cycle gets a unique rep_number
            "--max-missing-frames", "180",      # tolerate MediaPipe occlusion gaps up to ~3s at 60 FPS
            "--max-missing-duration", "3.0",     # explicit duration cap (live default is 1.0s)
        ]
        if headless:
            pipeline_args.append("--headless")

        parsed = parse_args(pipeline_args)

        v_start = time.perf_counter()
        try:
            exit_code = run_pipeline(parsed)
            v_duration = time.perf_counter() - v_start
            success = (exit_code == 0)
        except Exception as e:
            print(f"[BATCH ERROR] Pipeline failed on '{v_name}': {e}", file=sys.stderr)
            v_duration = time.perf_counter() - v_start
            success = False

        # 4. Extract per-rep features if recording artifacts exist
        rep_records = []
        if os.path.isfile(reps_csv_path):
            rep_records = extract_rep_features_from_csvs(
                filtered_csv_path=filtered_csv_path,
                reps_csv_path=reps_csv_path,
                source_video=v_name,
                video_label=assigned_label,
            )
            all_rep_records.extend(rep_records)

        valid_count = sum(1 for r in rep_records if r.get("quality_status") == "VALID")
        rejected_count = sum(
            1 for r in rep_records if r.get("quality_status") in ("REJECTED", "HEURISTIC_REJECT", "DISCARDED")
        )

        print(
            f"[BATCH {idx}/{len(video_paths)}] Completed in {v_duration:.1f}s -> "
            f"{len(rep_records)} reps extracted ({valid_count} VALID, {rejected_count} REJECTED)."
        )

        video_summaries.append({
            "video_name": v_name,
            "video_path": v_path,
            "assigned_label": assigned_label,
            "processing_time_sec": round(v_duration, 2),
            "reps_count": len(rep_records),
            "valid_reps": valid_count,
            "rejected_reps": rejected_count,
            "success": success,
            "raw_csv": raw_csv_path,
            "filtered_csv": filtered_csv_path,
            "reps_csv": reps_csv_path,
        })

    # 5. Save unified consolidated dataset
    saved_final_csv = save_consolidated_dataset(all_rep_records, final_csv_path)
    total_wall_time = time.perf_counter() - start_wall_time

    # 6. Save batch processing summary JSON
    summary_data = {
        "timestamp": datetime.now().isoformat(),
        "total_wall_time_sec": round(total_wall_time, 2),
        "total_videos_found": len(video_paths),
        "total_reps_extracted": len(all_rep_records),
        "final_csv": saved_final_csv,
        "videos": video_summaries,
    }
    summary_json_path = os.path.join(output_dir, "batch_processing_summary.json")
    with open(summary_json_path, mode="w", encoding="utf-8") as jf:
        json.dump(summary_data, jf, indent=2)

    # 7. Print summary report
    print("\n" + "=" * 78)
    print("BATCH PROCESSING COMPLETE — SUMMARY")
    print("=" * 78)
    print(f"Total Videos Processed : {len(video_paths)}")
    print(f"Total Reps Extracted   : {len(all_rep_records)}")
    print(f"Total Elapsed Time     : {total_wall_time:.1f}s")
    print(f"Consolidated Table CSV : {saved_final_csv}")
    print(f"Batch Metadata JSON    : {summary_json_path}")
    print("-" * 78)
    print(f"{'Video Filename':<32} | {'Label':<16} | {'Reps':<6} | {'Valid':<6} | {'Rej':<6}")
    print("-" * 78)
    for vs in video_summaries:
        print(
            f"{vs['video_name']:<32} | "
            f"{vs['assigned_label']:<16} | "
            f"{vs['reps_count']:<6} | "
            f"{vs['valid_reps']:<6} | "
            f"{vs['rejected_reps']:<6}"
        )
    print("=" * 78 + "\n")

    return summary_data
