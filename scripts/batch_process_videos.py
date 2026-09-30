#!/usr/bin/env python3
"""CLI entry point for batch processing recorded curl videos and generating a merged labeled dataset.

Usage:
    .venv/bin/python scripts/batch_process_videos.py \\
        --video-dir "/path/to/videos" \\
        --labels-file "/path/to/labels.csv" \\
        --output-dir "data/batch_output"
"""

import argparse
import os
import sys

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.batch.batch_processor import batch_process_videos


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Batch process workout videos through the offline pipeline and generate a consolidated labeled dataset."
    )
    parser.add_argument(
        "--video-dir",
        type=str,
        required=True,
        help="Path to directory containing input video files (.mp4, .mov, .avi, etc.)",
    )
    parser.add_argument(
        "--labels-file",
        type=str,
        default=None,
        help="Optional path to label-list file (CSV, TSV, or JSON) mapping video filename to intended label",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/batch_output",
        help="Destination directory for intermediate CSVs and the final consolidated dataset (default: data/batch_output)",
    )
    parser.add_argument(
        "--final-csv",
        type=str,
        default=None,
        help="Explicit filename for the consolidated per-rep dataset CSV (default: <output_dir>/curls_dataset_reps.csv)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        default=True,
        help="Suppress OpenCV window display for fast unattended batch processing (default: True)",
    )
    parser.add_argument(
        "--gui",
        action="store_false",
        dest="headless",
        help="Enable OpenCV visualizer window display during batch processing (slower)",
    )
    parser.add_argument(
        "--playback-speed",
        type=float,
        default=0.0,
        help="Playback speed multiplier (default: 0.0 for maximum hardware throughput)",
    )
    parser.add_argument(
        "--target-reps",
        type=int,
        default=999,
        help="Target rep ceiling per video to ensure complete playback to EOF (default: 999)",
    )
    parser.add_argument(
        "--filter-cutoff",
        type=float,
        default=6.0,
        help="Cutoff frequency in Hz for zero-phase Butterworth filter (default: 6.0)",
    )
    parser.add_argument(
        "--filter-order",
        type=int,
        default=4,
        help="Order for zero-phase Butterworth filter (default: 4)",
    )

    args = parser.parse_args()

    if not os.path.isdir(args.video_dir):
        print(f"[ERROR] Video directory not found: '{args.video_dir}'", file=sys.stderr)
        return 1

    if args.labels_file and not os.path.isfile(args.labels_file):
        print(f"[ERROR] Labels file not found: '{args.labels_file}'", file=sys.stderr)
        return 1

    summary = batch_process_videos(
        video_dir=args.video_dir,
        labels_file=args.labels_file,
        output_dir=args.output_dir,
        final_csv_path=args.final_csv,
        headless=args.headless,
        target_reps=args.target_reps,
        playback_speed=args.playback_speed,
        filter_cutoff=args.filter_cutoff,
        filter_order=args.filter_order,
    )

    return 0 if summary.get("total_videos_found", 0) > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
