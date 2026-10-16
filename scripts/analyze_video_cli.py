#!/usr/bin/env python3
"""Command-line entry point for offline one-video classifier inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.analyze_video import analyze_video


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract repetitions from one video and classify them with the saved curl form model."
    )
    parser.add_argument("video_path", help="Path to one input video")
    parser.add_argument("output_dir", help="Directory for extraction artifacts and result.json")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result = analyze_video(args.video_path, output_dir)
    result_path = output_dir / "result.json"
    with result_path.open("w", encoding="utf-8") as result_file:
        json.dump(result, result_file, indent=2, allow_nan=False)
        result_file.write("\n")
    print(result_path)
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
