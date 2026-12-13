"""CLI entry point for the Classical CV Object Detection prototype."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from src.config import ConfigError, PipelineConfig, ScaleConfig


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with planned prototype input/output options."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Model-free classical computer vision object detection prototype "
            "(Step 1 initialization; detection stages not yet implemented)."
        ),
    )
    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Path to the single input photograph containing two object categories.",
    )
    parser.add_argument(
        "--labels",
        nargs=2,
        metavar=("LABEL1", "LABEL2"),
        required=True,
        help="Two distinct category names corresponding to the reference selections.",
    )
    parser.add_argument(
        "--roi1",
        nargs=4,
        type=int,
        metavar=("X", "Y", "W", "H"),
        default=None,
        help="Optional explicit ROI for category 1 in original pixel coordinates.",
    )
    parser.add_argument(
        "--roi2",
        nargs=4,
        type=int,
        metavar=("X", "Y", "W", "H"),
        default=None,
        help="Optional explicit ROI for category 2 in original pixel coordinates.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory where annotated output image and results.json will be written.",
    )
    parser.add_argument(
        "--max-dim",
        type=int,
        default=ScaleConfig().max_working_dim,
        help=(
            "Maximum working-image dimension (pixels) while preserving aspect ratio "
            f"(default: {ScaleConfig().max_working_dim})."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and report Stage 1 initialization status."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.labels[0].strip() == "" or args.labels[1].strip() == "":
        print("Error: --labels values must be non-empty.", file=sys.stderr)
        return 2
    if args.labels[0].strip().lower() == args.labels[1].strip().lower():
        print("Error: --labels must specify two distinct categories.", file=sys.stderr)
        return 2

    try:
        config = PipelineConfig(scale=ScaleConfig(max_working_dim=args.max_dim))
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    _ = config
    print(
        "Error: Detection pipeline is not implemented yet (Step 1 initialization only). "
        "Implement Steps 2-6 before running detection.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
