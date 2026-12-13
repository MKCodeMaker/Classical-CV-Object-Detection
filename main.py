"""CLI entry point for the Classical CV Object Detection prototype."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from src.config import ConfigError, PipelineConfig, ScaleConfig
from src.image_io import (
    ImageLoadError,
    ROISelectionError,
    build_input_metadata,
    prepare_image_context,
    select_references,
    validate_category_labels,
)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with prototype input/output options."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Model-free classical computer vision object detection prototype "
            "(Step 2: image input and reference selection; detection stages pending)."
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
        help=(
            "Two distinct non-empty category names (excluding reserved 'Unknown') "
            "corresponding to the reference selections."
        ),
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
    """Run Step 2 image loading, working-space preparation, and ROI selection."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        labels = validate_category_labels(args.labels)
    except ROISelectionError as exc:
        print(f"Label error: {exc}", file=sys.stderr)
        return 2

    if (args.roi1 is None) != (args.roi2 is None):
        print(
            "ROI error: Both --roi1 and --roi2 must be provided together for headless mode, "
            "or omit both for interactive ROI selection.",
            file=sys.stderr,
        )
        return 2

    try:
        config = PipelineConfig(scale=ScaleConfig(max_working_dim=args.max_dim))
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    try:
        ctx = prepare_image_context(args.image, config.scale)
    except ImageLoadError as exc:
        print(f"Image load error: {exc}", file=sys.stderr)
        return 1

    try:
        references = select_references(
            ctx,
            labels,
            config.scale,
            roi1=args.roi1,
            roi2=args.roi2,
        )
    except ROISelectionError as exc:
        print(f"ROI selection error: {exc}", file=sys.stderr)
        return 2

    metadata = build_input_metadata(ctx, references)
    metadata["output_dir"] = str(args.output_dir)
    metadata["stage"] = "step2_input_and_reference_selection"
    metadata["note"] = (
        "Image loaded and reference ROIs validated; object search and matching "
        "are not implemented until Steps 3-6."
    )
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
