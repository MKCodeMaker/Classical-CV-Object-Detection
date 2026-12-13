"""CLI entry point for the Classical CV Object Detection prototype."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Sequence

from src.config import ConfigError, PipelineConfig, ScaleConfig
from src.features import (
    FeatureExtractionError,
    ReferenceDescriptorError,
    extract_reference_descriptor,
)
from src.image_io import (
    ImageLoadError,
    ROISelectionError,
    prepare_image_context,
    select_references,
    validate_category_labels,
)
from src.matching import MatchingError, match_candidates
from src.segmentation import (
    SegmentationError,
    render_segmentation_debug,
    search_candidates,
    split_merged_candidates,
    validate_classification_input,
)
from src.visualization import VisualizationError, export_results


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for interactive or headless reference detection."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Model-free classical computer vision object detection prototype. "
            "Locates and labels instances of two user-selected reference categories "
            "from a single input photograph without trained models."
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
        help="Directory where annotated.png and results.json will be written.",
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
    parser.add_argument(
        "--debug-segmentation",
        action="store_true",
        help="Optional: also save foreground mask and candidate debug overlays to --output-dir.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the end-to-end classical CV detection, matching, and export pipeline."""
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

    t_e2e_start = time.perf_counter()
    t_io = time.perf_counter()
    try:
        ctx = prepare_image_context(args.image, config.scale)
    except ImageLoadError as exc:
        print(f"Image load error: {exc}", file=sys.stderr)
        return 1
    image_io_ms = (time.perf_counter() - t_io) * 1000.0

    t_roi = time.perf_counter()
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
    roi_selection_ms = (time.perf_counter() - t_roi) * 1000.0

    t_algo = time.perf_counter()
    try:
        raw_seg_result = search_candidates(ctx, references, config.mask, config.features)
        seg_result = split_merged_candidates(ctx, raw_seg_result, config.mask)
        validate_classification_input(seg_result)

        ref_descriptors = []
        for idx, ref_fg in enumerate(seg_result.reference_masks, start=1):
            ref_desc = extract_reference_descriptor(
                ctx, ref_fg, config.features, region_id=f"ref_{idx}"
            )
            ref_descriptors.append((ref_fg.label, ref_desc))

        matching_result = match_candidates(
            ctx=ctx,
            seg_result=seg_result,
            ref_descriptors=ref_descriptors,
            feature_config=config.features,
            scoring_config=config.scoring,
        )
    except ReferenceDescriptorError as exc:
        print(f"Reference descriptor error: {exc}", file=sys.stderr)
        return 2
    except (SegmentationError, FeatureExtractionError, MatchingError) as exc:
        print(f"Pipeline error: {exc}", file=sys.stderr)
        return 1
    algorithm_ms = (time.perf_counter() - t_algo) * 1000.0

    timings_ms = {
        "image_io_ms": round(image_io_ms, 3),
        "roi_selection_ms": round(roi_selection_ms, 3),
        "algorithm_ms": round(algorithm_ms, 3),
    }

    export_timings: dict[str, float] = {}
    try:
        exported = export_results(
            output_dir=args.output_dir,
            ctx=ctx,
            references=references,
            config=config,
            seg_result=seg_result,
            matching_result=matching_result,
            timing_ms=timings_ms,
            export_timings_out=export_timings,
        )
        if args.debug_segmentation:
            t_debug = time.perf_counter()
            debug_paths = render_segmentation_debug(ctx, seg_result, args.output_dir)
            export_timings["debug_write_ms"] = round(
                (time.perf_counter() - t_debug) * 1000.0, 3
            )
            exported.update(debug_paths)
    except (VisualizationError, SegmentationError, OSError) as exc:
        print(f"Output write error: {exc}", file=sys.stderr)
        return 1

    end_to_end_ms = round((time.perf_counter() - t_e2e_start) * 1000.0, 3)
    summary_timings = {
        **timings_ms,
        **export_timings,
        "end_to_end_ms": end_to_end_ms,
    }
    summary = {
        "input_filename": ctx.source_path.name,
        "search_path": seg_result.search_path,
        "counts": matching_result.counts,
        "unknown_count": matching_result.unknown_count,
        "total_detections": matching_result.total_count,
        "outputs": {k: str(v) for k, v in exported.items()},
        "timing_ms": summary_timings,
        "warnings": list(matching_result.warnings),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
