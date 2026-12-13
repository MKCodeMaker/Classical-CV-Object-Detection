"""CLI entry point for the Classical CV Object Detection prototype."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from src.config import ConfigError, PipelineConfig, ScaleConfig
from src.features import (
    FeatureExtractionError,
    ReferenceDescriptorError,
    extract_candidate_descriptor,
    extract_reference_descriptor,
)
from src.image_io import (
    ImageLoadError,
    ROISelectionError,
    build_input_metadata,
    map_box_to_original,
    prepare_image_context,
    select_references,
    validate_category_labels,
)
from src.segmentation import (
    SegmentationError,
    render_segmentation_debug,
    search_candidates,
    split_merged_candidates,
    validate_classification_input,
)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with prototype input/output options."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Model-free classical computer vision object detection prototype "
            "(Step 5: input, segmentation, conditional watershed, and handcrafted "
            "descriptors; similarity matching pending)."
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
        help="Directory where outputs (or Step 3 debug masks) will be written.",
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
        help=(
            "Step 3 diagnostic mode: write foreground mask and unlabelled candidate "
            "overlay images to --output-dir."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run Step 2 input/ROI selection and Step 3 class-agnostic candidate search."""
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

    try:
        raw_seg_result = search_candidates(ctx, references, config.mask, config.features)
        seg_result = split_merged_candidates(ctx, raw_seg_result, config.mask)
        debug_paths: dict[str, str] = {}
        if args.debug_segmentation:
            rendered = render_segmentation_debug(ctx, seg_result, args.output_dir)
            debug_paths = {key: str(path) for key, path in rendered.items()}
    except (SegmentationError, OSError) as exc:
        print(f"Segmentation error: {exc}", file=sys.stderr)
        return 1

    ref_descriptor_summaries: list[dict[str, object]] = []
    cand_descriptor_summaries: list[dict[str, object]] = []
    if not seg_result.diagnostics.get("is_blank_scene"):
        try:
            validate_classification_input(seg_result)
        except SegmentationError as exc:
            print(f"Segmentation error: {exc}", file=sys.stderr)
            return 1

        try:
            for idx, ref_fg in enumerate(seg_result.reference_masks, start=1):
                ref_desc = extract_reference_descriptor(
                    ctx, ref_fg, config.features, region_id=f"ref_{idx}"
                )
                ref_descriptor_summaries.append(
                    {"label": ref_fg.label, **ref_desc.to_summary()}
                )
            for cand in seg_result.candidates:
                cand_desc = extract_candidate_descriptor(ctx, cand, config.features)
                cand_descriptor_summaries.append(cand_desc.to_summary())
        except ReferenceDescriptorError as exc:
            print(f"Reference descriptor error: {exc}", file=sys.stderr)
            return 2
        except FeatureExtractionError as exc:
            print(f"Feature extraction error: {exc}", file=sys.stderr)
            return 1

    metadata = build_input_metadata(ctx, references)
    metadata["stage"] = "step5_feature_extraction_diagnostics"
    metadata["search_path"] = seg_result.search_path
    metadata["reliable"] = seg_result.reliable
    metadata["warnings"] = list(seg_result.warnings)
    metadata["diagnostics"] = seg_result.diagnostics
    metadata["reference_descriptors"] = ref_descriptor_summaries
    metadata["candidates"] = [
        {
            **cand.to_metadata(bbox_original=map_box_to_original(cand.bbox_working, ctx)),
            "status": "unlabelled_candidate",
        }
        for cand in seg_result.candidates
    ]
    metadata["candidate_descriptors"] = cand_descriptor_summaries
    if debug_paths:
        metadata["debug_artifacts"] = debug_paths
    if seg_result.diagnostics.get("is_blank_scene"):
        metadata["note"] = (
            "Blank scene: zero candidates extracted (not valid classification input)."
        )
    else:
        metadata["note"] = (
            "Handcrafted descriptors extracted for references and candidates; "
            "similarity matching and labelling (Step 6) are not yet implemented."
        )
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
