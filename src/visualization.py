"""Annotated output image rendering and JSON results export."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Sequence

import cv2
import numpy as np

from src.config import PipelineConfig
from src.image_io import ImageContext, ReferenceROI
from src.matching import MatchingResult, UNKNOWN_LABEL
from src.segmentation import SegmentationResult

# Distinct BGR colours (class 1: green, class 2: orange, Unknown: gray-amber).
_CLASS_PALETTE: tuple[tuple[int, int, int], tuple[int, int, int]] = (
    (40, 190, 60),
    (0, 150, 255),
)
_UNKNOWN_COLOR: tuple[int, int, int] = (140, 140, 220)


class VisualizationError(RuntimeError):
    """Raised when rendering or writing output artifacts fails."""


def render_annotated_image(
    ctx: ImageContext,
    matching_result: MatchingResult,
    category_labels: Sequence[str],
) -> np.ndarray:
    """Draw original-coordinate boxes and labels on a copy of the source photo."""
    annotated = ctx.original_bgr.copy()
    img_h, img_w = annotated.shape[:2]

    color_map: dict[str, tuple[int, int, int]] = {
        category_labels[0]: _CLASS_PALETTE[0],
        category_labels[1]: _CLASS_PALETTE[1],
        UNKNOWN_LABEL: _UNKNOWN_COLOR,
    }

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.45, min(1.1, max(img_w, img_h) / 1100.0))
    box_thickness = max(2, int(round(max(img_w, img_h) / 450.0)))
    text_thickness = max(1, int(round(font_scale * 2.0)))

    for det in matching_result.detections:
        x, y, w, h = det.bbox_original
        color = color_map.get(det.label, _UNKNOWN_COLOR)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, box_thickness)

        best_score = max(det.scores.values()) if det.scores else 0.0
        caption = f"#{det.instance_id} {det.label} ({best_score:.2f})"
        (tw, th), baseline = cv2.getTextSize(caption, font, font_scale, text_thickness)

        pad = 4
        bg_w = min(img_w, tw + 2 * pad)
        bg_h = th + baseline + 2 * pad

        # Keep text background and baseline strictly inside image boundaries.
        tx = max(0, min(img_w - bg_w, x))
        if y - bg_h >= 0:
            ty_top = y - bg_h
        elif y + bg_h <= img_h:
            ty_top = y
        else:
            ty_top = max(0, img_h - bg_h)

        cv2.rectangle(
            annotated,
            (tx, ty_top),
            (min(img_w - 1, tx + bg_w), min(img_h - 1, ty_top + bg_h)),
            color,
            -1,
        )
        text_org = (tx + pad, min(img_h - 2, ty_top + pad + th))
        cv2.putText(
            annotated,
            caption,
            text_org,
            font,
            font_scale,
            (15, 15, 15),
            text_thickness,
            cv2.LINE_AA,
        )

    return annotated


def build_results_payload(
    ctx: ImageContext,
    references: Sequence[ReferenceROI],
    config: PipelineConfig,
    seg_result: SegmentationResult,
    matching_result: MatchingResult,
    timing_ms: dict[str, float],
) -> dict[str, Any]:
    """Build the Step 6 structured JSON results payload."""
    return {
        "input_filename": ctx.source_path.name,
        "original_size": [ctx.orig_width, ctx.orig_height],
        "working_size": [ctx.work_width, ctx.work_height],
        "scale": {"scale_x": ctx.scale_x, "scale_y": ctx.scale_y},
        "categories": [ref.to_metadata() for ref in references],
        "effective_config": config.to_dict(),
        "score_semantics": (
            "Heuristic similarity scores in [0, 1]; NOT probabilities or calibrated confidence."
        ),
        "search_diagnostics": {
            "search_path": seg_result.search_path,
            "reliable": seg_result.reliable,
            "warnings": list(seg_result.warnings),
            "reconciled_duplicates_removed": matching_result.reconciled_duplicates_removed,
            **seg_result.diagnostics,
        },
        "detections": [det.to_json_record() for det in matching_result.detections],
        "counts": dict(matching_result.counts),
        "unknown_count": matching_result.unknown_count,
        "total_detections": matching_result.total_count,
        "matching_warnings": list(matching_result.warnings),
        "timing_ms": {k: round(float(v), 3) for k, v in timing_ms.items()},
    }


def export_results(
    output_dir: str | Path,
    ctx: ImageContext,
    references: Sequence[ReferenceROI],
    config: PipelineConfig,
    seg_result: SegmentationResult,
    matching_result: MatchingResult,
    timing_ms: dict[str, float],
    annotated_filename: str = "annotated.png",
) -> dict[str, Path]:
    """Write annotated output image and results.json to output_dir."""
    out_path = Path(output_dir)
    if out_path.exists() and not out_path.is_dir():
        raise VisualizationError(
            f"Output path exists and is not a directory: {out_path}"
        )
    try:
        out_path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise VisualizationError(
            f"Could not create output directory '{out_path}': {exc}"
        ) from exc

    t_write_start = time.perf_counter()
    annotated_path = out_path / annotated_filename
    results_path = out_path / "results.json"

    annotated_img = render_annotated_image(
        ctx, matching_result, [ref.label for ref in references]
    )
    try:
        wrote_image = cv2.imwrite(str(annotated_path), annotated_img)
    except cv2.error as exc:
        raise VisualizationError(
            f"OpenCV failed writing annotated image to '{annotated_path}': {exc}"
        ) from exc
    if not wrote_image:
        raise VisualizationError(
            f"Failed to write annotated image to '{annotated_path}'."
        )

    # Record output write elapsed ms up through image write + serialize JSON.
    image_write_ms = (time.perf_counter() - t_write_start) * 1000.0
    full_timings = dict(timing_ms)
    full_timings["output_write_ms"] = round(image_write_ms, 3)
    full_timings["total_ms"] = round(
        full_timings.get("image_io_ms", 0.0)
        + full_timings.get("roi_selection_ms", 0.0)
        + full_timings.get("algorithm_ms", 0.0)
        + image_write_ms,
        3,
    )

    payload = build_results_payload(
        ctx=ctx,
        references=references,
        config=config,
        seg_result=seg_result,
        matching_result=matching_result,
        timing_ms=full_timings,
    )

    try:
        results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError as exc:
        raise VisualizationError(
            f"Failed to write results JSON to '{results_path}': {exc}"
        ) from exc

    return {"annotated_image": annotated_path, "results_json": results_path}
