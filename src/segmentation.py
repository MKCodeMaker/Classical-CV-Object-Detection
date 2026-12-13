"""Class-agnostic classical object search and candidate region extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from src.config import FeatureConfig, MaskConfig
from src.image_io import Box, ImageContext, ReferenceROI


class SegmentationError(RuntimeError):
    """Raised when candidate segmentation fails unrecoverably."""


class ReferenceForegroundError(SegmentationError):
    """Raised when reliable foreground cannot be isolated inside a reference ROI."""


@dataclass(frozen=True)
class BackgroundEstimate:
    """Robust Lab border background estimate and coherence check."""

    median_lab: tuple[float, float, float]
    mad_lab: float
    is_coherent: bool
    sample_count: int


@dataclass(frozen=True)
class ReferenceForeground:
    """Refined local foreground mask isolated inside a reference ROI."""

    label: str
    roi_working: Box
    mask: np.ndarray
    area_px: int
    method: str


@dataclass(frozen=True)
class CandidateRegion:
    """Single extracted foreground candidate region in working-image coordinates."""

    candidate_id: int
    bbox_working: Box
    mask: np.ndarray
    contour: np.ndarray
    area_px: int
    source_path: str
    was_split: bool = False
    split_warning: str | None = None

    def to_metadata(self, bbox_original: Box | None = None) -> dict[str, Any]:
        """Serialize candidate diagnostics without claiming object labels."""
        record: dict[str, Any] = {
            "candidate_id": self.candidate_id,
            "bbox_working": list(self.bbox_working),
            "area_px": self.area_px,
            "source_path": self.source_path,
            "was_split": self.was_split,
        }
        if bbox_original is not None:
            record["bbox_original"] = list(bbox_original)
        if self.split_warning is not None:
            record["split_warning"] = self.split_warning
        return record


@dataclass(frozen=True)
class SegmentationResult:
    """Output of class-agnostic search, fallback handling, and diagnostics."""

    candidates: tuple[CandidateRegion, ...]
    search_path: str
    reliable: bool
    warnings: tuple[str, ...]
    background_estimate: BackgroundEstimate
    reference_masks: tuple[ReferenceForeground, ...]
    foreground_mask: np.ndarray
    diagnostics: dict[str, Any]


def compute_scale_aware_kernel_size(
    work_width: int, work_height: int, mask_config: MaskConfig
) -> int:
    """Derive a small odd morphological kernel size from working image dimensions."""
    raw = int(round(min(work_width, work_height) * mask_config.morph_kernel_fraction))
    if raw <= 3:
        return 3
    return raw if raw % 2 == 1 else raw + 1


def _apply_morphology(
    binary_mask: np.ndarray, kernel_size: int, mask_config: MaskConfig
) -> np.ndarray:
    """Apply conservative opening and closing to suppress noise without over-merging."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    cleaned = binary_mask.copy()
    if mask_config.open_iterations > 0:
        cleaned = cv2.morphologyEx(
            cleaned, cv2.MORPH_OPEN, kernel, iterations=mask_config.open_iterations
        )
    if mask_config.close_iterations > 0:
        cleaned = cv2.morphologyEx(
            cleaned, cv2.MORPH_CLOSE, kernel, iterations=mask_config.close_iterations
        )
    return cleaned


def estimate_border_background(
    working_lab: np.ndarray, mask_config: MaskConfig
) -> BackgroundEstimate:
    """Estimate background Lab colour and dispersion from a narrow image border."""
    if working_lab.ndim != 3 or working_lab.shape[2] != 3:
        raise SegmentationError(
            f"Expected 3-channel Lab image, got shape={working_lab.shape}"
        )
    h, w = working_lab.shape[:2]
    bw = max(
        mask_config.border_min_pixels,
        int(round(min(h, w) * mask_config.border_fraction)),
    )
    bw = max(1, min(bw, max(1, h // 4), max(1, w // 4)))

    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:bw, :] = True
    border_mask[-bw:, :] = True
    border_mask[:, :bw] = True
    border_mask[:, -bw:] = True

    border_pixels = working_lab[border_mask].astype(np.float32)
    median_vec = np.median(border_pixels, axis=0)
    distances = np.linalg.norm(border_pixels - median_vec, axis=1)
    mad_lab = float(np.median(distances))
    is_coherent = mad_lab <= mask_config.border_max_mad

    return BackgroundEstimate(
        median_lab=(float(median_vec[0]), float(median_vec[1]), float(median_vec[2])),
        mad_lab=mad_lab,
        is_coherent=is_coherent,
        sample_count=int(border_pixels.shape[0]),
    )


def _keep_dominant_foreground(binary_mask: np.ndarray) -> np.ndarray:
    """Keep the largest connected component and substantial nearby components."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )
    if num_labels <= 1:
        return np.zeros_like(binary_mask)

    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max())
    if max_area <= 0:
        return np.zeros_like(binary_mask)

    # Keep the dominant foreground region (and any piece >= 25% of it).
    keep_threshold = max(1, int(round(0.25 * max_area)))
    refined = np.zeros_like(binary_mask)
    for comp_idx in range(1, num_labels):
        if int(stats[comp_idx, cv2.CC_STAT_AREA]) >= keep_threshold:
            refined[labels == comp_idx] = 255
    return refined


def extract_reference_foreground(
    ctx: ImageContext,
    ref: ReferenceROI,
    bg_estimate: BackgroundEstimate,
    mask_config: MaskConfig,
) -> ReferenceForeground:
    """Isolate reliable foreground inside a reference ROI, excluding background."""
    x, y, w, h = ref.roi_working
    roi_lab = ctx.working_lab[y : y + h, x : x + w]
    if roi_lab.size == 0:
        raise ReferenceForegroundError(
            f"Reference ROI for '{ref.label}' is empty in working space."
        )

    min_fg_pixels = max(16, int(round(0.05 * w * h)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def _clean_roi_mask(raw_mask: np.ndarray) -> np.ndarray:
        cleaned = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=1)
        return _keep_dominant_foreground(cleaned)

    # Method 1: Global border Lab separation when coherent.
    if bg_estimate.is_coherent:
        bg_vec = np.array(bg_estimate.median_lab, dtype=np.float32)
        dist = np.linalg.norm(roi_lab.astype(np.float32) - bg_vec, axis=2)
        global_mask = _clean_roi_mask(
            (dist > mask_config.bg_lab_distance_threshold).astype(np.uint8) * 255
        )
        area = int(np.count_nonzero(global_mask))
        if area >= min_fg_pixels:
            return ReferenceForeground(
                label=ref.label,
                roi_working=ref.roi_working,
                mask=global_mask,
                area_px=area,
                method="global_bg",
            )

    # Reject essentially flat/uniform crops before attempting ROI-local separation.
    roi_lab_f = roi_lab.astype(np.float32)
    channel_std = float(np.std(roi_lab_f, axis=(0, 1)).max())
    if channel_std < 6.0:
        raise ReferenceForegroundError(
            f"Reference ROI for '{ref.label}' lacks foreground contrast "
            f"(max Lab std={channel_std:.2f})."
        )

    # Method 2: ROI-local border Lab separation.
    pad = max(1, min(3, min(w, h) // 8))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:pad, :] = True
    border_mask[-pad:, :] = True
    border_mask[:, :pad] = True
    border_mask[:, -pad:] = True

    roi_border_pixels = roi_lab_f[border_mask]
    local_bg = np.median(roi_border_pixels, axis=0)
    local_border_mad = float(
        np.median(np.linalg.norm(roi_border_pixels - local_bg, axis=1))
    )
    local_dist = np.linalg.norm(roi_lab_f - local_bg, axis=2)

    if local_border_mad <= mask_config.border_max_mad * 1.5:
        local_thresh = max(12.0, mask_config.bg_lab_distance_threshold * 0.75)
        local_mask = _clean_roi_mask((local_dist > local_thresh).astype(np.uint8) * 255)
        area = int(np.count_nonzero(local_mask))
        if area >= min_fg_pixels and area < int(0.98 * w * h):
            return ReferenceForeground(
                label=ref.label,
                roi_working=ref.roi_working,
                mask=local_mask,
                area_px=area,
                method="roi_local_bg",
            )

    # Method 3: Otsu thresholding on distance from ROI border median.
    max_dist = float(local_dist.max())
    if max_dist > 10.0:
        dist_u8 = np.clip((local_dist / max_dist) * 255.0, 0, 255).astype(np.uint8)
        _, otsu_raw = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        otsu_mask = _clean_roi_mask(otsu_raw)
        area = int(np.count_nonzero(otsu_mask))
        if area >= min_fg_pixels and area < int(0.95 * w * h):
            return ReferenceForeground(
                label=ref.label,
                roi_working=ref.roi_working,
                mask=otsu_mask,
                area_px=area,
                method="roi_otsu_dist",
            )

    raise ReferenceForegroundError(
        f"Could not isolate reliable foreground inside ROI for '{ref.label}'."
    )


def _extract_candidates_from_mask(
    fg_mask: np.ndarray,
    mask_config: MaskConfig,
    source_path: str,
) -> tuple[tuple[CandidateRegion, ...], dict[str, int]]:
    """Extract per-region candidate masks and boxes from a binary foreground mask."""
    h, w = fg_mask.shape[:2]
    img_area = h * w
    min_area_px = max(16, int(round(img_area * mask_config.min_area_ratio)))
    max_area_px = int(round(img_area * mask_config.max_area_ratio))

    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Sort deterministically top-to-bottom, left-to-right.
    contours_sorted = sorted(
        contours, key=lambda c: (cv2.boundingRect(c)[1], cv2.boundingRect(c)[0])
    )

    candidates: list[CandidateRegion] = []
    rejected_noise = 0
    rejected_oversized = 0

    for contour in contours_sorted:
        bx, by, bw, bh = cv2.boundingRect(contour)
        if bw < 4 or bh < 4:
            rejected_noise += 1
            continue

        local_poly = np.zeros((bh, bw), dtype=np.uint8)
        shifted = contour - np.array([[[bx, by]]], dtype=contour.dtype)
        cv2.drawContours(local_poly, [shifted], -1, 255, thickness=cv2.FILLED)
        local_mask = cv2.bitwise_and(fg_mask[by : by + bh, bx : bx + bw], local_poly)
        area_px = int(np.count_nonzero(local_mask))

        if area_px < min_area_px:
            rejected_noise += 1
            continue
        if area_px > max_area_px:
            rejected_oversized += 1
            continue

        candidates.append(
            CandidateRegion(
                candidate_id=len(candidates) + 1,
                bbox_working=(bx, by, bw, bh),
                mask=local_mask,
                contour=contour,
                area_px=area_px,
                source_path=source_path,
            )
        )

    counts = {
        "raw_contours": len(contours_sorted),
        "retained_candidates": len(candidates),
        "rejected_noise": rejected_noise,
        "rejected_oversized": rejected_oversized,
        "min_area_px": min_area_px,
        "max_area_px": max_area_px,
    }
    return tuple(candidates), counts


def _check_reference_candidate_support(
    ref_masks: Sequence[ReferenceForeground],
    candidates: Sequence[CandidateRegion],
    min_overlap_ratio: float = 0.10,
) -> tuple[dict[str, int], list[str]]:
    """Measure overlap between each reference foreground mask and retained candidates."""
    overlap_by_label: dict[str, int] = {}
    unsupported: list[str] = []

    for ref_fg in ref_masks:
        rx, ry, rw, rh = ref_fg.roi_working
        total_overlap = 0
        for cand in candidates:
            cx, cy, cw, ch = cand.bbox_working
            ix1 = max(rx, cx)
            iy1 = max(ry, cy)
            ix2 = min(rx + rw, cx + cw)
            iy2 = min(ry + rh, cy + ch)
            if ix1 >= ix2 or iy1 >= iy2:
                continue
            ref_slice = ref_fg.mask[iy1 - ry : iy2 - ry, ix1 - rx : ix2 - rx]
            cand_slice = cand.mask[iy1 - cy : iy2 - cy, ix1 - cx : ix2 - cx]
            total_overlap += int(np.count_nonzero(cv2.bitwise_and(ref_slice, cand_slice)))

        overlap_by_label[ref_fg.label] = total_overlap
        min_required = max(1, int(round(min_overlap_ratio * ref_fg.area_px)))
        if total_overlap < min_required:
            unsupported.append(ref_fg.label)

    return overlap_by_label, unsupported


def _run_backproj_fallback(
    ctx: ImageContext,
    references: Sequence[ReferenceROI],
    bg_estimate: BackgroundEstimate,
    mask_config: MaskConfig,
    feature_config: FeatureConfig,
    kernel_size: int,
    initial_warnings: list[str],
) -> tuple[
    np.ndarray,
    tuple[CandidateRegion, ...],
    tuple[ReferenceForeground, ...],
    dict[str, Any],
    bool,
    tuple[str, ...],
]:
    """Run masked HSV histogram back-projection fallback and reconcile combined mask."""
    warnings = list(initial_warnings)
    ref_foregrounds: list[ReferenceForeground] = []
    class_masks: list[np.ndarray] = []
    ref_responses: dict[str, int] = {}

    for ref in references:
        try:
            ref_fg = extract_reference_foreground(ctx, ref, bg_estimate, mask_config)
        except ReferenceForegroundError as exc:
            warnings.append(str(exc))
            ref_responses[ref.label] = 0
            continue

        ref_foregrounds.append(ref_fg)
        rx, ry, rw, rh = ref.roi_working
        roi_hsv = ctx.working_hsv[ry : ry + rh, rx : rx + rw]

        hist = cv2.calcHist(
            [roi_hsv],
            [0, 1],
            ref_fg.mask,
            [feature_config.hue_bins, feature_config.sat_bins],
            [0, 180, 0, 256],
        )
        if float(hist.sum()) <= 0.0:
            warnings.append(f"Empty HSV histogram for reference '{ref.label}'.")
            ref_responses[ref.label] = 0
            continue

        cv2.normalize(hist, hist, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
        backproj = cv2.calcBackProject(
            [ctx.working_hsv],
            [0, 1],
            hist,
            [0, 180, 0, 256],
            scale=1,
        )
        smoothed = cv2.GaussianBlur(backproj, (5, 5), sigmaX=0.0)
        _, binary = cv2.threshold(
            smoothed, mask_config.backproj_threshold, 255, cv2.THRESH_BINARY
        )

        roi_response = int(
            np.count_nonzero(
                cv2.bitwise_and(binary[ry : ry + rh, rx : rx + rw], ref_fg.mask)
            )
        )
        ref_responses[ref.label] = roi_response
        if roi_response == 0:
            warnings.append(
                f"Back-projection produced zero foreground response inside '{ref.label}' ROI."
            )
        else:
            class_masks.append(binary)

    h, w = ctx.work_height, ctx.work_width
    if not class_masks:
        empty_mask = np.zeros((h, w), dtype=np.uint8)
        diagnostics = {
            "fallback_responses": ref_responses,
            "reference_support_px": {},
            "raw_contours": 0,
            "retained_candidates": 0,
            "rejected_noise": 0,
            "rejected_oversized": 0,
            "occupancy_ratio": 0.0,
            "limitation": (
                "Colour back-projection fallback failed to isolate usable foreground "
                "from the reference ROIs."
            ),
        }
        return (
            empty_mask,
            (),
            tuple(ref_foregrounds),
            diagnostics,
            False,
            tuple(warnings),
        )

    combined = class_masks[0].copy()
    for extra in class_masks[1:]:
        combined = cv2.bitwise_or(combined, extra)
    combined_clean = _apply_morphology(combined, kernel_size, mask_config)

    candidates, counts = _extract_candidates_from_mask(
        combined_clean, mask_config, source_path="backproj_fallback"
    )
    occupancy = float(np.count_nonzero(combined_clean)) / float(h * w)
    support_px, unsupported_refs = _check_reference_candidate_support(
        ref_foregrounds, candidates
    )
    if unsupported_refs:
        warnings.append(
            "Back-projection retained candidates do not support reference(s): "
            + ", ".join(unsupported_refs)
            + "."
        )

    reliable = (
        len(ref_foregrounds) == len(references)
        and all(v > 0 for v in ref_responses.values())
        and not unsupported_refs
        and len(candidates) > 0
        and occupancy <= mask_config.max_area_ratio
        and counts["rejected_oversized"] == 0
    )
    if not reliable and len(warnings) == len(initial_warnings):
        warnings.append(
            "Back-projection fallback produced an implausible or empty candidate mask."
        )

    diagnostics = {
        **counts,
        "fallback_responses": ref_responses,
        "reference_support_px": support_px,
        "occupancy_ratio": occupancy,
        "limitation": (
            "Colour back-projection fallback relies on reference hue/saturation and "
            "may miss low-saturation objects or merge background matching reference hues."
        ),
    }
    return (
        combined_clean,
        candidates,
        tuple(ref_foregrounds),
        diagnostics,
        reliable,
        tuple(warnings),
    )


def search_candidates(
    ctx: ImageContext,
    references: Sequence[ReferenceROI],
    mask_config: MaskConfig,
    feature_config: FeatureConfig,
) -> SegmentationResult:
    """Run primary border-Lab foreground search with deterministic back-projection fallback."""
    mask_config.validate()
    feature_config.validate()

    h, w = ctx.work_height, ctx.work_width
    kernel_size = compute_scale_aware_kernel_size(w, h, mask_config)
    bg_estimate = estimate_border_background(ctx.working_lab, mask_config)

    # Primary path: float32 Lab distance from border background + conservative morphology.
    bg_vec = np.array(bg_estimate.median_lab, dtype=np.float32)
    dist_map = np.linalg.norm(ctx.working_lab.astype(np.float32) - bg_vec, axis=2)
    primary_raw = (dist_map > mask_config.bg_lab_distance_threshold).astype(np.uint8) * 255
    primary_clean = _apply_morphology(primary_raw, kernel_size, mask_config)
    primary_occupancy = float(np.count_nonzero(primary_clean)) / float(h * w)
    primary_candidates, primary_counts = _extract_candidates_from_mask(
        primary_clean, mask_config, source_path="border_lab"
    )

    warnings: list[str] = []
    fallback_reason: str | None = None

    if not bg_estimate.is_coherent:
        fallback_reason = (
            f"Border Lab background incoherent (MAD={bg_estimate.mad_lab:.2f} > "
            f"{mask_config.border_max_mad:.2f})"
        )
    elif primary_occupancy > mask_config.max_area_ratio or primary_counts["rejected_oversized"] > 0:
        fallback_reason = (
            f"Primary foreground occupancy implausible ({primary_occupancy:.3f})"
        )

    # Extract reference foreground masks for diagnostics and reference support check.
    ref_masks_primary: list[ReferenceForeground] = []
    missing_refs: list[str] = []
    ref_errors: list[str] = []
    for ref in references:
        try:
            ref_masks_primary.append(
                extract_reference_foreground(ctx, ref, bg_estimate, mask_config)
            )
        except ReferenceForegroundError as exc:
            missing_refs.append(ref.label)
            ref_errors.append(str(exc))

    is_blank_frame = (
        bg_estimate.is_coherent
        and primary_occupancy == 0.0
        and len(primary_candidates) == 0
        and primary_counts["rejected_oversized"] == 0
        and len(ref_masks_primary) == 0
    )

    primary_support_px, unsupported_primary = _check_reference_candidate_support(
        ref_masks_primary, primary_candidates
    )

    if fallback_reason is None and not is_blank_frame:
        if len(primary_candidates) == 0 and ref_masks_primary:
            fallback_reason = (
                "Primary mask produced zero candidates despite supported reference contrast"
            )
        elif missing_refs:
            fallback_reason = (
                "Missing foreground in reference ROI(s): " + ", ".join(missing_refs)
            )
        elif unsupported_primary:
            fallback_reason = (
                "Primary retained candidates do not support reference ROI(s): "
                + ", ".join(unsupported_primary)
            )

    if fallback_reason is None:
        warnings.extend(ref_errors)
        diagnostics = {
            **primary_counts,
            "kernel_size": kernel_size,
            "border_mad_lab": bg_estimate.mad_lab,
            "border_coherent": bg_estimate.is_coherent,
            "occupancy_ratio": primary_occupancy,
            "reference_support_px": primary_support_px,
            "fallback_triggered": False,
        }
        return SegmentationResult(
            candidates=primary_candidates,
            search_path="border_lab",
            reliable=True,
            warnings=tuple(warnings),
            background_estimate=bg_estimate,
            reference_masks=tuple(ref_masks_primary),
            foreground_mask=primary_clean,
            diagnostics=diagnostics,
        )

    warnings.append(f"Fallback triggered: {fallback_reason}.")
    fb_mask, fb_candidates, fb_refs, fb_diag, fb_reliable, fb_warnings = (
        _run_backproj_fallback(
            ctx=ctx,
            references=references,
            bg_estimate=bg_estimate,
            mask_config=mask_config,
            feature_config=feature_config,
            kernel_size=kernel_size,
            initial_warnings=warnings,
        )
    )
    search_path = "backproj_fallback" if fb_refs else "unreliable"
    fb_diag["kernel_size"] = kernel_size
    fb_diag["border_mad_lab"] = bg_estimate.mad_lab
    fb_diag["border_coherent"] = bg_estimate.is_coherent
    fb_diag["fallback_triggered"] = True
    fb_diag["fallback_reason"] = fallback_reason

    final_warnings = list(fb_warnings)
    if not fb_reliable:
        final_warnings.append("Segmentation result marked unreliable.")

    return SegmentationResult(
        candidates=fb_candidates,
        search_path=search_path,
        reliable=fb_reliable,
        warnings=tuple(final_warnings),
        background_estimate=bg_estimate,
        reference_masks=fb_refs,
        foreground_mask=fb_mask,
        diagnostics=fb_diag,
    )


def render_segmentation_debug(
    ctx: ImageContext, result: SegmentationResult, output_dir: str | Path
) -> dict[str, Path]:
    """Save diagnostic foreground mask and unlabelled candidate overlay images."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    mask_path = out_path / "debug_foreground_mask.png"
    overlay_path = out_path / "debug_candidates_overlay.png"

    overlay = ctx.working_bgr.copy()
    for candidate in result.candidates:
        x, y, w, h = candidate.bbox_working
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 220, 0), 2)
        text_y = max(14, y - 6)
        cv2.putText(
            overlay,
            f"CAND #{candidate.candidate_id}",
            (x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 220, 0),
            1,
            cv2.LINE_AA,
        )

    if not cv2.imwrite(str(mask_path), result.foreground_mask):
        raise SegmentationError(f"Failed to write debug mask to {mask_path}")
    if not cv2.imwrite(str(overlay_path), overlay):
        raise SegmentationError(f"Failed to write debug overlay to {overlay_path}")

    return {"foreground_mask": mask_path, "candidates_overlay": overlay_path}
