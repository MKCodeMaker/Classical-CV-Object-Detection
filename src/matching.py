"""Reference-based similarity matching, labelling, counting, and reconciliation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import cv2
import numpy as np

from src.config import FeatureConfig, ScoringConfig, normalize_weights
from src.features import (
    ColorFeatures,
    RegionDescriptor,
    ShapeFeatures,
    TextureFeatures,
    extract_candidate_descriptor,
)
from src.image_io import Box, ImageContext, map_box_to_original
from src.segmentation import (
    CandidateRegion,
    SegmentationResult,
    validate_classification_input,
)

UNKNOWN_LABEL: str = "Unknown"


class MatchingError(RuntimeError):
    """Raised when similarity matching configuration or inputs are invalid."""


@dataclass(frozen=True)
class DetectionRecord:
    """Classified or Unknown detection record in original and working coordinates."""

    instance_id: int
    label: str
    bbox_original: Box
    bbox_working: Box
    scores: dict[str, float]
    component_scores: dict[str, dict[str, float | None]]
    reason: str
    warnings: tuple[str, ...]
    source_path: str
    was_split: bool

    def to_json_record(self) -> dict[str, Any]:
        """Serialize detection instance without claiming statistical confidence."""
        return {
            "id": self.instance_id,
            "label": self.label,
            "bbox": list(self.bbox_original),
            "bbox_working": list(self.bbox_working),
            "scores": {k: round(v, 6) for k, v in self.scores.items()},
            "component_scores": {
                label: {
                    comp: (round(val, 6) if val is not None else None)
                    for comp, val in comps.items()
                }
                for label, comps in self.component_scores.items()
            },
            "reason": self.reason,
            "warnings": list(self.warnings),
            "source_path": self.source_path,
            "was_split": self.was_split,
        }


@dataclass(frozen=True)
class MatchingResult:
    """Final matched detection list, class/unknown counts, and warnings."""

    detections: tuple[DetectionRecord, ...]
    counts: dict[str, int]
    unknown_count: int
    total_count: int
    warnings: tuple[str, ...]
    reconciled_duplicates_removed: int


def compute_color_similarity(
    cand_color: ColorFeatures, ref_color: ColorFeatures
) -> float | None:
    """Compute bounded [0, 1] colour similarity via 1 - Bhattacharyya distance."""
    if not cand_color.valid or not ref_color.valid:
        return None
    if cand_color.hsv_hist.shape != ref_color.hsv_hist.shape:
        raise MatchingError(
            f"Histogram shape mismatch: {cand_color.hsv_hist.shape} vs {ref_color.hsv_hist.shape}"
        )

    bhatt = float(
        cv2.compareHist(
            cand_color.hsv_hist.astype(np.float32),
            ref_color.hsv_hist.astype(np.float32),
            cv2.HISTCMP_BHATTACHARYYA,
        )
    )
    if not math.isfinite(bhatt):
        return None
    s_hsv = min(1.0, max(0.0, 1.0 - bhatt))

    if cand_color.low_saturation or ref_color.low_saturation:
        # When hue is unreliable under low saturation, blend with normalized Lab distance.
        lab_sq = sum(
            (a - b) ** 2
            for a, b in zip(cand_color.mean_lab_norm, ref_color.mean_lab_norm)
        )
        lab_rms = math.sqrt(lab_sq / 3.0)
        s_lab = min(1.0, max(0.0, 1.0 - 2.0 * lab_rms))
        return min(1.0, max(0.0, 0.40 * s_hsv + 0.60 * s_lab))

    return s_hsv


def compute_shape_similarity(
    cand_shape: ShapeFeatures, ref_shape: ShapeFeatures
) -> float | None:
    """Compute bounded [0, 1] scale-independent shape similarity."""
    if not cand_shape.valid or not ref_shape.valid:
        return None
    diff = (
        abs(cand_shape.circularity - ref_shape.circularity)
        + abs(cand_shape.aspect_ratio - ref_shape.aspect_ratio)
        + abs(cand_shape.solidity - ref_shape.solidity)
    ) / 3.0
    return min(1.0, max(0.0, 1.0 - diff))


def compute_texture_similarity(
    cand_texture: TextureFeatures, ref_texture: TextureFeatures
) -> float | None:
    """Compute bounded [0, 1] texture similarity when both descriptors are valid."""
    if not cand_texture.valid or not ref_texture.valid:
        return None
    diff = (
        abs(cand_texture.sobel_mean - ref_texture.sobel_mean)
        + abs(cand_texture.sobel_std - ref_texture.sobel_std)
        + abs(cand_texture.laplacian_mean - ref_texture.laplacian_mean)
    ) / 3.0
    return min(1.0, max(0.0, 1.0 - diff))


def reconcile_candidates(
    candidates: Sequence[CandidateRegion],
    min_mask_overlap_ratio: float = 0.50,
) -> tuple[tuple[CandidateRegion, ...], list[str]]:
    """Suppress duplicate overlapping masks while preserving disjoint touching regions."""
    ordered = sorted(candidates, key=lambda c: c.area_px, reverse=True)
    kept: list[CandidateRegion] = []
    warnings: list[str] = []

    for cand in ordered:
        cx, cy, cw, ch = cand.bbox_working
        duplicate_of: int | None = None
        for existing in kept:
            ex, ey, ew, eh = existing.bbox_working
            ix1 = max(cx, ex)
            iy1 = max(cy, ey)
            ix2 = min(cx + cw, ex + ew)
            iy2 = min(cy + ch, ey + eh)
            if ix1 >= ix2 or iy1 >= iy2:
                continue

            c_slice = cand.mask[iy1 - cy : iy2 - cy, ix1 - cx : ix2 - cx]
            e_slice = existing.mask[iy1 - ey : iy2 - ey, ix1 - ex : ix2 - ex]
            inter = int(np.count_nonzero(cv2.bitwise_and(c_slice, e_slice)))
            min_area = max(1, min(cand.area_px, existing.area_px))
            if (inter / float(min_area)) >= min_mask_overlap_ratio:
                duplicate_of = existing.candidate_id
                break

        if duplicate_of is not None:
            warnings.append(
                f"Reconciled duplicate candidate #{cand.candidate_id} overlapping #{duplicate_of}."
            )
        else:
            kept.append(cand)

    kept.sort(key=lambda c: (c.bbox_working[1], c.bbox_working[0]))
    reindexed = tuple(
        CandidateRegion(
            candidate_id=idx,
            bbox_working=c.bbox_working,
            mask=c.mask,
            contour=c.contour,
            area_px=c.area_px,
            source_path=c.source_path,
            was_split=c.was_split,
            split_warning=c.split_warning,
        )
        for idx, c in enumerate(kept, start=1)
    )
    return reindexed, warnings


def _score_candidate_against_references(
    cand_desc: RegionDescriptor,
    ref1_label: str,
    ref1_desc: RegionDescriptor,
    ref2_label: str,
    ref2_desc: RegionDescriptor,
    scoring_config: ScoringConfig,
) -> tuple[str, dict[str, float], dict[str, dict[str, float | None]], str, tuple[str, ...]]:
    """Compute bounded heuristic similarities and assign label or Unknown with reason."""
    if not cand_desc.valid:
        zero_scores = {ref1_label: 0.0, ref2_label: 0.0}
        empty_comps = {
            ref1_label: {"color": None, "shape": None, "texture": None},
            ref2_label: {"color": None, "shape": None, "texture": None},
        }
        reason = (
            f"Invalid candidate descriptor: {cand_desc.invalid_reason or 'degenerate region'}."
        )
        return UNKNOWN_LABEL, zero_scores, empty_comps, reason, cand_desc.warnings

    s_col_1 = compute_color_similarity(cand_desc.color, ref1_desc.color)
    s_col_2 = compute_color_similarity(cand_desc.color, ref2_desc.color)
    s_shp_1 = compute_shape_similarity(cand_desc.shape, ref1_desc.shape)
    s_shp_2 = compute_shape_similarity(cand_desc.shape, ref2_desc.shape)
    s_tex_1 = compute_texture_similarity(cand_desc.texture, ref1_desc.texture)
    s_tex_2 = compute_texture_similarity(cand_desc.texture, ref2_desc.texture)

    if s_col_1 is None or s_col_2 is None or s_shp_1 is None or s_shp_2 is None:
        zero_scores = {ref1_label: 0.0, ref2_label: 0.0}
        empty_comps = {
            ref1_label: {"color": s_col_1, "shape": s_shp_1, "texture": s_tex_1},
            ref2_label: {"color": s_col_2, "shape": s_shp_2, "texture": s_tex_2},
        }
        return (
            UNKNOWN_LABEL,
            zero_scores,
            empty_comps,
            "Required colour or shape similarity unavailable.",
            cand_desc.warnings,
        )

    local_warnings = list(cand_desc.warnings)
    if s_tex_1 is None or s_tex_2 is None:
        if (scoring_config.color_weight + scoring_config.shape_weight) <= 0.0:
            zero_scores = {ref1_label: 0.0, ref2_label: 0.0}
            empty_comps = {
                ref1_label: {"color": s_col_1, "shape": s_shp_1, "texture": None},
                ref2_label: {"color": s_col_2, "shape": s_shp_2, "texture": None},
            }
            local_warnings.append(
                "Texture unavailable and colour/shape weights are both zero."
            )
            return (
                UNKNOWN_LABEL,
                zero_scores,
                empty_comps,
                f"Rejected as {UNKNOWN_LABEL}: texture feature unavailable and colour/shape weights are both zero.",
                tuple(local_warnings),
            )
        w_col, w_shp, w_tex = normalize_weights(
            scoring_config.color_weight, scoring_config.shape_weight, 0.0
        )
        s_tex_1_val = None
        s_tex_2_val = None
        total_1 = min(1.0, max(0.0, w_col * s_col_1 + w_shp * s_shp_1))
        total_2 = min(1.0, max(0.0, w_col * s_col_2 + w_shp * s_shp_2))
        local_warnings.append(
            "Texture unavailable; renormalized colour/shape weights "
            f"({w_col:.3f}, {w_shp:.3f})."
        )
    else:
        w_col, w_shp, w_tex = normalize_weights(
            scoring_config.color_weight,
            scoring_config.shape_weight,
            scoring_config.texture_weight,
        )
        s_tex_1_val = s_tex_1
        s_tex_2_val = s_tex_2
        total_1 = min(
            1.0, max(0.0, w_col * s_col_1 + w_shp * s_shp_1 + w_tex * s_tex_1)
        )
        total_2 = min(
            1.0, max(0.0, w_col * s_col_2 + w_shp * s_shp_2 + w_tex * s_tex_2)
        )

    scores = {ref1_label: total_1, ref2_label: total_2}
    comp_scores = {
        ref1_label: {"color": s_col_1, "shape": s_shp_1, "texture": s_tex_1_val},
        ref2_label: {"color": s_col_2, "shape": s_shp_2, "texture": s_tex_2_val},
    }

    if total_1 >= total_2:
        winner_label, winner_score = ref1_label, total_1
        runner_label, runner_score = ref2_label, total_2
    else:
        winner_label, winner_score = ref2_label, total_2
        runner_label, runner_score = ref1_label, total_1

    margin = winner_score - runner_score
    if winner_score < scoring_config.acceptance_threshold:
        reason = (
            f"Rejected as {UNKNOWN_LABEL}: top similarity {winner_score:.3f} "
            f"({winner_label}) < threshold {scoring_config.acceptance_threshold:.3f}."
        )
        return UNKNOWN_LABEL, scores, comp_scores, reason, tuple(local_warnings)

    if margin < scoring_config.ambiguity_margin:
        reason = (
            f"Rejected as {UNKNOWN_LABEL}: margin {margin:.3f} "
            f"({winner_label} vs {runner_label}) < {scoring_config.ambiguity_margin:.3f}."
        )
        return UNKNOWN_LABEL, scores, comp_scores, reason, tuple(local_warnings)

    reason = (
        f"Accepted {winner_label}: similarity={winner_score:.3f}, margin={margin:.3f}."
    )
    return winner_label, scores, comp_scores, reason, tuple(local_warnings)


def match_candidates(
    ctx: ImageContext,
    seg_result: SegmentationResult,
    ref_descriptors: Sequence[tuple[str, RegionDescriptor]],
    feature_config: FeatureConfig,
    scoring_config: ScoringConfig,
) -> MatchingResult:
    """Match all reconciled candidates against both reference descriptors."""
    feature_config.validate()
    scoring_config.validate()
    validate_classification_input(seg_result)

    if len(ref_descriptors) != 2:
        raise MatchingError(
            f"Expected exactly 2 reference descriptors, got {len(ref_descriptors)}."
        )
    (ref1_label, ref1_desc), (ref2_label, ref2_desc) = ref_descriptors
    if ref1_label.lower() == ref2_label.lower():
        raise MatchingError("Reference labels must be distinct.")
    if not ref1_desc.valid or not ref2_desc.valid:
        raise MatchingError("Both reference descriptors must be valid before matching.")

    reconciled, rec_warnings = reconcile_candidates(seg_result.candidates)
    duplicates_removed = len(seg_result.candidates) - len(reconciled)

    counts: dict[str, int] = {ref1_label: 0, ref2_label: 0}
    unknown_count = 0
    detections: list[DetectionRecord] = []
    all_warnings = list(rec_warnings)

    for cand in reconciled:
        cand_desc = extract_candidate_descriptor(ctx, cand, feature_config)
        label, scores, comp_scores, reason, det_warnings = (
            _score_candidate_against_references(
                cand_desc,
                ref1_label,
                ref1_desc,
                ref2_label,
                ref2_desc,
                scoring_config,
            )
        )
        if label == UNKNOWN_LABEL:
            unknown_count += 1
        else:
            counts[label] += 1

        all_warnings.extend(det_warnings)
        bbox_original = map_box_to_original(cand.bbox_working, ctx)
        detections.append(
            DetectionRecord(
                instance_id=cand.candidate_id,
                label=label,
                bbox_original=bbox_original,
                bbox_working=cand.bbox_working,
                scores=scores,
                component_scores=comp_scores,
                reason=reason,
                warnings=det_warnings,
                source_path=cand.source_path,
                was_split=cand.was_split,
            )
        )

    return MatchingResult(
        detections=tuple(detections),
        counts=counts,
        unknown_count=unknown_count,
        total_count=len(detections),
        warnings=tuple(dict.fromkeys(all_warnings)),
        reconciled_duplicates_removed=duplicates_removed,
    )
