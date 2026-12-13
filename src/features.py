"""Handcrafted colour, shape, and texture descriptor extraction."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import cv2
import numpy as np

from src.config import FeatureConfig
from src.image_io import Box, ImageContext
from src.segmentation import CandidateRegion, ReferenceForeground

# OpenCV HSV channel ranges: H in [0, 179], S in [0, 255].
HSV_HIST_RANGES: tuple[int, int, int, int] = (0, 180, 0, 256)
LOW_SATURATION_THRESHOLD: float = 0.20
MIN_TEXTURE_INTERIOR_PIXELS: int = 9

# Analytical scale factors for OpenCV Sobel/Laplacian kernels on uint8 [0, 255].
_SOBEL_MAX_GAIN: dict[int, float] = {1: 1.0, 3: 4.0, 5: 48.0, 7: 768.0}
_LAPLACIAN_MAX_GAIN: dict[int, float] = {1: 4.0, 3: 4.0, 5: 32.0, 7: 256.0}


class FeatureExtractionError(RuntimeError):
    """Base error for feature descriptor extraction failures."""


class ReferenceDescriptorError(FeatureExtractionError):
    """Raised when a reference ROI cannot yield a valid single-object descriptor."""


@dataclass(frozen=True)
class ColorFeatures:
    """Masked 2D HSV histogram and auxiliary normalized Lab/saturation stats."""

    hsv_hist: np.ndarray
    hue_bins: int
    sat_bins: int
    mean_saturation: float
    mean_lab_norm: tuple[float, float, float]
    low_saturation: bool
    valid: bool
    invalid_reason: str | None = None


@dataclass(frozen=True)
class ShapeFeatures:
    """Bounded, rotation-independent contour shape descriptors plus area metadata."""

    contour_area_px: float
    mask_area_px: int
    perimeter_px: float
    min_rect_short_px: float
    min_rect_long_px: float
    circularity: float
    aspect_ratio: float
    solidity: float
    valid: bool
    invalid_reason: str | None = None


@dataclass(frozen=True)
class TextureFeatures:
    """Normalized Sobel gradient and Laplacian statistics over eroded interior."""

    sobel_mean: float
    sobel_std: float
    laplacian_mean: float
    interior_pixels: int
    valid: bool
    invalid_reason: str | None = None


@dataclass(frozen=True)
class RegionDescriptor:
    """Compact class-independent feature record for references and candidates."""

    region_id: int | str
    bbox_working: Box
    mask_area_px: int
    color: ColorFeatures
    shape: ShapeFeatures
    texture: TextureFeatures
    valid: bool
    invalid_reason: str | None = None
    warnings: tuple[str, ...] = ()

    def to_summary(self) -> dict[str, Any]:
        """Return a JSON-serializable debug summary without large histogram arrays."""
        return {
            "region_id": self.region_id,
            "bbox_working": list(self.bbox_working),
            "mask_area_px": self.mask_area_px,
            "valid": self.valid,
            "invalid_reason": self.invalid_reason,
            "warnings": list(self.warnings),
            "color": {
                "bins": [self.color.hue_bins, self.color.sat_bins],
                "hist_sum": float(self.color.hsv_hist.sum()),
                "mean_saturation": round(self.color.mean_saturation, 4),
                "mean_lab_norm": [round(v, 4) for v in self.color.mean_lab_norm],
                "low_saturation": self.color.low_saturation,
                "valid": self.color.valid,
            },
            "shape": {
                "circularity": round(self.shape.circularity, 4),
                "aspect_ratio": round(self.shape.aspect_ratio, 4),
                "solidity": round(self.shape.solidity, 4),
                "contour_area_px": round(self.shape.contour_area_px, 2),
                "perimeter_px": round(self.shape.perimeter_px, 2),
                "valid": self.shape.valid,
            },
            "texture": {
                "sobel_mean": round(self.texture.sobel_mean, 4),
                "sobel_std": round(self.texture.sobel_std, 4),
                "laplacian_mean": round(self.texture.laplacian_mean, 4),
                "interior_pixels": self.texture.interior_pixels,
                "valid": self.texture.valid,
                "invalid_reason": self.texture.invalid_reason,
            },
        }


def _empty_color_features(
    feature_config: FeatureConfig, reason: str
) -> ColorFeatures:
    return ColorFeatures(
        hsv_hist=np.zeros(
            (feature_config.hue_bins, feature_config.sat_bins), dtype=np.float32
        ),
        hue_bins=feature_config.hue_bins,
        sat_bins=feature_config.sat_bins,
        mean_saturation=0.0,
        mean_lab_norm=(0.0, 0.0, 0.0),
        low_saturation=True,
        valid=False,
        invalid_reason=reason,
    )


def _empty_shape_features(mask_area_px: int, reason: str) -> ShapeFeatures:
    return ShapeFeatures(
        contour_area_px=0.0,
        mask_area_px=mask_area_px,
        perimeter_px=0.0,
        min_rect_short_px=0.0,
        min_rect_long_px=0.0,
        circularity=0.0,
        aspect_ratio=0.0,
        solidity=0.0,
        valid=False,
        invalid_reason=reason,
    )


def _empty_texture_features(interior_pixels: int, reason: str) -> TextureFeatures:
    return TextureFeatures(
        sobel_mean=0.0,
        sobel_std=0.0,
        laplacian_mean=0.0,
        interior_pixels=interior_pixels,
        valid=False,
        invalid_reason=reason,
    )


def _extract_color_features(
    roi_hsv: np.ndarray,
    roi_lab: np.ndarray,
    local_mask: np.ndarray,
    feature_config: FeatureConfig,
) -> ColorFeatures:
    """Compute normalized 2D HSV histogram and masked Lab/saturation auxiliary stats."""
    fg_bool = local_mask > 0
    if not np.any(fg_bool):
        return _empty_color_features(feature_config, "Empty foreground mask.")

    hist = cv2.calcHist(
        [roi_hsv],
        [0, 1],
        local_mask,
        [feature_config.hue_bins, feature_config.sat_bins],
        list(HSV_HIST_RANGES),
    ).astype(np.float32)

    hist_sum = float(hist.sum())
    if not math.isfinite(hist_sum) or hist_sum <= 0.0:
        return _empty_color_features(
            feature_config, "Zero-sum HSV histogram over foreground mask."
        )

    hist_norm = (hist / hist_sum).astype(np.float32)
    mean_sat = float(roi_hsv[:, :, 1][fg_bool].mean()) / 255.0
    lab_pixels = roi_lab[fg_bool].astype(np.float32)
    mean_lab_norm = (
        float(lab_pixels[:, 0].mean()) / 255.0,
        float(lab_pixels[:, 1].mean()) / 255.0,
        float(lab_pixels[:, 2].mean()) / 255.0,
    )
    return ColorFeatures(
        hsv_hist=hist_norm,
        hue_bins=feature_config.hue_bins,
        sat_bins=feature_config.sat_bins,
        mean_saturation=min(1.0, max(0.0, mean_sat)),
        mean_lab_norm=mean_lab_norm,
        low_saturation=(mean_sat < LOW_SATURATION_THRESHOLD),
        valid=True,
    )


def _extract_shape_features(
    local_mask: np.ndarray,
    contour: np.ndarray | None,
) -> ShapeFeatures:
    """Extract bounded, rotation-independent contour shape descriptors."""
    mask_area_px = int(np.count_nonzero(local_mask))
    if mask_area_px <= 0:
        return _empty_shape_features(0, "Empty foreground mask.")

    if contour is None:
        contours, _ = cv2.findContours(
            local_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return _empty_shape_features(mask_area_px, "No contour found in mask.")
        contour = max(contours, key=cv2.contourArea)

    if len(contour) < 3:
        return _empty_shape_features(
            mask_area_px, f"Degenerate contour with {len(contour)} points."
        )

    contour_area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, closed=True))
    if (
        not math.isfinite(contour_area)
        or not math.isfinite(perimeter)
        or contour_area <= 0.0
        or perimeter <= 0.0
    ):
        return _empty_shape_features(
            mask_area_px,
            f"Degenerate contour geometry (area={contour_area:.2f}, perimeter={perimeter:.2f}).",
        )

    _, (rect_w, rect_h), _ = cv2.minAreaRect(contour)
    short_side = float(min(rect_w, rect_h))
    long_side = float(max(rect_w, rect_h))
    if not math.isfinite(long_side) or long_side <= 0.0 or short_side <= 0.0:
        return _empty_shape_features(
            mask_area_px,
            f"Degenerate minAreaRect dimensions ({rect_w:.2f}x{rect_h:.2f}).",
        )

    circularity = min(
        1.0, max(0.0, (4.0 * math.pi * contour_area) / (perimeter * perimeter))
    )
    aspect_ratio = min(1.0, max(0.0, short_side / long_side))

    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    solidity = (
        min(1.0, max(0.0, contour_area / hull_area)) if hull_area > 0.0 else 0.0
    )

    return ShapeFeatures(
        contour_area_px=contour_area,
        mask_area_px=mask_area_px,
        perimeter_px=perimeter,
        min_rect_short_px=short_side,
        min_rect_long_px=long_side,
        circularity=circularity,
        aspect_ratio=aspect_ratio,
        solidity=solidity,
        valid=True,
    )


def _extract_texture_features(
    ctx: ImageContext,
    bbox_working: Box,
    local_mask: np.ndarray,
    feature_config: FeatureConfig,
) -> TextureFeatures:
    """Compute Sobel gradient and Laplacian statistics over eroded interior pixels."""
    bx, by, bw, bh = bbox_working
    # Account for both preceding Gaussian smoothing and derivative kernel support
    # (square Chebyshev reach) so background changes outside the mask do not leak.
    blur_radius = max(0, ctx.gaussian_kernel_size // 2)
    deriv_radius = max(1, feature_config.sobel_ksize // 2)
    effective_erode_px = max(feature_config.texture_erode_px, blur_radius + deriv_radius)

    if effective_erode_px > 0:
        # Pad 1px zero border so mask edges touching crop boundaries still erode inward.
        padded_mask = cv2.copyMakeBorder(
            local_mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0
        )
        k = 2 * effective_erode_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        interior_mask = cv2.erode(padded_mask, kernel, iterations=1)[1:-1, 1:-1]
    else:
        interior_mask = local_mask

    interior_bool = interior_mask > 0
    interior_count = int(np.count_nonzero(interior_bool))
    if interior_count < MIN_TEXTURE_INTERIOR_PIXELS:
        return _empty_texture_features(
            interior_count,
            f"Insufficient interior pixels after erosion ({interior_count} < {MIN_TEXTURE_INTERIOR_PIXELS}).",
        )

    pad = max(2, deriv_radius + 1)
    x0 = max(0, bx - pad)
    y0 = max(0, by - pad)
    x1 = min(ctx.work_width, bx + bw + pad)
    y1 = min(ctx.work_height, by + bh + pad)

    gray_crop = ctx.working_gray[y0:y1, x0:x1].astype(np.float32)
    ksize = feature_config.sobel_ksize
    gx = cv2.Sobel(gray_crop, cv2.CV_32F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(gray_crop, cv2.CV_32F, 0, 1, ksize=ksize)
    grad_mag = cv2.magnitude(gx, gy)
    lap_abs = np.abs(cv2.Laplacian(gray_crop, cv2.CV_32F, ksize=ksize))

    ox = bx - x0
    oy = by - y0
    grad_vals = grad_mag[oy : oy + bh, ox : ox + bw][interior_bool]
    lap_vals = lap_abs[oy : oy + bh, ox : ox + bw][interior_bool]

    sobel_denom = 255.0 * _SOBEL_MAX_GAIN[ksize] * math.sqrt(2.0)
    lap_denom = 255.0 * _LAPLACIAN_MAX_GAIN[ksize]

    sobel_norm = np.clip(grad_vals / sobel_denom, 0.0, 1.0)
    lap_norm = np.clip(lap_vals / lap_denom, 0.0, 1.0)

    sobel_mean = float(np.mean(sobel_norm))
    sobel_std = float(np.std(sobel_norm)) if interior_count > 1 else 0.0
    lap_mean = float(np.mean(lap_norm))

    return TextureFeatures(
        sobel_mean=sobel_mean,
        sobel_std=sobel_std,
        laplacian_mean=lap_mean,
        interior_pixels=interior_count,
        valid=True,
    )


def extract_region_descriptor(
    ctx: ImageContext,
    bbox_working: Box,
    local_mask: np.ndarray,
    feature_config: FeatureConfig,
    contour: np.ndarray | None = None,
    region_id: int | str = "region",
) -> RegionDescriptor:
    """Extract identical colour, shape, and texture descriptors for any working-space region."""
    feature_config.validate()
    bx, by, bw, bh = bbox_working
    if (
        bw <= 0
        or bh <= 0
        or bx < 0
        or by < 0
        or (bx + bw) > ctx.work_width
        or (by + bh) > ctx.work_height
    ):
        raise FeatureExtractionError(
            f"Region bbox {bbox_working} is out of working image bounds "
            f"{ctx.work_width}x{ctx.work_height}."
        )
    if local_mask.shape != (bh, bw):
        raise FeatureExtractionError(
            f"Mask shape {local_mask.shape} does not match bbox size {(bh, bw)}."
        )

    mask_u8 = ((local_mask > 0).astype(np.uint8)) * 255
    mask_area_px = int(np.count_nonzero(mask_u8))

    src_hsv = (
        ctx.working_unblurred_hsv
        if ctx.working_unblurred_hsv is not None
        else cv2.cvtColor(ctx.working_bgr, cv2.COLOR_BGR2HSV)
    )
    src_lab = (
        ctx.working_unblurred_lab
        if ctx.working_unblurred_lab is not None
        else cv2.cvtColor(ctx.working_bgr, cv2.COLOR_BGR2Lab)
    )
    roi_hsv = src_hsv[by : by + bh, bx : bx + bw]
    roi_lab = src_lab[by : by + bh, bx : bx + bw]

    color = _extract_color_features(roi_hsv, roi_lab, mask_u8, feature_config)
    shape = _extract_shape_features(mask_u8, contour)
    texture = _extract_texture_features(ctx, bbox_working, mask_u8, feature_config)

    warnings: list[str] = []
    if color.valid and color.low_saturation:
        warnings.append(
            f"Low-saturation region (mean_S={color.mean_saturation:.2f}); hue may be unreliable."
        )
    if not texture.valid and texture.invalid_reason is not None:
        warnings.append(texture.invalid_reason)

    invalid_reasons = [
        reason
        for ok, reason in (
            (color.valid, color.invalid_reason),
            (shape.valid, shape.invalid_reason),
        )
        if not ok and reason is not None
    ]
    valid = color.valid and shape.valid
    invalid_reason = "; ".join(invalid_reasons) if invalid_reasons else None

    return RegionDescriptor(
        region_id=region_id,
        bbox_working=bbox_working,
        mask_area_px=mask_area_px,
        color=color,
        shape=shape,
        texture=texture,
        valid=valid,
        invalid_reason=invalid_reason,
        warnings=tuple(warnings),
    )


def extract_reference_descriptor(
    ctx: ImageContext,
    ref_fg: ReferenceForeground,
    feature_config: FeatureConfig,
    region_id: int | str = "reference",
) -> RegionDescriptor:
    """Validate single-object reference foreground and extract its descriptor."""
    if ref_fg.area_px <= 0 or int(np.count_nonzero(ref_fg.mask)) <= 0:
        raise ReferenceDescriptorError(
            f"Reference '{ref_fg.label}' contains no reliable foreground; "
            "please re-select a valid representative object."
        )

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
        ref_fg.mask, connectivity=8
    )
    if num_labels <= 1:
        raise ReferenceDescriptorError(
            f"Reference '{ref_fg.label}' contains no connected foreground; "
            "please re-select."
        )

    areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, num_labels)]
    max_area = max(areas)
    substantial_count = sum(
        1 for area in areas if area >= max(16, int(round(0.15 * max_area)))
    )
    if substantial_count > 1:
        raise ReferenceDescriptorError(
            f"Reference '{ref_fg.label}' contains multiple separate objects "
            f"({substantial_count}); please re-select a single representative object."
        )

    descriptor = extract_region_descriptor(
        ctx=ctx,
        bbox_working=ref_fg.roi_working,
        local_mask=ref_fg.mask,
        feature_config=feature_config,
        contour=None,
        region_id=region_id,
    )
    if not descriptor.valid:
        raise ReferenceDescriptorError(
            f"Reference '{ref_fg.label}' produced an invalid descriptor: "
            f"{descriptor.invalid_reason}"
        )
    return descriptor


def extract_candidate_descriptor(
    ctx: ImageContext,
    candidate: CandidateRegion,
    feature_config: FeatureConfig,
) -> RegionDescriptor:
    """Extract colour, shape, and texture descriptors for a candidate region."""
    return extract_region_descriptor(
        ctx=ctx,
        bbox_working=candidate.bbox_working,
        local_mask=candidate.mask,
        feature_config=feature_config,
        contour=candidate.contour,
        region_id=candidate.candidate_id,
    )
