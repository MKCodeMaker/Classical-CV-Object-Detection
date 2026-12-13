"""Centralized, validated configuration for the classical CV prototype."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any


class ConfigError(ValueError):
    """Raised when configuration values are invalid."""


RESERVED_LABELS: frozenset[str] = frozenset({"unknown"})


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{name} must be an integer, got {type(value).__name__}")
    return value


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be a real number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ConfigError(f"{name} must be finite, got {value!r}")
    return result


@dataclass(frozen=True)
class ScaleConfig:
    """Working-image scaling, smoothing, and ROI size bounds."""

    max_working_dim: int = 1024
    gaussian_kernel_size: int = 5
    gaussian_sigma: float = 0.0
    min_roi_size: int = 16

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        max_dim = _require_int(self.max_working_dim, "max_working_dim")
        if max_dim < 64:
            raise ConfigError(f"max_working_dim must be >= 64, got {max_dim}")

        ksize = _require_int(self.gaussian_kernel_size, "gaussian_kernel_size")
        if ksize < 1 or ksize % 2 == 0:
            raise ConfigError(
                f"gaussian_kernel_size must be a positive odd integer, got {ksize}"
            )

        sigma = _require_finite_float(self.gaussian_sigma, "gaussian_sigma")
        if sigma < 0.0:
            raise ConfigError(f"gaussian_sigma must be >= 0.0, got {sigma}")

        min_roi = _require_int(self.min_roi_size, "min_roi_size")
        if min_roi < 4:
            raise ConfigError(f"min_roi_size must be >= 4, got {min_roi}")
        if min_roi > max_dim:
            raise ConfigError(
                f"min_roi_size ({min_roi}) cannot exceed max_working_dim ({max_dim})"
            )


@dataclass(frozen=True)
class MaskConfig:
    """Background estimation, morphology, area filtering, and fallback settings."""

    border_fraction: float = 0.05
    border_min_pixels: int = 4
    border_max_mad: float = 18.0
    bg_lab_distance_threshold: float = 22.0
    morph_kernel_fraction: float = 0.005
    open_iterations: int = 1
    close_iterations: int = 1
    min_area_ratio: float = 0.001
    max_area_ratio: float = 0.50
    backproj_threshold: int = 40
    watershed_area_factor: float = 1.35
    watershed_solidity_threshold: float = 0.88
    watershed_peak_ratio: float = 0.52
    watershed_min_peak_distance_ratio: float = 0.70
    watershed_neck_valley_ratio: float = 0.88
    watershed_min_child_area_ratio: float = 0.15
    watershed_min_coverage_ratio: float = 0.80

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        border_frac = _require_finite_float(self.border_fraction, "border_fraction")
        if not (0.0 < border_frac < 0.25):
            raise ConfigError(
                f"border_fraction must be in (0.0, 0.25), got {border_frac}"
            )

        border_min = _require_int(self.border_min_pixels, "border_min_pixels")
        if border_min < 1:
            raise ConfigError(f"border_min_pixels must be >= 1, got {border_min}")

        max_mad = _require_finite_float(self.border_max_mad, "border_max_mad")
        if max_mad < 0.0:
            raise ConfigError(f"border_max_mad must be >= 0.0, got {max_mad}")

        bg_thresh = _require_finite_float(
            self.bg_lab_distance_threshold, "bg_lab_distance_threshold"
        )
        if bg_thresh <= 0.0:
            raise ConfigError(
                f"bg_lab_distance_threshold must be > 0.0, got {bg_thresh}"
            )

        morph_frac = _require_finite_float(
            self.morph_kernel_fraction, "morph_kernel_fraction"
        )
        if not (0.0 < morph_frac <= 0.05):
            raise ConfigError(
                f"morph_kernel_fraction must be in (0.0, 0.05], got {morph_frac}"
            )

        open_iter = _require_int(self.open_iterations, "open_iterations")
        if open_iter < 0:
            raise ConfigError(f"open_iterations must be >= 0, got {open_iter}")

        close_iter = _require_int(self.close_iterations, "close_iterations")
        if close_iter < 0:
            raise ConfigError(f"close_iterations must be >= 0, got {close_iter}")

        min_area = _require_finite_float(self.min_area_ratio, "min_area_ratio")
        max_area = _require_finite_float(self.max_area_ratio, "max_area_ratio")
        if not (0.0 < min_area < max_area <= 1.0):
            raise ConfigError(
                "Area ratios must satisfy 0.0 < min_area_ratio < max_area_ratio <= 1.0, "
                f"got min={min_area}, max={max_area}"
            )

        bp_thresh = _require_int(self.backproj_threshold, "backproj_threshold")
        if not (0 <= bp_thresh <= 255):
            raise ConfigError(
                f"backproj_threshold must be in [0, 255], got {bp_thresh}"
            )

        ws_area_factor = _require_finite_float(
            self.watershed_area_factor, "watershed_area_factor"
        )
        if ws_area_factor <= 1.0:
            raise ConfigError(
                f"watershed_area_factor must be > 1.0, got {ws_area_factor}"
            )

        ws_solidity = _require_finite_float(
            self.watershed_solidity_threshold, "watershed_solidity_threshold"
        )
        if not (0.0 < ws_solidity <= 1.0):
            raise ConfigError(
                f"watershed_solidity_threshold must be in (0.0, 1.0], got {ws_solidity}"
            )

        ws_peak = _require_finite_float(
            self.watershed_peak_ratio, "watershed_peak_ratio"
        )
        if not (0.1 <= ws_peak < 0.95):
            raise ConfigError(
                f"watershed_peak_ratio must be in [0.1, 0.95), got {ws_peak}"
            )

        ws_min_dist = _require_finite_float(
            self.watershed_min_peak_distance_ratio,
            "watershed_min_peak_distance_ratio",
        )
        if not (0.2 <= ws_min_dist <= 2.0):
            raise ConfigError(
                "watershed_min_peak_distance_ratio must be in [0.2, 2.0], "
                f"got {ws_min_dist}"
            )

        ws_neck = _require_finite_float(
            self.watershed_neck_valley_ratio, "watershed_neck_valley_ratio"
        )
        if not (0.2 <= ws_neck < 1.0):
            raise ConfigError(
                f"watershed_neck_valley_ratio must be in [0.2, 1.0), got {ws_neck}"
            )

        ws_child_min = _require_finite_float(
            self.watershed_min_child_area_ratio, "watershed_min_child_area_ratio"
        )
        if not (0.0 < ws_child_min < 0.5):
            raise ConfigError(
                f"watershed_min_child_area_ratio must be in (0.0, 0.5), got {ws_child_min}"
            )

        ws_cov = _require_finite_float(
            self.watershed_min_coverage_ratio, "watershed_min_coverage_ratio"
        )
        if not (0.5 <= ws_cov <= 1.0):
            raise ConfigError(
                f"watershed_min_coverage_ratio must be in [0.5, 1.0], got {ws_cov}"
            )


@dataclass(frozen=True)
class FeatureConfig:
    """Handcrafted colour histogram and texture extraction settings."""

    hue_bins: int = 24
    sat_bins: int = 16
    texture_erode_px: int = 2
    sobel_ksize: int = 3

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        h_bins = _require_int(self.hue_bins, "hue_bins")
        if not (1 <= h_bins <= 180):
            raise ConfigError(f"hue_bins must be in [1, 180], got {h_bins}")

        s_bins = _require_int(self.sat_bins, "sat_bins")
        if not (1 <= s_bins <= 256):
            raise ConfigError(f"sat_bins must be in [1, 256], got {s_bins}")

        erode_px = _require_int(self.texture_erode_px, "texture_erode_px")
        if erode_px < 0:
            raise ConfigError(f"texture_erode_px must be >= 0, got {erode_px}")

        sobel_k = _require_int(self.sobel_ksize, "sobel_ksize")
        if sobel_k not in (1, 3, 5, 7):
            raise ConfigError(f"sobel_ksize must be one of (1, 3, 5, 7), got {sobel_k}")


def normalize_weights(
    color_weight: float, shape_weight: float, texture_weight: float
) -> tuple[float, float, float]:
    """Validate non-negative finite weights and normalize them to sum to 1.0."""
    c = _require_finite_float(color_weight, "color_weight")
    s = _require_finite_float(shape_weight, "shape_weight")
    t = _require_finite_float(texture_weight, "texture_weight")
    if c < 0.0 or s < 0.0 or t < 0.0:
        raise ConfigError(
            f"Feature weights must be non-negative, got ({c}, {s}, {t})"
        )
    max_weight = max(c, s, t)
    if max_weight <= 0.0:
        raise ConfigError("Sum of feature weights must be > 0.0")

    # Scale by max_weight before summing to prevent floating-point overflow/underflow.
    c_scaled = c / max_weight
    s_scaled = s / max_weight
    t_scaled = t / max_weight
    scaled_total = c_scaled + s_scaled + t_scaled
    return (
        c_scaled / scaled_total,
        s_scaled / scaled_total,
        t_scaled / scaled_total,
    )


@dataclass(frozen=True)
class ScoringConfig:
    """Provisional heuristic similarity weights and decision thresholds."""

    color_weight: float = 0.60
    shape_weight: float = 0.25
    texture_weight: float = 0.15
    acceptance_threshold: float = 0.65
    ambiguity_margin: float = 0.08
    weight_tolerance: float = 1e-6

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        c = _require_finite_float(self.color_weight, "color_weight")
        s = _require_finite_float(self.shape_weight, "shape_weight")
        t = _require_finite_float(self.texture_weight, "texture_weight")
        if c < 0.0 or s < 0.0 or t < 0.0:
            raise ConfigError(
                f"Feature weights must be non-negative, got ({c}, {s}, {t})"
            )

        tol = _require_finite_float(self.weight_tolerance, "weight_tolerance")
        if tol <= 0.0 or tol >= 0.1:
            raise ConfigError(
                f"weight_tolerance must be in (0.0, 0.1), got {tol}"
            )

        total = c + s + t
        if not math.isfinite(total) or total <= 0.0:
            raise ConfigError("Sum of feature weights must be finite and > 0.0")
        if abs(total - 1.0) > tol:
            raise ConfigError(
                f"Feature weights must sum to 1.0 within {tol}, got {total}"
            )

        accept = _require_finite_float(
            self.acceptance_threshold, "acceptance_threshold"
        )
        if not (0.0 <= accept <= 1.0):
            raise ConfigError(
                f"acceptance_threshold must be in [0.0, 1.0], got {accept}"
            )

        margin = _require_finite_float(self.ambiguity_margin, "ambiguity_margin")
        if not (0.0 <= margin <= 1.0):
            raise ConfigError(
                f"ambiguity_margin must be in [0.0, 1.0], got {margin}"
            )


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level configuration container for the classical CV pipeline."""

    scale: ScaleConfig = field(default_factory=ScaleConfig)
    mask: MaskConfig = field(default_factory=MaskConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.scale, ScaleConfig):
            raise ConfigError("scale must be a ScaleConfig instance")
        if not isinstance(self.mask, MaskConfig):
            raise ConfigError("mask must be a MaskConfig instance")
        if not isinstance(self.features, FeatureConfig):
            raise ConfigError("features must be a FeatureConfig instance")
        if not isinstance(self.scoring, ScoringConfig):
            raise ConfigError("scoring must be a ScoringConfig instance")
        self.scale.validate()
        self.mask.validate()
        self.features.validate()
        self.scoring.validate()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of all configuration fields."""
        return asdict(self)
