"""Image loading, working-space preparation, and reference ROI selection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from src.config import RESERVED_LABELS, ScaleConfig

Box = tuple[int, int, int, int]
ROISelectorFn = Callable[[str, np.ndarray], Sequence[int]]


class ImageIOError(Exception):
    """Base error for image loading and reference ROI selection failures."""


class ImageLoadError(ImageIOError):
    """Raised when an input image cannot be found, read, or decoded."""


class ROISelectionError(ImageIOError):
    """Raised when ROI selection or ROI coordinate validation fails."""


class ROICancelledError(ROISelectionError):
    """Raised when interactive ROI selection is cancelled by the user."""


@dataclass(frozen=True)
class ImageContext:
    """Original image alongside Gaussian-smoothed working representations and scales."""

    source_path: Path
    original_bgr: np.ndarray
    orig_width: int
    orig_height: int
    working_bgr: np.ndarray
    working_blurred_bgr: np.ndarray
    working_hsv: np.ndarray
    working_lab: np.ndarray
    working_gray: np.ndarray
    work_width: int
    work_height: int
    scale_x: float
    scale_y: float
    working_unblurred_hsv: np.ndarray | None = None
    working_unblurred_lab: np.ndarray | None = None
    gaussian_kernel_size: int = 5

    def to_metadata(self) -> dict[str, Any]:
        """Return image dimensions and scale metadata without private full paths."""
        return {
            "filename": self.source_path.name,
            "original_size": [self.orig_width, self.orig_height],
            "working_size": [self.work_width, self.work_height],
            "scale_x": self.scale_x,
            "scale_y": self.scale_y,
            "resized": (self.work_width != self.orig_width)
            or (self.work_height != self.orig_height),
        }


@dataclass(frozen=True)
class ReferenceROI:
    """Validated user-selected reference ROI with original and working coordinates."""

    label: str
    roi_original: Box
    roi_working: Box
    selection_mode: str

    def to_metadata(self) -> dict[str, Any]:
        """Return JSON-serializable reference metadata in original and working space."""
        return {
            "label": self.label,
            "roi_original": list(self.roi_original),
            "roi_working": list(self.roi_working),
            "selection_mode": self.selection_mode,
        }


def validate_category_labels(labels: Sequence[str]) -> tuple[str, str]:
    """Validate two distinct, non-empty, non-reserved category labels."""
    if len(labels) != 2:
        raise ROISelectionError(
            f"Expected exactly 2 category labels, got {len(labels)}."
        )
    cleaned: list[str] = []
    for index, raw in enumerate(labels, start=1):
        if not isinstance(raw, str):
            raise ROISelectionError(f"Label {index} must be a string.")
        stripped = raw.strip()
        if not stripped:
            raise ROISelectionError(f"Label {index} must be non-empty.")
        if stripped.lower() in RESERVED_LABELS:
            raise ROISelectionError(
                f"Label '{stripped}' is reserved for system-generated outputs."
            )
        cleaned.append(stripped)

    if cleaned[0].lower() == cleaned[1].lower():
        raise ROISelectionError(
            f"Category labels must be distinct, got '{cleaned[0]}' and '{cleaned[1]}'."
        )
    return (cleaned[0], cleaned[1])


def load_image(image_path: str | Path) -> np.ndarray:
    """Read a colour image from disk without modifying the source file."""
    path = Path(image_path)
    if not path.exists():
        raise ImageLoadError(f"Input image not found: {path}")
    if not path.is_file():
        raise ImageLoadError(f"Input image path is not a file: {path}")

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ImageLoadError(
            f"Could not decode a readable colour image from: {path}"
        )
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ImageLoadError(
            f"Expected 3-channel uint8 BGR image from {path}, "
            f"got shape={image.shape}, dtype={image.dtype}"
        )
    return image


def compute_working_dimensions(
    orig_width: int, orig_height: int, max_working_dim: int
) -> tuple[int, int]:
    """Compute aspect-preserving working dimensions bounded by max_working_dim."""
    if orig_width <= 0 or orig_height <= 0:
        raise ImageLoadError(
            f"Image dimensions must be positive, got {orig_width}x{orig_height}"
        )
    if max_working_dim <= 0:
        raise ImageLoadError(
            f"max_working_dim must be positive, got {max_working_dim}"
        )

    longest = max(orig_width, orig_height)
    if longest <= max_working_dim:
        return (orig_width, orig_height)

    scale = max_working_dim / float(longest)
    work_width = max(1, min(max_working_dim, int(round(orig_width * scale))))
    work_height = max(1, min(max_working_dim, int(round(orig_height * scale))))
    return (work_width, work_height)


def prepare_image_context(
    image_path: str | Path, scale_config: ScaleConfig
) -> ImageContext:
    """Load input image and build working-space blurred BGR, HSV, Lab, and Gray copies."""
    scale_config.validate()
    path = Path(image_path)
    original_bgr = load_image(path)
    orig_height, orig_width = original_bgr.shape[:2]

    work_width, work_height = compute_working_dimensions(
        orig_width, orig_height, scale_config.max_working_dim
    )
    if (work_width, work_height) == (orig_width, orig_height):
        working_bgr = original_bgr.copy()
    else:
        working_bgr = cv2.resize(
            original_bgr, (work_width, work_height), interpolation=cv2.INTER_AREA
        )

    scale_x = work_width / float(orig_width)
    scale_y = work_height / float(orig_height)

    k = scale_config.gaussian_kernel_size
    working_blurred_bgr = cv2.GaussianBlur(
        working_bgr, (k, k), sigmaX=scale_config.gaussian_sigma
    )
    working_hsv = cv2.cvtColor(working_blurred_bgr, cv2.COLOR_BGR2HSV)
    working_lab = cv2.cvtColor(working_blurred_bgr, cv2.COLOR_BGR2Lab)
    working_gray = cv2.cvtColor(working_blurred_bgr, cv2.COLOR_BGR2GRAY)
    working_unblurred_hsv = cv2.cvtColor(working_bgr, cv2.COLOR_BGR2HSV)
    working_unblurred_lab = cv2.cvtColor(working_bgr, cv2.COLOR_BGR2Lab)

    return ImageContext(
        source_path=path,
        original_bgr=original_bgr,
        orig_width=orig_width,
        orig_height=orig_height,
        working_bgr=working_bgr,
        working_blurred_bgr=working_blurred_bgr,
        working_hsv=working_hsv,
        working_lab=working_lab,
        working_gray=working_gray,
        work_width=work_width,
        work_height=work_height,
        scale_x=scale_x,
        scale_y=scale_y,
        working_unblurred_hsv=working_unblurred_hsv,
        working_unblurred_lab=working_unblurred_lab,
        gaussian_kernel_size=k,
    )


def validate_roi_box(
    roi: Sequence[int],
    image_width: int,
    image_height: int,
    min_size: int,
    space_name: str = "image",
) -> Box:
    """Validate (x, y, width, height) is integral, non-empty, in-bounds, and large enough."""
    if len(roi) != 4:
        raise ROISelectionError(
            f"ROI in {space_name} space must have 4 integers (x, y, w, h), "
            f"got {len(roi)} values."
        )
    parsed: list[int] = []
    for coord in roi:
        if isinstance(coord, bool) or not isinstance(coord, (int, np.integer)):
            raise ROISelectionError(
                f"ROI coordinates must be integers, got {type(coord).__name__}."
            )
        parsed.append(int(coord))

    x, y, w, h = parsed
    if w <= 0 or h <= 0:
        raise ROISelectionError(
            f"ROI in {space_name} space must have positive width and height, "
            f"got ({x}, {y}, {w}, {h})."
        )
    if x < 0 or y < 0 or (x + w) > image_width or (y + h) > image_height:
        raise ROISelectionError(
            f"ROI ({x}, {y}, {w}, {h}) is out of {space_name} bounds "
            f"{image_width}x{image_height}."
        )
    if w < min_size or h < min_size:
        raise ROISelectionError(
            f"ROI ({x}, {y}, {w}, {h}) in {space_name} space is smaller than "
            f"minimum required size {min_size}x{min_size}."
        )
    return (x, y, w, h)


def map_box_to_original(box_working: Box, ctx: ImageContext) -> Box:
    """Map a working-space (x, y, w, h) box back to clamped original pixel coordinates."""
    wx, wy, ww, wh = box_working
    if ctx.work_width == ctx.orig_width and ctx.work_height == ctx.orig_height:
        return (wx, wy, ww, wh)

    ox1 = max(0, min(ctx.orig_width - 1, int(round(wx / ctx.scale_x))))
    oy1 = max(0, min(ctx.orig_height - 1, int(round(wy / ctx.scale_y))))
    ox2 = max(ox1 + 1, min(ctx.orig_width, int(round((wx + ww) / ctx.scale_x))))
    oy2 = max(oy1 + 1, min(ctx.orig_height, int(round((wy + wh) / ctx.scale_y))))
    return (ox1, oy1, ox2 - ox1, oy2 - oy1)


def map_box_to_working(box_original: Box, ctx: ImageContext) -> Box:
    """Map an original-space (x, y, w, h) box into clamped working pixel coordinates."""
    ox, oy, ow, oh = box_original
    if ctx.work_width == ctx.orig_width and ctx.work_height == ctx.orig_height:
        return (ox, oy, ow, oh)

    wx1 = max(0, min(ctx.work_width - 1, int(round(ox * ctx.scale_x))))
    wy1 = max(0, min(ctx.work_height - 1, int(round(oy * ctx.scale_y))))
    wx2 = max(wx1 + 1, min(ctx.work_width, int(round((ox + ow) * ctx.scale_x))))
    wy2 = max(wy1 + 1, min(ctx.work_height, int(round((oy + oh) * ctx.scale_y))))
    return (wx1, wy1, wx2 - wx1, wy2 - wy1)


def _select_roi_gui(
    label: str,
    image: np.ndarray,
    image_path: Path,
    labels: tuple[str, str],
) -> Sequence[int]:
    """Open an OpenCV ROI selector window for one category label."""
    window_name = f"Select ROI: {label} (ENTER/SPACE confirm, C/ESC cancel)"
    try:
        roi = cv2.selectROI(window_name, image, showCrosshair=True, fromCenter=False)
    except cv2.error as exc:
        raise ROISelectionError(
            "Interactive ROI selection failed because OpenCV GUI support is unavailable "
            f"({exc}). Run in headless mode instead, for example:\n"
            f'  python main.py --image "{image_path}" '
            f'--labels "{labels[0]}" "{labels[1]}" '
            "--roi1 X1 Y1 W1 H1 --roi2 X2 Y2 W2 H2"
        ) from exc
    finally:
        try:
            cv2.destroyWindow(window_name)
        except cv2.error:
            pass
    return roi


def select_references(
    ctx: ImageContext,
    labels: Sequence[str],
    scale_config: ScaleConfig,
    roi1: Sequence[int] | None = None,
    roi2: Sequence[int] | None = None,
    roi_selector: ROISelectorFn | None = None,
) -> tuple[ReferenceROI, ReferenceROI]:
    """Select and validate two reference ROIs either headlessly or interactively."""
    label1, label2 = validate_category_labels(labels)

    if (roi1 is None) != (roi2 is None):
        raise ROISelectionError(
            "Both --roi1 and --roi2 must be provided together for headless mode, "
            "or omit both for interactive GUI selection."
        )

    if roi1 is not None and roi2 is not None:
        refs: list[ReferenceROI] = []
        for label, raw_roi in ((label1, roi1), (label2, roi2)):
            orig_box = validate_roi_box(
                raw_roi,
                ctx.orig_width,
                ctx.orig_height,
                min_size=1,
                space_name=f"original ({label})",
            )
            work_box = map_box_to_working(orig_box, ctx)
            validate_roi_box(
                work_box,
                ctx.work_width,
                ctx.work_height,
                min_size=scale_config.min_roi_size,
                space_name=f"working ({label})",
            )
            refs.append(
                ReferenceROI(
                    label=label,
                    roi_original=orig_box,
                    roi_working=work_box,
                    selection_mode="explicit",
                )
            )
        if refs[0].roi_original == refs[1].roi_original:
            raise ROISelectionError(
                "Reference ROIs for both categories must not be identical rectangles."
            )
        return (refs[0], refs[1])

    selector = roi_selector
    interactive_refs: list[ReferenceROI] = []
    for label in (label1, label2):
        if selector is not None:
            raw_selected = selector(label, ctx.working_bgr)
        else:
            raw_selected = _select_roi_gui(
                label, ctx.working_bgr, ctx.source_path, (label1, label2)
            )
        if len(raw_selected) == 4 and (int(raw_selected[2]) == 0 or int(raw_selected[3]) == 0):
            raise ROICancelledError(
                f"Interactive ROI selection was cancelled for '{label}'."
            )
        work_box = validate_roi_box(
            raw_selected,
            ctx.work_width,
            ctx.work_height,
            min_size=scale_config.min_roi_size,
            space_name=f"working ({label})",
        )
        orig_box = map_box_to_original(work_box, ctx)
        orig_box = validate_roi_box(
            orig_box,
            ctx.orig_width,
            ctx.orig_height,
            min_size=1,
            space_name=f"original ({label})",
        )
        interactive_refs.append(
            ReferenceROI(
                label=label,
                roi_original=orig_box,
                roi_working=work_box,
                selection_mode="interactive",
            )
        )
    if interactive_refs[0].roi_original == interactive_refs[1].roi_original:
        raise ROISelectionError(
            "Reference ROIs for both categories must not be identical rectangles."
        )
    return (interactive_refs[0], interactive_refs[1])


def build_input_metadata(
    ctx: ImageContext, references: Sequence[ReferenceROI]
) -> dict[str, Any]:
    """Assemble Step 2 image, scale, and original-space reference ROI metadata."""
    return {
        "image": ctx.to_metadata(),
        "references": [ref.to_metadata() for ref in references],
    }
