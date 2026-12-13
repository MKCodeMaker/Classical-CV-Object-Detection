"""Unit tests for Step 2 image loading, working-space prep, and ROI selection."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.config import ScaleConfig
from src.image_io import (
    ImageLoadError,
    ROICancelledError,
    ROISelectionError,
    build_input_metadata,
    compute_working_dimensions,
    map_box_to_original,
    map_box_to_working,
    prepare_image_context,
    select_references,
    validate_category_labels,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_synthetic_image(width: int, height: int) -> np.ndarray:
    """Create a deterministic BGR fixture with two distinct coloured regions."""
    img = np.full((height, width, 3), (235, 235, 235), dtype=np.uint8)
    cv2.circle(img, (width // 4, height // 2), min(width, height) // 8, (30, 40, 210), -1)
    cv2.circle(img, (3 * width // 4, height // 2), min(width, height) // 8, (20, 140, 240), -1)
    return img


class TestImageLoadingAndPreparation(unittest.TestCase):
    """Verify image loading, error handling, source preservation, and working prep."""

    def test_valid_image_loads_and_preserves_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "fixture.png"
            synthetic = _make_synthetic_image(320, 240)
            self.assertTrue(cv2.imwrite(str(img_path), synthetic))
            before_sha = hashlib.sha256(img_path.read_bytes()).hexdigest()

            ctx = prepare_image_context(img_path, ScaleConfig(max_working_dim=512))
            after_sha = hashlib.sha256(img_path.read_bytes()).hexdigest()

            self.assertEqual(before_sha, after_sha)
            self.assertEqual((ctx.orig_width, ctx.orig_height), (320, 240))
            self.assertEqual((ctx.work_width, ctx.work_height), (320, 240))
            self.assertEqual(ctx.scale_x, 1.0)
            self.assertEqual(ctx.scale_y, 1.0)
            self.assertEqual(ctx.working_hsv.dtype, np.uint8)
            self.assertEqual(ctx.working_lab.dtype, np.uint8)
            self.assertEqual(ctx.working_gray.dtype, np.uint8)
            self.assertEqual(ctx.working_hsv.shape, (240, 320, 3))
            self.assertEqual(ctx.working_lab.shape, (240, 320, 3))
            self.assertEqual(ctx.working_gray.shape, (240, 320))
            self.assertLessEqual(int(ctx.working_hsv[:, :, 0].max()), 179)

            # Mutating working_bgr must not mutate original_bgr.
            orig_snapshot = ctx.original_bgr.copy()
            ctx.working_bgr[0, 0] = (0, 0, 0)
            self.assertTrue(np.array_equal(ctx.original_bgr, orig_snapshot))

    def test_invalid_paths_and_corrupt_file_fail_cleanly(self) -> None:
        cfg = ScaleConfig()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with self.assertRaises(ImageLoadError):
                prepare_image_context(tmp / "missing.jpg", cfg)

            with self.assertRaises(ImageLoadError):
                prepare_image_context(tmp, cfg)

            corrupt = tmp / "corrupt.jpg"
            corrupt.write_bytes(b"not an image")
            with self.assertRaises(ImageLoadError):
                prepare_image_context(corrupt, cfg)

    def test_resize_preserves_aspect_ratio_and_maps_coordinates(self) -> None:
        work_w, work_h = compute_working_dimensions(1920, 1080, 1024)
        self.assertEqual((work_w, work_h), (1024, 576))
        self.assertAlmostEqual(work_w / work_h, 1920 / 1080, places=3)

        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "large.png"
            synthetic = _make_synthetic_image(1600, 800)
            self.assertTrue(cv2.imwrite(str(img_path), synthetic))

            ctx = prepare_image_context(img_path, ScaleConfig(max_working_dim=800))
            self.assertEqual((ctx.orig_width, ctx.orig_height), (1600, 800))
            self.assertEqual((ctx.work_width, ctx.work_height), (800, 400))
            self.assertAlmostEqual(ctx.scale_x, 0.5, places=6)
            self.assertAlmostEqual(ctx.scale_y, 0.5, places=6)

            orig_box = (301, 151, 200, 120)
            work_box = map_box_to_working(orig_box, ctx)
            roundtrip = map_box_to_original(work_box, ctx)

            for got, expected in zip(roundtrip, orig_box):
                self.assertLessEqual(abs(got - expected), 2)

            # Edge clamping check near bottom-right corner.
            edge_work = (790, 390, 10, 10)
            edge_orig = map_box_to_original(edge_work, ctx)
            self.assertGreaterEqual(edge_orig[0], 0)
            self.assertGreaterEqual(edge_orig[1], 0)
            self.assertLessEqual(edge_orig[0] + edge_orig[2], ctx.orig_width)
            self.assertLessEqual(edge_orig[1] + edge_orig[3], ctx.orig_height)


class TestReferenceSelection(unittest.TestCase):
    """Verify label checks, headless ROI validation, and interactive ROI handling."""

    def test_validate_category_labels_rejects_invalid(self) -> None:
        self.assertEqual(validate_category_labels([" Apple ", "Orange"]), ("Apple", "Orange"))
        for bad_pair in (
            ["", "Orange"],
            ["Apple", "  "],
            ["Apple", "apple"],
            ["Unknown", "Orange"],
            ["Apple", "unknown"],
            ["Apple"],
        ):
            with self.subTest(bad_pair=bad_pair):
                with self.assertRaises(ROISelectionError):
                    validate_category_labels(bad_pair)

    def test_headless_selection_skips_gui_and_validates_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "scene.png"
            self.assertTrue(cv2.imwrite(str(img_path), _make_synthetic_image(640, 480)))
            cfg = ScaleConfig(max_working_dim=320, min_roi_size=16)
            ctx = prepare_image_context(img_path, cfg)

            with patch("src.image_io.cv2.selectROI") as mock_select:
                ref1, ref2 = select_references(
                    ctx,
                    ("ItemA", "ItemB"),
                    cfg,
                    roi1=(80, 120, 100, 100),
                    roi2=(400, 120, 120, 120),
                )
                mock_select.assert_not_called()

            self.assertEqual(ref1.label, "ItemA")
            self.assertEqual(ref1.roi_original, (80, 120, 100, 100))
            self.assertEqual(ref1.roi_working, (40, 60, 50, 50))
            self.assertEqual(ref1.selection_mode, "explicit")
            self.assertEqual(ref2.label, "ItemB")
            self.assertEqual(ref2.roi_original, (400, 120, 120, 120))
            self.assertEqual(ref2.roi_working, (200, 60, 60, 60))

            meta = build_input_metadata(ctx, (ref1, ref2))
            self.assertEqual(meta["image"]["filename"], "scene.png")
            self.assertEqual(meta["references"][0]["roi_original"], [80, 120, 100, 100])

            # Partial ROIs rejected.
            with self.assertRaises(ROISelectionError):
                select_references(ctx, ("ItemA", "ItemB"), cfg, roi1=(80, 120, 100, 100))

            # Identical ROIs for two different categories rejected.
            with self.assertRaises(ROISelectionError):
                select_references(
                    ctx,
                    ("ItemA", "ItemB"),
                    cfg,
                    roi1=(80, 120, 100, 100),
                    roi2=(80, 120, 100, 100),
                )

            # Out-of-bounds, empty, and too-small in working space rejected.
            invalid_rois = [
                (-1, 10, 80, 80),
                (600, 10, 80, 80),
                (10, 10, 0, 80),
                (10, 10, 20, 20),  # scales to 10x10 < min_roi_size=16
            ]
            for bad_roi in invalid_rois:
                with self.subTest(bad_roi=bad_roi):
                    with self.assertRaises(ROISelectionError):
                        select_references(
                            ctx,
                            ("ItemA", "ItemB"),
                            cfg,
                            roi1=bad_roi,
                            roi2=(400, 120, 120, 120),
                        )

    def test_interactive_selection_mapping_cancellation_and_missing_gui(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "scene.png"
            self.assertTrue(cv2.imwrite(str(img_path), _make_synthetic_image(1000, 500)))
            cfg = ScaleConfig(max_working_dim=500, min_roi_size=16)
            ctx = prepare_image_context(img_path, cfg)

            selections = iter([(50, 40, 60, 60), (300, 40, 80, 80)])
            ref1, ref2 = select_references(
                ctx,
                ("Alpha", "Beta"),
                cfg,
                roi_selector=lambda _label, _img: next(selections),
            )
            self.assertEqual(ref1.selection_mode, "interactive")
            self.assertEqual(ref1.roi_working, (50, 40, 60, 60))
            self.assertEqual(ref1.roi_original, (100, 80, 120, 120))
            self.assertEqual(ref2.roi_original, (600, 80, 160, 160))

            # Cancelled ROI (0, 0, 0, 0) raises ROICancelledError.
            with self.assertRaises(ROICancelledError):
                select_references(
                    ctx,
                    ("Alpha", "Beta"),
                    cfg,
                    roi_selector=lambda _label, _img: (0, 0, 0, 0),
                )

            # Identical interactive ROIs rejected.
            with self.assertRaises(ROISelectionError):
                select_references(
                    ctx,
                    ("Alpha", "Beta"),
                    cfg,
                    roi_selector=lambda _label, _img: (50, 40, 60, 60),
                )

            # GUI failure surfaces reproducible coordinate-mode instructions.
            with patch(
                "src.image_io.cv2.selectROI",
                side_effect=cv2.error("no display"),
            ):
                with self.assertRaises(ROISelectionError) as exc_ctx:
                    select_references(ctx, ("Alpha", "Beta"), cfg)
                self.assertIn("--roi1", str(exc_ctx.exception))
                self.assertIn("--roi2", str(exc_ctx.exception))


class TestCliStepTwoIntegration(unittest.TestCase):
    """Verify headless CLI execution for Step 2 without claiming detection."""

    def test_headless_cli_outputs_metadata_and_keeps_source_intact(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "demo.png"
            self.assertTrue(cv2.imwrite(str(img_path), _make_synthetic_image(800, 600)))
            before_sha = hashlib.sha256(img_path.read_bytes()).hexdigest()

            proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "main.py"),
                    "--image",
                    str(img_path),
                    "--labels",
                    "Item1",
                    "Item2",
                    "--roi1",
                    "100",
                    "200",
                    "180",
                    "180",
                    "--roi2",
                    "500",
                    "200",
                    "180",
                    "180",
                    "--max-dim",
                    "400",
                    "--output-dir",
                    str(Path(tmpdir) / "out"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            after_sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
            self.assertEqual(before_sha, after_sha)

            summary = json.loads(proc.stdout)
            results = json.loads(
                Path(summary["outputs"]["results_json"]).read_text(encoding="utf-8")
            )
            self.assertEqual(results["original_size"], [800, 600])
            self.assertEqual(results["working_size"], [400, 300])
            self.assertEqual(results["categories"][0]["label"], "Item1")
            self.assertEqual(results["categories"][0]["roi_original"], [100, 200, 180, 180])
            self.assertEqual(results["categories"][0]["roi_working"], [50, 100, 90, 90])
            self.assertEqual(results["total_detections"], len(results["detections"]))


if __name__ == "__main__":
    unittest.main()
