"""Unit tests for Step 3 class-agnostic segmentation and fallback search."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from src.config import FeatureConfig, MaskConfig, ScaleConfig
from src.image_io import prepare_image_context, select_references
from src.segmentation import (
    ReferenceForegroundError,
    SegmentationError,
    estimate_border_background,
    extract_reference_foreground,
    render_segmentation_debug,
    search_candidates,
    split_merged_candidates,
    validate_classification_input,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _write_and_prepare(
    tmpdir: str,
    name: str,
    image: np.ndarray,
    roi1: tuple[int, int, int, int],
    roi2: tuple[int, int, int, int],
    labels: tuple[str, str] = ("BlueBox", "GreenCircle"),
    max_dim: int = 512,
):
    path = Path(tmpdir) / name
    assert cv2.imwrite(str(path), image)
    scale_cfg = ScaleConfig(max_working_dim=max_dim, min_roi_size=16)
    ctx = prepare_image_context(path, scale_cfg)
    refs = select_references(ctx, labels, scale_cfg, roi1=roi1, roi2=roi2)
    return path, ctx, refs


class TestSegmentationPrimaryPath(unittest.TestCase):
    """Verify border-Lab foreground search, noise rejection, blank frame, and merged blobs."""

    def test_distinct_non_fruit_objects_and_mask_geometry(self) -> None:
        # 5 objects total (3 blue rectangles, 2 green circles) on light neutral matte background.
        img = np.full((360, 480, 3), (230, 230, 230), dtype=np.uint8)
        truth_boxes = [
            (40, 40, 60, 60),
            (180, 40, 60, 60),
            (320, 40, 60, 60),
            (80, 200, 70, 70),
            (270, 200, 70, 70),
        ]
        for bx, by, bw, bh in truth_boxes[:3]:
            cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (210, 80, 30), -1)
        for bx, by, bw, bh in truth_boxes[3:]:
            cx, cy = bx + bw // 2, by + bh // 2
            cv2.circle(img, (cx, cy), bw // 2, (40, 175, 45), -1)

        with tempfile.TemporaryDirectory() as tmpdir:
            # Give generous ROIs that include surrounding background around one object each.
            _, ctx, refs = _write_and_prepare(
                tmpdir,
                "objects.png",
                img,
                roi1=(25, 25, 90, 90),
                roi2=(65, 185, 100, 100),
            )
            result = search_candidates(ctx, refs, MaskConfig(), FeatureConfig())

            self.assertEqual(result.search_path, "border_lab")
            self.assertTrue(result.reliable)
            self.assertEqual(len(result.candidates), 5)

            for cand in result.candidates:
                cx, cy, cw, ch = cand.bbox_working
                self.assertEqual(cand.mask.shape, (ch, cw))
                self.assertEqual(cand.mask.dtype, np.uint8)
                self.assertGreaterEqual(cx, 0)
                self.assertGreaterEqual(cy, 0)
                self.assertLessEqual(cx + cw, ctx.work_width)
                self.assertLessEqual(cy + ch, ctx.work_height)
                self.assertGreater(cand.area_px, 0)
                self.assertEqual(cand.area_px, int(np.count_nonzero(cand.mask)))
                # Contour coordinates must fit inside working image bounds.
                self.assertGreaterEqual(int(cand.contour[:, :, 0].min()), cx)
                self.assertLess(int(cand.contour[:, :, 0].max()), cx + cw)

            # Verify bounding boxes stay near fixture truth.
            for tx, ty, tw, th in truth_boxes:
                matched = any(
                    abs(c.bbox_working[0] - tx) <= 6
                    and abs(c.bbox_working[1] - ty) <= 6
                    and abs(c.bbox_working[2] - tw) <= 8
                    and abs(c.bbox_working[3] - th) <= 8
                    for c in result.candidates
                )
                self.assertTrue(matched, msg=f"Missing truth box {(tx, ty, tw, th)}")

            # Verify reference foreground masks exclude obvious ROI border background.
            self.assertEqual(len(result.reference_masks), 2)
            for ref_fg in result.reference_masks:
                rh, rw = ref_fg.mask.shape
                self.assertLess(ref_fg.area_px, rw * rh)
                self.assertEqual(int(ref_fg.mask[0, 0]), 0)

    def test_noise_is_rejected_and_blank_frame_has_no_candidates(self) -> None:
        img = np.full((300, 400, 3), (225, 225, 225), dtype=np.uint8)
        # Two valid objects plus isolated 4x4 noise specks below min_area_ratio.
        cv2.rectangle(img, (50, 80), (120, 150), (200, 60, 40), -1)
        cv2.rectangle(img, (250, 80), (320, 150), (40, 160, 210), -1)
        for nx, ny in ((30, 30), (200, 240), (360, 260), (150, 200)):
            img[ny : ny + 4, nx : nx + 4] = (20, 20, 20)

        with tempfile.TemporaryDirectory() as tmpdir:
            _, ctx, refs = _write_and_prepare(
                tmpdir,
                "noisy.png",
                img,
                roi1=(40, 70, 90, 90),
                roi2=(240, 70, 90, 90),
            )
            result = search_candidates(ctx, refs, MaskConfig(), FeatureConfig())
            self.assertEqual(result.search_path, "border_lab")
            self.assertEqual(len(result.candidates), 2)

            # Blank frame test: completely uniform image yields zero candidates.
            blank = np.full((300, 400, 3), (220, 220, 220), dtype=np.uint8)
            _, blank_ctx, blank_refs = _write_and_prepare(
                tmpdir,
                "blank.png",
                blank,
                roi1=(40, 70, 90, 90),
                roi2=(240, 70, 90, 90),
            )
            blank_res = search_candidates(blank_ctx, blank_refs, MaskConfig(), FeatureConfig())
            self.assertEqual(blank_res.search_path, "border_lab")
            self.assertEqual(len(blank_res.candidates), 0)
            self.assertTrue(blank_res.reliable)

    def test_merged_component_is_retained_for_step_four(self) -> None:
        img = np.full((320, 420, 3), (235, 235, 235), dtype=np.uint8)
        # Two touching circles forming one merged foreground blob + one isolated circle.
        cv2.circle(img, (110, 150), 42, (30, 50, 210), -1)
        cv2.circle(img, (175, 150), 42, (30, 50, 210), -1)
        cv2.circle(img, (320, 150), 42, (30, 170, 230), -1)

        with tempfile.TemporaryDirectory() as tmpdir:
            _, ctx, refs = _write_and_prepare(
                tmpdir,
                "merged.png",
                img,
                roi1=(65, 105, 90, 90),
                roi2=(275, 105, 90, 90),
            )
            result = search_candidates(ctx, refs, MaskConfig(), FeatureConfig())
            self.assertEqual(result.search_path, "border_lab")
            self.assertEqual(len(result.candidates), 2)
            widths = sorted(c.bbox_working[2] for c in result.candidates)
            self.assertGreater(widths[1], 130)


class TestSegmentationFallbackAndDiagnostics(unittest.TestCase):
    """Verify deterministic fallback, unreliable surfacing, and debug rendering."""

    def test_incoherent_border_triggers_backproj_fallback_without_duplicates(self) -> None:
        # High-contrast alternating border strips make border Lab incoherent (MAD >> 18).
        img = np.zeros((320, 420, 3), dtype=np.uint8)
        img[:, :] = (200, 200, 200)
        for x in range(0, 420, 16):
            color = (30, 30, 30) if (x // 16) % 2 == 0 else (230, 230, 230)
            img[:24, x : x + 16] = color
            img[-24:, x : x + 16] = color
        for y in range(0, 320, 16):
            color = (30, 30, 30) if (y // 16) % 2 == 0 else (230, 230, 230)
            img[y : y + 16, :24] = color
            img[y : y + 16, -24:] = color

        # Saturated objects inside the uniform interior.
        cv2.circle(img, (110, 160), 38, (220, 60, 20), -1)  # vivid blue
        cv2.circle(img, (210, 160), 38, (220, 60, 20), -1)  # vivid blue
        cv2.circle(img, (310, 160), 38, (30, 190, 60), -1)  # vivid green

        with tempfile.TemporaryDirectory() as tmpdir:
            _, ctx, refs = _write_and_prepare(
                tmpdir,
                "cluttered_border.png",
                img,
                roi1=(65, 115, 90, 90),
                roi2=(265, 115, 90, 90),
            )
            bg_est = estimate_border_background(ctx.working_lab, MaskConfig())
            self.assertFalse(bg_est.is_coherent)

            result = search_candidates(ctx, refs, MaskConfig(), FeatureConfig())
            self.assertEqual(result.search_path, "backproj_fallback")
            self.assertTrue(result.diagnostics["fallback_triggered"])
            self.assertTrue(result.reliable)
            # Reconciled combined mask must produce 3 non-duplicate candidates.
            self.assertEqual(len(result.candidates), 3)

    def test_unrecoverable_fallback_is_surfaced_as_unreliable(self) -> None:
        # Incoherent border + flat gray interior inside both ROIs -> cannot isolate foreground.
        img = np.full((300, 400, 3), (128, 128, 128), dtype=np.uint8)
        for x in range(0, 400, 12):
            c = (15, 15, 15) if (x // 12) % 2 == 0 else (245, 245, 245)
            img[:20, x : x + 12] = c
            img[-20:, x : x + 12] = c

        with tempfile.TemporaryDirectory() as tmpdir:
            _, ctx, refs = _write_and_prepare(
                tmpdir,
                "unreliable.png",
                img,
                roi1=(60, 90, 80, 80),
                roi2=(240, 90, 80, 80),
            )
            with self.assertRaises(ReferenceForegroundError):
                extract_reference_foreground(
                    ctx,
                    refs[0],
                    estimate_border_background(ctx.working_lab, MaskConfig()),
                    MaskConfig(),
                )

            result = search_candidates(ctx, refs, MaskConfig(), FeatureConfig())
            self.assertFalse(result.reliable)
            self.assertEqual(result.search_path, "unreliable")
            self.assertEqual(len(result.candidates), 0)
            self.assertTrue(len(result.warnings) >= 1)
            self.assertTrue(
                any("lacks foreground contrast" in w for w in result.warnings),
                msg=f"Expected fallback ReferenceForegroundError warning in {result.warnings}",
            )

    def test_missing_reference_foreground_on_nonblank_image_marks_unreliable(self) -> None:
        img = np.full((300, 400, 3), (230, 230, 230), dtype=np.uint8)
        cv2.circle(img, (100, 150), 40, (210, 70, 30), -1)

        with tempfile.TemporaryDirectory() as tmpdir:
            _, ctx, refs = _write_and_prepare(
                tmpdir,
                "missing_ref_fg.png",
                img,
                roi1=(50, 100, 100, 100),
                roi2=(250, 100, 90, 90),  # empty background patch
            )
            result = search_candidates(ctx, refs, MaskConfig(), FeatureConfig())
            self.assertFalse(result.reliable)
            self.assertTrue(result.diagnostics["fallback_triggered"])
            self.assertTrue(
                any("lacks foreground contrast" in w for w in result.warnings),
                msg=f"Missing fallback warning in {result.warnings}",
            )

    def test_unsupported_reference_triggers_fallback_and_marks_unreliable(self) -> None:
        img = np.full((300, 400, 3), (230, 230, 230), dtype=np.uint8)
        cv2.rectangle(img, (60, 100), (140, 180), (210, 70, 30), -1)
        # Small contrasting square: large enough for ROI foreground mask (>=16 px),
        # but smaller than min_area_px (0.01 * 300 * 400 = 1200 px) so not retained.
        cv2.rectangle(img, (280, 130), (296, 146), (30, 170, 50), -1)

        with tempfile.TemporaryDirectory() as tmpdir:
            _, ctx, refs = _write_and_prepare(
                tmpdir,
                "unsupported_ref.png",
                img,
                roi1=(45, 85, 110, 110),
                roi2=(272, 122, 32, 32),
            )
            cfg = MaskConfig(min_area_ratio=0.01)
            result = search_candidates(ctx, refs, cfg, FeatureConfig())
            self.assertFalse(result.reliable)
            self.assertEqual(result.search_path, "backproj_fallback")
            self.assertTrue(result.diagnostics["fallback_triggered"])
            self.assertTrue(
                any("do not support reference(s): GreenCircle" in w for w in result.warnings),
                msg=f"Missing unsupported-reference warning in {result.warnings}",
            )

    def test_fallback_zero_response_warning_propagated(self) -> None:
        # Incoherent border; ROI 1 has vivid blue object, ROI 2 has low-saturation dark patch
        # whose hue/saturation histogram fails backproj_threshold=240.
        img = np.full((300, 400, 3), (210, 210, 210), dtype=np.uint8)
        for x in range(0, 400, 12):
            c = (20, 20, 20) if (x // 12) % 2 == 0 else (240, 240, 240)
            img[:20, x : x + 12] = c
            img[-20:, x : x + 12] = c
        cv2.circle(img, (110, 150), 38, (220, 60, 20), -1)
        cv2.circle(img, (290, 150), 38, (40, 40, 40), -1)

        with tempfile.TemporaryDirectory() as tmpdir:
            _, ctx, refs = _write_and_prepare(
                tmpdir,
                "zero_resp.png",
                img,
                roi1=(65, 105, 90, 90),
                roi2=(245, 105, 90, 90),
            )
            cfg = MaskConfig(backproj_threshold=254)
            result = search_candidates(ctx, refs, cfg, FeatureConfig())
            self.assertFalse(result.reliable)
            self.assertTrue(
                any(
                    "zero foreground response" in w or "do not support reference" in w
                    for w in result.warnings
                ),
                msg=f"Missing fallback diagnostic warning in {result.warnings}",
            )

    def test_debug_artifacts_and_cli_diagnostic_mode(self) -> None:
        img = np.full((300, 400, 3), (235, 235, 235), dtype=np.uint8)
        cv2.circle(img, (100, 150), 40, (200, 70, 30), -1)
        cv2.circle(img, (290, 150), 40, (30, 160, 220), -1)

        with tempfile.TemporaryDirectory() as tmpdir:
            img_path, ctx, refs = _write_and_prepare(
                tmpdir,
                "cli_seg.png",
                img,
                roi1=(55, 105, 90, 90),
                roi2=(245, 105, 90, 90),
            )
            out_dir = Path(tmpdir) / "debug_out"

            result = search_candidates(ctx, refs, MaskConfig(), FeatureConfig())
            written = render_segmentation_debug(ctx, result, out_dir)
            self.assertTrue(written["foreground_mask"].is_file())
            self.assertTrue(written["candidates_overlay"].is_file())

            proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "main.py"),
                    "--image",
                    str(img_path),
                    "--labels",
                    "CatA",
                    "CatB",
                    "--roi1",
                    "55",
                    "105",
                    "90",
                    "90",
                    "--roi2",
                    "245",
                    "105",
                    "90",
                    "90",
                    "--output-dir",
                    str(out_dir),
                    "--debug-segmentation",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            summary = json.loads(proc.stdout)
            results = json.loads(
                Path(summary["outputs"]["results_json"]).read_text(encoding="utf-8")
            )
            self.assertEqual(results["search_diagnostics"]["search_path"], "border_lab")
            self.assertTrue(results["search_diagnostics"]["reliable"])
            self.assertEqual(results["total_detections"], 2)
            self.assertIn("watershed", results["search_diagnostics"])
            self.assertIn("foreground_mask", summary["outputs"])
            self.assertTrue(Path(summary["outputs"]["foreground_mask"]).is_file())


class TestConditionalWatershed(unittest.TestCase):
    """Verify Step 4 conditional separation of touching objects."""

    def test_touching_round_objects_split_into_nonoverlapping_children(self) -> None:
        img = np.full((320, 420, 3), (235, 235, 235), dtype=np.uint8)
        # Two touching circles forming one merged foreground component + one isolated circle.
        cv2.circle(img, (110, 150), 42, (30, 50, 210), -1)
        cv2.circle(img, (175, 150), 42, (30, 50, 210), -1)
        cv2.circle(img, (325, 150), 42, (30, 170, 230), -1)

        with tempfile.TemporaryDirectory() as tmpdir:
            _, ctx, refs = _write_and_prepare(
                tmpdir,
                "touching.png",
                img,
                roi1=(65, 105, 90, 90),
                roi2=(280, 105, 90, 90),
            )
            cfg = MaskConfig()
            raw_res = search_candidates(ctx, refs, cfg, FeatureConfig())
            self.assertEqual(len(raw_res.candidates), 2)

            split_res = split_merged_candidates(ctx, raw_res, cfg)
            ws_diag = split_res.diagnostics["watershed"]
            self.assertEqual(ws_diag["attempted"], 1)
            self.assertEqual(ws_diag["skipped_isolated"], 1)
            self.assertEqual(ws_diag["split_parents"], 1)
            self.assertEqual(ws_diag["children_created"], 2)
            self.assertEqual(len(split_res.candidates), 3)

            # Verify child masks are non-overlapping, within bounds, and cover parent.
            canvas = np.zeros((ctx.work_height, ctx.work_width), dtype=np.uint8)
            split_children = [c for c in split_res.candidates if c.was_split]
            self.assertEqual(len(split_children), 2)

            centers = []
            for child in split_children:
                x, y, w, h = child.bbox_working
                self.assertGreaterEqual(x, 0)
                self.assertGreaterEqual(y, 0)
                self.assertLessEqual(x + w, ctx.work_width)
                self.assertLessEqual(y + h, ctx.work_height)
                self.assertEqual(child.mask.shape, (h, w))

                placed = np.zeros_like(canvas)
                placed[y : y + h, x : x + w] = child.mask
                self.assertEqual(int(np.count_nonzero(cv2.bitwise_and(canvas, placed))), 0)
                canvas = cv2.bitwise_or(canvas, placed)

                ys, xs = np.nonzero(child.mask)
                centers.append((x + float(xs.mean()), y + float(ys.mean())))

            centers.sort(key=lambda pt: pt[0])
            self.assertLess(abs(centers[0][0] - 110.0), 12.0)
            self.assertLess(abs(centers[1][0] - 175.0), 12.0)

    def test_isolated_round_and_elongated_objects_not_spuriously_split(self) -> None:
        img = np.full((360, 480, 3), (235, 235, 235), dtype=np.uint8)
        # 1) Isolated small circle (reference 1)
        cv2.circle(img, (75, 110), 28, (210, 70, 30), -1)
        # 2) Isolated elongated rotated rectangle (larger than small circle)
        rect_pts = cv2.boxPoints(((260, 115), (140, 38), 20.0)).astype(np.int32)
        cv2.fillPoly(img, [rect_pts], (40, 175, 45))
        # 3) Isolated elongated ellipse
        cv2.ellipse(img, (240, 260), (70, 22), -15.0, 0, 360, (40, 175, 45), -1)

        with tempfile.TemporaryDirectory() as tmpdir:
            _, ctx, refs = _write_and_prepare(
                tmpdir,
                "elongated.png",
                img,
                roi1=(40, 75, 70, 70),
                roi2=(160, 210, 160, 100),
            )
            cfg = MaskConfig()
            raw_res = search_candidates(ctx, refs, cfg, FeatureConfig())
            self.assertEqual(len(raw_res.candidates), 3)

            split_res = split_merged_candidates(ctx, raw_res, cfg)
            self.assertEqual(len(split_res.candidates), 3)
            self.assertEqual(split_res.diagnostics["watershed"]["split_parents"], 0)
            self.assertTrue(all(not c.was_split for c in split_res.candidates))

    def test_weak_or_implausible_markers_retain_original_with_warning(self) -> None:
        img = np.full((320, 420, 3), (235, 235, 235), dtype=np.uint8)
        # Concave C-shaped arc (low solidity triggers split attempt, single thick lobe or
        # weak split validation fails strict coverage/peak check -> retained unsplit).
        cv2.circle(img, (100, 150), 30, (210, 70, 30), -1)
        cv2.ellipse(img, (270, 160), (55, 55), 0, 40, 320, (30, 160, 220), 22)

        with tempfile.TemporaryDirectory() as tmpdir:
            _, ctx, refs = _write_and_prepare(
                tmpdir,
                "concave.png",
                img,
                roi1=(65, 115, 70, 70),
                roi2=(200, 95, 140, 130),
            )
            # Make coverage check unreachable so even if peaks exist, validation rejects split.
            cfg = MaskConfig(watershed_min_coverage_ratio=0.999)
            raw_res = search_candidates(ctx, refs, cfg, FeatureConfig())
            self.assertEqual(len(raw_res.candidates), 2)

            split_res = split_merged_candidates(ctx, raw_res, cfg)
            self.assertEqual(len(split_res.candidates), 2)
            self.assertEqual(split_res.diagnostics["watershed"]["split_parents"], 0)
            self.assertGreaterEqual(
                split_res.diagnostics["watershed"]["retained_on_failure"], 1
            )
            self.assertTrue(
                any(c.split_warning is not None for c in split_res.candidates)
            )
            self.assertTrue(
                any("retained unsplit" in w for w in split_res.warnings)
            )

    def test_blank_scene_not_valid_classification_input_and_no_watershed(self) -> None:
        blank = np.full((300, 400, 3), (220, 220, 220), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmpdir:
            _, ctx, refs = _write_and_prepare(
                tmpdir,
                "blank_ws.png",
                blank,
                roi1=(40, 70, 90, 90),
                roi2=(240, 70, 90, 90),
            )
            cfg = MaskConfig()
            raw_res = search_candidates(ctx, refs, cfg, FeatureConfig())
            split_res = split_merged_candidates(ctx, raw_res, cfg)

            self.assertEqual(len(split_res.candidates), 0)
            self.assertTrue(split_res.diagnostics["is_blank_scene"])
            self.assertFalse(split_res.diagnostics["valid_classification_input"])
            self.assertEqual(split_res.diagnostics["watershed"]["attempted"], 0)

    def test_post_watershed_reference_support_revalidated(self) -> None:
        img = np.full((320, 420, 3), (235, 235, 235), dtype=np.uint8)
        cv2.circle(img, (110, 150), 42, (30, 50, 210), -1)
        cv2.circle(img, (175, 150), 42, (30, 50, 210), -1)
        cv2.circle(img, (325, 150), 42, (30, 170, 230), -1)

        with tempfile.TemporaryDirectory() as tmpdir:
            _, ctx, refs = _write_and_prepare(
                tmpdir,
                "post_ws_support.png",
                img,
                roi1=(65, 105, 90, 90),
                roi2=(280, 105, 90, 90),
            )
            cfg = MaskConfig()
            raw_res = search_candidates(ctx, refs, cfg, FeatureConfig())
            split_res = split_merged_candidates(ctx, raw_res, cfg)

            self.assertTrue(split_res.reliable)
            self.assertIn("reference_support_px", split_res.diagnostics)
            self.assertGreater(split_res.diagnostics["reference_support_px"]["BlueBox"], 0)
            self.assertGreater(split_res.diagnostics["reference_support_px"]["GreenCircle"], 0)

            # Simulate an unaligned/unsupported reference foreground post-watershed.
            from src.segmentation import ReferenceForeground, SegmentationResult

            bad_ref_fg = ReferenceForeground(
                label="OffTarget",
                roi_working=(10, 10, 30, 30),
                mask=np.full((30, 30), 255, dtype=np.uint8),
                area_px=900,
                method="synthetic",
            )
            fake_raw = SegmentationResult(
                candidates=raw_res.candidates,
                search_path=raw_res.search_path,
                reliable=True,
                warnings=raw_res.warnings,
                background_estimate=raw_res.background_estimate,
                reference_masks=(raw_res.reference_masks[0], bad_ref_fg),
                foreground_mask=raw_res.foreground_mask,
                diagnostics=raw_res.diagnostics,
            )
            post_res = split_merged_candidates(ctx, fake_raw, cfg)
            self.assertFalse(post_res.reliable)
            self.assertFalse(post_res.is_valid_classification_input)
            self.assertFalse(post_res.diagnostics["valid_classification_input"])
            self.assertTrue(
                any("Post-watershed retained candidates do not support" in w for w in post_res.warnings)
            )
            with self.assertRaises(SegmentationError):
                validate_classification_input(post_res)

    def test_unreliable_or_missing_reference_cannot_pass_classification_gate(self) -> None:
        img = np.full((300, 400, 3), (230, 230, 230), dtype=np.uint8)
        cv2.circle(img, (100, 150), 40, (210, 70, 30), -1)

        with tempfile.TemporaryDirectory() as tmpdir:
            path, ctx, refs = _write_and_prepare(
                tmpdir,
                "missing_ref_gate.png",
                img,
                roi1=(50, 100, 100, 100),
                roi2=(250, 100, 90, 90),  # empty background patch
            )
            raw_res = search_candidates(ctx, refs, MaskConfig(), FeatureConfig())
            split_res = split_merged_candidates(ctx, raw_res, MaskConfig())
            self.assertFalse(split_res.is_valid_classification_input)
            with self.assertRaises(SegmentationError):
                validate_classification_input(split_res)

            # CLI must also exit non-zero instead of succeeding on missing reference.
            proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "main.py"),
                    "--image",
                    str(path),
                    "--labels",
                    "CatA",
                    "CatB",
                    "--roi1",
                    "50",
                    "100",
                    "100",
                    "100",
                    "--roi2",
                    "250",
                    "100",
                    "90",
                    "90",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("missing reference foreground mask", proc.stderr.lower())


if __name__ == "__main__":
    unittest.main()
