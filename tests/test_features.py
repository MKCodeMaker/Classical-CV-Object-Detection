"""Unit tests for Step 5 handcrafted colour, shape, and texture descriptors."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from src.config import FeatureConfig, MaskConfig, ScaleConfig
from src.features import (
    ReferenceDescriptorError,
    extract_candidate_descriptor,
    extract_reference_descriptor,
    extract_region_descriptor,
)
from src.image_io import prepare_image_context, select_references
from src.segmentation import (
    ReferenceForeground,
    search_candidates,
    split_merged_candidates,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _prepare_ctx_from_array(tmpdir: str, filename: str, img: np.ndarray):
    path = Path(tmpdir) / filename
    assert cv2.imwrite(str(path), img)
    scale_cfg = ScaleConfig(max_working_dim=512, gaussian_kernel_size=1, min_roi_size=16)
    return path, prepare_image_context(path, scale_cfg)


class TestHandcraftedFeatures(unittest.TestCase):
    """Verify colour, shape, texture extraction and edge-case handling."""

    def test_identical_region_yields_identical_finite_normalized_descriptors(self) -> None:
        img = np.full((240, 320, 3), (235, 235, 235), dtype=np.uint8)
        cv2.circle(img, (160, 120), 45, (210, 80, 30), -1)

        mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.circle(mask, (50, 50), 45, 255, -1)
        bbox = (110, 70, 100, 100)

        with tempfile.TemporaryDirectory() as tmpdir:
            _, ctx = _prepare_ctx_from_array(tmpdir, "identical.png", img)
            cfg = FeatureConfig()
            d1 = extract_region_descriptor(ctx, bbox, mask, cfg, region_id="r1")
            d2 = extract_region_descriptor(ctx, bbox, mask, cfg, region_id="r1")

            self.assertTrue(d1.valid)
            self.assertTrue(d1.color.valid)
            self.assertTrue(d1.shape.valid)
            self.assertTrue(d1.texture.valid)
            self.assertAlmostEqual(float(d1.color.hsv_hist.sum()), 1.0, places=5)
            self.assertTrue(np.array_equal(d1.color.hsv_hist, d2.color.hsv_hist))
            self.assertEqual(d1.shape, d2.shape)
            self.assertEqual(d1.texture, d2.texture)

    def test_background_outside_mask_does_not_affect_color_shape_or_eroded_texture(self) -> None:
        bbox = (80, 60, 120, 120)
        mask = np.zeros((120, 120), dtype=np.uint8)
        cv2.circle(mask, (60, 60), 40, 255, -1)

        img_a = np.full((240, 300, 3), (240, 240, 240), dtype=np.uint8)
        cv2.circle(img_a, (140, 120), 40, (40, 180, 60), -1)

        # Change background completely (dark red instead of light gray) while keeping
        # the exact same masked object pixels.
        img_b = np.full((240, 300, 3), (20, 20, 180), dtype=np.uint8)
        cv2.circle(img_b, (140, 120), 40, (40, 180, 60), -1)

        with tempfile.TemporaryDirectory() as tmpdir:
            _, ctx_a = _prepare_ctx_from_array(tmpdir, "bg_a.png", img_a)
            _, ctx_b = _prepare_ctx_from_array(tmpdir, "bg_b.png", img_b)
            cfg = FeatureConfig(texture_erode_px=3)

            desc_a = extract_region_descriptor(ctx_a, bbox, mask, cfg)
            desc_b = extract_region_descriptor(ctx_b, bbox, mask, cfg)

            self.assertTrue(np.allclose(desc_a.color.hsv_hist, desc_b.color.hsv_hist, atol=1e-6))
            self.assertEqual(desc_a.color.mean_lab_norm, desc_b.color.mean_lab_norm)
            self.assertEqual(desc_a.shape, desc_b.shape)
            # Eroded interior stays away from the background border, so texture also matches.
            self.assertAlmostEqual(desc_a.texture.sobel_mean, desc_b.texture.sobel_mean, places=5)
            self.assertAlmostEqual(desc_a.texture.laplacian_mean, desc_b.texture.laplacian_mean, places=5)

    def test_background_independence_with_default_gaussian_and_derivative_config(self) -> None:
        bbox = (80, 60, 120, 120)
        mask = np.zeros((120, 120), dtype=np.uint8)
        cv2.circle(mask, (60, 60), 42, 255, -1)

        def _draw_textured_object(canvas: np.ndarray) -> None:
            cv2.circle(canvas, (140, 120), 42, (40, 175, 60), -1)
            for delta in range(-24, 25, 8):
                cv2.line(canvas, (140 + delta, 96), (140 + delta, 144), (20, 100, 30), 2)

        img_light = np.full((240, 300, 3), (245, 245, 245), dtype=np.uint8)
        _draw_textured_object(img_light)

        img_dark = np.full((240, 300, 3), (10, 10, 220), dtype=np.uint8)
        _draw_textured_object(img_dark)

        with tempfile.TemporaryDirectory() as tmpdir:
            p_light = Path(tmpdir) / "default_light.png"
            p_dark = Path(tmpdir) / "default_dark.png"
            self.assertTrue(cv2.imwrite(str(p_light), img_light))
            self.assertTrue(cv2.imwrite(str(p_dark), img_dark))

            # Actual default ScaleConfig (gaussian_kernel_size=5) and FeatureConfig (erode=2, sobel=3).
            default_scale = ScaleConfig()
            default_feat = FeatureConfig()
            ctx_light = prepare_image_context(p_light, default_scale)
            ctx_dark = prepare_image_context(p_dark, default_scale)

            desc_light = extract_region_descriptor(ctx_light, bbox, mask, default_feat)
            desc_dark = extract_region_descriptor(ctx_dark, bbox, mask, default_feat)

            self.assertTrue(np.array_equal(desc_light.color.hsv_hist, desc_dark.color.hsv_hist))
            self.assertEqual(desc_light.color.mean_lab_norm, desc_dark.color.mean_lab_norm)
            self.assertEqual(desc_light.shape, desc_dark.shape)
            self.assertTrue(desc_light.texture.valid)
            self.assertEqual(desc_light.texture, desc_dark.texture)

            # Even with larger Gaussian (7) + Sobel (5), automatic kernel-aware erosion
            # still isolates interior texture from background changes.
            large_scale = ScaleConfig(gaussian_kernel_size=7)
            large_feat = FeatureConfig(texture_erode_px=2, sobel_ksize=5)
            d_large_a = extract_region_descriptor(
                prepare_image_context(p_light, large_scale), bbox, mask, large_feat
            )
            d_large_b = extract_region_descriptor(
                prepare_image_context(p_dark, large_scale), bbox, mask, large_feat
            )
            self.assertTrue(d_large_a.texture.valid)
            self.assertEqual(d_large_a.texture, d_large_b.texture)

    def test_distinct_colors_shapes_textures_and_rotation_invariant_aspect_ratio(self) -> None:
        img = np.full((320, 460, 3), (235, 235, 235), dtype=np.uint8)
        # 1) Smooth blue circle
        cv2.circle(img, (80, 90), 40, (220, 70, 20), -1)
        # 2) Textured green circle (interior grid lines)
        cv2.circle(img, (210, 90), 40, (40, 180, 50), -1)
        for offset in range(-28, 29, 8):
            cv2.line(img, (210 + offset, 60), (210 + offset, 120), (20, 110, 25), 2)
            cv2.line(img, (180, 90 + offset), (240, 90 + offset), (20, 110, 25), 2)
        # 3) Horizontal elongated rectangle (120 x 40 -> aspect ~ 0.333)
        cv2.rectangle(img, (30, 210), (150, 250), (30, 140, 230), -1)
        # 4) Rotated elongated rectangle (120 x 40 at 37 deg -> aspect ~ 0.333)
        rot_pts = cv2.boxPoints(((310, 230), (120, 40), 37.0)).astype(np.int32)
        cv2.fillPoly(img, [rot_pts], (30, 140, 230))
        # 5) Low-saturation gray circle
        cv2.circle(img, (370, 90), 35, (110, 110, 110), -1)

        with tempfile.TemporaryDirectory() as tmpdir:
            _, ctx = _prepare_ctx_from_array(tmpdir, "features.png", img)
            cfg = FeatureConfig()

            m_c1 = np.zeros((90, 90), dtype=np.uint8)
            cv2.circle(m_c1, (45, 45), 40, 255, -1)
            d_smooth = extract_region_descriptor(ctx, (35, 45, 90, 90), m_c1, cfg)

            m_c2 = np.zeros((90, 90), dtype=np.uint8)
            cv2.circle(m_c2, (45, 45), 40, 255, -1)
            d_tex = extract_region_descriptor(ctx, (165, 45, 90, 90), m_c2, cfg)

            m_r1 = np.zeros((60, 140), dtype=np.uint8)
            cv2.rectangle(m_r1, (10, 10), (130, 50), 255, -1)
            d_rect = extract_region_descriptor(ctx, (20, 200, 140, 60), m_r1, cfg)

            m_r2 = np.zeros((140, 140), dtype=np.uint8)
            local_rot = cv2.boxPoints(((70, 70), (120, 40), 37.0)).astype(np.int32)
            cv2.fillPoly(m_r2, [local_rot], 255)
            d_rot = extract_region_descriptor(ctx, (240, 160, 140, 140), m_r2, cfg)

            m_gray = np.zeros((80, 80), dtype=np.uint8)
            cv2.circle(m_gray, (40, 40), 35, 255, -1)
            d_gray = extract_region_descriptor(ctx, (330, 50, 80, 80), m_gray, cfg)

            # Distinct colour histograms
            bhatt = cv2.compareHist(
                d_smooth.color.hsv_hist, d_tex.color.hsv_hist, cv2.HISTCMP_BHATTACHARYYA
            )
            self.assertGreater(bhatt, 0.5)
            self.assertTrue(d_gray.color.low_saturation)
            self.assertFalse(d_smooth.color.low_saturation)

            # Distinct textures
            self.assertGreater(d_tex.texture.sobel_mean, d_smooth.texture.sobel_mean + 0.01)
            self.assertGreater(d_tex.texture.laplacian_mean, d_smooth.texture.laplacian_mean + 0.01)

            # Distinct shapes & rotation-independent aspect ratio
            self.assertGreater(d_smooth.shape.circularity, 0.85)
            self.assertLess(d_rect.shape.aspect_ratio, 0.45)
            self.assertAlmostEqual(d_rect.shape.aspect_ratio, d_rot.shape.aspect_ratio, places=1)

    def test_degenerate_masks_insufficient_interior_and_invalid_references(self) -> None:
        img = np.full((200, 240, 3), (230, 230, 230), dtype=np.uint8)
        cv2.rectangle(img, (40, 40), (90, 90), (200, 60, 30), -1)

        with tempfile.TemporaryDirectory() as tmpdir:
            _, ctx = _prepare_ctx_from_array(tmpdir, "edge.png", img)
            cfg = FeatureConfig(texture_erode_px=2)

            # 1) Empty mask -> invalid descriptor, finite zeros, no NaN/ZeroDivisionError
            empty_mask = np.zeros((40, 40), dtype=np.uint8)
            d_empty = extract_region_descriptor(ctx, (40, 40, 40, 40), empty_mask, cfg)
            self.assertFalse(d_empty.valid)
            self.assertIsNotNone(d_empty.invalid_reason)
            self.assertFalse(math.isnan(d_empty.shape.circularity))

            # 2) Degenerate 2-point contour -> invalid shape, no NaN
            single_px = np.zeros((20, 20), dtype=np.uint8)
            single_px[10, 10:15] = 255
            degen_cnt = np.array([[[10, 10]], [[14, 10]]], dtype=np.int32)
            d_degen = extract_region_descriptor(
                ctx, (40, 40, 20, 20), single_px, cfg, contour=degen_cnt
            )
            self.assertFalse(d_degen.shape.valid)
            self.assertFalse(d_degen.valid)

            # 3) Thin strip (3px high) -> valid colour & shape, insufficient interior pixels for texture
            thin_mask = np.zeros((20, 50), dtype=np.uint8)
            thin_mask[8:11, 5:45] = 255
            d_thin = extract_region_descriptor(ctx, (40, 40, 50, 20), thin_mask, cfg)
            self.assertTrue(d_thin.color.valid)
            self.assertTrue(d_thin.shape.valid)
            self.assertFalse(d_thin.texture.valid)
            self.assertEqual(d_thin.texture.interior_pixels, 0)
            self.assertIn("Insufficient interior pixels", d_thin.texture.invalid_reason or "")

            # 4) Invalid reference: empty foreground
            empty_ref = ReferenceForeground(
                label="EmptyRef",
                roi_working=(40, 40, 40, 40),
                mask=empty_mask,
                area_px=0,
                method="test",
            )
            with self.assertRaises(ReferenceDescriptorError):
                extract_reference_descriptor(ctx, empty_ref, cfg)

            # 5) Invalid reference: multiple separate objects inside ROI
            multi_mask = np.zeros((80, 80), dtype=np.uint8)
            cv2.circle(multi_mask, (20, 40), 12, 255, -1)
            cv2.circle(multi_mask, (60, 40), 12, 255, -1)
            multi_ref = ReferenceForeground(
                label="MultiRef",
                roi_working=(20, 20, 80, 80),
                mask=multi_mask,
                area_px=int(np.count_nonzero(multi_mask)),
                method="test",
            )
            with self.assertRaises(ReferenceDescriptorError) as exc_ctx:
                extract_reference_descriptor(ctx, multi_ref, cfg)
            self.assertIn("multiple separate objects", str(exc_ctx.exception).lower())

    def test_references_and_candidates_use_same_pipeline_and_cli_summary(self) -> None:
        img = np.full((300, 400, 3), (235, 235, 235), dtype=np.uint8)
        cv2.circle(img, (100, 150), 40, (210, 70, 20), -1)
        cv2.circle(img, (290, 150), 40, (30, 175, 45), -1)

        with tempfile.TemporaryDirectory() as tmpdir:
            path, ctx = _prepare_ctx_from_array(tmpdir, "pipeline.png", img)
            scale_cfg = ScaleConfig(max_working_dim=512, gaussian_kernel_size=1, min_roi_size=16)
            refs = select_references(
                ctx,
                ("BlueBall", "GreenBall"),
                scale_cfg,
                roi1=(50, 100, 100, 100),
                roi2=(240, 100, 100, 100),
            )
            seg_raw = search_candidates(ctx, refs, MaskConfig(), FeatureConfig())
            seg = split_merged_candidates(ctx, seg_raw, MaskConfig())

            ref_desc = extract_reference_descriptor(ctx, seg.reference_masks[0], FeatureConfig())
            cand_desc = extract_candidate_descriptor(ctx, seg.candidates[0], FeatureConfig())

            self.assertAlmostEqual(
                float(cv2.compareHist(ref_desc.color.hsv_hist, cand_desc.color.hsv_hist, cv2.HISTCMP_BHATTACHARYYA)),
                0.0,
                places=3,
            )
            self.assertAlmostEqual(ref_desc.shape.circularity, cand_desc.shape.circularity, places=2)

            proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "main.py"),
                    "--image",
                    str(path),
                    "--labels",
                    "BlueBall",
                    "GreenBall",
                    "--roi1",
                    "50",
                    "100",
                    "100",
                    "100",
                    "--roi2",
                    "240",
                    "100",
                    "100",
                    "100",
                    "--output-dir",
                    str(Path(tmpdir) / "out"),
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
            self.assertEqual(results["total_detections"], 2)
            self.assertEqual(results["counts"], {"BlueBall": 1, "GreenBall": 1})


if __name__ == "__main__":
    unittest.main()
