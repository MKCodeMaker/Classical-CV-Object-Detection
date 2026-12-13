"""Unit and end-to-end integration tests for Step 6 matching and visualization."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from src.config import FeatureConfig, MaskConfig, PipelineConfig, ScaleConfig, ScoringConfig
from src.features import (
    ColorFeatures,
    RegionDescriptor,
    ShapeFeatures,
    TextureFeatures,
    extract_reference_descriptor,
)
from src.image_io import prepare_image_context, select_references
from src.matching import (
    UNKNOWN_LABEL,
    _score_candidate_against_references,
    match_candidates,
    reconcile_candidates,
)
from src.segmentation import (
    CandidateRegion,
    SegmentationError,
    render_segmentation_debug,
    search_candidates,
    split_merged_candidates,
)
from src.visualization import VisualizationError, export_results


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_synthetic_descriptor(
    hue_idx: int,
    circularity: float,
    aspect_ratio: float,
    sobel_mean: float,
    texture_valid: bool = True,
    region_id: str | int = "synthetic",
) -> RegionDescriptor:
    hist = np.zeros((24, 16), dtype=np.float32)
    hist[hue_idx, 12] = 1.0
    color = ColorFeatures(
        hsv_hist=hist,
        hue_bins=24,
        sat_bins=16,
        mean_saturation=0.8,
        mean_lab_norm=(0.6, 0.5, 0.5),
        low_saturation=False,
        valid=True,
    )
    shape = ShapeFeatures(
        contour_area_px=1000.0,
        mask_area_px=1000,
        perimeter_px=120.0,
        min_rect_short_px=30.0,
        min_rect_long_px=30.0 / aspect_ratio,
        circularity=circularity,
        aspect_ratio=aspect_ratio,
        solidity=0.98,
        valid=True,
    )
    texture = TextureFeatures(
        sobel_mean=sobel_mean if texture_valid else 0.0,
        sobel_std=0.01 if texture_valid else 0.0,
        laplacian_mean=sobel_mean * 0.5 if texture_valid else 0.0,
        interior_pixels=500 if texture_valid else 0,
        valid=texture_valid,
        invalid_reason=None if texture_valid else "Insufficient interior pixels.",
    )
    return RegionDescriptor(
        region_id=region_id,
        bbox_working=(0, 0, 40, 40),
        mask_area_px=1000,
        color=color,
        shape=shape,
        texture=texture,
        valid=True,
    )


class TestSimilarityMatchingAndReconciliation(unittest.TestCase):
    """Verify bounded scores, Unknown rejections, texture policy, and reconciliation."""

    def test_ambiguous_and_low_similarity_candidates_rejected_as_unknown(self) -> None:
        ref1 = _make_synthetic_descriptor(hue_idx=2, circularity=0.95, aspect_ratio=0.95, sobel_mean=0.05)
        ref2 = _make_synthetic_descriptor(hue_idx=15, circularity=0.60, aspect_ratio=0.40, sobel_mean=0.20)
        scoring = ScoringConfig()

        # Low-match candidate: completely different hue + shape -> below threshold 0.65.
        low_cand = _make_synthetic_descriptor(hue_idx=9, circularity=0.25, aspect_ratio=0.20, sobel_mean=0.35)
        lbl_low, scores_low, _, reason_low, _ = _score_candidate_against_references(
            low_cand, "CatA", ref1, "CatB", ref2, scoring
        )
        self.assertEqual(lbl_low, UNKNOWN_LABEL)
        self.assertIn("threshold", reason_low.lower())
        for val in scores_low.values():
            self.assertTrue(math.isfinite(val))
            self.assertGreaterEqual(val, 0.0)
            self.assertLessEqual(val, 1.0)

        # Ambiguous candidate: two visually close references (e.g. overlapping hue bins)
        # yield top score >= 0.65 but margin < 0.08 -> rejected on margin.
        h1 = np.zeros((24, 16), dtype=np.float32)
        h1[2, 12] = 0.85
        h1[3, 12] = 0.15
        h2 = np.zeros((24, 16), dtype=np.float32)
        h2[2, 12] = 0.75
        h2[4, 12] = 0.25
        h_cand = np.zeros((24, 16), dtype=np.float32)
        h_cand[2, 12] = 0.80
        h_cand[3, 12] = 0.10
        h_cand[4, 12] = 0.10

        ref_a = RegionDescriptor(
            region_id="ref_a",
            bbox_working=(0, 0, 40, 40),
            mask_area_px=1000,
            color=ColorFeatures(h1, 24, 16, 0.8, (0.6, 0.5, 0.5), False, True),
            shape=ShapeFeatures(1000.0, 1000, 120.0, 30.0, 32.0, 0.92, 0.93, 0.98, True),
            texture=TextureFeatures(0.05, 0.01, 0.025, 500, True),
            valid=True,
        )
        ref_b = RegionDescriptor(
            region_id="ref_b",
            bbox_working=(0, 0, 40, 40),
            mask_area_px=1000,
            color=ColorFeatures(h2, 24, 16, 0.8, (0.6, 0.5, 0.5), False, True),
            shape=ShapeFeatures(1000.0, 1000, 120.0, 30.0, 32.0, 0.90, 0.91, 0.98, True),
            texture=TextureFeatures(0.05, 0.01, 0.025, 500, True),
            valid=True,
        )
        ambig_cand = RegionDescriptor(
            region_id="ambig",
            bbox_working=(0, 0, 40, 40),
            mask_area_px=1000,
            color=ColorFeatures(h_cand, 24, 16, 0.8, (0.6, 0.5, 0.5), False, True),
            shape=ShapeFeatures(1000.0, 1000, 120.0, 30.0, 32.0, 0.91, 0.92, 0.98, True),
            texture=TextureFeatures(0.05, 0.01, 0.025, 500, True),
            valid=True,
        )
        lbl_amb, scores_amb, _, reason_amb, _ = _score_candidate_against_references(
            ambig_cand, "CatA", ref_a, "CatB", ref_b, scoring
        )
        self.assertEqual(lbl_amb, UNKNOWN_LABEL)
        self.assertGreaterEqual(max(scores_amb.values()), scoring.acceptance_threshold)
        self.assertIn("margin", reason_amb.lower())
        for val in scores_amb.values():
            self.assertTrue(math.isfinite(val))
            self.assertGreaterEqual(val, 0.0)
            self.assertLessEqual(val, 1.0)

    def test_unavailable_texture_renormalizes_color_and_shape_weights(self) -> None:
        ref1 = _make_synthetic_descriptor(hue_idx=2, circularity=0.95, aspect_ratio=0.95, sobel_mean=0.02)
        ref2 = _make_synthetic_descriptor(hue_idx=15, circularity=0.60, aspect_ratio=0.40, sobel_mean=0.20)
        cand_no_tex = _make_synthetic_descriptor(
            hue_idx=2,
            circularity=0.95,
            aspect_ratio=0.95,
            sobel_mean=0.0,
            texture_valid=False,
        )
        scoring = ScoringConfig()
        lbl, scores, comps, _, warns = _score_candidate_against_references(
            cand_no_tex, "CatA", ref1, "CatB", ref2, scoring
        )
        self.assertEqual(lbl, "CatA")
        self.assertAlmostEqual(scores["CatA"], 1.0, places=5)
        self.assertIsNone(comps["CatA"]["texture"])
        self.assertIsNone(comps["CatB"]["texture"])
        self.assertTrue(any("renormalized" in w.lower() for w in warns))

    def test_unavailable_texture_with_zero_color_shape_weights_returns_unknown(self) -> None:
        ref1 = _make_synthetic_descriptor(hue_idx=2, circularity=0.95, aspect_ratio=0.95, sobel_mean=0.02)
        ref2 = _make_synthetic_descriptor(hue_idx=15, circularity=0.60, aspect_ratio=0.40, sobel_mean=0.20)
        cand_no_tex = _make_synthetic_descriptor(
            hue_idx=2,
            circularity=0.95,
            aspect_ratio=0.95,
            sobel_mean=0.0,
            texture_valid=False,
        )
        texture_only = ScoringConfig(color_weight=0.0, shape_weight=0.0, texture_weight=1.0)
        lbl, scores, comps, reason, warns = _score_candidate_against_references(
            cand_no_tex, "CatA", ref1, "CatB", ref2, texture_only
        )
        self.assertEqual(lbl, UNKNOWN_LABEL)
        self.assertEqual(scores, {"CatA": 0.0, "CatB": 0.0})
        self.assertIsNone(comps["CatA"]["texture"])
        self.assertIsNone(comps["CatB"]["texture"])
        self.assertIn("zero", reason.lower())
        self.assertTrue(any("zero" in w.lower() for w in warns))

    def test_reconcile_suppresses_duplicates_but_preserves_disjoint_touching_masks(self) -> None:
        # Two disjoint half-masks whose bounding boxes touch/overlap slightly.
        m1 = np.zeros((40, 40), dtype=np.uint8)
        m1[:, :20] = 255
        m2 = np.zeros((40, 40), dtype=np.uint8)
        m2[:, 20:] = 255
        # Duplicate of m1.
        m1_dup = m1.copy()

        cnt = np.array([[[0, 0]], [[39, 0]], [[39, 39]], [[0, 39]]], dtype=np.int32)
        c1 = CandidateRegion(1, (10, 10, 40, 40), m1, cnt, int(np.count_nonzero(m1)), "border_lab")
        c2 = CandidateRegion(2, (10, 10, 40, 40), m2, cnt, int(np.count_nonzero(m2)), "border_lab")
        c3 = CandidateRegion(3, (10, 10, 40, 40), m1_dup, cnt, int(np.count_nonzero(m1_dup)), "backproj_fallback")

        kept, warns = reconcile_candidates([c1, c2, c3])
        self.assertEqual(len(kept), 2)
        self.assertEqual(len(warns), 1)


class TestEndToEndStepSixPipeline(unittest.TestCase):
    """Verify full headless CLI, non-fruit accuracy, original coordinates, and error handling."""

    def test_end_to_end_non_fruit_fixture_and_touching_objects(self) -> None:
        # 1200x900 image scaled to max_dim=600 (0.5x scale) to verify original coordinate mapping.
        img = np.full((900, 1200, 3), (235, 235, 235), dtype=np.uint8)
        # 4 BlueSquare objects (including 1 reference)
        blue_boxes = [(80, 90, 120, 120), (340, 90, 120, 120), (620, 90, 120, 120), (920, 90, 120, 120)]
        for bx, by, bw, bh in blue_boxes:
            cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (215, 75, 25), -1)

        # 3 GreenCircle objects (2 touching + 1 isolated reference)
        cv2.circle(img, (260, 620), 75, (35, 180, 45), -1)
        cv2.circle(img, (380, 620), 75, (35, 180, 45), -1)
        cv2.circle(img, (860, 620), 75, (35, 180, 45), -1)

        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "non_fruit_scene.png"
            out_dir = Path(tmpdir) / "demo_out"
            self.assertTrue(cv2.imwrite(str(img_path), img))
            before_sha = hashlib.sha256(img_path.read_bytes()).hexdigest()

            proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "main.py"),
                    "--image",
                    str(img_path),
                    "--labels",
                    "BlueSquare",
                    "GreenCircle",
                    "--roi1",
                    "60",
                    "70",
                    "160",
                    "160",
                    "--roi2",
                    "760",
                    "520",
                    "200",
                    "200",
                    "--max-dim",
                    "600",
                    "--output-dir",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(before_sha, hashlib.sha256(img_path.read_bytes()).hexdigest())

            summary = json.loads(proc.stdout)
            self.assertEqual(summary["counts"], {"BlueSquare": 4, "GreenCircle": 3})
            self.assertEqual(summary["unknown_count"], 0)
            self.assertEqual(summary["total_detections"], 7)

            annotated_path = out_dir / "annotated.png"
            results_path = out_dir / "results.json"
            self.assertTrue(annotated_path.is_file())
            self.assertTrue(results_path.is_file())

            annotated_img = cv2.imread(str(annotated_path), cv2.IMREAD_COLOR)
            self.assertIsNotNone(annotated_img)
            self.assertEqual(annotated_img.shape, (900, 1200, 3))

            results = json.loads(results_path.read_text(encoding="utf-8"))
            self.assertEqual(results["input_filename"], "non_fruit_scene.png")
            self.assertEqual(results["original_size"], [1200, 900])
            self.assertEqual(results["working_size"], [600, 450])
            self.assertEqual(results["total_detections"], len(results["detections"]))
            self.assertEqual(
                sum(results["counts"].values()) + results["unknown_count"],
                len(results["detections"]),
            )
            ids = [d["id"] for d in results["detections"]]
            self.assertEqual(len(ids), len(set(ids)))

            for det in results["detections"]:
                x, y, w, h = det["bbox"]
                self.assertGreaterEqual(x, 0)
                self.assertGreaterEqual(y, 0)
                self.assertLessEqual(x + w, 1200)
                self.assertLessEqual(y + h, 900)
                for score in det["scores"].values():
                    self.assertTrue(math.isfinite(score))
                    self.assertGreaterEqual(score, 0.0)
                    self.assertLessEqual(score, 1.0)

            for key in (
                "image_io_ms",
                "roi_selection_ms",
                "algorithm_ms",
                "annotated_image_export_ms",
            ):
                self.assertIn(key, results["timing_ms"])
                self.assertGreaterEqual(results["timing_ms"][key], 0.0)
            self.assertNotIn("results_json_write_ms", results["timing_ms"])
            self.assertNotIn("end_to_end_ms", results["timing_ms"])

            for key in (
                "image_io_ms",
                "roi_selection_ms",
                "algorithm_ms",
                "annotated_image_export_ms",
                "results_json_write_ms",
                "end_to_end_ms",
            ):
                self.assertIn(key, summary["timing_ms"])
                self.assertGreaterEqual(summary["timing_ms"][key], 0.0)
            self.assertGreaterEqual(
                summary["timing_ms"]["end_to_end_ms"],
                summary["timing_ms"]["algorithm_ms"],
            )

    def test_refuses_to_overwrite_source_image_for_outputs_or_debug_artifacts(self) -> None:
        img = np.full((300, 400, 3), (235, 235, 235), dtype=np.uint8)
        cv2.rectangle(img, (40, 100), (140, 200), (215, 75, 25), -1)
        cv2.circle(img, (290, 150), 50, (35, 180, 45), -1)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            # Case 1: source image is named annotated.png inside --output-dir.
            ann_src = out_dir / "annotated.png"
            self.assertTrue(cv2.imwrite(str(ann_src), img))
            ann_sha_before = hashlib.sha256(ann_src.read_bytes()).hexdigest()

            proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "main.py"),
                    "--image",
                    str(ann_src),
                    "--labels",
                    "BlueBox",
                    "GreenCircle",
                    "--roi1",
                    "25",
                    "85",
                    "130",
                    "130",
                    "--roi2",
                    "230",
                    "90",
                    "120",
                    "120",
                    "--output-dir",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("overwrite", proc.stderr.lower())
            self.assertEqual(ann_sha_before, hashlib.sha256(ann_src.read_bytes()).hexdigest())

            # Case 2: source image is named debug_foreground_mask.png inside debug output dir.
            dbg_src = out_dir / "debug_foreground_mask.png"
            self.assertTrue(cv2.imwrite(str(dbg_src), img))
            dbg_sha_before = hashlib.sha256(dbg_src.read_bytes()).hexdigest()

            ctx = prepare_image_context(dbg_src, ScaleConfig())
            refs = select_references(
                ctx,
                ("BlueBox", "GreenCircle"),
                ScaleConfig(),
                roi1=(25, 85, 130, 130),
                roi2=(230, 90, 120, 120),
            )
            seg = search_candidates(ctx, refs, MaskConfig(), FeatureConfig())
            with self.assertRaises(SegmentationError) as exc_ctx:
                render_segmentation_debug(ctx, seg, out_dir)
            self.assertIn("overwrite", str(exc_ctx.exception).lower())
            self.assertEqual(dbg_sha_before, hashlib.sha256(dbg_src.read_bytes()).hexdigest())

    def test_unknown_item_in_real_pipeline_and_blank_or_output_error_handling(self) -> None:
        # Scene with BlueSquare, GreenCircle, and an unrelated thin dark cross/star item -> Unknown.
        img = np.full((360, 520, 3), (235, 235, 235), dtype=np.uint8)
        cv2.rectangle(img, (40, 120), (140, 220), (215, 75, 25), -1)
        cv2.circle(img, (260, 170), 50, (35, 180, 45), -1)
        # Third distinct category (bright yellow thin elongated bar)
        cv2.rectangle(img, (370, 155), (490, 185), (20, 220, 230), -1)

        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "with_unknown.png"
            out_dir = Path(tmpdir) / "out_unknown"
            self.assertTrue(cv2.imwrite(str(img_path), img))

            proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "main.py"),
                    "--image",
                    str(img_path),
                    "--labels",
                    "BlueSquare",
                    "GreenCircle",
                    "--roi1",
                    "25",
                    "105",
                    "130",
                    "130",
                    "--roi2",
                    "200",
                    "110",
                    "120",
                    "120",
                    "--output-dir",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(results["counts"], {"BlueSquare": 1, "GreenCircle": 1})
            self.assertEqual(results["unknown_count"], 1)
            self.assertEqual(results["total_detections"], 3)

            # Output path error: passing an existing regular file as --output-dir fails non-zero.
            bad_out = Path(tmpdir) / "not_a_dir.txt"
            bad_out.write_text("file", encoding="utf-8")
            proc_bad_out = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "main.py"),
                    "--image",
                    str(img_path),
                    "--labels",
                    "BlueSquare",
                    "GreenCircle",
                    "--roi1",
                    "25",
                    "105",
                    "130",
                    "130",
                    "--roi2",
                    "200",
                    "110",
                    "120",
                    "120",
                    "--output-dir",
                    str(bad_out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_bad_out.returncode, 0)
            self.assertIn("output", proc_bad_out.stderr.lower())

            # Blank image must exit non-zero and must NOT report successful classification.
            blank_path = Path(tmpdir) / "blank.png"
            self.assertTrue(
                cv2.imwrite(str(blank_path), np.full((300, 400, 3), (220, 220, 220), dtype=np.uint8))
            )
            proc_blank = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "main.py"),
                    "--image",
                    str(blank_path),
                    "--labels",
                    "BlueSquare",
                    "GreenCircle",
                    "--roi1",
                    "25",
                    "105",
                    "100",
                    "100",
                    "--roi2",
                    "200",
                    "105",
                    "100",
                    "100",
                    "--output-dir",
                    str(Path(tmpdir) / "blank_out"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_blank.returncode, 0)
            self.assertFalse((Path(tmpdir) / "blank_out" / "results.json").exists())


if __name__ == "__main__":
    unittest.main()
