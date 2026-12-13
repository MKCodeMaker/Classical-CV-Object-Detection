"""Step 7 synthetic regression suite and IoU evaluation tests."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scripts.evaluate_benchmark import (
    compute_iou,
    evaluate_predictions_against_ground_truth,
)
from src.config import FeatureConfig, MaskConfig, ScaleConfig, ScoringConfig
from src.features import extract_reference_descriptor
from src.image_io import ROISelectionError, prepare_image_context, select_references
from src.matching import UNKNOWN_LABEL, match_candidates
from src.segmentation import search_candidates, split_merged_candidates


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _run_pipeline(
    tmpdir: str,
    filename: str,
    img: np.ndarray,
    labels: tuple[str, str],
    roi1: tuple[int, int, int, int],
    roi2: tuple[int, int, int, int],
):
    path = Path(tmpdir) / filename
    assert cv2.imwrite(str(path), img)
    scale_cfg = ScaleConfig(max_working_dim=512, min_roi_size=16)
    mask_cfg = MaskConfig()
    feat_cfg = FeatureConfig()
    score_cfg = ScoringConfig()
    ctx = prepare_image_context(path, scale_cfg)
    refs = select_references(ctx, labels, scale_cfg, roi1=roi1, roi2=roi2)
    raw_seg = search_candidates(ctx, refs, mask_cfg, feat_cfg)
    seg = split_merged_candidates(ctx, raw_seg, mask_cfg)
    ref_descs = [
        (rf.label, extract_reference_descriptor(ctx, rf, feat_cfg, region_id=f"ref_{i}"))
        for i, rf in enumerate(seg.reference_masks, start=1)
    ]
    match_res = match_candidates(ctx, seg, ref_descs, feat_cfg, score_cfg)
    return path, seg, match_res


class TestStepSevenRegressionSuite(unittest.TestCase):
    """Synthetic regression checks covering lighting, touching, noise, blank, ROIs, Unknown."""

    def test_uneven_illumination_vignette_triggers_spatial_bg_lab(self) -> None:
        # Radial vignette background: dark borders (L ~ 95) and bright center (L ~ 205),
        # causing global border_lab to merge objects unless spatial_bg_lab triggers.
        h, w = 360, 480
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dist_center = np.hypot((xx - w / 2.0) / (w / 2.0), (yy - h / 2.0) / (h / 2.0))
        bg_val = np.clip(210.0 - 95.0 * (dist_center**1.5), 75, 220).astype(np.uint8)
        img = np.stack([bg_val, bg_val, bg_val], axis=2)

        # Distinct non-fruit objects: purple rectangles & bright yellow-green circles.
        cv2.rectangle(img, (90, 80), (160, 150), (190, 40, 180), -1)
        cv2.rectangle(img, (290, 80), (360, 150), (190, 40, 180), -1)
        cv2.circle(img, (150, 250), 40, (40, 210, 140), -1)
        cv2.circle(img, (320, 250), 40, (40, 210, 140), -1)

        with tempfile.TemporaryDirectory() as tmpdir:
            _, seg, match_res = _run_pipeline(
                tmpdir,
                "vignette.png",
                img,
                ("PurpleSquare", "LimeCircle"),
                roi1=(75, 65, 100, 100),
                roi2=(100, 200, 100, 100),
            )
            self.assertEqual(seg.search_path, "spatial_bg_lab")
            self.assertTrue(seg.reliable)
            self.assertEqual(match_res.counts, {"PurpleSquare": 2, "LimeCircle": 2})
            self.assertEqual(match_res.unknown_count, 0)

    def test_preserves_reliable_backproj_when_spatial_bg_fails_validation(self) -> None:
        # Incoherent border with interior L spread > threshold and a low-saturation
        # object so backproj_fallback runs and succeeds while spatial_bg_lab fails.
        h, w = 320, 420
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        bg = np.clip(195.0 - 45.0 * (yy / h), 140, 200).astype(np.uint8)
        img = np.stack([bg, bg, bg], axis=2)
        for x in range(0, w, 14):
            c = (20, 20, 20) if (x // 14) % 2 == 0 else (240, 240, 240)
            img[:20, x : x + 14] = c
            img[-20:, x : x + 14] = c
        # Vivid blue object + pale green low-saturation object (mean_S < 0.20, distinct hue)
        cv2.circle(img, (110, 160), 38, (220, 60, 20), -1)
        cv2.circle(img, (310, 160), 38, (105, 130, 105), -1)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "preserve_fb.png"
            self.assertTrue(cv2.imwrite(str(path), img))
            cfg = ScaleConfig(max_working_dim=512, min_roi_size=16)
            ctx = prepare_image_context(path, cfg)
            refs = select_references(
                ctx,
                ("Vivid", "LowSat"),
                cfg,
                roi1=(65, 115, 90, 90),
                roi2=(265, 115, 90, 90),
            )
            empty_mask = np.zeros((ctx.work_height, ctx.work_width), dtype=np.uint8)
            with patch(
                "src.segmentation._run_spatial_bg_lab",
                return_value=(empty_mask, (), (), {"occupancy_ratio": 0.0}, False, ("spatial failed",)),
            ) as mock_sp:
                res = search_candidates(ctx, refs, MaskConfig(backproj_threshold=20), FeatureConfig())
                mock_sp.assert_called_once()

            self.assertEqual(res.search_path, "backproj_fallback")
            self.assertTrue(res.reliable)
            self.assertEqual(len(res.candidates), 2)
            self.assertTrue(
                any("Retained reliable backproj_fallback" in w for w in res.warnings),
                msg=f"Missing retention warning in {res.warnings}",
            )

    def test_separated_non_fruit_touching_noisy_unknown_and_invalid_rois(self) -> None:
        # Non-fruit purple pentagons vs cyan triangles (with 2 touching circles/triangles + noise + unknown)
        img = np.full((380, 520, 3), (232, 232, 232), dtype=np.uint8)
        # 2 separated purple diamonds
        for cx, cy in ((80, 90), (200, 90)):
            pts = np.array([[cx, cy - 38], [cx + 38, cy], [cx, cy + 38], [cx - 38, cy]], np.int32)
            cv2.fillPoly(img, [pts], (185, 50, 165))
        # 2 touching teal circles + 1 isolated teal circle
        cv2.circle(img, (110, 260), 36, (180, 175, 30), -1)
        cv2.circle(img, (168, 260), 36, (180, 175, 30), -1)
        cv2.circle(img, (330, 260), 36, (180, 175, 30), -1)
        # 1 unrelated bright orange thin bar -> Unknown
        cv2.rectangle(img, (350, 75), (470, 105), (20, 130, 240), -1)
        # Speckle noise
        for nx, ny in ((30, 30), (490, 350), (260, 180)):
            img[ny : ny + 3, nx : nx + 3] = (15, 15, 15)

        with tempfile.TemporaryDirectory() as tmpdir:
            path, seg, match_res = _run_pipeline(
                tmpdir,
                "regression_combo.png",
                img,
                ("PurpleDiamond", "TealDisk"),
                roi1=(35, 45, 90, 90),
                roi2=(285, 215, 90, 90),
            )
            self.assertEqual(match_res.counts, {"PurpleDiamond": 2, "TealDisk": 3})
            self.assertEqual(match_res.unknown_count, 1)

            # Invalid ROI check (out-of-bounds)
            ctx = prepare_image_context(path, ScaleConfig())
            with self.assertRaises(ROISelectionError):
                select_references(
                    ctx,
                    ("PurpleDiamond", "TealDisk"),
                    ScaleConfig(),
                    roi1=(500, 350, 60, 60),
                    roi2=(285, 215, 90, 90),
                )

            # Blank scene CLI rejection
            blank_path = Path(tmpdir) / "blank.png"
            cv2.imwrite(str(blank_path), np.full((240, 320, 3), 220, dtype=np.uint8))
            proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "main.py"),
                    "--image",
                    str(blank_path),
                    "--labels",
                    "PurpleDiamond",
                    "TealDisk",
                    "--roi1",
                    "20",
                    "20",
                    "80",
                    "80",
                    "--roi2",
                    "160",
                    "20",
                    "80",
                    "80",
                    "--output-dir",
                    str(Path(tmpdir) / "blank_out"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)


class TestGroundTruthIoUMatching(unittest.TestCase):
    """Verify deterministic one-to-one IoU evaluation logic."""

    def test_one_to_one_greedy_iou_matching(self) -> None:
        self.assertAlmostEqual(compute_iou([0, 0, 100, 100], [0, 0, 100, 100]), 1.0)
        self.assertEqual(compute_iou([0, 0, 50, 50], [100, 100, 50, 50]), 0.0)

        preds = [
            {"id": 1, "label": "Bowl", "bbox": [10, 10, 100, 100]},
            {"id": 2, "label": "Bowl", "bbox": [12, 12, 100, 100]},  # duplicate FP
            {"id": 3, "label": "Container", "bbox": [200, 200, 80, 80]},  # wrong label
            {"id": 4, "label": UNKNOWN_LABEL, "bbox": [350, 350, 40, 40]},  # FP unknown
        ]
        gt = [
            {"label": "Bowl", "bbox": [10, 10, 100, 100]},
            {"label": "Bowl", "bbox": [200, 200, 80, 80]},
            {"label": "Container", "bbox": [400, 100, 90, 90]},  # missed FN
        ]
        res = evaluate_predictions_against_ground_truth(
            preds, gt, ["Bowl", "Container"], iou_threshold=0.50
        )
        self.assertEqual(res["localization"]["tp"], 2)
        self.assertEqual(res["localization"]["fp"], 2)
        self.assertEqual(res["localization"]["fn"], 1)
        self.assertEqual(res["classification_among_matched"]["correct"], 1)
        self.assertEqual(res["classification_among_matched"]["wrong_labels"], 1)
        # Demonstrates why count_errors == 0 alone cannot prove instance correctness.
        self.assertEqual(res["count_errors"], {"Bowl": 0, "Container": 0})


if __name__ == "__main__":
    unittest.main()
