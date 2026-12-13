"""Unit tests for runtime dependencies, configuration validation, and Step 1 CLI."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
import unittest

import cv2
import numpy as np

from src.config import (
    ConfigError,
    FeatureConfig,
    MaskConfig,
    PipelineConfig,
    ScaleConfig,
    ScoringConfig,
    normalize_weights,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestEnvironmentDependencies(unittest.TestCase):
    """Verify required runtime libraries are importable."""

    def test_opencv_and_numpy_available(self) -> None:
        self.assertTrue(hasattr(cv2, "__version__"))
        self.assertTrue(hasattr(cv2, "selectROI"))
        self.assertTrue(hasattr(np, "__version__"))


class TestScaleConfig(unittest.TestCase):
    """Validate ScaleConfig bounds and type checking."""

    def test_defaults_valid(self) -> None:
        cfg = ScaleConfig()
        self.assertEqual(cfg.max_working_dim, 1024)
        self.assertEqual(cfg.gaussian_kernel_size, 5)
        self.assertEqual(cfg.gaussian_sigma, 0.0)
        self.assertEqual(cfg.min_roi_size, 16)

    def test_invalid_values_raise(self) -> None:
        invalid_cases = [
            {"max_working_dim": 0},
            {"max_working_dim": 32},
            {"max_working_dim": True},
            {"gaussian_kernel_size": 0},
            {"gaussian_kernel_size": 4},
            {"gaussian_sigma": -0.5},
            {"gaussian_sigma": math.nan},
            {"min_roi_size": 2},
            {"max_working_dim": 64, "min_roi_size": 128},
        ]
        for kwargs in invalid_cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ConfigError):
                    ScaleConfig(**kwargs)


class TestMaskConfig(unittest.TestCase):
    """Validate MaskConfig thresholds and ratios."""

    def test_invalid_values_raise(self) -> None:
        invalid_cases = [
            {"border_fraction": 0.0},
            {"border_fraction": 0.25},
            {"border_fraction": math.inf},
            {"border_min_pixels": 0},
            {"border_max_mad": -1.0},
            {"bg_lab_distance_threshold": 0.0},
            {"morph_kernel_fraction": 0.0},
            {"morph_kernel_fraction": 0.1},
            {"open_iterations": -1},
            {"close_iterations": -1},
            {"min_area_ratio": 0.0},
            {"min_area_ratio": 0.6, "max_area_ratio": 0.5},
            {"max_area_ratio": 1.2},
            {"backproj_threshold": -1},
            {"backproj_threshold": 256},
            {"watershed_area_factor": 1.0},
            {"watershed_solidity_threshold": 0.0},
            {"watershed_peak_ratio": 0.05},
            {"watershed_min_peak_distance_ratio": 0.1},
            {"watershed_neck_valley_ratio": 1.0},
            {"watershed_min_child_area_ratio": 0.5},
            {"watershed_min_coverage_ratio": 0.4},
        ]
        for kwargs in invalid_cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ConfigError):
                    MaskConfig(**kwargs)


class TestFeatureConfig(unittest.TestCase):
    """Validate FeatureConfig histogram and derivative bounds."""

    def test_invalid_values_raise(self) -> None:
        invalid_cases = [
            {"hue_bins": 0},
            {"hue_bins": 181},
            {"sat_bins": 0},
            {"sat_bins": 257},
            {"texture_erode_px": -1},
            {"sobel_ksize": 2},
            {"sobel_ksize": 9},
        ]
        for kwargs in invalid_cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ConfigError):
                    FeatureConfig(**kwargs)


class TestScoringConfig(unittest.TestCase):
    """Validate ScoringConfig weights, thresholds, and normalization."""

    def test_defaults_sum_to_one(self) -> None:
        cfg = ScoringConfig()
        total = cfg.color_weight + cfg.shape_weight + cfg.texture_weight
        self.assertAlmostEqual(total, 1.0, places=6)

    def test_normalize_weights(self) -> None:
        c, s, t = normalize_weights(6.0, 2.5, 1.5)
        self.assertAlmostEqual(c, 0.60, places=6)
        self.assertAlmostEqual(s, 0.25, places=6)
        self.assertAlmostEqual(t, 0.15, places=6)
        self.assertAlmostEqual(c + s + t, 1.0, places=6)

    def test_normalize_weights_rejects_invalid(self) -> None:
        with self.assertRaises(ConfigError):
            normalize_weights(-0.1, 0.6, 0.5)
        with self.assertRaises(ConfigError):
            normalize_weights(0.0, 0.0, 0.0)
        with self.assertRaises(ConfigError):
            normalize_weights(math.nan, 0.5, 0.5)

    def test_normalize_weights_handles_overflow_and_underflow(self) -> None:
        c, s, t = normalize_weights(1e308, 1e308, 1e308)
        self.assertTrue(all(math.isfinite(w) for w in (c, s, t)))
        self.assertAlmostEqual(c, 1.0 / 3.0, places=6)
        self.assertAlmostEqual(s, 1.0 / 3.0, places=6)
        self.assertAlmostEqual(t, 1.0 / 3.0, places=6)
        self.assertAlmostEqual(c + s + t, 1.0, places=6)

        c2, s2, t2 = normalize_weights(1e-308, 1e-308, 0.0)
        self.assertTrue(all(math.isfinite(w) for w in (c2, s2, t2)))
        self.assertAlmostEqual(c2, 0.5, places=6)
        self.assertAlmostEqual(s2, 0.5, places=6)
        self.assertEqual(t2, 0.0)

    def test_invalid_scoring_values_raise(self) -> None:
        invalid_cases = [
            {"color_weight": -0.1, "shape_weight": 0.6, "texture_weight": 0.5},
            {"color_weight": 0.0, "shape_weight": 0.0, "texture_weight": 0.0},
            {"color_weight": 0.5, "shape_weight": 0.5, "texture_weight": 0.5},
            {"color_weight": math.inf, "shape_weight": 0.25, "texture_weight": 0.15},
            {"acceptance_threshold": -0.01},
            {"acceptance_threshold": 1.01},
            {"ambiguity_margin": -0.01},
            {"ambiguity_margin": 1.01},
            {"weight_tolerance": 0.0},
        ]
        for kwargs in invalid_cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ConfigError):
                    ScoringConfig(**kwargs)


class TestPipelineConfig(unittest.TestCase):
    """Validate top-level PipelineConfig composition and serialization."""

    def test_to_dict_contains_expected_sections(self) -> None:
        cfg = PipelineConfig()
        data = cfg.to_dict()
        self.assertEqual(set(data.keys()), {"scale", "mask", "features", "scoring"})
        self.assertEqual(data["scoring"]["color_weight"], 0.60)

    def test_invalid_subconfig_type_raises(self) -> None:
        with self.assertRaises(ConfigError):
            PipelineConfig(scale="invalid")  # type: ignore[arg-type]


class TestCliValidation(unittest.TestCase):
    """Verify CLI --help and Step 2 argument/input validation."""

    def test_cli_help(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "main.py"), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        for flag in ("--image", "--labels", "--roi1", "--roi2", "--output-dir", "--max-dim"):
            self.assertIn(flag, proc.stdout)

    def test_cli_missing_image_fails_cleanly(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "main.py"),
                "--image",
                "data/nonexistent_sample.jpg",
                "--labels",
                "Apple",
                "Orange",
                "--roi1",
                "10",
                "10",
                "30",
                "30",
                "--roi2",
                "60",
                "10",
                "30",
                "30",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("not found", proc.stderr.lower())

    def test_cli_rejects_duplicate_labels(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "main.py"),
                "--image",
                "data/sample.jpg",
                "--labels",
                "Apple",
                "apple",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("distinct", proc.stderr.lower())

    def test_cli_rejects_reserved_unknown_label(self) -> None:
        for bad_label in ("Unknown", "unknown", " UNKNOWN "):
            with self.subTest(bad_label=bad_label):
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(PROJECT_ROOT / "main.py"),
                        "--image",
                        "data/sample.jpg",
                        "--labels",
                        bad_label,
                        "Orange",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 2)
                self.assertIn("reserved", proc.stderr.lower())

    def test_cli_rejects_incomplete_roi_arguments(self) -> None:
        single_roi_proc = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "main.py"),
                "--image",
                "data/sample.jpg",
                "--labels",
                "Apple",
                "Orange",
                "--roi1",
                "10",
                "10",
                "40",
                "40",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(single_roi_proc.returncode, 2)
        self.assertIn("both --roi1 and --roi2", single_roi_proc.stderr.lower())

        short_roi_proc = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "main.py"),
                "--image",
                "data/sample.jpg",
                "--labels",
                "Apple",
                "Orange",
                "--roi1",
                "10",
                "10",
                "40",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(short_roi_proc.returncode, 2)


if __name__ == "__main__":
    unittest.main()
