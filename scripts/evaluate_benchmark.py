"""Reproducible Step 7 ground-truth IoU evaluation and CPU-only benchmark."""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any, Sequence

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PipelineConfig, ScaleConfig
from src.features import extract_reference_descriptor
from src.image_io import prepare_image_context, select_references
from src.matching import UNKNOWN_LABEL, match_candidates
from src.segmentation import (
    search_candidates,
    split_merged_candidates,
    validate_classification_input,
)
from src.visualization import export_results


def compute_iou(box_a: Sequence[int], box_b: Sequence[int]) -> float:
    """Compute intersection-over-union for two (x, y, w, h) boxes."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0
    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)
    if ix1 >= ix2 or iy1 >= iy2:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    union = float(aw * ah + bw * bh - inter)
    return inter / union if union > 0.0 else 0.0


def evaluate_predictions_against_ground_truth(
    predictions: Sequence[dict[str, Any]],
    ground_truth: Sequence[dict[str, Any]],
    category_labels: Sequence[str],
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Perform deterministic greedy one-to-one IoU matching and assess class accuracy."""
    pairs: list[tuple[float, int, int]] = []
    for pred_idx, pred in enumerate(predictions):
        for gt_idx, gt in enumerate(ground_truth):
            score = compute_iou(pred["bbox"], gt["bbox"])
            if score >= iou_threshold:
                pairs.append((score, pred_idx, gt_idx))

    # Deterministic descending IoU ordering with index tie-breaker.
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))

    used_preds: set[int] = set()
    used_gts: set[int] = set()
    matches: list[dict[str, Any]] = []

    for iou_val, pred_idx, gt_idx in pairs:
        if pred_idx in used_preds or gt_idx in used_gts:
            continue
        used_preds.add(pred_idx)
        used_gts.add(gt_idx)
        pred = predictions[pred_idx]
        gt = ground_truth[gt_idx]
        matches.append(
            {
                "pred_id": pred["id"],
                "pred_label": pred["label"],
                "gt_label": gt["label"],
                "iou": round(iou_val, 4),
                "class_correct": pred["label"] == gt["label"],
                "pred_bbox": list(pred["bbox"]),
                "gt_bbox": list(gt["bbox"]),
            }
        )

    tp = len(matches)
    fp = len(predictions) - tp
    fn = len(ground_truth) - tp
    precision = tp / float(len(predictions)) if predictions else 0.0
    recall = tp / float(len(ground_truth)) if ground_truth else 0.0
    wrong_labels = sum(
        1 for m in matches if not m["class_correct"] and m["pred_label"] != UNKNOWN_LABEL
    )
    matched_unknowns = sum(1 for m in matches if m["pred_label"] == UNKNOWN_LABEL)
    total_unknowns = sum(1 for p in predictions if p["label"] == UNKNOWN_LABEL)

    actual_counts = {
        lbl: sum(1 for g in ground_truth if g["label"] == lbl) for lbl in category_labels
    }
    predicted_counts = {
        lbl: sum(1 for p in predictions if p["label"] == lbl) for lbl in category_labels
    }
    count_errors = {
        lbl: predicted_counts[lbl] - actual_counts[lbl] for lbl in category_labels
    }

    unmatched_predictions = [
        {
            "pred_id": predictions[i]["id"],
            "pred_label": predictions[i]["label"],
            "pred_bbox": list(predictions[i]["bbox"]),
        }
        for i in range(len(predictions))
        if i not in used_preds
    ]
    missed_ground_truth = [
        {"gt_label": ground_truth[j]["label"], "gt_bbox": list(ground_truth[j]["bbox"])}
        for j in range(len(ground_truth))
        if j not in used_gts
    ]

    return {
        "iou_threshold": iou_threshold,
        "localization": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
        },
        "classification_among_matched": {
            "correct": tp - wrong_labels - matched_unknowns,
            "wrong_labels": wrong_labels,
            "matched_unknowns": matched_unknowns,
        },
        "total_unknowns": total_unknowns,
        "actual_counts": actual_counts,
        "predicted_counts": predicted_counts,
        "count_errors": count_errors,
        "matches": matches,
        "unmatched_predictions": unmatched_predictions,
        "missed_ground_truth": missed_ground_truth,
    }


def _get_system_ram_gb() -> float | None:
    if platform.system() != "Windows":
        return None

    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("ullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    stat = _MemoryStatusEx()
    stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
        return round(stat.ullTotalPhys / (1024.0**3), 2)
    return None


def _get_peak_rss_mb() -> float | None:
    if platform.system() != "Windows":
        return None

    class _ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    proc = kernel32.GetCurrentProcess()
    k32_fn = getattr(kernel32, "K32GetProcessMemoryInfo", None)
    if k32_fn is None:
        k32_fn = ctypes.WinDLL("psapi").GetProcessMemoryInfo
    k32_fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ProcessMemoryCounters), wintypes.DWORD]
    k32_fn.restype = wintypes.BOOL
    if k32_fn(proc, ctypes.byref(counters), counters.cb):
        return round(counters.PeakWorkingSetSize / (1024.0**2), 2)
    return None


def run_cpu_benchmark(
    image_path: Path,
    labels: Sequence[str],
    roi1: Sequence[int],
    roi2: Sequence[int],
    max_dim: int,
    num_threads: int | None,
    warmup_runs: int = 3,
    measured_runs: int = 20,
) -> dict[str, Any]:
    """Benchmark CPU-only headless algorithm execution separately from disk I/O."""
    prev_threads = cv2.getNumThreads()
    if num_threads is not None:
        cv2.setNumThreads(num_threads)

    try:
        config = PipelineConfig(scale=ScaleConfig(max_working_dim=max_dim))

        t_io = time.perf_counter()
        ctx = prepare_image_context(image_path, config.scale)
        image_io_ms = (time.perf_counter() - t_io) * 1000.0

        refs = select_references(ctx, labels, config.scale, roi1=roi1, roi2=roi2)

        def _algo_once() -> tuple[int, dict[str, int], int]:
            raw_seg = search_candidates(ctx, refs, config.mask, config.features)
            seg = split_merged_candidates(ctx, raw_seg, config.mask)
            validate_classification_input(seg)
            ref_descs = [
                (
                    rf.label,
                    extract_reference_descriptor(
                        ctx, rf, config.features, region_id=f"ref_{i}"
                    ),
                )
                for i, rf in enumerate(seg.reference_masks, start=1)
            ]
            match_res = match_candidates(
                ctx, seg, ref_descs, config.features, config.scoring
            )
            return match_res.total_count, match_res.counts, match_res.unknown_count

        for _ in range(warmup_runs):
            _algo_once()

        timings_ms: list[float] = []
        last_summary: tuple[int, dict[str, int], int] = (0, {}, 0)
        for _ in range(measured_runs):
            t0 = time.perf_counter()
            last_summary = _algo_once()
            timings_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.array(timings_ms, dtype=np.float64)
        median_ms = float(np.percentile(arr, 50, method="linear"))
        p95_ms = float(np.percentile(arr, 95, method="linear"))
        mean_ms = float(arr.mean())
        min_ms = float(arr.min())
        max_ms = float(arr.max())

        return {
            "max_working_dim": max_dim,
            "opencv_threads": cv2.getNumThreads(),
            "original_resolution": [ctx.orig_width, ctx.orig_height],
            "working_resolution": [ctx.work_width, ctx.work_height],
            "warmup_runs": warmup_runs,
            "measured_runs": measured_runs,
            "percentile_method": "linear",
            "image_io_ms_single": round(image_io_ms, 3),
            "algorithm_median_ms": round(median_ms, 3),
            "algorithm_p95_ms": round(p95_ms, 3),
            "algorithm_mean_ms": round(mean_ms, 3),
            "algorithm_min_ms": round(min_ms, 3),
            "algorithm_max_ms": round(max_ms, 3),
            "counts": last_summary[1],
            "unknown_count": last_summary[2],
            "total_detections": last_summary[0],
            "process_peak_rss_mb": _get_peak_rss_mb(),
            "memory_scope": "cumulative_process_wide_peak_working_set",
        }
    finally:
        cv2.setNumThreads(prev_threads)


def evaluate_image_case(
    case_name: str,
    case_spec: dict[str, Any],
    output_dir: Path,
    max_dim: int | None = None,
) -> dict[str, Any]:
    """Run full pipeline and IoU >= 0.50 ground-truth evaluation on one image."""
    image_path = PROJECT_ROOT / case_spec["image_path"]
    labels = case_spec["labels"]
    roi1 = case_spec["rois"]["roi1"]
    roi2 = case_spec["rois"]["roi2"]
    gt = case_spec["ground_truth"]

    config = (
        PipelineConfig(scale=ScaleConfig(max_working_dim=max_dim))
        if max_dim is not None
        else PipelineConfig()
    )
    t_io = time.perf_counter()
    ctx = prepare_image_context(image_path, config.scale)
    image_io_ms = (time.perf_counter() - t_io) * 1000.0

    t_roi = time.perf_counter()
    refs = select_references(ctx, labels, config.scale, roi1=roi1, roi2=roi2)
    roi_ms = (time.perf_counter() - t_roi) * 1000.0

    t_algo = time.perf_counter()
    raw_seg = search_candidates(ctx, refs, config.mask, config.features)
    seg = split_merged_candidates(ctx, raw_seg, config.mask)
    validate_classification_input(seg)
    ref_descs = [
        (
            rf.label,
            extract_reference_descriptor(ctx, rf, config.features, region_id=f"ref_{i}"),
        )
        for i, rf in enumerate(seg.reference_masks, start=1)
    ]
    match_res = match_candidates(ctx, seg, ref_descs, config.features, config.scoring)
    algo_ms = (time.perf_counter() - t_algo) * 1000.0

    export_timings: dict[str, float] = {}
    exported = export_results(
        output_dir=output_dir,
        ctx=ctx,
        references=refs,
        config=config,
        seg_result=seg,
        matching_result=match_res,
        timing_ms={
            "image_io_ms": round(image_io_ms, 3),
            "roi_selection_ms": round(roi_ms, 3),
            "algorithm_ms": round(algo_ms, 3),
        },
        export_timings_out=export_timings,
    )

    preds = [det.to_json_record() for det in match_res.detections]
    eval_metrics = evaluate_predictions_against_ground_truth(
        preds, gt, labels, iou_threshold=0.50
    )
    return {
        "case": case_name,
        "role": case_spec.get("role", "evaluation"),
        "max_working_dim": config.scale.max_working_dim,
        "image_filename": image_path.name,
        "search_path": seg.search_path,
        "reliable": seg.reliable,
        "warnings": list(seg.warnings),
        "artifacts": {
            k: str(v.resolve().relative_to(PROJECT_ROOT))
            if v.resolve().is_relative_to(PROJECT_ROOT)
            else str(v)
            for k, v in exported.items()
        },
        "evaluation": eval_metrics,
        "single_run_timing_ms": {
            "image_io_ms": round(image_io_ms, 3),
            "roi_selection_ms": round(roi_ms, 3),
            "algorithm_ms": round(algo_ms, 3),
            **export_timings,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Step 7 ground-truth IoU evaluation and CPU-only benchmarks."
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "ground_truth.json",
        help="Path to evaluation-only ground truth JSON.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "step7_report",
        help="Directory for annotated outputs and evaluation/benchmark JSON.",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument(
        "--skip-benchmarks",
        action="store_true",
        help="Run IoU evaluations only without repeating CPU benchmark loops.",
    )
    args = parser.parse_args()

    gt_doc = json.loads(args.ground_truth.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    evaluations = {}
    for case_name, case_spec in gt_doc["images"].items():
        evaluations[case_name] = evaluate_image_case(
            case_name, case_spec, args.output_dir / case_name
        )
        evaluations[f"{case_name}_640px"] = evaluate_image_case(
            f"{case_name}_640px",
            case_spec,
            args.output_dir / f"{case_name}_640px",
            max_dim=640,
        )

    benchmarks: list[dict[str, Any]] = []
    if not args.skip_benchmarks:
        primary_spec = gt_doc["images"]["demo1"]
        primary_img = PROJECT_ROOT / primary_spec["image_path"]
        benchmarks = [
            run_cpu_benchmark(
                primary_img,
                primary_spec["labels"],
                primary_spec["rois"]["roi1"],
                primary_spec["rois"]["roi2"],
                max_dim=1024,
                num_threads=None,
                warmup_runs=args.warmup,
                measured_runs=args.runs,
            ),
            run_cpu_benchmark(
                primary_img,
                primary_spec["labels"],
                primary_spec["rois"]["roi1"],
                primary_spec["rois"]["roi2"],
                max_dim=640,
                num_threads=None,
                warmup_runs=args.warmup,
                measured_runs=args.runs,
            ),
            run_cpu_benchmark(
                primary_img,
                primary_spec["labels"],
                primary_spec["rois"]["roi1"],
                primary_spec["rois"]["roi2"],
                max_dim=1024,
                num_threads=2,
                warmup_runs=args.warmup,
                measured_runs=args.runs,
            ),
        ]

    report = {
        "environment": {
            "os": platform.platform(),
            "processor": platform.processor(),
            "cpu_logical_count": os.cpu_count(),
            "system_ram_gb": _get_system_ram_gb(),
            "python_version": platform.python_version(),
            "opencv_version": cv2.__version__,
            "numpy_version": np.__version__,
            "default_opencv_threads": cv2.getNumThreads(),
            "edge_hardware_tested": False,
        },
        "note": (
            "Single-photo evaluation results only (not a generalization claim). "
            + gt_doc["deviation_disclosure"]
            + " process_peak_rss_mb reflects cumulative process-wide PeakWorkingSetSize, "
            "not isolated per-configuration memory."
        ),
        "evaluations": evaluations,
        "cpu_benchmarks": benchmarks,
    }

    report_path = args.output_dir / "step7_evaluation_benchmark.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
