# Classical CV Object Detection

Lightweight, CPU-only prototype for **model-free object detection using classical computer vision**, built for the assessment scenario:

> *"Find the objects without an object detector. A new product shows up on the line tomorrow. No labelled data, no time to train a detector, but we still need to find every instance of it on camera."*

## Assessment Constraints & Disclosures

- **No Trained Models or Pre-Trained Detectors:** Zero YOLO, SSD, Faster R-CNN, DETR, SAM, Grounding DINO, OWL-ViT, VLMs, learned weights, neural inference, cloud AI APIs, or GPU requirements.
- **Minimal Runtime Stack:** Strictly **Python 3** (`3.13.5` tested), **OpenCV** (`opencv-python==5.1.0.95` / `cv2 5.1.0`), **NumPy** (`numpy==2.5.5`), and the Python standard library.
- **No Hardcoded Scene Logic:** No hardcoded object counts, expected positions, fixed dimensions, class colours, or fruit-specific thresholds.
- **Manual Reference Initialization Disclosure:** Because there is no labelled training dataset and no separate empty-background frame, the user manually selects **one representative example per category from the same input photograph**—either interactively via `cv2.selectROI` or reproducibly via `--roi1` / `--roi2` pixel coordinates.
- **AI Assistance Disclosure:** Code, tests, and documentation in this repository were implemented and verified iteratively with AI engineering assistance (Antigravity / Gemini) and independently checkpoint-reviewed at each stage.

---

## What the Prototype Does & Pipeline Architecture

Given a single input photograph and two distinct category names (`--labels`), the prototype locates foreground objects, optionally splits merged touching objects, describes each object using colour/shape/texture features, matches each candidate against both reference objects, rejects low-similarity or ambiguous regions as `Unknown`, and exports an annotated copy of the original image (`annotated.png`) plus structured diagnostics (`results.json`).

```text
Input Photo (Original Space, untouched on disk)
  │
  ├─► [src/image_io.py] Bounded aspect-preserving working copy + unblurred & blurred BGR/HSV/Lab/Gray
  │                      + 2 Reference ROIs (cv2.selectROI or --roi1/--roi2, mapped to original & working space)
  │
  ├─► [src/segmentation.py] Primary Border Lab Background Mask (float32 Euclidean distance + morphology)
  │     ├─► Fallback A (incoherent border): Masked HSV Histogram Back-Projection (bitwise_or reconciled)
  │     └─► Fallback B (uneven interior illumination): Coarse-Median Spatial Lab Background (spatial_bg_lab)
  │
  ├─► [src/segmentation.py] Conditional Distance-Transform + cv2.watershed Split (suspected merged blobs only)
  │
  ├─► [src/features.py] Shared Reference & Candidate Descriptors
  │                       (2D HSV Hist [unblurred], Circularity/Aspect Ratio/Solidity, Eroded-Interior Sobel/Laplacian)
  │
  └─► [src/matching.py + src/visualization.py] Weighted Similarity + Margin/Threshold + Mask Reconciliation
        └─► annotated.png (original coordinates) + results.json (counts, Unknowns, scores, reasons, timings)
```

---

## Algorithm Details

### 1. Background-Based Search & Fallbacks (`src/segmentation.py`)
- **Primary (`border_lab`):** Estimates background median Lab vector and median absolute deviation (MAD) across a narrow border strip (`border_fraction=0.05`) in `float32` to avoid `uint8` wraparound. Applies `bg_lab_distance_threshold=22.0`, scale-aware elliptical morphological opening/closing, and relative area filtering (`min_area_ratio=0.001`, `max_area_ratio=0.50`).
- **Colour Back-Projection Fallback (`backproj_fallback`):** Triggers deterministically when the border is incoherent (`MAD > 18.0`), occupancy is implausible, or references lack support. Extracts refined reference foreground masks, computes normalized 2D `(H, S)` histograms (`cv2.calcHist`), runs `cv2.calcBackProject`, smooths/thresholds, and reconciles both class masks with `cv2.bitwise_or` before contour extraction to prevent duplicate candidates.
- **Spatial Illumination Fallback (`spatial_bg_lab`):** Triggers when interior `L`-channel illumination spread exceeds `bg_lab_distance_threshold` and `border_lab` merges distinct references (e.g., radial vignette) or `backproj_fallback` struggles on low-saturation items under uneven lighting. Estimates a smooth spatial Lab background via `64x64` `INTER_AREA` downsampling + `medianBlur(21)` + `INTER_LINEAR` upsampling. Reliable `backproj_fallback` results are preserved if `spatial_bg_lab` fails validation.
- **Classification Gate (`validate_classification_input`):** Blank scenes, unreliable masks, or missing reference foregrounds cannot pass as valid classification input and exit non-zero via the CLI.

### 2. Conditional Instance Separation (`src/segmentation.py`)
- Evaluates only candidates large enough to hold two children (`>= 2 * min_area_px`) that show merge evidence (`area >= 1.35 * min_ref_area` or `solidity < 0.88`).
- Computes `cv2.distanceTransform` on a zero-padded candidate-local crop, finds scale-aware local maxima separated by a distance valley (`watershed_neck_valley_ratio=0.88`), and runs `cv2.watershed` on the 3-channel `uint8` working crop with `int32` markers.
- Validates non-overlapping child masks, minimum child area (`>= 0.15 * parent_area`), foreground coverage (`>= 0.80`), and post-watershed reference support. Weak or implausible splits retain the original candidate with a diagnostic warning.

### 3. Masked Handcrafted Descriptors (`src/features.py`)
Both references and candidates use `extract_region_descriptor()` identically:
- **Colour:** Masked 2D HSV histogram (`24 x 16` bins, OpenCV ranges `H: 0–179`, `S: 0–255`, normalized to sum `1.0`) extracted from **unblurred** `working_bgr` conversions (`working_unblurred_hsv` / `working_unblurred_lab`) to eliminate Gaussian background colour bleed across mask edges. Low-saturation regions (`mean_S < 0.20`) are flagged and carry normalized Lab mean stats.
- **Shape:** Scale-independent bounded metrics from the foreground contour (`circularity = 4*pi*area/perimeter^2`, rotation-independent `aspect_ratio = min(side)/max(side)` from `minAreaRect`, and `solidity = area/convex_hull_area`). Raw area/perimeter are kept strictly as diagnostic metadata.
- **Texture:** Grayscale Sobel gradient magnitude (`sobel_mean`, `sobel_std`) and `|Laplacian|` (`laplacian_mean`) normalized analytically to `[0, 1]` over an interior mask eroded with a square `MORPH_RECT` kernel of radius `max(texture_erode_px, blur_radius + deriv_radius)` to prevent boundary and diagonal background leakage.

### 4. Similarity Matching, Weights & `Unknown` Rejection (`src/matching.py`)
- **Component Similarities (`[0, 1]`):**
  - `S_color = 1 - Bhattacharyya(H_cand, H_ref)` via `cv2.compareHist` (blended `0.40 * S_hsv + 0.60 * S_lab` when either region has `low_saturation=True`).
  - `S_shape = 1 - mean(|circularity_diff|, |aspect_ratio_diff|, |solidity_diff|)`.
  - `S_texture = 1 - mean(|sobel_mean_diff|, |sobel_std_diff|, |laplacian_mean_diff|)` when texture is valid for both regions.
- **Total Score & Thresholds:** Provisional uncalibrated defaults `S = 0.60 * S_color + 0.25 * S_shape + 0.15 * S_texture`. If texture is unavailable, remaining colour/shape weights are symmetrically renormalized via `normalize_weights()`; if colour and shape weights are both `0`, the region is returned as `Unknown` without raising an error.
- **Rejection Policy:** Candidates with top similarity `< 0.65` (`acceptance_threshold`) or top-two margin `< 0.08` (`ambiguity_margin`) are labelled `Unknown` with explicit reasons. Scores are heuristic similarities, **not** probabilities or calibrated confidence.
- **Reconciliation:** `reconcile_candidates()` checks pixel mask overlap (`>= 0.50` of smaller mask) to remove duplicate masks while preserving disjoint touching objects. Reference items are detected through the same pipeline and never injected automatically.

---

## Prerequisites & Installation

Tested on Windows 11 with Python `3.13.5`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

[requirements.txt](file:///d:/Classical%20CV%20Object%20Detection/requirements.txt):
```text
opencv-python==5.1.0.95
numpy==2.5.5
```

---

## Usage & CLI Examples

Check options:
```powershell
python main.py --help
```

**Interactive ROI selection (`cv2.selectROI` GUI mode):**
```powershell
python main.py --image data/demo1.jpg.jpeg --labels Bowl Container --output-dir outputs/live_gui_demo1
```
*(Draw the box for `Bowl` and press `ENTER`/`SPACE`, then draw the box for `Container` and press `ENTER`/`SPACE`; press `C`/`ESC` to cancel.)*

**Reproducible headless coordinate mode (no GUI calls):**
```powershell
python main.py --image data/demo1.jpg.jpeg --labels Bowl Container --roi1 290 660 535 540 --roi2 1080 1060 450 460 --output-dir outputs/demo1
```

Optional flags:
- `--max-dim <int>`: maximum working dimension preserving aspect ratio (default `1024`).
- `--debug-segmentation`: additionally saves `debug_foreground_mask.png` and `debug_candidates_overlay.png` into `--output-dir`.

### Output Files & Data Contracts

All coordinates use explicit `(x, y, width, height)` tuples/lists distinguishing original pixel space from working pixel space:
- `outputs/<dir>/annotated.png`: copy of the original photograph with bounding boxes, IDs, labels (`<Label>` or `Unknown`), and top heuristic similarity scores in original pixel coordinates.
- `outputs/<dir>/results.json`: contains `input_filename`, `original_size`, `working_size`, `scale` (`scale_x`, `scale_y`), `categories` (`roi_original`, `roi_working`, `selection_mode`), `effective_config`, `score_semantics`, `search_diagnostics`, `detections` (`id`, `label`, `bbox`, `bbox_working`, `scores`, `component_scores`, `reason`, `warnings`, `source_path`, `was_split`), `counts`, `unknown_count`, `total_detections`, `matching_warnings`, and `timing_ms` (`image_io_ms`, `roi_selection_ms`, `algorithm_ms`, `annotated_image_export_ms` measured prior to JSON serialization; `results_json_write_ms` and `end_to_end_ms` printed in the terminal summary after all writes finish).

---

## Real-Photo Evaluation & CPU Benchmark Results

> **Disclosures:**
> - Two local photographs (`data/demo1.jpg.jpeg`, `2800x2893` and `data/demo2.jpg.jpeg`, `4000x3000`) are kept local and ignored by `.gitignore`.
> - **Seven-object count deviation:** Both photos contain **4 `Bowl` and 3 `Container` instances (7 total)** rather than 4–5 per category (`Container` has 3).
> - **Designations:** `data/demo1.jpg.jpeg` is the **primary successful demonstration** (uneven top-edge shadow, no direct flash glare); `data/demo2.jpg.jpeg` is the **lighting stress test** (vignette + direct camera flash glare + corner shadow). Results are single-photo measurements, not a generalization claim.
> - **GUI verification status:** OpenCV HighGUI window creation (`cv2.namedWindow` / `cv2.destroyWindow`) succeeded on this Windows machine; manual mouse-drag `cv2.selectROI` interaction was not simulated and remains for owner desktop execution using the interactive command above.

### Evaluation Summary (Deterministic 1-to-1 `IoU >= 0.50`, default config, zero tuning)

Reproduce via:
```powershell
python scripts/evaluate_benchmark.py --output-dir outputs/final_demo --skip-benchmarks
```

| Image & Role | Working Max Dim | Search Path | TP / FP / FN | Precision / Recall | Matched Wrong Labels | Predicted vs Actual Counts | Count Errors | Unknowns |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `demo1.jpg.jpeg` (Primary Demo) | `1024` | `spatial_bg_lab` | `7 / 0 / 0` | `1.000 / 1.000` | `0` | `Bowl: 4/4`, `Container: 3/3` | `0 / 0` | `0` |
| `demo1.jpg.jpeg` (Primary Demo) | `640` | `spatial_bg_lab` | `7 / 0 / 0` | `1.000 / 1.000` | `0` | `Bowl: 4/4`, `Container: 3/3` | `0 / 0` | `0` |
| `demo2.jpg.jpeg` (Lighting Stress) | `1024` | `spatial_bg_lab` | `6 / 2 / 1` | `0.750 / 0.857` | `0` | `Bowl: 4/4`, `Container: 3/3` | `0 / 0` | `1` |
| `demo2.jpg.jpeg` (Lighting Stress) | `640` | `spatial_bg_lab` | `6 / 2 / 1` | `0.750 / 0.857` | `0` | `Bowl: 4/4`, `Container: 3/3` | `0 / 0` | `1` |

- **`demo1.jpg.jpeg` IoUs:** `0.661–0.969` at `1024px`; `0.658–0.965` at `640px`. All 7 instances located and classified accurately with zero duplicates or false positives.
- **`demo2.jpg.jpeg` stress-test shortfall:** All 7 real objects were found and classified (`Bowl: 4, Container: 3, wrong_labels: 0`), with 6/7 localized at `IoU` `0.751–0.929` (`1024px`) / `0.757–0.930` (`640px`). Pred `#7 Container` (`IoU=0.430 < 0.50`) merged with an adjacent bright camera-flash floor reflection, and `#8 Unknown` (`[3770, 2820, 230, 180]`) was a dark bottom-right corner shadow rejected as `Unknown`.

### CPU-Only Benchmark Summary (`data/demo2.jpg.jpeg`, `4000x3000`)

Measured in Step 7 on `data/demo2.jpg.jpeg` (`4000x3000`, 3 warmup + 20 measured algorithm runs using `time.perf_counter()` with no GUI or disk I/O inside algorithm timing; linear percentile interpolation). **Note:** `scripts/evaluate_benchmark.py` was later updated in `dadef04` to designate `demo1.jpg.jpeg` as the default benchmark input; the 20-run measurements below are from the `98dd323` run on `demo2.jpg.jpeg`, and `process_peak_rss_mb` reflects cumulative process-wide `PeakWorkingSetSize`, not isolated per-configuration memory.

- **Machine:** `Windows-11-10.0.26300-SP0`, `AMD64 Family 25 Model 80 Stepping 0` (`12` logical CPUs), `5.86 GB` RAM, Python `3.13.5`, OpenCV `5.1.0`, NumPy `2.5.5`. **Edge hardware was not tested.**

| Configuration (`demo2.jpg.jpeg`) | Working Res | OpenCV Threads | Single Image I/O (ms) | Algorithm Median (ms) | Algorithm P95 (ms) | Cumulative Process Peak RSS (MB) |
| --- | --- | --- | --- | --- | --- | --- |
| `max_dim=1024` (default) | `1024x768` | `12` | `96.153` | `162.488` | `194.616` | `139.25` |
| `max_dim=640` | `640x480` | `12` | `91.909` | `52.828` | `56.023` | `139.25` |
| `max_dim=1024` | `1024x768` | `2` | `106.766` | `164.583` | `190.080` | `143.52` |

---

## Testing

Run the full automated `unittest` suite (`56` unit, CLI, and synthetic regression tests):

```powershell
python -m unittest discover -s tests -v
```

---

## Known Limitations

- **Background & Illumination:** Designed for reasonably uniform matte backgrounds under diffuse lighting. Harsh direct camera-flash reflections or strong localized shadows (as seen on `demo2.jpg.jpeg`) can merge into adjacent objects or trigger `Unknown` shadow detections.
- **Severe Occlusion & Heavy Contact:** Conditional watershed supports mild/moderate contact with a detectable distance-transform waist, not severe occlusion or heavy overlapping clusters.
- **Lookalike / Low-Saturation / Reflective Items:** Metallic or low-saturation objects rely primarily on luminance contrast, auxiliary Lab stats, and shape/texture; visually similar categories without colour/shape/texture separation may yield `Unknown` or mislabels.
- **Reference ROI Quality:** Poorly framed, empty, or multi-object reference ROIs will degrade or reject matching (`ReferenceDescriptorError`).
- **Uncalibrated Prototype Defaults & Hardware Scope:** Provisional similarity weights (`0.60/0.25/0.15`) and thresholds (`0.65` acceptance, `0.08` margin) are heuristic prototype defaults. CPU timings are measured on a Windows laptop; edge-device latency/memory was not tested.

---

## Final Requirement Verification Matrix

### Mandatory Assessment Requirements

| ID | Requirement / Constraint | Implementation Reference | Test / Evaluation Evidence | Output / Status |
| --- | --- | --- | --- | --- |
| R1 | Single real input photo with two categories (4–5 per category requested; 4+3 supplied) | [main.py](file:///d:/Classical%20CV%20Object%20Detection/main.py), [src/image_io.py](file:///d:/Classical%20CV%20Object%20Detection/src/image_io.py) | `scripts/evaluate_benchmark.py` on `demo1` & `demo2` | **PASS (with disclosed 4+3 count deviation)** |
| R2 | Locate & label every visible instance; no hardcoded count, positions, dimensions, class colours, or fruit rules | [src/segmentation.py](file:///d:/Classical%20CV%20Object%20Detection/src/segmentation.py), [src/features.py](file:///d:/Classical%20CV%20Object%20Detection/src/features.py), [src/matching.py](file:///d:/Classical%20CV%20Object%20Detection/src/matching.py) | `test_regression_step7.py`, `test_matching.py`, `demo1` (`7/7` TP) | **PASS** (`demo1`: `TP=7, FP=0, FN=0`; `demo2` stress: `TP=6, FP=2, FN=1`) |
| R3 | Classical CV search, region description, and explicit similarity matching | [src/segmentation.py](file:///d:/Classical%20CV%20Object%20Detection/src/segmentation.py), [src/features.py](file:///d:/Classical%20CV%20Object%20Detection/src/features.py), [src/matching.py](file:///d:/Classical%20CV%20Object%20Detection/src/matching.py) | `tests/test_segmentation.py`, `tests/test_features.py`, `tests/test_matching.py` | **PASS** |
| R4 | No training, learned weights, pretrained detectors/VLMs, cloud APIs, or GPU; manual 2-ROI assumption disclosed | [requirements.txt](file:///d:/Classical%20CV%20Object%20Detection/requirements.txt), AST import audit, [README.md](file:///d:/Classical%20CV%20Object%20Detection/README.md) | `test_opencv_and_numpy_available`, AST import check (`cv2`, `numpy`, stdlib only) | **PASS** |
| R5 | Lightweight & CPU-only; actual machine metrics reported without unverified edge claims | [scripts/evaluate_benchmark.py](file:///d:/Classical%20CV%20Object%20Detection/scripts/evaluate_benchmark.py) | 20-run CPU benchmark (`162.5 ms` @ `1024px`, `52.8 ms` @ `640px` on `demo2`) | **PASS (laptop CPU verified; edge hardware untested)** |

### Optional / Engineering Prototype Additions

| Addition | Purpose | Implementation Reference | Evidence / Status |
| --- | --- | --- | --- |
| Headless `--roi1` / `--roi2` coordinate mode | Reproducible non-GUI execution & automated testing | [src/image_io.py](file:///d:/Classical%20CV%20Object%20Detection/src/image_io.py) (`select_references`) | **PASS** (`test_headless_selection_skips_gui_and_validates_bounds`) |
| Spatial illumination fallback (`spatial_bg_lab`) | Handle vignette / uneven illumination gradients | [src/segmentation.py](file:///d:/Classical%20CV%20Object%20Detection/src/segmentation.py) (`_run_spatial_bg_lab`) | **PASS** (`test_uneven_illumination_vignette_triggers_spatial_bg_lab`, `demo1`, `demo2`) |
| Conditional watershed separation | Split touching items without splitting isolated/elongated objects | [src/segmentation.py](file:///d:/Classical%20CV%20Object%20Detection/src/segmentation.py) (`split_merged_candidates`) | **PASS** (`tests/test_segmentation.py`) |
| `Unknown` rejection & JSON/image export | Surface uncertain/low-match regions & timings cleanly | [src/matching.py](file:///d:/Classical%20CV%20Object%20Detection/src/matching.py), [src/visualization.py](file:///d:/Classical%20CV%20Object%20Detection/src/visualization.py) | **PASS** (`tests/test_matching.py`) |
| Evaluation & CPU benchmark script | Deterministic IoU >= 0.50 scoring & CPU timing/RSS | [scripts/evaluate_benchmark.py](file:///d:/Classical%20CV%20Object%20Detection/scripts/evaluate_benchmark.py) | **PASS** (`test_one_to_one_greedy_iou_matching`, `outputs/final_demo/`) |

---

## Stage-by-Stage Change Log (`git log`)

| Commit | Message | Summary of Changes |
| --- | --- | --- |
| `c80e11f` | `chore: initialize prototype structure` | Step 1 repository layout, `.gitignore`, pinned `requirements.txt`, `src/config.py`, `main.py --help`, `tests/test_config.py`. |
| `51fd5f3` | `feat: add image input and reference selection` | Step 2 `src/image_io.py`, headless & interactive ROI validation, coordinate mapping, `tests/test_image_io.py`, Step 1 fixes. |
| `dfbeb29` | `feat: implement classical image segmentation` | Step 3 `src/segmentation.py` (`border_lab`, ROI foreground extraction, `backproj_fallback`), identical ROI rejection, `tests/test_segmentation.py`. |
| `275fdaf` | `fix: improve segmentation reliability diagnostics` | Step 3 fixes: reference-candidate support checks, fallback warning propagation, README cleanup. |
| `57ccf36` | `feat: add conditional watershed segmentation` | Step 4 conditional `distanceTransform` + `cv2.watershed` separation, watershed config bounds, blank-scene guard. |
| `cd9972d` | `feat: implement handcrafted feature extraction` | Step 5 `src/features.py` (masked 2D HSV, shape, eroded Sobel/Laplacian), post-watershed support revalidation, `tests/test_features.py`. |
| `106f3ad` | `fix: prevent background leakage in feature descriptors` | Step 5 fixes: unblurred colour conversions, kernel-aware `MORPH_RECT` texture erosion, `validate_classification_input()` gate. |
| `b61600c` | `feat: add reference-based object matching` | Step 6 `src/matching.py`, `src/visualization.py`, end-to-end `main.py` export, `tests/test_matching.py`. |
| `4202bc5` | `fix: safeguard source image and matching edge cases` | Step 6 fixes: source-overwrite guard, zero-weight texture fallback to `Unknown`, accurate timing separation. |
| `98dd323` | `test: validate prototype and benchmark performance` | Step 7 `spatial_bg_lab` uneven-illumination fallback, `evaluation/ground_truth.json`, `scripts/evaluate_benchmark.py`, `tests/test_regression_step7.py`. |
| `dadef04` | `fix: finalize step 7 evaluation and fallback preservation` | Step 7 fixes: preserve reliable `backproj_fallback`, 640px IoU evaluation, cumulative RSS clarification, `demo1`/`demo2` roles. |
