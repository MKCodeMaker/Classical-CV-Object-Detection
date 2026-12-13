# Classical CV Object Detection

Lightweight, CPU-only prototype for **model-free object detection using classical computer vision** (no YOLO, no pre-trained detectors/segmenters/embeddings, no model training, no neural inference, and no labelled training dataset).

## Assessment Scope & Rules

- **Task:** Given a single input photograph containing two product categories (4–5 visible instances per category for the assessment demonstration), locate and label every individual visible instance.
- **Technical Restrictions:**
  - Runtime dependencies limited strictly to **Python 3**, **OpenCV (`opencv-python`, GUI-capable)**, **NumPy**, and the Python standard library.
  - **Prohibited:** YOLO, SSD, Faster R-CNN, DETR, SAM, Grounding DINO, OWL-ViT, VLMs, learned weights, neural inference, cloud AI APIs, or GPU requirements.
  - **No hardcoded counts, positions, dimensions, class colours, or apple/orange-specific rules.**
- **Reference Initialization Disclosure:** Because there is no labelled training dataset, the prototype requires manual selection of **one representative example per category from the same input photograph** (via `cv2.selectROI` interactively, or explicit `--roi1` / `--roi2` pixel rectangles for reproducible headless runs).

## Project Status (Step 6 — Similarity Matching, Labelling & Counting)

| Stage / Component | Status | Notes |
| --- | --- | --- |
| Project layout, `.gitignore`, `requirements.txt` | **Implemented (Step 1)** | Minimal prototype structure and pinned tested dependencies |
| Centralized validated configuration (`src/config.py`) | **Implemented (Step 1)** | Scale, mask, feature, watershed, and provisional scoring defaults with validation |
| Image I/O, working scale, ROI selection (`src/image_io.py`) | **Implemented (Step 2)** | BGR loading, bounded resize, unblurred & blurred HSV/Lab/Gray, headless & interactive ROIs |
| Background Lab mask & back-projection fallback (`src/segmentation.py`) | **Implemented (Step 3)** | Border Lab search, ROI foreground isolation, back-projection fallback, debug overlays |
| Conditional distance-transform + watershed splitting (`src/segmentation.py`) | **Implemented (Step 4)** | Candidate-local distance peaks, valley checks, `cv2.watershed`, classification gate |
| Masked HSV, shape, and texture descriptors (`src/features.py`) | **Implemented (Step 5)** | Shared reference/candidate 2D HSV, shape, and kernel-eroded interior Sobel/Laplacian |
| Similarity matching, reconciliation, visualization (`src/matching.py`, `src/visualization.py`) | **Implemented (Step 6)** | Weighted heuristic similarity, `Unknown` rejection, mask reconciliation, `annotated.png` & `results.json` |
| End-to-end CLI (`main.py`) | **Implemented (Step 6)** | Interactive and headless coordinate modes with separated timing measurements |
| Full automated unit/integration test suite (`tests/`) | **Implemented (Step 6)** | `unittest` suite covering config, I/O, search, watershed, features, matching & CLI |
| Similarity matching, reconciliation, visualization (`src/matching.py`, `src/visualization.py`) | **Planned (Step 6)** | Not yet implemented |
| Real-photo evaluation & CPU-only benchmark | **Planned (Step 7)** | Requires owner-supplied demonstration photograph |
| Final verification & complete README | **Planned (Step 8)** | Not yet implemented |

## Planned Pipeline Architecture

```text
Input Photo (Original Space)
  │
  ├─► [Step 2] Bounded Working Resize + Gaussian Blur + HSV/Lab + 2 Reference ROIs
  │
  ├─► [Step 3] Border Lab Background Mask (+ Colour Back-Projection Fallback)
  │
  ├─► [Step 4] Conditional Distance Transform + Watershed Split (merged regions only)
  │
  ├─► [Step 5] Masked Descriptors (2D HSV Hist, Shape, Interior Sobel/Laplacian)
  │
  └─► [Step 6] Weighted Similarity + Margin/Threshold + Reconciliation ─► Annotated Image & JSON
```

## Planned Data Contracts

All bounding boxes and ROIs use explicit `(x, y, width, height)` tuples/lists with clear distinction between **original pixel coordinates** and **working-image pixel coordinates**:

1. **Image / Scale Context** *(implemented in `src/image_io.py`)*:
   - Original BGR image (`uint8`), `(orig_width, orig_height)`
   - Working BGR, blurred BGR, HSV (`H: 0–179`, `S: 0–255`, `V: 0–255`), Lab, and grayscale images (`uint8`)
   - `(work_width, work_height)` and exact `(scale_x, scale_y)` where `scale_x = work_width / orig_width` and `scale_y = work_height / orig_height` for mapping boxes back to original pixel space.
2. **Reference ROI** *(implemented in `src/image_io.py`)*:
   - `label`: non-empty category string (`label1 != label2`, excluding reserved `"Unknown"`)
   - `roi_original`: `(x, y, width, height)` in original pixel coordinates
   - `roi_working`: `(x, y, width, height)` mapped and clamped to working-image bounds
   - `selection_mode`: `"explicit"` (headless) or `"interactive"` (`cv2.selectROI`)
3. **Candidate Region** *(implemented in `src/segmentation.py`)*:
   - `candidate_id`: unique integer ID
   - `bbox_working`: `(x, y, width, height)` in working-image coordinates
   - `mask`: local `uint8` binary mask aligned to `bbox_working`
   - `contour`: external contour points in working-image coordinates
   - `area_px`: foreground pixel count in working space
   - `source_path`: search path identifier (`"border_lab"` or `"backproj_fallback"`) and split flag (`was_split`)
4. **Feature Descriptor** *(implemented in `src/features.py`)*:
   - `color`: normalized 2D HSV `(hue_bins x sat_bins)` histogram summing to `1.0` (`H: 0–179`, `S: 0–255`), `mean_saturation`, `mean_lab_norm`, and `low_saturation` flag
   - `shape`: bounded/normalized features (`circularity`, `aspect_ratio`, `solidity`) plus `area_px` for diagnostics
   - `texture`: normalized eroded-interior Sobel gradient magnitude (`sobel_mean`, `sobel_std`) and `laplacian_mean`
   - `valid`: boolean flag and `invalid_reason` string if degenerate
5. **Similarity Decision** *(implemented in `src/matching.py`)*:
   - `label`: winning category name or `"Unknown"`
   - `scores`: per-category heuristic similarity scores in `[0.0, 1.0]` (NOT probabilities or calibrated confidence; provisional weights `0.60` colour, `0.25` shape, `0.15` texture, renormalizing colour/shape weights when texture is unavailable)
   - `component_scores`: `{"color", "shape", "texture"}` per category
   - `reason`: explicit accept, low-score rejection, ambiguity-margin rejection, or invalid-descriptor reason
6. **Final Detection Record** *(implemented in `main.py` / `src/visualization.py`)*:
   - `id`: unique instance ID
   - `label`: category name or `"Unknown"`
   - `bbox`: `[x, y, width, height]` in **original pixel coordinates**
   - `scores`: per-category heuristic similarity scores
   - `reason`: decision explanation
   - Exported to `annotated.png` and `results.json` alongside image metadata, effective config snapshot, search diagnostics, per-class + unknown counts, and measured stage timings (ms).

## Repository Layout (Step 6)

```text
Classical-CV-Object-Detection/
  main.py
  requirements.txt
  .gitignore
  README.md
  src/
    __init__.py
    config.py
    image_io.py
    segmentation.py
    features.py
    matching.py
    visualization.py
  tests/
    __init__.py
    test_config.py
    test_image_io.py
    test_segmentation.py
    test_features.py
    test_matching.py
  data/
    .gitkeep
  outputs/
    .gitkeep
```

## Setup & Verification

Tested environment:
- Python `3.13.5`
- `opencv-python==5.1.0.95` (`cv2` `5.1.0`)
- `numpy==2.5.5`

Create a local virtual environment (excluded from Git via `.gitignore`) and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Check CLI help and run unit tests:

```powershell
python main.py --help
python -m unittest discover -s tests -v
```

End-to-end CLI examples (interactive ROI selection or reproducible headless coordinates):

```powershell
python main.py --image data/your_photo.jpg --labels CategoryA CategoryB --output-dir outputs/demo
python main.py --image data/your_photo.jpg --labels CategoryA CategoryB --roi1 100 120 150 150 --roi2 400 130 160 160 --output-dir outputs/demo
```

> **Note:** Step 6 runs end-to-end detection, matching, and export (`annotated.png` + `results.json`). Real-photo evaluation and CPU benchmarking are covered in Step 7.
