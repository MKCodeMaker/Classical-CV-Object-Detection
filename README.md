# Classical CV Object Detection

A lightweight, CPU-only object detection prototype that finds, labels, and counts objects in a single image using classical computer vision. It requires no model training, labelled training dataset, pretrained detector, or GPU.

The project addresses an industrial inspection scenario where a new product needs to be detected without time to train a model. The user selects one reference object from each of two categories, and the system searches the same image for similar objects.

## Key Features

- Foreground detection using Lab background segmentation and HSV histogram back-projection, with a spatial background fallback for uneven lighting.
- Conditional watershed segmentation to separate touching objects.
- Colour, shape, and texture matching against user-selected references.
- Bounding boxes, category labels, object counts, and `Unknown` rejection for uncertain matches.
- Interactive reference selection and headless execution with explicit coordinates.

## How It Works

```text
Input image → Select two reference objects → Segment foreground
    → Separate touching objects → Extract features → Match and label
    → Export annotated image and JSON results
```

Matching combines colour (60%), shape (25%), and texture (15%) similarities. Low-scoring or ambiguous matches are labelled `Unknown`. These scores are heuristic similarities, not calibrated probabilities.

## Technology Stack

Python 3, OpenCV, NumPy, and the Python standard library. Tested on Windows 11 with Python 3.13.5. See [requirements.txt](requirements.txt) for pinned dependencies.

## Project Structure

```text
Classical-CV-Object-Detection/
├── main.py                              # Command-line entry point (tracked)
├── requirements.txt                     # Pinned runtime dependencies (tracked)
├── .gitignore                           # Ignore rules for caches, venv, local assets (tracked)
├── README.md                            # Project documentation (tracked)
├── src/                                 # Core pipeline modules (tracked)
│   ├── __init__.py
│   ├── config.py                        # Validated pipeline configuration
│   ├── image_io.py                      # Image loading, scaling, ROI selection
│   ├── segmentation.py                  # Border/spatial Lab search, back-proj, watershed
│   ├── features.py                      # Masked HSV, shape, and texture descriptors
│   ├── matching.py                      # Weighted similarity, Unknown rejection, reconciliation
│   └── visualization.py                 # Annotated image rendering and JSON export
├── evaluation/
│   └── ground_truth.json                # Evaluation-only boxes and ROIs (tracked)
├── scripts/
│   └── evaluate_benchmark.py            # IoU evaluation and CPU benchmark runner (tracked)
├── tests/                               # Unit and regression suite (tracked)
│   ├── __init__.py
│   ├── test_config.py
│   ├── test_image_io.py
│   ├── test_segmentation.py
│   ├── test_features.py
│   ├── test_matching.py
│   └── test_regression_step7.py
├── data/                                # .gitkeep tracked; input photos local-only (ignored)
├── outputs/                             # .gitkeep tracked; generated results local-only (ignored)
├── docs/prompts/                        # Local-only prompt specification (ignored)
│   └── Classical_CV_Object_Detection.md
└── .venv/                               # Local-only Python virtual environment (ignored)
```

## Installation

```bash
git clone https://github.com/MKCodeMaker/Classical-CV-Object-Detection.git
cd Classical-CV-Object-Detection
python -m venv .venv
```

Activate the virtual environment:

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Usage

Place your own photograph in `data/`, for example `data/input.jpg`. Use two visually distinct object categories, preferably on a plain background with even lighting.

### Interactive mode

```bash
python main.py --image data/input.jpg --labels Bowl Container --output-dir outputs/demo
```

Draw a box around one representative bowl and press Enter or Space. Repeat for one container. Replace the category names with those in your photograph.

### Headless mode

For a reproducible run, provide both reference boxes in original image coordinates `(x, y, width, height)`:

```bash
python main.py --image data/demo1.jpg.jpeg --labels Bowl Container --roi1 290 660 535 540 --roi2 1080 1060 450 460 --output-dir outputs/demo
```

This example uses the original evaluation photograph, which is not included in the repository. For your own image, replace the path, labels, and coordinates. Use `--max-dim 640` for a smaller working resolution or `--debug-segmentation` to save diagnostic masks. Run `python main.py --help` for all options.

## Outputs

| File | Description |
| --- | --- |
| `annotated.png` | Original image with bounding boxes, labels, and similarity scores |
| `results.json` | Object counts, bounding boxes, per-category scores, decision reasons, diagnostics, and timings |

Both files are saved in the specified output directory. The input image remains unchanged in normal use.

## Evaluation Results

Evaluated on two real photographs using one-to-one bounding-box matching at IoU ≥ 0.50.

| Metric | Primary demonstration | Lighting stress test |
| --- | ---: | ---: |
| Correctly localized and labelled | 7/7 | 6/7 |
| Localization precision | 100% | 75% |
| Localization recall | 100% | 85.7% |
| Predicted bowl / container counts | 4 / 3 | 4 / 3 |
| Unknown detections | 0 | 1 |

The stress test produced two localization false positives and one false negative because of flash glare and a corner shadow. Both photographs gave the same localization results at working dimensions of 1024 and 640 pixels.

### CPU Performance

Measured on a Windows laptop using the lighting stress-test photograph (4000 × 3000), with 3 warm-up runs, 20 measured runs, and 12 OpenCV threads. Measurements were recorded at commit `98dd323`.

| Working resolution | Median algorithm time | P95 |
| --- | ---: | ---: |
| 1024 × 768 | 162.49 ms | 194.62 ms |
| 640 × 480 | 52.83 ms | 56.02 ms |

Algorithm timings exclude image I/O, reference selection, and output writing. Cumulative process peak working-set memory across benchmark configurations was approximately 139–144 MB. Physical edge hardware was not tested.

## Testing

```bash
python -m unittest discover -s tests -v
```

The final development run reported 56 passing tests. To reproduce the real-photo evaluation, supply the original photographs referenced in [evaluation/ground_truth.json](evaluation/ground_truth.json), then run:

```bash
python scripts/evaluate_benchmark.py --output-dir outputs/final_demo --skip-benchmarks
```

Omit `--skip-benchmarks` to also benchmark the primary demonstration image. The original photographs and generated outputs are kept local and are not included in the repository.

## Limitations and Disclosures

- Requires one manually selected reference object per category in the input image.
- Strong shadows, reflections, severe occlusion, or visually similar categories can reduce accuracy.
- The assessment requested 4–5 objects per category; the demonstration contains 4 bowls and 3 containers, so this requirement is only partially met.
- Results are from two photographs after development fixes, not evidence of generalization. OpenCV window creation was verified; manual ROI interaction remains unverified.
- Implementation, testing, and documentation were developed with AI engineering assistance using Antigravity and reviewed iteratively.
