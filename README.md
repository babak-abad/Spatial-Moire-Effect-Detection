# Spatial Moiré Effect Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)

A computer-vision project for **detecting the spatial moiré effect** — the wavy, rainbow-colored interference pattern that appears when you take a photograph of a computer screen with a digital camera.

## Table of Contents

- [What is the spatial moiré effect?](#what-is-the-spatial-moiré-effect)
- [Why detect it?](#why-detect-it)
- [How it works](#how-it-works)
- [Planned project structure](#planned-project-structure)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Dataset and splits](#dataset-and-splits)
- [Documentation](#documentation)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

## What is the spatial moiré effect?

When a digital camera photographs a computer screen, two fine, regular grids are effectively superimposed:

1. the **display pixel grid** — the repeating RGB subpixel pattern of the screen, and
2. the **camera sensor grid** — the photosite (Bayer) pattern of the camera.

Because the two grids almost always differ slightly in pitch or orientation, their superimposition causes *spatial aliasing*. The result is a **moiré pattern**: large, low-frequency wavy bands, stripes, or rainbow-colored fringes that appear in the photograph even though nothing of the sort is visible on the physical screen — the same effect you see when two window screens or sheer fabrics overlap.

```mermaid
flowchart LR
    A["Display pixel grid<br/>(fine, regular RGB subpixel pattern)"]
    B["Camera sensor grid<br/>(fine, regular photosite / Bayer pattern)"]
    A --> C["Superimposition<br/>(slight pitch or angle difference)"]
    B --> C
    C --> D["Spatial aliasing"]
    D --> E["Moiré pattern<br/>wavy bands and rainbow-colored fringes<br/>(much coarser than either grid)"]
    style E fill:#e65100,stroke:#e65100,color:#ffffff
```

The moiré pattern acts as a **beat pattern** between the two grids — its spatial frequency equals the small difference between the screen's and the sensor's effective sampling frequencies, which is why the artifacts are far coarser than either grid.

This project targets the *spatial* (still-image) variant of the effect. Temporal moiré — the flicker seen in videos of screens — is out of scope.

## Why detect it?

- **Image quality screening** — automatically flag photographs of screens whose quality is degraded by moiré.
- **Dataset curation** — find and filter moiré-corrupted screen photographs in large image collections.
- **Photo forensics** — moiré artifacts are physical evidence that an image is a *photo of a display* rather than a direct screenshot.
- **Preprocessing for removal** — reliable detection is the first stage of any moiré-removal or restoration pipeline.

## How it works

The project follows a simple, high-level pipeline:

```mermaid
flowchart LR
    A["Input image<br/>(photo of a screen)"]
    B["Preprocessing<br/>decode, grayscale, normalization"]
    C["Moiré artifact analysis<br/>locate periodic, wavy artifacts"]
    D["Detection result<br/>presence score, artifact mask,<br/>annotated overlay"]
    A --> B --> C --> D
    style A fill:#0d47a1,stroke:#0d47a1,color:#ffffff
    style D fill:#1b5e20,stroke:#1b5e20,color:#ffffff
```

The concrete detection techniques are under active development — see the [roadmap](#roadmap) for the current status.

## Planned project structure

```
Spatial-Moire-Effect-Detection/
├── src/
│   └── spatial_moire/          # Core detection package
│       ├── io/                 # Image loading & preprocessing
│       ├── analysis/           # Moiré artifact analysis
│       └── reporting/          # Visualization & result export
├── tests/                      # Unit and integration tests
├── assets/
│   └── samples/                # Sample screen-photographed images
├── docs/                       # Additional documentation
├── requirements.txt            # Project dependencies (planned)
├── LICENSE
└── README.md
```

## Getting started

**Prerequisites:** [Python 3.12](https://www.python.org/) or newer.

```bash
# 1. Clone the repository
git clone https://github.com/babak-abad/Spatial-Moire-Effect-Detection.git
cd Spatial-Moire-Effect-Detection

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate         # Windows
source .venv/bin/activate      # Linux / macOS

# 3. Install dependencies (torch, torchvision, imgaug, matplotlib, tqdm, ...)
pip install -r requirements.txt
```

> **Project status:** the moiré synthesis / augmentation library and the ResNet-18 baseline pipeline (training, evaluation, offline sample generation, augmentation preview) are implemented in `src/` with sanity tests in `tests/`; a packaged release is still pending. Code lands on the [`dev`](https://github.com/babak-abad/Spatial-Moire-Effect-Detection/tree/dev) branch first.

## Usage

Run the scripts from the repository root inside the activated environment. The
dataset source folder lists — including the per-class train / val / test
assignments — come from `src/config.py` (see [Dataset and splits](#dataset-and-splits)).

```bash
# Train, validate and test-evaluate the ResNet-18 baseline in one run
# (writes best_model.pt, history.json, training_curves.png,
# training_report.html and, when the test folder lists hold a source,
# test_metrics.json + patch_confusion_matrix.png + image_confusion_matrix.png
# into results/baseline_resnet18)
python src/train_baseline.py

# Patch (tiled) variant: slice every image into the deterministic
# 224x224 / 96px patch grid over the 1024x1024 base image and train on
# single patches (same artifacts under results/baseline_resnet18_patches;
# moire / group augmentation is off)
python src/train_baseline.py --patches

# Re-evaluate the trained checkpoint on the config test folder lists
# (test_metrics.json + patch_confusion_matrix.png + image_confusion_matrix.png
# next to the checkpoint)
python src/evaluate.py

# Re-evaluate the patch-mode checkpoint (looks in the patch-mode output dir)
python src/evaluate.py --patches

# Ad hoc / cross-dataset check on explicit folder pairs — e.g. the
# foreign UHDM test split (writes results/uhdm_eval)
python src/evaluate.py --clean-folders datasets/UHDM/test/gt --moire-folders datasets/UHDM/test/moire --output-dir results/uhdm_eval

# Generate offline synthetic moiré samples from clean sources
python src/generate_moire_samples.py

# Render the HTML gallery of the training augmentation behavior
python src/preview_train_augmentation.py
```

Per-epoch validation and the final test evaluation follow the val / test
folder lists in `src/config.py`: with no validation source training runs
without validation (the checkpoint is the final epoch); with no test source
the test evaluation is skipped. Every run also writes
`training_report.html` — a self-contained summary (run settings, per-epoch
history, best checkpoint, the held-out test evaluation split into the
patch-level and image-level sections with both confusion matrices, and the
PNG figures embedded as base64) that renders offline with no external
resources.

Every evaluation stage is sliding-window based in both modes: per-epoch
validation scores every patch of the full per-image grid (`evaluate_patches`
— no window or patch selection), and the held-out test evaluation runs one
sliding-window pass of the best checkpoint reporting both the patch-level
metrics (`evaluate_patches`) and the whole-image decisions (`evaluate_images`:
an image counts as moire when more than `PATCH_MOIRE_COUNT_THRESHOLD` of its
grid windows are individually predicted moire). The reported loss is the
mean per-patch BCE. Patch fetches decode each source image to its base form
once per DataLoader worker and crop the grid patches from a bounded FIFO
cache of `PATCH_BASE_CACHE_SIZE` decoded bases (0 disables it) —
pixel-identical to re-decoding per patch, but one decode per image instead
of one per patch on the full-grid passes.

Useful flags: `--epochs`, `--batch-size`, `--seed` (train — fixes the
augmentation and DataLoader draws for reproducibility), `--patches` (train —
the patch-grid mode above; evaluate — look for the checkpoint in the
patch-mode output dir), `--moire-augment-prob`, `--group-augment`,
`--threshold` (per-patch moire probability of the sliding-window
evaluation), `--patch-count-threshold` (whole-image criterion — an image
counts as moire when more than this many windows are moire), `--model-dir`,
`--clean-folders`, `--moire-folders`,
`--output-dir`, `--threshold` (evaluate — checkpoint evaluation on the
config test folder lists or on explicit clean/moire folder pairs),
`--sampling`, `--groups` (sample generation), `--num-scenes`, `--passes`
(preview).

## Dataset and splits

The baseline consumes two **independent per-class folder pools** configured in
`src/config.py` — `CLEAN_IMAGE_FOLDERS*` (65 folders, 3583 clean / gt images)
and `MOIRE_IMAGE_FOLDERS*` (104 folders, 3545 real-moire images) — with no
pairing between them. Six explicit folder lists
(`*_IMAGE_FOLDERS_{TRAIN,VAL,TEST}`) assign every source folder to its split:
`split_datasets` collects each list in (folder, filename) order, giving
**6000 / 808 / 320 samples** — train 3000 clean + 3000 moire (exactly 50 / 50
by construction, and 50 / 50 in every train batch via balanced batches), val
423 clean + 385 moire, test 160 clean + 160 moire. The split is the folder
assignment alone — deterministic, with no seed, manifest or fractions — and
the val / test lists are optional: `python src/train_baseline.py` runs
training, per-epoch validation and the held-out test evaluation in one pass
and skips the validation / evaluation stage when its source lists are empty.
Full details: [`docs/dataset.md`](docs/dataset.md).

## Documentation

Detailed design documents live in [`docs/`](docs/):

- [`docs/dataset.md`](docs/dataset.md) — the dataset source folder pools and the explicit folder-list train / val / test split: the independent clean/moire pools, the six per-class-split folder lists, how training / evaluation consume them, and the tuning guide.
- [`docs/augmentation.md`](docs/augmentation.md) — the label-preserving, class-aware augmentation pipeline: weighted type sampling and procedural moiré synthesis that only ever adds a pattern to moire-class fetches, plus the six seeded capture-style augmentation groups that corrupt pixels without ever moving the clean/moire label, with flow diagrams, the `apply_group_augmentation` algorithm, CLI flags, and a tuning guide.
- [`docs/moire_types.md`](docs/moire_types.md) — the canonical catalogue of the nine moiré effect types: physical causes, visual signatures, prevalence weights, and their mapping onto the synthesis generators.

## Roadmap

- [ ] Image loading and preprocessing utilities
- [ ] Moiré artifact detection engine (global presence score)
- [ ] Artifact localization (per-region masks)
- [ ] Annotated visual reports
- [ ] Command-line interface
- [ ] Sample dataset and benchmark metrics
- [ ] API documentation
- [ ] First packaged release (PyPI)

## Contributing

Contributions are welcome! Please open an issue first to discuss your idea, then submit a pull request targeting the `dev` branch.

## License

Distributed under the MIT License. See [LICENSE](LICENSE) for details.

Copyright (c) 2026 Babak Abad
