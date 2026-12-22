# Leaf Count Estimation — Multi-Architecture CNN Framework

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![torchvision](https://img.shields.io/badge/torchvision-0.15%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/vision/stable/index.html)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A modular PyTorch framework for **estimating visible leaf counts from plant images** via transfer learning regression. Supports training, evaluation, inference, checkpoint resumption, and structured benchmarking across five pretrained CNN backbones through a single CLI and Colab-compatible notebook.

> Originally developed as a research notebook during an internship at **IIT Roorkee**, then refactored into a reusable multi-architecture pipeline with automated experiment tracking and cross-model comparison.

---

## Visual Results

**Best recorded model — EfficientNet-B0** (MAE `0.1714` · RMSE `0.2301` · R² `0.9986` on the 20% validation split):

| Predicted vs. Actual Leaf Count | Training & Validation Loss (MAE) |
| :---: | :---: |
| ![EfficientNet-B0 Predicted vs Actual](assets/results/efficientnet_b0/predictions_scatter.png) | ![EfficientNet-B0 Training History](assets/results/efficientnet_b0/training_history.png) |

<details>
<summary><b>View EfficientNet-B0 Error Distribution</b></summary>
<p align="center">
  <img src="assets/results/efficientnet_b0/error_distribution.png" alt="EfficientNet-B0 Error Distribution" width="720" />
</p>
</details>

- **Scatter plot:** Predictions cluster tightly along the `y = x` diagonal across leaf counts from ~1 to 40.
- **Loss curve:** Training and validation L1 (MAE) loss decrease smoothly across 25 epochs, reaching the best validation loss at epoch **23**.
- **Error distribution:** Residuals (`predicted − actual`) are narrowly centered near zero, consistent with the low MAE (`0.1714`) and RMSE (`0.2301`).

### Plots Across All Architectures

Diagnostic figures (`training_history.png`, `predictions_scatter.png`, and `error_distribution.png`) are committed for all five supported backbones:

| Architecture | Directory | Plots |
| --- | --- | --- |
| **EfficientNet-B0** | [`assets/results/efficientnet_b0/`](assets/results/efficientnet_b0/) | [Loss](assets/results/efficientnet_b0/training_history.png) · [Scatter](assets/results/efficientnet_b0/predictions_scatter.png) · [Errors](assets/results/efficientnet_b0/error_distribution.png) |
| **ResNet-50** | [`assets/results/resnet50/`](assets/results/resnet50/) | [Loss](assets/results/resnet50/training_history.png) · [Scatter](assets/results/resnet50/predictions_scatter.png) · [Errors](assets/results/resnet50/error_distribution.png) |
| **MobileNet-V3-Small** | [`assets/results/mobilenet_v3_small/`](assets/results/mobilenet_v3_small/) | [Loss](assets/results/mobilenet_v3_small/training_history.png) · [Scatter](assets/results/mobilenet_v3_small/predictions_scatter.png) · [Errors](assets/results/mobilenet_v3_small/error_distribution.png) |
| **ConvNeXt-Tiny** | [`assets/results/convnext_tiny/`](assets/results/convnext_tiny/) | [Loss](assets/results/convnext_tiny/training_history.png) · [Scatter](assets/results/convnext_tiny/predictions_scatter.png) · [Errors](assets/results/convnext_tiny/error_distribution.png) |
| **ResNet-18** *(plots only — see note below)* | [`assets/results/resnet18/`](assets/results/resnet18/) | [Loss](assets/results/resnet18/training_history.png) · [Scatter](assets/results/resnet18/predictions_scatter.png) · [Errors](assets/results/resnet18/error_distribution.png) |

---

## Table of Contents

- [Visual Results](#visual-results)
- [Problem Statement & Approach](#problem-statement--approach)
- [Dataset](#dataset)
- [Models & Pipeline](#models--pipeline)
- [Experiment Results](#experiment-results)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Configuration](#configuration)
- [Experiment Tracking](#experiment-tracking)
- [Project Structure](#project-structure)
- [Known Limitations & Future Work](#known-limitations--future-work)
- [License](#license)
- [Author & Attribution](#author--attribution)

---

## Problem Statement & Approach

Leaf counting is a foundational task in plant phenotyping, used as a proxy for plant health, growth stage, and yield potential. Manual counting from imagery is slow and error-prone at scale.

This project formulates leaf counting as a **single-output regression problem** rather than classification, preserving the ordinal relationship between leaf counts (`1`–`40`). Each pretrained ImageNet backbone has its classification head replaced with a single linear neuron (`nn.Linear(in_features, 1)`), trained with **L1 loss (MAE)**, **Adam** with weight decay (`1e-4`), **ReduceLROnPlateau** scheduling, and **early stopping**.

```mermaid
flowchart TD
    A["Dataset (CSV + Plant Images)"] --> B["Preprocessing & Augmentation (224×224, ImageNet norm)"]
    B --> C["Model Factory (src/model.py)"]
    C --> D["Training Loop (L1 Loss, Adam, LR Plateau, Early Stopping)"]
    D --> E["3-Tier Checkpointing (best / last / versioned)"]
    E --> F["Evaluation (MAE, RMSE, R² + 3 Diagnostic Plots)"]
    F --> G["Experiment Tracking (experiments/*.json + summary CSV)"]
    G --> H["Cross-Model Comparison (main.py --mode compare)"]
```

---

## Dataset

The dataset is **not committed** to the repository (`data/` is gitignored). As documented in [`notebooks/experimentation.ipynb`](notebooks/experimentation.ipynb), it contains:

- **2,976 training images** and **744 test images** across multiple crop types (mustard, wheat, okra, and others)
- **Leaf counts ranging from 1 to 40** per image, varying in lighting, angle, and background
- **80 / 20 train/validation split** (`VAL_SPLIT = 0.2`, `RANDOM_SEED = 42`) via `sklearn.model_selection.train_test_split`

### Expected Directory Layout

Place `leaf_estimation_dataset.zip` in `data/raw/` and extract it to `data/processed/` (or pass a custom location with `--data_path`):

```bash
unzip data/raw/leaf_estimation_dataset.zip -d data/processed/
```

```text
data/processed/leaf_estimation_dataset/
├── train/
│   ├── mustard/d01/mustard_d01_000.png
│   └── ...
├── test/
│   └── images/img_XXXXXX.png
├── train.csv          # columns: filename, leaf_count
└── test.csv           # column:  filename
```

On Google Colab, [`src/config.py`](src/config.py) automatically switches paths to `/content/leaf_estimation_dataset` and `/content/drive/MyDrive/leaf_estimation_dataset.zip`. Note that `src/utils.py` includes `extract_dataset()`, though `main.py` expects the dataset to already be extracted (or extracted via the notebook's setup cell).

### Preprocessing & Augmentation (`src/transforms.py`)

- **Training:** `Resize(224×224)` → `RandomHorizontalFlip(p=0.5)` → `RandomRotation(20°)` → `ColorJitter(brightness=0.2, contrast=0.2)` → `ToTensor()` → ImageNet normalization
- **Validation / Test:** `Resize(224×224)` → `ToTensor()` → ImageNet normalization (deterministic)

---

## Models & Pipeline

All five architectures are registered in `MODEL_REGISTRY` ([`src/config.py`](src/config.py)) and built by `create_model()` ([`src/model.py`](src/model.py)) with pretrained `torchvision` ImageNet weights:

| CLI Key | Architecture | Approx. Params | Replaced Head | Key Characteristic |
| --- | --- | :---: | --- | --- |
| `efficientnet_b0` | EfficientNet-B0 | ~5M | `model.classifier[-1]` | Compound scaling, best accuracy/size tradeoff |
| `resnet50` | ResNet-50 | ~25M | `model.fc` | Deeper residual backbone, higher capacity |
| `mobilenet_v3_small` | MobileNet-V3-Small | ~2.5M | `model.classifier[-1]` | Lightweight, mobile/edge-oriented |
| `convnext_tiny` | ConvNeXt-Tiny | ~28M | `model.classifier[-1]` | Modern pure-CNN backbone (2022) |
| `resnet18` | ResNet-18 | ~11M | `model.fc` | Fast, lightweight baseline (default in `config.py`) |

---

## Experiment Results

Metrics below are taken directly from [`experiments/experiment_summary.csv`](experiments/experiment_summary.csv) and [`experiments/experiment_summary.json`](experiments/experiment_summary.json) (ranked by validation MAE).

All four recorded runs used: **CUDA**, **Adam** (`lr=0.0005`, `weight_decay=0.0001`), **L1 loss**, **`batch_size=32`**, **`num_epochs=25`**, **`image_size=224`**, **`early_stopping_patience=7`**, **`lr_scheduler_patience=3`**, **`lr_scheduler_factor=0.5`**, **`pretrained=True`**, **`val_split=0.2`**.

| Model | MAE ↓ | RMSE ↓ | R² ↑ | Best Epoch | Run Timestamp |
| --- | :---: | :---: | :---: | :---: | --- |
| **EfficientNet-B0** (`efficientnet_b0`) | **0.1714** (`0.171368`) | **0.2301** (`0.230138`) | **0.9986** (`0.998612`) | 23 | `2026-05-25T17:35:11` |
| **ResNet-50** (`resnet50`) | 0.2240 (`0.224036`) | 0.4636 (`0.463555`) | 0.9944 (`0.994370`) | 25 | `2026-05-25T16:39:55` |
| **MobileNet-V3-Small** (`mobilenet_v3_small`) | 0.2490 (`0.249042`) | 0.3490 (`0.349048`) | 0.9968 (`0.996808`) | 24 | `2026-05-25T18:39:51` |
| **ConvNeXt-Tiny** (`convnext_tiny`) | 0.2605 (`0.260498`) | 1.1151 (`1.115103`) | 0.9674 (`0.967421`) | 24 | `2026-05-25T19:49:42` |
| **ResNet-18** (`resnet18`) | *Not recorded* | *Not recorded* | *Not recorded* | *—* | *Plots only — see note* |

> **Notes on recorded artifacts:**
> - **ResNet-18 (`resnet18`):** Diagnostic plots exist in [`assets/results/resnet18/`](assets/results/resnet18/), but no `resnet18_experiment.json` is present in `experiments/`, and `resnet18` is not included in `experiment_summary.csv` / `experiment_summary.json` (`total_experiments: 4`). Its `training_history.png` shows 18 epochs starting at loss ~0.34 (consistent with a separate or earlier run prior to automated summary tracking). Numerical metrics are intentionally left unrecorded rather than estimated.
> - **`epochs_trained` field in JSON/CSV:** [`src/evaluate.py`](src/evaluate.py) reads `epoch` from the saved best checkpoint (`best_model.pth`) and writes that same value to both `epochs_trained` and `best_epoch`. Accordingly, the table above reports **Best Epoch**; for example, EfficientNet-B0's `training_history.png` shows the run continued through epoch 25 with its best validation checkpoint at epoch 23.
> - **ConvNeXt-Tiny RMSE:** Shows notably higher RMSE (`1.1151`) relative to its MAE (`0.2605`), indicating occasional large outlier errors despite strong median accuracy.

Full unrounded metrics, hyperparameters, and checkpoint paths are stored in [`experiments/`](experiments/).

---

## Getting Started

### Prerequisites

- Python **3.9+** (per [`requirements.txt`](requirements.txt))
- PyTorch **2.0+** and torchvision **0.15+** (`0.15+` is required for ConvNeXt pretrained weights)
- Optional: CUDA-capable GPU (automatically detected; falls back to CPU)

### Local Installation

```bash
# 1. Clone the repository
git clone https://github.com/decodeansh/Leaf-Counting-for-Plant-Growth-Analysis.git
cd Leaf-Counting-for-Plant-Growth-Analysis

# 2. Create and activate a virtual environment
python -m venv venv
# macOS / Linux:
source venv/bin/activate
# Windows (PowerShell):
venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Verify environment, torchvision architectures, and dataset path
python check_env.py
```

### Google Colab

Open [`notebooks/experimentation.ipynb`](notebooks/experimentation.ipynb) in Colab with a GPU runtime. Its setup cell installs:

```python
!pip install -q torch torchvision Pillow tqdm scikit-learn matplotlib seaborn pandas
```

---

## Usage

All commands below match the actual argument parsers in [`main.py`](main.py) and [`train_all_models.py`](train_all_models.py).

### 1. Train a Single Model

```bash
# Train with config.py defaults (MODEL_NAME=resnet18, epochs=20, lr=0.0005, batch_size=32, patience=5)
python main.py --mode train --model_name efficientnet_b0

# Override hyperparameters and dataset path
python main.py --mode train \
    --model_name efficientnet_b0 \
    --epochs 25 \
    --lr 0.0005 \
    --batch_size 32 \
    --patience 7 \
    --data_path data/processed/leaf_estimation_dataset

# Resume from the latest checkpoint (last_model.pth → best_model.pth → legacy flat paths)
python main.py --mode train --model_name efficientnet_b0 --resume
```

Outputs are isolated per model under `outputs/<model_name>/` (`logs/`, `plots/`, `predictions/`) and `saved_models/<model_name>/` (`best_model.pth`, `last_model.pth`, `checkpoints/`).

### 2. Evaluate a Trained Model

```bash
# Evaluate using the default best checkpoint (saved_models/<model_name>/best_model.pth)
python main.py --mode evaluate --model_name efficientnet_b0

# Evaluate a specific checkpoint
python main.py --mode evaluate \
    --model_name efficientnet_b0 \
    --checkpoint saved_models/efficientnet_b0/best_model.pth
```

Prints **MAE**, **RMSE**, and **R²**, saves `predictions_scatter.png` and `error_distribution.png` to `outputs/<model_name>/plots/`, writes `experiments/<model_name>_experiment.json`, and updates `experiments/experiment_summary.{json,csv}`.

### 3. Predict (Batch Test Set & Single Image)

```bash
# Generate outputs/<model_name>/predictions/submission.csv (columns: filename, predicted_leaf_count)
python main.py --mode predict --model_name efficientnet_b0

# Predict rounded leaf count for a single image (clipped to >= 0)
python main.py --mode predict_single \
    --model_name efficientnet_b0 \
    --image path/to/leaf.png
```

### 4. Train All Architectures Sequentially

```bash
# Runs resnet18, resnet50, efficientnet_b0, mobilenet_v3_small, convnext_tiny, then compares
python train_all_models.py

# Customize shared training settings (defaults shown)
python train_all_models.py --epochs 25 --batch_size 32 --lr 0.0005 --patience 7
```

### 5. Compare Recorded Experiments

```bash
python main.py --mode compare
```

Reads `experiments/experiment_summary.json` and prints a console table ranked by MAE.

### `main.py` CLI Reference

| Flag | Required | Default | Description |
| --- | :---: | --- | --- |
| `--mode` | Yes | — | `train`, `evaluate`, `predict`, `predict_single`, or `compare` |
| `--model_name` | No | `resnet18` | One of `resnet18`, `resnet50`, `efficientnet_b0`, `mobilenet_v3_small`, `convnext_tiny` |
| `--epochs` | No | `20` | Override `NUM_EPOCHS` |
| `--lr` | No | `0.0005` | Override `LEARNING_RATE` |
| `--batch_size` | No | `32` | Override `BATCH_SIZE` |
| `--patience` | No | `5` | Override `EARLY_STOPPING_PATIENCE` |
| `--resume` | No | `False` | Resume training from latest saved checkpoint |
| `--image` | No | — | Path to a single image (required for `predict_single`) |
| `--checkpoint` | No | `saved_models/<model>/best_model.pth` | Explicit checkpoint path override |
| `--data_path` | No | `data/processed/leaf_estimation_dataset` | Custom dataset root directory |

---

## Configuration

All defaults live in [`src/config.py`](src/config.py) and can be overridden via CLI flags without editing source files:

| Constant | Default | Description |
| --- | --- | --- |
| `MODEL_NAME` | `"resnet18"` | Default backbone from `SUPPORTED_MODELS` |
| `PRETRAINED` | `True` | Load ImageNet pretrained weights |
| `IMAGE_SIZE` | `224` | Input resolution (`224×224`) |
| `BATCH_SIZE` | `32` | Mini-batch size |
| `LEARNING_RATE` | `0.0005` | Initial Adam learning rate |
| `NUM_EPOCHS` | `20` | Maximum training epochs (`train_all_models.py` defaults to `25`) |
| `WEIGHT_DECAY` | `1e-4` | L2 regularization weight decay |
| `VAL_SPLIT` | `0.2` | Fraction of `train.csv` held out for validation |
| `NUM_WORKERS` | `2` | DataLoader worker processes |
| `EARLY_STOPPING_PATIENCE` | `5` | Epochs without val-loss improvement before stopping (`train_all_models.py` uses `7`) |
| `LR_SCHEDULER_PATIENCE` | `3` | Epochs before `ReduceLROnPlateau` lowers LR |
| `LR_SCHEDULER_FACTOR` | `0.5` | Multiplicative LR decay factor |
| `RANDOM_SEED` | `42` | Seed for Python, NumPy, and PyTorch (with deterministic cuDNN) |

---

## Experiment Tracking

After evaluation, [`src/experiment_tracker.py`](src/experiment_tracker.py) writes a per-model JSON file under `experiments/` (example below matches [`experiments/efficientnet_b0_experiment.json`](experiments/efficientnet_b0_experiment.json)):

```json
{
  "model_name": "efficientnet_b0",
  "model_description": "EfficientNet-B0 — efficient scaling",
  "timestamp": "2026-05-25T17:35:11.445681",
  "metrics": {
    "mae": 0.17136764406357835,
    "rmse": 0.23013762486726874,
    "r2": 0.9986123401130256
  },
  "epochs_trained": 23,
  "best_epoch": 23,
  "checkpoint_path": "saved_models/efficientnet_b0/best_model.pth",
  "hyperparameters": {
    "learning_rate": 0.0005,
    "batch_size": 32,
    "weight_decay": 0.0001,
    "num_epochs": 25,
    "image_size": 224,
    "early_stopping_patience": 7,
    "lr_scheduler_patience": 3,
    "lr_scheduler_factor": 0.5,
    "pretrained": true,
    "val_split": 0.2
  },
  "device": "cuda"
}
```

It also aggregates all `*_experiment.json` files into:
- [`experiments/experiment_summary.json`](experiments/experiment_summary.json)
- [`experiments/experiment_summary.csv`](experiments/experiment_summary.csv)

---

## Project Structure

```text
Leaf-Counting-for-Plant-Growth-Analysis/
├── assets/
│   └── results/                          # Committed evaluation figures (3 PNGs per model)
│       ├── convnext_tiny/
│       ├── efficientnet_b0/
│       ├── mobilenet_v3_small/
│       ├── resnet18/
│       └── resnet50/
├── experiments/                          # Committed benchmark metadata & summaries
│   ├── convnext_tiny_experiment.json
│   ├── efficientnet_b0_experiment.json
│   ├── mobilenet_v3_small_experiment.json
│   ├── resnet50_experiment.json
│   ├── experiment_summary.csv
│   └── experiment_summary.json
├── notebooks/
│   └── experimentation.ipynb             # Colab-compatible walkthrough notebook
├── src/
│   ├── __init__.py
│   ├── checkpoint_manager.py             # Best / last / versioned checkpoints & resume
│   ├── config.py                         # Central config, model registry, dynamic paths
│   ├── dataset.py                        # LeafDataset, LeafTestDataset & DataLoader factories
│   ├── evaluate.py                       # Validation evaluation, plots & tracker hook
│   ├── experiment_tracker.py             # Per-model JSON logging & comparison table
│   ├── metrics.py                        # MAE / RMSE / R² & Matplotlib/Seaborn plots
│   ├── model.py                          # Multi-architecture regression model factory
│   ├── predict.py                        # Single-image & batch CSV inference
│   ├── train.py                          # Training loop, LR scheduler & early stopping
│   ├── transforms.py                     # Train / val / test torchvision pipelines
│   └── utils.py                          # Directories, ZIP extraction, seeding, logging
├── check_env.py                          # PyTorch, CUDA, torchvision & dataset check
├── main.py                               # Unified CLI entry point
├── train_all_models.py                   # Sequential 5-model training & comparison runner
├── requirements.txt                      # Python dependencies
├── LICENSE                               # MIT License
├── .gitignore
└── README.md
```

*(Runtime directories `data/`, `saved_models/`, and `outputs/` are created automatically as needed and excluded via `.gitignore`.)*

---

## Known Limitations & Future Work

### Current Limitations
- **Single dataset** — trained on one multi-crop leaf estimation dataset; cross-dataset generalization may require fine-tuning.
- **No segmentation pre-step** — counts leaves directly from full images without isolating foliage from background clutter.
- **Fixed `224×224` input** — higher resolution may help separate densely packed or overlapping leaves.
- **Outlier errors in ConvNeXt-Tiny** — RMSE (`1.1151`) is notably higher than MAE (`0.2605`).
- **Missing ResNet-18 summary JSON** — evaluation plots are committed, but quantitative metrics need to be re-logged to complete the 5-model table.

### Roadmap
- [ ] Re-run ResNet-18 evaluation to record metrics in `experiments/`
- [ ] Grad-CAM visualization to inspect spatial regions driving predictions
- [ ] K-fold cross-validation for stronger statistical comparison
- [ ] Higher-resolution input experiments (`256×256` / `320×320`) and CutMix/MixUp augmentation
- [ ] ONNX export for lightweight deployment and API serving
- [ ] Interactive demo app (Streamlit or Gradio)

---

## License

This project is distributed under the **MIT License** — see [`LICENSE`](LICENSE) for full terms.

---

## Author & Attribution

- **Author:** Ansh Kumar — [@decodeansh](https://github.com/decodeansh)
- **Research context:** Originally developed during research at **IIT Roorkee**.

```bibtex
@misc{cnn-leaf-estimation,
  author = {Ansh Kumar},
  title  = {Leaf Count Estimation — Multi-Architecture CNN Framework},
  year   = {2026},
  note   = {Originally developed during research at IIT Roorkee.},
  url    = {https://github.com/decodeansh/Leaf-Counting-for-Plant-Growth-Analysis}
}
```

### Acknowledgements
- Pretrained ImageNet weights via **torchvision**
- **PyTorch**, **scikit-learn**, **Pandas**, **Matplotlib**, and **Seaborn**
- Original research context at **IIT Roorkee**
