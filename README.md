# Attention U-Net — Semantic Segmentation
# Pascal VOC 2012 · 10 Classes · Attention Gate Visualisation

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/pytorch-2.x-orange)
![License](https://img.shields.io/badge/license-MIT-green)

## Overview

This repository contains a **production-ready implementation of Attention U-Net** (Oktay et al., MIDL 2018) for semantic segmentation on Pascal VOC 2012 (10-class subset).

**Key architectural feature:** Every skip connection between encoder and decoder is gated by a learned *Attention Gate* that computes a spatial weight map α ∈ [0,1]^{H×W}. High values of α indicate regions the model focuses on (object boundaries, foreground), while low values suppress irrelevant background (sky, landscape).

### Architecture Diagram

```
Input (3×H×W)
     │
  [E0: 64] ──────────────────────── AG0 ──► [D0: 64]
     │ pool                                      │ up
  [E1: 128] ─────────────────── AG1 ──► [D1: 128]
     │ pool                                  │ up
  [E2: 256] ──────────── AG2 ──► [D2: 256]
     │ pool                            │ up
  [E3: 512] ──── AG3 ──► [D3: 512]
     │ pool              │ up
  [Bottleneck: 1024]
```

---

## File Structure

```
attention-u-net/
├── config.py       # All hyperparameters, paths, class mappings
├── dataset.py      # VOC Dataset + DataLoader factory
├── model.py        # AttentionGate, ConvBlock, AttentionUNet
├── train.py        # Training loop (AMP, checkpointing, TensorBoard)
├── test.py         # Evaluation: IoU, confusion matrix, latency
├── visualize.py    # Attention map overlays and grids
├── utils.py        # set_seed, AverageMeter, IoU, checkpoint helpers
├── requirements.txt
└── README.md
```

---

## Environment Setup

### 1. Create a virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Dataset: Pascal VOC 2012

### Option A — Auto-download (≈2 GB)

Pass `--download` on your first training run and the dataset is downloaded automatically:

```bash
python train.py --download --data-root ./data
```

### Option B — Manual download

1. Download **VOCtrainval_11-May-2012.tar** from the [official site](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/).
2. Extract to `./data/`:

```bash
tar -xf VOCtrainval_11-May-2012.tar -C ./data
```

Expected layout:

```
data/
└── VOCdevkit/
    └── VOC2012/
        ├── Annotations/
        ├── ImageSets/
        ├── JPEGImages/
        └── SegmentationClass/
```

### 10-Class Mapping

| ID | Class       | Original VOC ID |
|----|-------------|-----------------|
| 0  | background  | 0, 255          |
| 1  | person      | 15              |
| 2  | car         | 7               |
| 3  | dog         | 12              |
| 4  | cat         | 8               |
| 5  | bird        | 3               |
| 6  | horse       | 13              |
| 7  | sheep       | 17              |
| 8  | cow         | 10              |
| 9  | aeroplane   | 1               |

All other VOC classes are remapped to background (0).

---

## Training

### Quick start (all defaults from config.py)

```bash
python train.py --download
```

### Custom run

```bash
python train.py \
  --epochs 50 \
  --batch-size 8 \
  --lr 1e-4 \
  --scheduler cosine \
  --data-root ./data \
  --checkpoint-dir ./checkpoints \
  --log-dir ./logs
```

### Resume from checkpoint

```bash
python train.py --resume checkpoints/last_model.pth
```

### Disable Automatic Mixed Precision (AMP)

```bash
python train.py --no-amp
```

### TensorBoard

```bash
tensorboard --logdir ./logs
```

Then open `http://localhost:6006` in your browser.

---

## Evaluation

```bash
python test.py --checkpoint checkpoints/best_model.pth
```

Output files in `outputs/`:

| File | Description |
|------|-------------|
| `confusion_matrix.png` | Normalised confusion matrix heatmap |
| `metrics_report.txt` | mIoU, per-class IoU, pixel accuracy, latency |
| `qualitative/` | Side-by-side panels: input \| GT \| prediction |
| `attention_maps/` | Attention overlays per sample |

---

## Attention Map Visualisation

```bash
python visualize.py --num-samples 8
```

Generates in `outputs/attention_maps/`:
- `attention_sample_NNN.png` — 2×2 panel per sample (one per decoder level)
- `pure_heatmap_alpha_K_sample_NNN.png` — raw heatmaps without overlay
- `attention_grid_all_levels.png` — N×4 batch grid for all 4 attention levels

### What the attention maps show

| Level | Spatial Res | What it focuses on |
|-------|-------------|-------------------|
| alpha_3 | H/8 × W/8 | Semantic object blobs (coarse) |
| alpha_2 | H/4 × W/4 | Object regions, suppresses sky |
| alpha_1 | H/2 × W/2 | Boundary sharpening |
| alpha_0 | H   × W   | Fine-grained edge details |

---

## Key Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `img_height/width` | 256×256 | Input resolution |
| `base_channels` | 64 | First encoder block channels |
| `learning_rate` | 1e-4 | AdamW initial LR |
| `weight_decay` | 1e-5 | L2 regularisation |
| `batch_size` | 8 | Per-GPU batch size |
| `epochs` | 50 | Training epochs |
| `scheduler` | cosine | LR schedule |
| `use_amp` | True | Automatic Mixed Precision |
| `early_stopping_patience` | 10 | Patience epochs |

All values can be overridden via CLI arguments or environment variables.

---

## Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | 6 GB VRAM | 8–16 GB VRAM |
| RAM | 8 GB | 16 GB |
| Storage | 5 GB | 10 GB |

> **AMP note:** On CUDA GPUs, AMP reduces VRAM usage by ~30% and accelerates training by 1.5–2× with minimal impact on accuracy. Disable with `--no-amp` for CPU debugging.

---

## Expected Results

| Metric | Expected Range |
|--------|----------------|
| mIoU (val) | 45–60% |
| Pixel Accuracy | 85–90% |
| Inference latency (256×256, GPU) | < 20 ms |
| Inference latency (256×256, CPU) | 50–200 ms |

---

## Reproducibility

The `set_seed()` function in `utils.py` sets seeds for `random`, `numpy`, `torch`, and `torch.cuda`. Pass `--seed 42` (default) to guarantee identical results across runs.

```python
from utils import set_seed
set_seed(42)
```

---

## Reference

Oktay, O., Schlemper, J., Folgoc, L. L., Lee, M., Heinrich, M., Misawa, K., ... & Rueckert, D. (2018).  
**Attention U-Net: Learning Where to Look for the Pancreas.**  
*Medical Imaging with Deep Learning (MIDL), 2018.*  
[arXiv:1804.03999](https://arxiv.org/abs/1804.03999)
