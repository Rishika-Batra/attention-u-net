"""
config.py
---------
Central configuration for the Attention U-Net Semantic Segmentation project.

All hyperparameters, file paths, dataset class mappings, and hardware toggles
are defined here. No magic numbers should appear in any other module.

Author : Staff-Level ML Engineer
Project: Attention U-Net — Pascal VOC 2012 (10 classes)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# Dataset class mapping
# ---------------------------------------------------------------------------
# Pascal VOC 2012 has 21 classes (background + 20 objects).
# We remap to 10 classes by selecting a representative subset.
# Class index 255 is the VOC "ignore/boundary" label → mapped to 0 (background).

VOC_CLASS_NAMES: List[str] = [
    "background",   # 0
    "person",       # 1
    "car",          # 2
    "dog",          # 3
    "cat",          # 4
    "bird",         # 5
    "horse",        # 6
    "sheep",        # 7
    "cow",          # 8
    "aeroplane",    # 9
]

# Mapping from original VOC class index (0-20) to our 10-class scheme.
# VOC original indices:
#   0=background, 1=aeroplane, 2=bicycle, 3=bird, 4=boat, 5=bottle,
#   6=bus, 7=car, 8=cat, 9=chair, 10=cow, 11=diningtable, 12=dog,
#   13=horse, 14=motorbike, 15=person, 16=pottedplant, 17=sheep,
#   18=sofa, 19=train, 20=tvmonitor, 255=border/ignore
VOC_TO_10CLASS: Dict[int, int] = {
    0: 0,    # background → background
    1: 9,    # aeroplane  → aeroplane
    2: 0,    # bicycle    → background (not in our 10)
    3: 5,    # bird       → bird
    4: 0,    # boat       → background
    5: 0,    # bottle     → background
    6: 0,    # bus        → background
    7: 2,    # car        → car
    8: 4,    # cat        → cat
    9: 0,    # chair      → background
    10: 8,   # cow        → cow
    11: 0,   # diningtable→ background
    12: 3,   # dog        → dog
    13: 6,   # horse      → horse
    14: 0,   # motorbike  → background
    15: 1,   # person     → person
    16: 0,   # pottedplant→ background
    17: 7,   # sheep      → sheep
    18: 0,   # sofa       → background
    19: 0,   # train      → background
    20: 0,   # tvmonitor  → background
    255: 0,  # border/ignore → background
}

# Colour palette for visualisation (BGR for OpenCV, RGB for matplotlib)
CLASS_COLORS: List[Tuple[int, int, int]] = [
    (0,   0,   0),    # 0: background  — black
    (220, 20,  60),   # 1: person      — crimson
    (0,   0,   142),  # 2: car         — dark blue
    (102, 51,  0),    # 3: dog         — brown
    (0,   128, 0),    # 4: cat         — green
    (128, 0,   128),  # 5: bird        — purple
    (250, 170, 30),   # 6: horse       — amber
    (107, 142, 35),   # 7: sheep       — olive
    (70,  130, 180),  # 8: cow         — steel blue
    (0,   60,  100),  # 9: aeroplane   — navy
]


# ---------------------------------------------------------------------------
# Main configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class Config:
    """
    Centralised project configuration.

    All values can be overridden via environment variables or argparse at
    runtime.  Prefer ENV vars for CI/CD pipelines and argparse for quick
    local experiments.
    """

    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------
    data_root: str = field(
        default_factory=lambda: os.environ.get("VOC_DATA_ROOT", "./data")
    )
    checkpoint_dir: str = field(
        default_factory=lambda: os.environ.get("CHECKPOINT_DIR", "./checkpoints")
    )
    log_dir: str = field(
        default_factory=lambda: os.environ.get("LOG_DIR", "./logs")
    )
    output_dir: str = field(
        default_factory=lambda: os.environ.get("OUTPUT_DIR", "./outputs")
    )
    attention_map_dir: str = "outputs/attention_maps"
    confusion_matrix_path: str = "outputs/confusion_matrix.png"

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------
    dataset_year: str = "2012"
    num_classes: int = 10
    ignore_index: int = 255   # used in loss; we remap 255→0 in dataset

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    in_channels: int = 3
    base_channels: int = 64   # first encoder block channels; doubles each layer
    # Encoder channel progression: [64, 128, 256, 512, 1024]

    # ------------------------------------------------------------------
    # Training hyperparameters
    # ------------------------------------------------------------------
    seed: int = 42
    epochs: int = 50
    batch_size: int = 8
    num_workers: int = 4
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    lr_scheduler: str = "cosine"   # options: "cosine" | "step" | "plateau"
    lr_step_size: int = 20         # used if lr_scheduler == "step"
    lr_gamma: float = 0.5          # used if lr_scheduler == "step"
    early_stopping_patience: int = 10

    # ------------------------------------------------------------------
    # Data augmentation
    # ------------------------------------------------------------------
    img_height: int = 256
    img_width: int = 256
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)

    # ------------------------------------------------------------------
    # Hardware toggles
    # ------------------------------------------------------------------
    use_amp: bool = True        # Automatic Mixed Precision
    pin_memory: bool = True
    # device is resolved at runtime; do not set here

    # ------------------------------------------------------------------
    # Logging & checkpointing
    # ------------------------------------------------------------------
    log_interval: int = 10      # log every N batches
    save_best_only: bool = True
    best_checkpoint_name: str = "best_model.pth"
    last_checkpoint_name: str = "last_model.pth"

    # ------------------------------------------------------------------
    # Inference / test
    # ------------------------------------------------------------------
    inference_size: Tuple[int, int] = (256, 256)  # (H, W)
    # Target latency <50ms per image; measured via time.perf_counter()

    # ------------------------------------------------------------------
    # Visualisation
    # ------------------------------------------------------------------
    num_vis_samples: int = 8    # number of attention-map samples to save
    attention_alpha: float = 0.5  # blend weight for attention overlay

    def __post_init__(self) -> None:
        """Create output directories if they do not exist."""
        for d in [
            self.data_root,
            self.checkpoint_dir,
            self.log_dir,
            self.output_dir,
            self.attention_map_dir,
            "outputs",
        ]:
            os.makedirs(d, exist_ok=True)


# Module-level singleton — import this in all other modules
cfg = Config()
