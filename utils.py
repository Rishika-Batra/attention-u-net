"""
utils.py
--------
Shared utility helpers for the Attention U-Net project.

Provides:
  - set_seed()        — cross-library reproducibility
  - AverageMeter      — running-mean tracker
  - compute_iou()     — per-class and mean IoU
  - save_checkpoint() — persist model state
  - load_checkpoint() — restore model state

Author : Staff-Level ML Engineer
Project: Attention U-Net — Pascal VOC 2012 (10 classes)
"""

from __future__ import annotations

import logging
import os
import random
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    """
    Set random seeds across all libraries used in the project.

    Parameters
    ----------
    seed : int
        Master seed value.  Must be the same value used at every entry point
        (train.py, test.py, visualize.py) to guarantee reproducible results.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Deterministic algorithms — minor speed trade-off for reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info("Random seed set to %d across random / numpy / torch.", seed)


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

class AverageMeter:
    """
    Computes and stores the running average of a scalar metric.

    Typical usage::

        loss_meter = AverageMeter("Loss")
        for batch in loader:
            loss = compute_loss(batch)
            loss_meter.update(loss.item(), n=len(batch))
        print(loss_meter)   # AverageMeter(Loss: avg=0.3214, count=500)
    """

    def __init__(self, name: str = "Metric") -> None:
        self.name = name
        self.reset()

    def reset(self) -> None:
        """Reset all accumulators to zero."""
        self.val: float = 0.0
        self.avg: float = 0.0
        self.sum: float = 0.0
        self.count: int = 0

    def update(self, val: float, n: int = 1) -> None:
        """
        Update the meter with a new value.

        Parameters
        ----------
        val : float
            Mean value for the current batch.
        n   : int
            Number of samples in the current batch.
        """
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __repr__(self) -> str:
        return (
            f"AverageMeter({self.name}: "
            f"val={self.val:.4f}, avg={self.avg:.4f}, count={self.count})"
        )


def compute_iou(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    ignore_index: int = 255,
) -> Tuple[np.ndarray, float]:
    """
    Compute per-class IoU and mean IoU over a batch.

    Uses the standard intersection-over-union formula:
        IoU_c = TP_c / (TP_c + FP_c + FN_c)

    Parameters
    ----------
    preds        : (N, H, W) long tensor — argmax predictions.
    targets      : (N, H, W) long tensor — ground-truth labels.
    num_classes  : int — number of valid classes.
    ignore_index : int — label value to exclude from calculation.

    Returns
    -------
    class_iou : np.ndarray of shape (num_classes,)
    mean_iou  : float
    """
    assert preds.shape == targets.shape, (
        f"Shape mismatch: preds={preds.shape}, targets={targets.shape}"
    )

    # Move to CPU for numpy ops
    preds = preds.cpu().numpy().astype(np.int64)
    targets = targets.cpu().numpy().astype(np.int64)

    # Build confusion matrix: rows = true class, cols = pred class
    mask = targets != ignore_index
    conf_matrix = np.bincount(
        num_classes * targets[mask] + preds[mask],
        minlength=num_classes ** 2,
    ).reshape(num_classes, num_classes)

    # IoU per class
    tp = np.diag(conf_matrix)
    fp = conf_matrix.sum(axis=0) - tp
    fn = conf_matrix.sum(axis=1) - tp
    denominator = tp + fp + fn

    with np.errstate(divide="ignore", invalid="ignore"):
        class_iou = np.where(denominator > 0, tp / denominator, np.nan)

    mean_iou = float(np.nanmean(class_iou))
    return class_iou, mean_iou


def compute_pixel_accuracy(
    preds: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = 255,
) -> float:
    """
    Compute overall pixel-level accuracy.

    Parameters
    ----------
    preds        : (N, H, W) long tensor — argmax predictions.
    targets      : (N, H, W) long tensor — ground-truth labels.
    ignore_index : int — label value to exclude.

    Returns
    -------
    accuracy : float in [0, 1]
    """
    mask = targets != ignore_index
    correct = (preds[mask] == targets[mask]).sum().item()
    total = mask.sum().item()
    return correct / total if total > 0 else 0.0


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def save_checkpoint(
    state: Dict,
    checkpoint_dir: str,
    filename: str,
) -> None:
    """
    Persist training state to disk.

    Parameters
    ----------
    state          : dict containing model state_dict, optimizer state, epoch,
                     best_miou, and any other metadata.
    checkpoint_dir : directory where the file will be written.
    filename       : file name (e.g. "best_model.pth").
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, filename)
    torch.save(state, path)
    logger.info("Checkpoint saved → %s", path)


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: torch.device = torch.device("cpu"),
) -> Dict:
    """
    Restore model (and optionally optimizer) state from a checkpoint file.

    Parameters
    ----------
    path      : absolute or relative path to the .pth file.
    model     : the model instance to load weights into.
    optimizer : if provided, optimizer state is also restored.
    device    : map location for the loaded tensors.

    Returns
    -------
    state : the full checkpoint dict (contains epoch, best_miou, etc.)
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    state = torch.load(path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    logger.info(
        "Loaded model weights from %s (epoch %d, best mIoU=%.4f)",
        path,
        state.get("epoch", -1),
        state.get("best_miou", float("nan")),
    )

    if optimizer is not None and "optimizer_state_dict" in state:
        optimizer.load_state_dict(state["optimizer_state_dict"])
        logger.info("Optimizer state restored.")

    return state


# ---------------------------------------------------------------------------
# Device resolution
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    """
    Resolve the best available compute device.

    Returns
    -------
    device : torch.device — "cuda", "mps" (Apple Silicon), or "cpu".
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(
            "CUDA device: %s (compute capability %s)",
            torch.cuda.get_device_name(0),
            torch.cuda.get_device_capability(0),
        )
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("Using Apple Silicon MPS device.")
    else:
        device = torch.device("cpu")
        logger.warning("No GPU found — falling back to CPU. Training will be slow.")
    return device
