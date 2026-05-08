"""
test.py
-------
Inference and evaluation script for the trained Attention U-Net.

Features
  - Loads the best checkpoint and runs full validation-set evaluation.
  - Measures per-image inference latency with time.perf_counter().
  - Reports: per-class IoU, mIoU, pixel accuracy.
  - Generates and saves a confusion matrix (seaborn heatmap).
  - Saves N qualitative prediction visualisations (image | GT | prediction).
  - Calls visualize.py helpers to overlay attention maps on predictions.

Usage
  python test.py --checkpoint checkpoints/best_model.pth

Author : Staff-Level ML Engineer
Project: Attention U-Net — Pascal VOC 2012 (10 classes)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from typing import List

import matplotlib
matplotlib.use("Agg")   # headless backend; no display required
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import CLASS_COLORS, VOC_CLASS_NAMES, cfg
from dataset import VOCSegmentationDataset, build_transforms
from model import build_model
from utils import (
    compute_iou,
    compute_pixel_accuracy,
    get_device,
    load_checkpoint,
    set_seed,
)
from visualize import AttentionMapVisualizer

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(log_dir: str) -> None:
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(os.path.join(log_dir, "test.log"), mode="a"),
        ],
    )


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Attention U-Net on Pascal VOC 2012 validation set."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=os.path.join(cfg.checkpoint_dir, cfg.best_checkpoint_name),
        help="Path to the model checkpoint (.pth).",
    )
    parser.add_argument(
        "--data-root", type=str, default=cfg.data_root,
        help=f"Root directory of the VOC dataset (default: {cfg.data_root}).",
    )
    parser.add_argument(
        "--batch-size", type=int, default=1,
        help="Batch size for inference (default: 1 for accurate latency measurement).",
    )
    parser.add_argument(
        "--workers", type=int, default=cfg.num_workers,
    )
    parser.add_argument(
        "--output-dir", type=str, default=cfg.output_dir,
        help=f"Directory for output files (default: {cfg.output_dir}).",
    )
    parser.add_argument(
        "--num-vis", type=int, default=cfg.num_vis_samples,
        help="Number of qualitative samples to visualise.",
    )
    parser.add_argument(
        "--seed", type=int, default=cfg.seed,
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

def mask_to_colour(mask: np.ndarray) -> np.ndarray:
    """
    Convert a (H, W) integer class mask to an (H, W, 3) uint8 RGB image.

    Parameters
    ----------
    mask : np.ndarray of shape (H, W) with values in [0, num_classes-1].

    Returns
    -------
    colour_img : np.ndarray of shape (H, W, 3) uint8 RGB.
    """
    colour_img = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls_id, colour in enumerate(CLASS_COLORS):
        colour_img[mask == cls_id] = colour
    return colour_img


def denormalise(tensor: torch.Tensor) -> np.ndarray:
    """
    Reverse ImageNet normalisation and convert to uint8 HWC numpy array.

    Parameters
    ----------
    tensor : (3, H, W) float32 tensor on CPU.

    Returns
    -------
    image  : (H, W, 3) uint8 numpy array.
    """
    mean = np.array(cfg.mean, dtype=np.float32)
    std = np.array(cfg.std, dtype=np.float32)
    img = tensor.numpy().transpose(1, 2, 0)   # CHW → HWC
    img = img * std + mean
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return img


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    conf_matrix: np.ndarray,
    class_names: List[str],
    save_path: str,
) -> None:
    """
    Plot and save a normalised confusion matrix as a seaborn heatmap.

    Parameters
    ----------
    conf_matrix  : (N, N) int64 array — raw counts.
    class_names  : list of class name strings.
    save_path    : output file path (.png).
    """
    # Normalise row-wise (per true class)
    row_sums = conf_matrix.sum(axis=1, keepdims=True).astype(np.float64)
    norm_cm = np.divide(
        conf_matrix.astype(np.float64),
        row_sums,
        out=np.zeros_like(conf_matrix, dtype=np.float64),
        where=row_sums != 0,
    )

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        norm_cm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        vmin=0.0,
        vmax=1.0,
    )
    ax.set_xlabel("Predicted Class", fontsize=13)
    ax.set_ylabel("True Class", fontsize=13)
    ax.set_title("Normalised Confusion Matrix — Attention U-Net", fontsize=15)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Confusion matrix saved → %s", save_path)


# ---------------------------------------------------------------------------
# Qualitative visualisation
# ---------------------------------------------------------------------------

def save_qualitative_samples(
    images: List[np.ndarray],
    gt_masks: List[np.ndarray],
    pred_masks: List[np.ndarray],
    output_dir: str,
    prefix: str = "sample",
) -> None:
    """
    Save side-by-side panels: original image | ground truth | prediction.

    Parameters
    ----------
    images     : list of (H, W, 3) uint8 RGB arrays.
    gt_masks   : list of (H, W) int arrays.
    pred_masks : list of (H, W) int arrays.
    output_dir : directory to save PNG files.
    prefix     : filename prefix.
    """
    os.makedirs(output_dir, exist_ok=True)
    legend_patches = [
        mpatches.Patch(color=np.array(c) / 255.0, label=n)
        for c, n in zip(CLASS_COLORS, VOC_CLASS_NAMES)
    ]

    for i, (img, gt, pred) in enumerate(zip(images, gt_masks, pred_masks)):
        gt_rgb = mask_to_colour(gt)
        pred_rgb = mask_to_colour(pred)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(img);      axes[0].set_title("Input Image");       axes[0].axis("off")
        axes[1].imshow(gt_rgb);   axes[1].set_title("Ground Truth");      axes[1].axis("off")
        axes[2].imshow(pred_rgb); axes[2].set_title("Prediction");        axes[2].axis("off")

        fig.legend(
            handles=legend_patches,
            loc="lower center",
            ncol=5,
            fontsize=8,
            bbox_to_anchor=(0.5, -0.05),
        )
        plt.suptitle(f"Attention U-Net — Sample {i + 1}", fontsize=13)
        plt.tight_layout()
        out_path = os.path.join(output_dir, f"{prefix}_{i + 1:03d}.png")
        plt.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close(fig)

    logger.info("Saved %d qualitative samples → %s", len(images), output_dir)


# ---------------------------------------------------------------------------
# Main evaluation routine
# ---------------------------------------------------------------------------

def main() -> None:
    """Entry point — load checkpoint, evaluate, report metrics, save visuals."""
    args = parse_args()
    setup_logging(cfg.log_dir)
    set_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    device = get_device()

    # ── Model ─────────────────────────────────────────────────────────────
    model = build_model(num_classes=cfg.num_classes).to(device)
    load_checkpoint(args.checkpoint, model, device=device)
    model.eval()

    # ── Data (validation split only) ─────────────────────────────────────
    val_dataset = VOCSegmentationDataset(
        root=args.data_root,
        image_set="val",
        transforms=build_transforms(train=False),
        download=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    # ── Inference & metric accumulation ───────────────────────────────────
    num_classes = cfg.num_classes
    conf_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    latencies: List[float] = []

    # Qualitative sample buffers
    sample_images: List[np.ndarray] = []
    sample_gts: List[np.ndarray] = []
    sample_preds: List[np.ndarray] = []

    # Attention map visualiser (collects attention maps from the model)
    attn_vis = AttentionMapVisualizer(
        model=model,
        output_dir=cfg.attention_map_dir,
        num_classes=num_classes,
    )

    logger.info("Running inference on %d samples …", len(val_dataset))

    with torch.no_grad():
        for batch_idx, (images, masks) in enumerate(val_loader):
            images_dev = images.to(device, non_blocking=True)
            masks_dev = masks.to(device, non_blocking=True)

            # ── Latency measurement ───────────────────────────────────────
            # Warm-up the GPU on first batch to avoid cold-start bias
            if batch_idx == 0 and device.type == "cuda":
                _ = model(images_dev)
                torch.cuda.synchronize()

            t_start = time.perf_counter()
            logits = model(images_dev)
            if device.type == "cuda":
                torch.cuda.synchronize()   # ensure GPU work is done before measuring
            t_end = time.perf_counter()

            latency_ms = (t_end - t_start) * 1000.0 / images.size(0)
            latencies.append(latency_ms)

            # ── Predictions ───────────────────────────────────────────────
            preds = torch.argmax(logits, dim=1)   # (B, H, W)

            # Accumulate confusion matrix
            preds_np = preds.cpu().numpy().astype(np.int64)
            masks_np = masks_dev.cpu().numpy().astype(np.int64)
            valid_mask = masks_np != 255
            np.add.at(
                conf_matrix,
                (masks_np[valid_mask], preds_np[valid_mask]),
                1,
            )

            # Collect qualitative samples
            if len(sample_images) < args.num_vis:
                for b in range(images.size(0)):
                    if len(sample_images) >= args.num_vis:
                        break
                    img_np = denormalise(images[b].cpu())
                    gt_np = masks_np[b]
                    pred_np = preds_np[b]
                    sample_images.append(img_np)
                    sample_gts.append(gt_np)
                    sample_preds.append(pred_np)

                    # Save attention map overlay for this sample
                    attn_maps = model.get_attention_maps()
                    attn_vis.save_attention_overlay(
                        image_np=img_np,
                        attention_maps=attn_maps,
                        sample_idx=len(sample_images),
                    )

    # ── Metrics ───────────────────────────────────────────────────────────
    tp = np.diag(conf_matrix)
    fp = conf_matrix.sum(axis=0) - tp
    fn = conf_matrix.sum(axis=1) - tp
    denom = tp + fp + fn

    with np.errstate(divide="ignore", invalid="ignore"):
        class_iou = np.where(denom > 0, tp / denom, np.nan)

    mean_iou = float(np.nanmean(class_iou))
    pixel_acc = tp.sum() / conf_matrix.sum()

    lat_arr = np.array(latencies)
    logger.info("=" * 60)
    logger.info("EVALUATION RESULTS — Attention U-Net")
    logger.info("=" * 60)
    logger.info("mIoU (mean over valid classes)   : %.4f", mean_iou)
    logger.info("Pixel Accuracy                   : %.4f", pixel_acc)
    logger.info(
        "Inference Latency (per image)    : mean=%.2f ms | p50=%.2f ms | p95=%.2f ms",
        lat_arr.mean(), np.percentile(lat_arr, 50), np.percentile(lat_arr, 95),
    )
    logger.info("-" * 60)
    logger.info("Per-class IoU:")
    for i, name in enumerate(VOC_CLASS_NAMES):
        iou_val = class_iou[i]
        val_str = f"{iou_val:.4f}" if not np.isnan(iou_val) else "N/A (no samples)"
        logger.info("  %-15s: %s", name, val_str)
    logger.info("=" * 60)

    # ── Confusion matrix ──────────────────────────────────────────────────
    cm_path = os.path.join(args.output_dir, "confusion_matrix.png")
    plot_confusion_matrix(conf_matrix, VOC_CLASS_NAMES, save_path=cm_path)

    # ── Qualitative panels ────────────────────────────────────────────────
    qual_dir = os.path.join(args.output_dir, "qualitative")
    save_qualitative_samples(
        sample_images, sample_gts, sample_preds, qual_dir
    )

    # ── Save metrics text report ──────────────────────────────────────────
    report_path = os.path.join(args.output_dir, "metrics_report.txt")
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("Attention U-Net — Evaluation Report\n")
        fh.write("=" * 60 + "\n")
        fh.write(f"Checkpoint : {args.checkpoint}\n")
        fh.write(f"mIoU       : {mean_iou:.4f}\n")
        fh.write(f"Pixel Acc  : {pixel_acc:.4f}\n")
        fh.write(
            f"Latency    : mean={lat_arr.mean():.2f}ms "
            f"p50={np.percentile(lat_arr,50):.2f}ms "
            f"p95={np.percentile(lat_arr,95):.2f}ms\n"
        )
        fh.write("\nPer-class IoU:\n")
        for i, name in enumerate(VOC_CLASS_NAMES):
            v = class_iou[i]
            fh.write(f"  {name:<15}: {v:.4f}\n" if not np.isnan(v) else f"  {name:<15}: N/A\n")
    logger.info("Metrics report saved → %s", report_path)


if __name__ == "__main__":
    main()
