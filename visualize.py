"""
visualize.py
------------
Attention map extraction and overlay visualisation for the Attention U-Net.

This module is responsible for producing the figures required in the 8-page
report, specifically:
  - Jet-coloured attention heatmaps per decoder level.
  - Heatmaps blended (alpha composite) on the input image.
  - A 2×4 grid showing all 4 attention levels for a single sample.
  - A batch grid of N samples × 4 attention levels.

All output is saved to ``outputs/attention_maps/``.

Key design decisions
  - We expose attention maps via ``model.get_attention_maps()`` (no hooks needed,
    since AttentionGate stores them in ``model._attention_maps`` during forward).
  - Attention maps are upsampled to the original image resolution with bilinear
    interpolation before overlaying, which matches the resolution used in the report.
  - The jet colourmap is used (cool→warm) to highlight high-attention regions.

Author : Staff-Level ML Engineer
Project: Attention U-Net — Pascal VOC 2012 (10 classes)
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from config import cfg

logger = logging.getLogger(__name__)

# Ordered from coarsest to finest attention level
ATTENTION_LEVEL_LABELS: List[str] = [
    "Level 3 (Coarse — H/8)",
    "Level 2 (Medium — H/4)",
    "Level 1 (Fine   — H/2)",
    "Level 0 (Finest — H/1)",
]

ATTENTION_KEYS_ORDERED: List[str] = ["alpha_3", "alpha_2", "alpha_1", "alpha_0"]


class AttentionMapVisualizer:
    """
    Handles all attention-map visualisation tasks.

    Parameters
    ----------
    model      : trained AttentionUNet; used to call get_attention_maps().
    output_dir : directory where all figures are saved.
    num_classes: number of segmentation classes (informational).
    alpha      : blending weight for the attention overlay (0=no overlay, 1=full).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        output_dir: str = cfg.attention_map_dir,
        num_classes: int = cfg.num_classes,
        alpha: float = cfg.attention_alpha,
    ) -> None:
        self.model = model
        self.output_dir = output_dir
        self.num_classes = num_classes
        self.alpha = alpha
        os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Core: single-sample overlay
    # ------------------------------------------------------------------

    def save_attention_overlay(
        self,
        image_np: np.ndarray,
        attention_maps: Dict[str, torch.Tensor],
        sample_idx: int,
        pred_mask: Optional[np.ndarray] = None,
    ) -> None:
        """
        Create and save a 2×2 panel (one subplot per attention level)
        showing the attention map overlaid on the input image.

        Parameters
        ----------
        image_np      : (H, W, 3) uint8 RGB input image.
        attention_maps: dict from ``model.get_attention_maps()``.
                        Keys: "alpha_3" … "alpha_0"; values: (B,1,h,w) tensors.
        sample_idx    : integer index used for the output filename.
        pred_mask     : optional (H, W) uint8 prediction mask (unused currently).
        """
        H, W = image_np.shape[:2]
        n_levels = len(ATTENTION_KEYS_ORDERED)
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()

        for ax_idx, (key, label) in enumerate(
            zip(ATTENTION_KEYS_ORDERED, ATTENTION_LEVEL_LABELS)
        ):
            if key not in attention_maps:
                axes[ax_idx].axis("off")
                continue

            # Extract first item in batch, squeeze channel dim → (h, w)
            attn: torch.Tensor = attention_maps[key][0, 0]   # (h, w)
            attn_np = attn.cpu().numpy()                      # float32 [0, 1]

            # Upsample to input resolution using OpenCV (faster than F.interpolate)
            attn_resized = cv2.resize(
                attn_np, (W, H), interpolation=cv2.INTER_LINEAR
            )

            # Normalise to [0, 255] for colourmap application
            attn_norm = (attn_resized - attn_resized.min()) / (
                attn_resized.max() - attn_resized.min() + 1e-8
            )
            heatmap_uint8 = (attn_norm * 255).astype(np.uint8)

            # Apply jet colourmap → (H, W, 3) uint8 BGR
            heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
            heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

            # Alpha blend: image_np * (1-α) + heatmap * α
            overlay = cv2.addWeighted(
                image_np,
                1 - self.alpha,
                heatmap_rgb.astype(np.uint8),
                self.alpha,
                0,
            )

            axes[ax_idx].imshow(overlay)
            axes[ax_idx].set_title(label, fontsize=11, fontweight="bold")
            axes[ax_idx].axis("off")

            # Inset colourbar
            sm = plt.cm.ScalarMappable(cmap="jet", norm=plt.Normalize(0, 1))
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=axes[ax_idx], fraction=0.046, pad=0.04)
            cbar.set_label("Attention weight", fontsize=8)

        plt.suptitle(
            f"Attention U-Net — Sample {sample_idx} Attention Maps",
            fontsize=14,
            fontweight="bold",
        )
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, f"attention_sample_{sample_idx:03d}.png")
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Attention overlay saved → %s", save_path)

    # ------------------------------------------------------------------
    # Batch grid: N samples across 4 attention levels
    # ------------------------------------------------------------------

    def save_attention_grid(
        self,
        images_np: List[np.ndarray],
        attention_maps_list: List[Dict[str, torch.Tensor]],
        filename: str = "attention_grid.png",
    ) -> None:
        """
        Save an (N × 4) grid showing attention maps for N samples,
        one column per attention level.

        Parameters
        ----------
        images_np            : list of N (H, W, 3) uint8 arrays.
        attention_maps_list  : list of N attention-map dicts.
        filename             : output filename.
        """
        n_samples = len(images_np)
        n_levels = len(ATTENTION_KEYS_ORDERED)

        fig, axes = plt.subplots(
            n_samples, n_levels + 1,   # +1 column for the input image
            figsize=(4 * (n_levels + 1), 3 * n_samples),
        )

        # Ensure axes is always 2D
        if n_samples == 1:
            axes = axes[np.newaxis, :]

        for row_idx, (image_np, attn_maps) in enumerate(
            zip(images_np, attention_maps_list)
        ):
            H, W = image_np.shape[:2]

            # Column 0: input image
            axes[row_idx, 0].imshow(image_np)
            axes[row_idx, 0].set_title("Input" if row_idx == 0 else "", fontsize=9)
            axes[row_idx, 0].axis("off")

            for col_idx, (key, label) in enumerate(
                zip(ATTENTION_KEYS_ORDERED, ATTENTION_LEVEL_LABELS),
                start=1,
            ):
                if key not in attn_maps:
                    axes[row_idx, col_idx].axis("off")
                    continue

                attn = attn_maps[key][0, 0].cpu().numpy()
                attn_resized = cv2.resize(attn, (W, H), interpolation=cv2.INTER_LINEAR)
                attn_norm = (attn_resized - attn_resized.min()) / (
                    attn_resized.max() - attn_resized.min() + 1e-8
                )
                heatmap_uint8 = (attn_norm * 255).astype(np.uint8)
                heatmap_rgb = cv2.cvtColor(
                    cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET),
                    cv2.COLOR_BGR2RGB,
                )
                overlay = cv2.addWeighted(
                    image_np, 1 - self.alpha, heatmap_rgb, self.alpha, 0
                )
                axes[row_idx, col_idx].imshow(overlay)
                if row_idx == 0:
                    short_label = label.split("—")[0].strip()
                    axes[row_idx, col_idx].set_title(short_label, fontsize=9)
                axes[row_idx, col_idx].axis("off")

        plt.suptitle(
            "Attention U-Net — Attention Map Grid (All Decoder Levels)",
            fontsize=13,
            fontweight="bold",
        )
        plt.tight_layout()
        grid_path = os.path.join(self.output_dir, filename)
        plt.savefig(grid_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Attention grid saved → %s", grid_path)

    # ------------------------------------------------------------------
    # Pure heatmap (no overlay) — useful for standalone report figures
    # ------------------------------------------------------------------

    def save_pure_heatmaps(
        self,
        attention_maps: Dict[str, torch.Tensor],
        sample_idx: int,
    ) -> None:
        """
        Save raw (unnormalised) attention heatmaps without image overlay.

        Useful for report figures where the attention weight distribution
        should be interpreted independently from the input.

        Parameters
        ----------
        attention_maps : dict from ``model.get_attention_maps()``.
        sample_idx     : integer index for filename.
        """
        for key, label in zip(ATTENTION_KEYS_ORDERED, ATTENTION_LEVEL_LABELS):
            if key not in attention_maps:
                continue

            attn = attention_maps[key][0, 0].cpu().numpy()   # (h, w)
            fig, ax = plt.subplots(1, 1, figsize=(5, 5))
            im = ax.imshow(attn, cmap="jet", vmin=0.0, vmax=1.0)
            ax.set_title(label, fontsize=11)
            ax.axis("off")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="α ∈ [0,1]")
            plt.tight_layout()
            fname = f"pure_heatmap_{key}_sample_{sample_idx:03d}.png"
            plt.savefig(os.path.join(self.output_dir, fname), dpi=150)
            plt.close(fig)


# ---------------------------------------------------------------------------
# Stand-alone visualisation script
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Stand-alone entry point to visualise attention maps for saved samples.

    Loads the best checkpoint, runs inference on the first N validation
    images, and saves attention overlays and the batch grid.
    """
    import sys
    import argparse
    from dataset import VOCSegmentationDataset, build_transforms
    from model import build_model
    from utils import get_device, load_checkpoint, set_seed

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    parser = argparse.ArgumentParser(description="Visualise Attention U-Net maps.")
    parser.add_argument(
        "--checkpoint",
        default=os.path.join(cfg.checkpoint_dir, cfg.best_checkpoint_name),
    )
    parser.add_argument("--data-root", default=cfg.data_root)
    parser.add_argument("--num-samples", type=int, default=cfg.num_vis_samples)
    parser.add_argument("--seed", type=int, default=cfg.seed)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()

    model = build_model(num_classes=cfg.num_classes).to(device)
    load_checkpoint(args.checkpoint, model, device=device)
    model.eval()

    val_dataset = VOCSegmentationDataset(
        root=args.data_root,
        image_set="val",
        transforms=build_transforms(train=False),
    )

    # Denormalise helper (mirrors test.py)
    mean = np.array(cfg.mean, dtype=np.float32)
    std = np.array(cfg.std, dtype=np.float32)

    def denorm(t: torch.Tensor) -> np.ndarray:
        img = t.numpy().transpose(1, 2, 0)
        img = np.clip((img * std + mean) * 255, 0, 255).astype(np.uint8)
        return img

    visualizer = AttentionMapVisualizer(model=model)

    collected_images: List[np.ndarray] = []
    collected_maps: List[Dict[str, torch.Tensor]] = []

    with torch.no_grad():
        for i in range(min(args.num_samples, len(val_dataset))):
            image_t, _ = val_dataset[i]
            image_batch = image_t.unsqueeze(0).to(device)
            _ = model(image_batch)

            attn_maps = model.get_attention_maps()
            img_np = denorm(image_t.cpu())

            visualizer.save_attention_overlay(img_np, attn_maps, sample_idx=i + 1)
            visualizer.save_pure_heatmaps(attn_maps, sample_idx=i + 1)

            collected_images.append(img_np)
            # Store map with batch dim 1 for grid function
            collected_maps.append(
                {k: v[:1] for k, v in attn_maps.items()}
            )

    visualizer.save_attention_grid(
        images_np=collected_images,
        attention_maps_list=collected_maps,
        filename="attention_grid_all_levels.png",
    )
    logger.info("All attention visualisations complete.")


if __name__ == "__main__":
    main()
