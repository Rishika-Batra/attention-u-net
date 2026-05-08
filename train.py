"""
train.py
--------
Training entry point for the Attention U-Net segmentation project.

Features
  - CLI via argparse (--epochs, --batch-size, --lr, --resume, --no-amp …)
  - Python logging (no print() statements for metric tracking)
  - AMP (Automatic Mixed Precision) via torch.cuda.amp
  - Best-model checkpointing based on validation mIoU
  - TensorBoard SummaryWriter for loss/IoU curves
  - Cosine-annealing / step / plateau LR schedulers
  - Early stopping with configurable patience

Usage examples
  # Fresh training with defaults from config.py
  python train.py

  # Override batch size and learning rate; disable AMP
  python train.py --batch-size 4 --lr 5e-4 --no-amp

  # Resume from a checkpoint
  python train.py --resume checkpoints/last_model.pth

Author : Staff-Level ML Engineer
Project: Attention U-Net — Pascal VOC 2012 (10 classes)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

from config import VOC_CLASS_NAMES, cfg
from dataset import get_dataloaders
from model import build_model
from utils import (
    AverageMeter,
    compute_iou,
    compute_pixel_accuracy,
    get_device,
    load_checkpoint,
    save_checkpoint,
    set_seed,
)

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_dir: str, level: int = logging.INFO) -> None:
    """
    Configure root logger to write to both stdout and a rotating log file.

    Parameters
    ----------
    log_dir : directory where ``train.log`` will be written.
    level   : logging verbosity level (default INFO).
    """
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "train.log")

    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    logging.basicConfig(
        level=level,
        format=fmt,
        datefmt=datefmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path, mode="a", encoding="utf-8"),
        ],
    )
    logging.getLogger("PIL").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments, falling back to values from config.py."""
    parser = argparse.ArgumentParser(
        description="Train Attention U-Net on Pascal VOC 2012."
    )
    parser.add_argument(
        "--epochs", type=int, default=cfg.epochs,
        help=f"Number of training epochs (default: {cfg.epochs}).",
    )
    parser.add_argument(
        "--batch-size", type=int, default=cfg.batch_size,
        help=f"Batch size per GPU (default: {cfg.batch_size}).",
    )
    parser.add_argument(
        "--lr", type=float, default=cfg.learning_rate,
        help=f"Initial learning rate (default: {cfg.learning_rate}).",
    )
    parser.add_argument(
        "--weight-decay", type=float, default=cfg.weight_decay,
        help=f"L2 regularisation weight decay (default: {cfg.weight_decay}).",
    )
    parser.add_argument(
        "--seed", type=int, default=cfg.seed,
        help=f"Random seed for reproducibility (default: {cfg.seed}).",
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to checkpoint to resume training from.",
    )
    parser.add_argument(
        "--no-amp", action="store_true",
        help="Disable Automatic Mixed Precision (AMP).",
    )
    parser.add_argument(
        "--data-root", type=str, default=cfg.data_root,
        help=f"Root directory of the VOC dataset (default: {cfg.data_root}).",
    )
    parser.add_argument(
        "--download", action="store_true",
        help="Auto-download the VOC 2012 dataset if not present.",
    )
    parser.add_argument(
        "--workers", type=int, default=cfg.num_workers,
        help=f"Number of DataLoader worker processes (default: {cfg.num_workers}).",
    )
    parser.add_argument(
        "--scheduler", type=str, default=cfg.lr_scheduler,
        choices=["cosine", "step", "plateau"],
        help=f"LR scheduler type (default: {cfg.lr_scheduler}).",
    )
    parser.add_argument(
        "--log-dir", type=str, default=cfg.log_dir,
        help=f"Directory for log files and TensorBoard events (default: {cfg.log_dir}).",
    )
    parser.add_argument(
        "--checkpoint-dir", type=str, default=cfg.checkpoint_dir,
        help=f"Directory for checkpoints (default: {cfg.checkpoint_dir}).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Loss function
# ---------------------------------------------------------------------------

def build_loss(num_classes: int) -> nn.Module:
    """
    Build the segmentation loss.

    Uses CrossEntropyLoss with ignore_index=255 (VOC boundary pixels).
    A per-class weight could be added here to handle class imbalance
    (background heavily dominates Pascal VOC).

    Parameters
    ----------
    num_classes : number of classes (used for optional weight construction).

    Returns
    -------
    nn.CrossEntropyLoss
    """
    # Background (class 0) is extremely frequent → downweight it slightly
    class_weights = torch.ones(num_classes)
    class_weights[0] = 0.5   # background weight
    return nn.CrossEntropyLoss(weight=class_weights, ignore_index=255)


# ---------------------------------------------------------------------------
# Training / validation steps
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: GradScaler,
    device: torch.device,
    use_amp: bool,
    epoch: int,
    log_interval: int,
) -> Tuple[float, float]:
    """
    Run one full pass over the training set.

    Parameters
    ----------
    model        : the Attention U-Net.
    loader       : training DataLoader.
    optimizer    : configured optimiser.
    criterion    : loss function.
    scaler       : GradScaler for AMP.
    device       : compute device.
    use_amp      : whether AMP is enabled.
    epoch        : current epoch number (for logging).
    log_interval : how frequently (in batches) to log metrics.

    Returns
    -------
    avg_loss : float — mean cross-entropy loss over the epoch.
    mean_iou : float — mean IoU over the epoch.
    """
    model.train()
    loss_meter = AverageMeter("Loss")
    iou_sum: float = 0.0
    iou_count: int = 0

    for batch_idx, (images, masks) in enumerate(loader):
        images = images.to(device, non_blocking=True)          # (B, 3, H, W)
        masks = masks.to(device, non_blocking=True)            # (B, H, W) int64

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=use_amp):
            logits = model(images)                              # (B, C, H, W)
            loss = criterion(logits, masks)

        scaler.scale(loss).backward()
        # Gradient clipping — stabilises training especially with AMP
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        loss_meter.update(loss.item(), n=images.size(0))

        # Compute batch IoU (detached, cpu)
        with torch.no_grad():
            preds = torch.argmax(logits, dim=1)   # (B, H, W)
            _, batch_miou = compute_iou(preds, masks, cfg.num_classes)
        iou_sum += batch_miou
        iou_count += 1

        if (batch_idx + 1) % log_interval == 0:
            logger.info(
                "Epoch [%d] | Batch [%d/%d] | Loss=%.4f | mIoU=%.4f",
                epoch, batch_idx + 1, len(loader),
                loss_meter.avg, iou_sum / iou_count,
            )

    return loss_meter.avg, iou_sum / max(iou_count, 1)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
) -> Tuple[float, float, float]:
    """
    Evaluate the model on the validation set.

    Parameters
    ----------
    model       : the Attention U-Net (in eval mode inside this function).
    loader      : validation DataLoader.
    criterion   : loss function.
    device      : compute device.
    num_classes : number of classes.

    Returns
    -------
    avg_loss     : float — mean cross-entropy loss.
    mean_iou     : float — macro-averaged mIoU.
    pixel_acc    : float — overall pixel accuracy.
    """
    model.eval()
    loss_meter = AverageMeter("Val Loss")
    all_preds: list = []
    all_targets: list = []

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, masks)
        loss_meter.update(loss.item(), n=images.size(0))

        preds = torch.argmax(logits, dim=1)
        all_preds.append(preds.cpu())
        all_targets.append(masks.cpu())

    all_preds_t = torch.cat(all_preds, dim=0)
    all_targets_t = torch.cat(all_targets, dim=0)

    class_iou, mean_iou = compute_iou(all_preds_t, all_targets_t, num_classes)
    pixel_acc = compute_pixel_accuracy(all_preds_t, all_targets_t)

    # Log per-class IoU
    iou_str = " | ".join(
        f"{VOC_CLASS_NAMES[i]}={class_iou[i]:.3f}"
        for i in range(num_classes)
        if not (hasattr(class_iou[i], "__float__") and class_iou[i] != class_iou[i])  # skip NaN
    )
    logger.info("Val per-class IoU → %s", iou_str)

    return loss_meter.avg, mean_iou, pixel_acc


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main() -> None:
    """Entry point — parse args, build all components, run training loop."""
    args = parse_args()
    setup_logging(args.log_dir)
    set_seed(args.seed)

    device = get_device()
    use_amp: bool = cfg.use_amp and not args.no_amp and device.type == "cuda"
    logger.info("AMP enabled: %s | Device: %s", use_amp, device)

    # ── Data ──────────────────────────────────────────────────────────────
    loaders = get_dataloaders(
        root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=cfg.pin_memory and device.type == "cuda",
        download=args.download,
    )

    # ── Model ─────────────────────────────────────────────────────────────
    model = build_model(num_classes=cfg.num_classes).to(device)
    criterion = build_loss(cfg.num_classes).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # ── LR Scheduler ──────────────────────────────────────────────────────
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=1e-6
        )
    elif args.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=cfg.lr_step_size, gamma=cfg.lr_gamma
        )
    else:  # plateau
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", patience=5, factor=0.5, verbose=False
        )

    scaler = GradScaler(enabled=use_amp)
    writer = SummaryWriter(log_dir=args.log_dir)

    # ── Resume ────────────────────────────────────────────────────────────
    start_epoch: int = 1
    best_miou: float = 0.0
    no_improve_count: int = 0

    if args.resume:
        state = load_checkpoint(args.resume, model, optimizer, device=device)
        start_epoch = state.get("epoch", 0) + 1
        best_miou = state.get("best_miou", 0.0)
        logger.info("Resuming from epoch %d | best_mIoU=%.4f", start_epoch, best_miou)

    # ── Training loop ─────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Starting Attention U-Net training for %d epochs.", args.epochs)
    logger.info("=" * 60)

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.perf_counter()

        train_loss, train_miou = train_one_epoch(
            model=model,
            loader=loaders["train"],
            optimizer=optimizer,
            criterion=criterion,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            epoch=epoch,
            log_interval=cfg.log_interval,
        )

        val_loss, val_miou, val_acc = validate(
            model=model,
            loader=loaders["val"],
            criterion=criterion,
            device=device,
            num_classes=cfg.num_classes,
        )

        epoch_time = time.perf_counter() - epoch_start
        current_lr = optimizer.param_groups[0]["lr"]

        logger.info(
            "Epoch [%d/%d] | Time=%.1fs | LR=%.2e | "
            "TrainLoss=%.4f | TrainmIoU=%.4f | "
            "ValLoss=%.4f | ValmIoU=%.4f | ValAcc=%.4f",
            epoch, args.epochs, epoch_time, current_lr,
            train_loss, train_miou,
            val_loss, val_miou, val_acc,
        )

        # TensorBoard
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("mIoU/train", train_miou, epoch)
        writer.add_scalar("mIoU/val", val_miou, epoch)
        writer.add_scalar("PixelAcc/val", val_acc, epoch)
        writer.add_scalar("LR", current_lr, epoch)

        # LR step
        if args.scheduler == "plateau":
            scheduler.step(val_miou)  # type: ignore[arg-type]
        else:
            scheduler.step()

        # Checkpoint — save every epoch as "last"
        ckpt_state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_miou": best_miou,
            "val_miou": val_miou,
        }
        save_checkpoint(ckpt_state, args.checkpoint_dir, cfg.last_checkpoint_name)

        # Save best model
        if val_miou > best_miou:
            best_miou = val_miou
            no_improve_count = 0
            save_checkpoint(ckpt_state, args.checkpoint_dir, cfg.best_checkpoint_name)
            logger.info("★ New best mIoU: %.4f  → saved best checkpoint.", best_miou)
        else:
            no_improve_count += 1
            logger.info(
                "No improvement for %d / %d patience epochs.",
                no_improve_count, cfg.early_stopping_patience,
            )

        # Early stopping
        if no_improve_count >= cfg.early_stopping_patience:
            logger.info(
                "Early stopping triggered after %d epochs without improvement.",
                cfg.early_stopping_patience,
            )
            break

    writer.close()
    logger.info("Training complete.  Best validation mIoU = %.4f", best_miou)


if __name__ == "__main__":
    main()
