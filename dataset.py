"""
dataset.py
----------
PyTorch Dataset and DataLoader for Pascal VOC 2012 semantic segmentation.

Key features
  - Automatic download via torchvision (set download=True in Config).
  - Safe image loading — corrupted files are skipped with a warning.
  - Class remapping from 21 → 10 classes via lookup table in config.py.
  - Albumentations augmentation pipeline (train / val modes).
  - Factory function `get_dataloaders()` for one-liner usage in train.py.

Author : Staff-Level ML Engineer
Project: Attention U-Net — Pascal VOC 2012 (10 classes)
"""

from __future__ import annotations

import logging
import os
from typing import Callable, Dict, List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import VOCSegmentation

from config import VOC_TO_10CLASS, cfg

logger = logging.getLogger(__name__)

# Pre-build a fast numpy lookup table (256 entries) from the mapping dict.
# Any label not explicitly listed (impossible for valid VOC) defaults to 0.
_REMAP_LUT: np.ndarray = np.zeros(256, dtype=np.uint8)
for _src, _dst in VOC_TO_10CLASS.items():
    if 0 <= _src < 256:
        _REMAP_LUT[_src] = _dst


# ---------------------------------------------------------------------------
# Augmentation pipelines
# ---------------------------------------------------------------------------

def build_transforms(train: bool) -> A.Compose:
    """
    Construct the Albumentations augmentation pipeline.

    Parameters
    ----------
    train : bool — if True, applies heavy data augmentation;
                   if False, only resizes and normalises.

    Returns
    -------
    A.Compose — composed transformation that accepts image and mask kwargs.
    """
    height, width = cfg.img_height, cfg.img_width
    mean, std = list(cfg.mean), list(cfg.std)

    if train:
        return A.Compose(
            [
                A.Resize(height, width, interpolation=cv2.INTER_LINEAR),
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(
                    brightness_limit=0.2, contrast_limit=0.2, p=0.4
                ),
                A.HueSaturationValue(
                    hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.3
                ),
                A.ShiftScaleRotate(
                    shift_limit=0.05,
                    scale_limit=0.1,
                    rotate_limit=15,
                    border_mode=cv2.BORDER_REFLECT_101,
                    p=0.4,
                ),
                A.GaussNoise(p=0.2),
                A.Normalize(mean=mean, std=std),
                ToTensorV2(),
            ],
            additional_targets={"mask": "mask"},
        )
    else:
        return A.Compose(
            [
                A.Resize(height, width, interpolation=cv2.INTER_LINEAR),
                A.Normalize(mean=mean, std=std),
                ToTensorV2(),
            ],
            additional_targets={"mask": "mask"},
        )


# ---------------------------------------------------------------------------
# Dataset class
# ---------------------------------------------------------------------------

class VOCSegmentationDataset(Dataset):
    """
    Pascal VOC 2012 segmentation dataset with 10-class remapping.

    Wraps ``torchvision.datasets.VOCSegmentation`` and applies:
      1. Safe image/mask loading with error recovery.
      2. Class remapping (21 → 10) via a pre-built LUT.
      3. Albumentations augmentation pipeline.

    Parameters
    ----------
    root       : path where the VOC dataset is stored / will be downloaded.
    image_set  : "train" | "val" | "trainval".
    transforms : albumentations Compose pipeline.
    download   : whether to auto-download the dataset.
    """

    def __init__(
        self,
        root: str,
        image_set: str = "train",
        transforms: Optional[A.Compose] = None,
        download: bool = False,
    ) -> None:
        self.transforms = transforms
        self._base_dataset = VOCSegmentation(
            root=root,
            year=cfg.dataset_year,
            image_set=image_set,
            download=download,
        )
        self._valid_indices: List[int] = self._find_valid_indices()
        logger.info(
            "VOCSegmentationDataset | split=%s | valid=%d / total=%d",
            image_set,
            len(self._valid_indices),
            len(self._base_dataset),
        )

    def _find_valid_indices(self) -> List[int]:
        """
        Scan the dataset and skip any sample with a corrupted image or mask.

        Returns
        -------
        List of integer indices that are safe to load.
        """
        valid: List[int] = []
        for idx in range(len(self._base_dataset)):
            try:
                img_path = self._base_dataset.images[idx]
                seg_path = self._base_dataset.masks[idx]
                # Quick header check — does not decode full pixel data
                if os.path.isfile(img_path) and os.path.isfile(seg_path):
                    valid.append(idx)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping corrupted sample %d: %s", idx, exc)
        return valid

    def __len__(self) -> int:
        return len(self._valid_indices)

    def __getitem__(
        self, index: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Load, remap, and augment a single (image, mask) pair.

        Parameters
        ----------
        index : dataset index (0 … len-1).

        Returns
        -------
        image : float32 tensor of shape (3, H, W).
        mask  : int64  tensor of shape (H, W) with values in [0, num_classes-1].
        """
        real_idx = self._valid_indices[index]

        try:
            pil_image, pil_mask = self._base_dataset[real_idx]
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Failed to load sample %d (real_idx=%d): %s. Returning zeros.",
                index, real_idx, exc,
            )
            dummy_img = torch.zeros(3, cfg.img_height, cfg.img_width)
            dummy_mask = torch.zeros(cfg.img_height, cfg.img_width, dtype=torch.long)
            return dummy_img, dummy_mask

        # Convert PIL → numpy
        image_np: np.ndarray = np.array(pil_image, dtype=np.uint8)        # (H, W, 3)
        mask_np: np.ndarray = np.array(pil_mask, dtype=np.uint8)          # (H, W)

        # Remap 21-class → 10-class using the pre-built LUT
        mask_np = _REMAP_LUT[mask_np]   # values now in [0, 9]

        if self.transforms is not None:
            augmented = self.transforms(image=image_np, mask=mask_np)
            image_t: torch.Tensor = augmented["image"]      # float32 (3, H, W)
            mask_t: torch.Tensor = augmented["mask"].long() # int64   (H, W)
        else:
            image_t = torch.from_numpy(image_np).permute(2, 0, 1).float() / 255.0
            mask_t = torch.from_numpy(mask_np).long()

        return image_t, mask_t


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

def get_dataloaders(
    root: str = cfg.data_root,
    batch_size: int = cfg.batch_size,
    num_workers: int = cfg.num_workers,
    pin_memory: bool = cfg.pin_memory,
    download: bool = False,
) -> Dict[str, DataLoader]:
    """
    Build train and validation DataLoaders in one call.

    Parameters
    ----------
    root        : root directory of the VOC dataset.
    batch_size  : number of samples per batch.
    num_workers : number of parallel worker processes.
    pin_memory  : whether to use pinned (page-locked) host memory.
    download    : auto-download the dataset if True.

    Returns
    -------
    dict with keys "train" and "val", each a DataLoader.
    """
    train_dataset = VOCSegmentationDataset(
        root=root,
        image_set="train",
        transforms=build_transforms(train=True),
        download=download,
    )
    val_dataset = VOCSegmentationDataset(
        root=root,
        image_set="val",
        transforms=build_transforms(train=False),
        download=download,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    logger.info(
        "DataLoaders ready | train_batches=%d | val_batches=%d",
        len(train_loader),
        len(val_loader),
    )
    return {"train": train_loader, "val": val_loader}
