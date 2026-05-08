"""
model.py
--------
Attention U-Net architecture for semantic segmentation.

Based on:
  Oktay et al., "Attention U-Net: Learning Where to Look for the Pancreas",
  MIDL 2018.  https://arxiv.org/abs/1804.03999

Architecture overview
  Encoder (5 levels) → Bottleneck → Decoder (4 levels with Attention Gates)
  Each decoder level:
    1. Upsample gating signal g from deeper decoder level.
    2. Compute Attention Gate(g, x_skip) → soft attention map α.
    3. Weight skip features:  x_attended = α ⊗ x_skip.
    4. Concatenate x_attended + g, pass through ConvBlock.

Attention Gate formula (additive attention):
  q_g = W_g · g + b_g                 (1×1 conv on gating signal)
  q_x = W_x · x + b_x                 (1×1 conv on skip features)
  ψ   = σ_relu(q_g + q_x)             (element-wise add + ReLU)
  α   = σ_sigmoid(W_ψ · ψ + b_ψ)      (1×1 conv + sigmoid → [0,1])
  out = α ⊗ x                          (scale skip features)

Author : Staff-Level ML Engineer
Project: Attention U-Net — Pascal VOC 2012 (10 classes)
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import cfg

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    """
    Double (3×3 Conv → BatchNorm → ReLU) block.

    This is the fundamental feature extraction unit in both the encoder
    and decoder of the U-Net.

    Parameters
    ----------
    in_channels  : number of input feature maps.
    out_channels : number of output feature maps.
    dropout_p    : dropout probability applied between the two convolutions
                   (set to 0.0 to disable; useful in bottleneck).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_p),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.block(x)


class AttentionGate(nn.Module):
    """
    Additive Soft Attention Gate (Oktay et al., 2018).

    Produces a spatial attention map α ∈ [0,1]^(H×W) that suppresses
    irrelevant background features (e.g. Sky, Landscape) in the skip
    connection before it is merged with the decoder path.

    Parameters
    ----------
    F_g   : number of channels in the gating signal (from deeper decoder).
    F_l   : number of channels in the skip connection (from encoder).
    F_int : number of intermediate channels (bottleneck of the gate).
            Rule of thumb: F_int = F_l // 2.
    """

    def __init__(self, F_g: int, F_l: int, F_int: int) -> None:
        super().__init__()

        # 1×1 convolutions to project gating signal and skip features
        # into a common F_int-dimensional space.
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int),
        )

        # Final 1×1 conv that collapses F_int → 1 channel attention map
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(
        self, g: torch.Tensor, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute attended skip features.

        Parameters
        ----------
        g : gating signal tensor  (B, F_g, H', W') — from deeper decoder level.
        x : skip connection tensor (B, F_l, H,  W)  — from encoder.
            H, W may differ from H', W'; we upsample g to match x.

        Returns
        -------
        attended : (B, F_l, H, W) — skip features scaled by attention.
        alpha    : (B, 1,  H, W) — raw attention map (used for visualisation).
        """
        # Upsample g to match spatial dims of x
        g_up = F.interpolate(g, size=x.shape[2:], mode="bilinear", align_corners=True)

        g1 = self.W_g(g_up)   # (B, F_int, H, W)
        x1 = self.W_x(x)      # (B, F_int, H, W)

        psi_input = self.relu(g1 + x1)     # (B, F_int, H, W)
        alpha = self.psi(psi_input)         # (B, 1,     H, W)  ∈ [0,1]

        attended = x * alpha                # (B, F_l,   H, W)
        return attended, alpha


# ---------------------------------------------------------------------------
# Full Attention U-Net
# ---------------------------------------------------------------------------

class AttentionUNet(nn.Module):
    """
    Attention U-Net with 4 Attention Gates (one per decoder level).

    Architecture
    ============
    Encoder (E):
      E0: ConvBlock(3,  64)  → pool
      E1: ConvBlock(64, 128) → pool
      E2: ConvBlock(128,256) → pool
      E3: ConvBlock(256,512) → pool

    Bottleneck (B):
      B:  ConvBlock(512,1024, dropout=0.3)

    Decoder (D):
      D3: AttentionGate(1024,512,256) + ConvBlock(1024,512)
      D2: AttentionGate(512, 256,128) + ConvBlock(512, 256)
      D1: AttentionGate(256, 128, 64) + ConvBlock(256, 128)
      D0: AttentionGate(128,  64, 32) + ConvBlock(128,  64)

    Head:
      1×1 Conv(64 → num_classes)

    Parameters
    ----------
    in_channels  : number of input image channels (default 3 for RGB).
    num_classes  : number of segmentation classes (default 10).
    base_channels: number of feature maps in the first encoder block;
                   subsequent blocks double this value.
    """

    def __init__(
        self,
        in_channels: int = cfg.in_channels,
        num_classes: int = cfg.num_classes,
        base_channels: int = cfg.base_channels,
    ) -> None:
        super().__init__()

        f = base_channels  # shorthand: 64

        # ── Encoder ────────────────────────────────────────────────────────
        self.enc0 = ConvBlock(in_channels, f)           # 64
        self.enc1 = ConvBlock(f,     f * 2)             # 128
        self.enc2 = ConvBlock(f * 2, f * 4)             # 256
        self.enc3 = ConvBlock(f * 4, f * 8)             # 512
        self.pool = nn.MaxPool2d(2, 2)

        # ── Bottleneck ─────────────────────────────────────────────────────
        self.bottleneck = ConvBlock(f * 8, f * 16, dropout_p=0.3)   # 1024

        # ── Decoder upsampling (bilinear for speed; transposed conv optional)
        self.up3 = nn.ConvTranspose2d(f * 16, f * 8,  kernel_size=2, stride=2)
        self.up2 = nn.ConvTranspose2d(f * 8,  f * 4,  kernel_size=2, stride=2)
        self.up1 = nn.ConvTranspose2d(f * 4,  f * 2,  kernel_size=2, stride=2)
        self.up0 = nn.ConvTranspose2d(f * 2,  f,      kernel_size=2, stride=2)

        # ── Attention Gates ────────────────────────────────────────────────
        # AttentionGate(F_g=channels_from_decoder, F_l=channels_from_encoder, F_int)
        self.ag3 = AttentionGate(F_g=f * 8,  F_l=f * 8,  F_int=f * 4)
        self.ag2 = AttentionGate(F_g=f * 4,  F_l=f * 4,  F_int=f * 2)
        self.ag1 = AttentionGate(F_g=f * 2,  F_l=f * 2,  F_int=f)
        self.ag0 = AttentionGate(F_g=f,      F_l=f,       F_int=f // 2)

        # ── Decoder ConvBlocks ─────────────────────────────────────────────
        # input channels = upsampled g + attended skip = 2× skip channels
        self.dec3 = ConvBlock(f * 16, f * 8)
        self.dec2 = ConvBlock(f * 8,  f * 4)
        self.dec1 = ConvBlock(f * 4,  f * 2)
        self.dec0 = ConvBlock(f * 2,  f)

        # ── Segmentation head ──────────────────────────────────────────────
        self.head = nn.Conv2d(f, num_classes, kernel_size=1)

        # ── Storage for attention maps (populated during forward pass) ─────
        self._attention_maps: Dict[str, torch.Tensor] = {}

        # Weight initialisation
        self._init_weights()
        logger.info(
            "AttentionUNet | in_ch=%d | num_classes=%d | base_ch=%d | params=%.2fM",
            in_channels, num_classes, base_channels,
            sum(p.numel() for p in self.parameters()) / 1e6,
        )

    # ------------------------------------------------------------------
    # Weight initialisation
    # ------------------------------------------------------------------
    def _init_weights(self) -> None:
        """
        Initialise convolutional weights with Kaiming (He) normal init and
        set BatchNorm parameters to the identity transform.
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Perform one forward pass through the Attention U-Net.

        Parameters
        ----------
        x : input tensor of shape (B, 3, H, W).

        Returns
        -------
        logits : raw class scores of shape (B, num_classes, H, W).
                 Apply softmax / argmax during inference.

        Side effect
        -----------
        Populates ``self._attention_maps`` with keys
        "alpha_3", "alpha_2", "alpha_1", "alpha_0" for visualisation.
        """
        # ── Encoder ────────────────────────────────────────────────────────
        s0 = self.enc0(x)                   # (B, 64,   H,    W   )
        s1 = self.enc1(self.pool(s0))       # (B, 128,  H/2,  W/2 )
        s2 = self.enc2(self.pool(s1))       # (B, 256,  H/4,  W/4 )
        s3 = self.enc3(self.pool(s2))       # (B, 512,  H/8,  W/8 )

        # ── Bottleneck ─────────────────────────────────────────────────────
        b = self.bottleneck(self.pool(s3))  # (B, 1024, H/16, W/16)

        # ── Decoder level 3 ───────────────────────────────────────────────
        g3 = self.up3(b)                            # (B, 512,  H/8, W/8)
        s3_att, alpha3 = self.ag3(g3, s3)           # attend skip s3
        d3 = self.dec3(torch.cat([s3_att, g3], 1))  # (B, 512,  H/8, W/8)
        self._attention_maps["alpha_3"] = alpha3.detach()

        # ── Decoder level 2 ───────────────────────────────────────────────
        g2 = self.up2(d3)                           # (B, 256,  H/4, W/4)
        s2_att, alpha2 = self.ag2(g2, s2)
        d2 = self.dec2(torch.cat([s2_att, g2], 1)) # (B, 256,  H/4, W/4)
        self._attention_maps["alpha_2"] = alpha2.detach()

        # ── Decoder level 1 ───────────────────────────────────────────────
        g1 = self.up1(d2)                           # (B, 128,  H/2, W/2)
        s1_att, alpha1 = self.ag1(g1, s1)
        d1 = self.dec1(torch.cat([s1_att, g1], 1)) # (B, 128,  H/2, W/2)
        self._attention_maps["alpha_1"] = alpha1.detach()

        # ── Decoder level 0 ───────────────────────────────────────────────
        g0 = self.up0(d1)                           # (B, 64,   H,   W  )
        s0_att, alpha0 = self.ag0(g0, s0)
        d0 = self.dec0(torch.cat([s0_att, g0], 1)) # (B, 64,   H,   W  )
        self._attention_maps["alpha_0"] = alpha0.detach()

        # ── Segmentation head ──────────────────────────────────────────────
        logits = self.head(d0)   # (B, num_classes, H, W)
        return logits

    # ------------------------------------------------------------------
    # Attention map accessor
    # ------------------------------------------------------------------
    def get_attention_maps(self) -> Dict[str, torch.Tensor]:
        """
        Retrieve the attention maps produced during the most recent forward pass.

        Returns
        -------
        dict with keys "alpha_0" … "alpha_3":
          - "alpha_3" : coarsest map   (H/8  × W/8 ) — semantic context
          - "alpha_2" : medium map     (H/4  × W/4 )
          - "alpha_1" : fine map       (H/2  × W/2 )
          - "alpha_0" : finest map     (H    × W   ) — boundary precision

        All tensors are detached from the computation graph and on the
        original device.  Shape: (B, 1, h, w).
        """
        if not self._attention_maps:
            raise RuntimeError(
                "No attention maps available. Call model.forward(x) first."
            )
        return dict(self._attention_maps)


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def build_model(
    num_classes: int = cfg.num_classes,
    pretrained_encoder: bool = False,
) -> AttentionUNet:
    """
    Instantiate and return an AttentionUNet.

    Parameters
    ----------
    num_classes        : number of segmentation classes.
    pretrained_encoder : placeholder for future backbone swap; currently
                         the encoder is trained from scratch.

    Returns
    -------
    model : AttentionUNet ready for training.
    """
    model = AttentionUNet(
        in_channels=cfg.in_channels,
        num_classes=num_classes,
        base_channels=cfg.base_channels,
    )
    if pretrained_encoder:
        logger.warning(
            "pretrained_encoder=True is reserved for future backbone integration. "
            "Currently training from scratch."
        )
    return model
