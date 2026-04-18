"""Deformable alignment via offset prediction and grid_sample warping.

Predicts per-pixel 2D offsets and a confidence mask to align one feature map
to another, using only PyTorch built-ins (no torchvision.ops dependency).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict
from torch import Tensor

__all__ = ["DeformableAlignment"]


class DeformableAlignment(nn.Module):
    """Align source features to a reference using predicted offsets.

    Uses a lightweight CNN to predict 2D flow offsets and a scalar confidence
    map, then warps the source via F.grid_sample.

    Args:
        in_channels: Number of input feature channels (concatenated pair).
        mid_channels: Hidden layer channel count.
        offset_scale: Scale factor applied to raw predicted offsets.
    """

    def __init__(
        self,
        in_channels: int = 256,
        mid_channels: int = 64,
        offset_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.offset_scale = offset_scale

        # Offset prediction head: 2 channels (dx, dy)
        self.offset_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, 2, 3, padding=1),
        )

        # Confidence prediction head: 1 channel in [0, 1]
        self.conf_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, 1, 3, padding=1),
            nn.Sigmoid(),
        )

        # Initialize offsets to zero (identity alignment)
        nn.init.zeros_(self.offset_conv[-1].weight)
        nn.init.zeros_(self.offset_conv[-1].bias)

    def forward(
        self,
        source: Tensor,
        reference: Tensor,
    ) -> Dict[str, Tensor]:
        """Align *source* to *reference* and return warped features + metadata.

        Args:
            source: Feature map to warp (B, C, H, W).
            reference: Target feature map (B, C, H, W).

        Returns:
            Dict with:
                aligned: Warped source features (B, C, H, W).
                confidence: Alignment confidence (B, 1, H, W) in [0, 1].
                offsets: Raw predicted offsets (B, 2, H, W).
        """
        B, C, H, W = source.shape

        # Concatenate along channel dim for joint reasoning
        concat = torch.cat([source, reference], dim=1)

        # Predict offsets and confidence
        offsets = self.offset_conv(concat) * self.offset_scale
        confidence = self.conf_conv(concat)

        # Build sampling grid: identity + predicted offsets
        # Normalized coordinates in [-1, 1]
        grid_y = torch.linspace(-1.0, 1.0, H, device=source.device, dtype=source.dtype)
        grid_x = torch.linspace(-1.0, 1.0, W, device=source.device, dtype=source.dtype)
        grid_y, grid_x = torch.meshgrid(grid_y, grid_x, indexing="ij")

        identity = torch.stack([grid_x, grid_y], dim=-1)  # (H, W, 2)
        identity = identity.unsqueeze(0).expand(B, -1, -1, -1)  # (B, H, W, 2)

        # Normalize offsets to [-1, 1] range relative to spatial dims
        offset_norm = offsets.permute(0, 2, 3, 1)  # (B, H, W, 2)
        offset_norm[..., 0] = offset_norm[..., 0] / (W * 0.5)
        offset_norm[..., 1] = offset_norm[..., 1] / (H * 0.5)

        grid = identity + offset_norm  # (B, H, W, 2)

        # Warp source using predicted grid
        aligned = F.grid_sample(
            source,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )

        return {
            "aligned": aligned,
            "confidence": confidence,
            "offsets": offsets,
        }
