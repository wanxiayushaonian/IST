"""Detachable semantic segmentation decoder for training supervision."""
import torch
import torch.nn as nn
from typing import Dict, List, Optional
from torch import Tensor

from .decoder_blocks import ConvBlock, TransposedConvUpsample

__all__ = ["SemanticDecoder"]


class SemanticDecoder(nn.Module):
    """Semantic segmentation decoder using multi-scale reflectance features.

    Takes multi-scale features from the reflectance decoder and produces
    semantic segmentation maps. Detachable during inference.

    Args:
        in_channels: Channel count of multi-scale features (128 by default).
        num_classes: Number of semantic segmentation classes.
        enabled: Whether this decoder is active (set False for inference).
    """

    def __init__(
        self,
        in_channels: int = 128,
        num_classes: int = 40,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.enabled = enabled
        self.num_classes = num_classes

        # Upsample blocks from deepest to shallowest
        # Features: [ms1(H/2), ms2(H/4), ms3(H/8), ms4(H/16)]
        # Process from ms4 -> ms3 -> ms2 -> ms1 -> full res

        self.up4 = TransposedConvUpsample(in_channels, in_channels)
        self.refine3 = ConvBlock(in_channels * 2, in_channels)

        self.up3 = TransposedConvUpsample(in_channels, in_channels)
        self.refine2 = ConvBlock(in_channels * 2, in_channels)

        self.up2 = TransposedConvUpsample(in_channels, in_channels)
        self.refine1 = ConvBlock(in_channels * 2, in_channels)

        self.up1 = TransposedConvUpsample(in_channels, in_channels // 2)

        # Final upsample + classification head
        self.up_final = TransposedConvUpsample(in_channels // 2, in_channels // 2)
        self.head = nn.Conv2d(in_channels // 2, num_classes, 1)

    def forward(
        self,
        multi_scale_features: List[Tensor],
        target_size: Optional[tuple] = None,
    ) -> Optional[Tensor]:
        """Decode semantic segmentation from multi-scale features.

        Args:
            multi_scale_features: List [ms1(H/2), ms2(H/4), ms3(H/8), ms4(H/16)].
            target_size: Optional (H, W) to resize output.

        Returns:
            segmentation: (B, num_classes, H, W) logits, or None if not enabled.
        """
        if not self.enabled:
            return None

        ms1, ms2, ms3, ms4 = multi_scale_features

        # Upsample from deepest level
        x = self.up4(ms4)  # (B, 128, H/8, W/8)
        x = self.refine3(torch.cat([x, ms3], dim=1))  # (B, 128, H/8, W/8)

        x = self.up3(x)  # (B, 128, H/4, W/4)
        x = self.refine2(torch.cat([x, ms2], dim=1))  # (B, 128, H/4, W/4)

        x = self.up2(x)  # (B, 128, H/2, W/2)
        x = self.refine1(torch.cat([x, ms1], dim=1))  # (B, 128, H/2, W/2)

        x = self.up1(x)  # (B, 64, H, W)
        x = self.up_final(x)  # (B, 64, H, W)

        seg = self.head(x)  # (B, num_classes, H, W)

        if target_size is not None and seg.shape[-2:] != target_size:
            seg = nn.functional.interpolate(
                seg, size=target_size, mode="bilinear", align_corners=False
            )

        return seg
