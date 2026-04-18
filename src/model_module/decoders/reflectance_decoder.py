"""Reflectance decoder with progressive upsampling and skip connections."""
import torch
import torch.nn as nn
from typing import Dict, List, Tuple
from torch import Tensor

from .decoder_blocks import ConvBlock, ResidualBlock, TransposedConvUpsample

__all__ = ["ReflectanceDecoder"]


class ReflectanceDecoder(nn.Module):
    """4-level progressive decoder for reflectance estimation.

    Takes encoder features (f4->f1) and progressively upsamples with skip connections.
    Also returns multi-scale features for the semantic decoder.

    Args:
        in_channels: Tuple of channel counts for (f4, f3, f2, f1) = (1024, 512, 256, 128)
        base_channels: Base channel count for decoder (default 64).
        output_channels: Number of output channels (3 for RGB reflectance).
    """

    def __init__(
        self,
        in_channels: Tuple[int, ...] = (1024, 512, 256, 128),
        base_channels: int = 64,
        output_channels: int = 3,
    ) -> None:
        super().__init__()

        # Level 4 (deepest): process f4 (1024) -> base_channels*8 (512)
        self.res4 = ResidualBlock(in_channels[0])
        self.up4 = TransposedConvUpsample(in_channels[0], base_channels * 8)
        self.skip4 = ConvBlock(in_channels[1], base_channels * 8)
        self.merge4 = ConvBlock(base_channels * 8 * 2, base_channels * 8)

        # Level 3: process + upsample
        self.res3 = ResidualBlock(base_channels * 8)
        self.up3 = TransposedConvUpsample(base_channels * 8, base_channels * 4)
        self.skip3 = ConvBlock(in_channels[2], base_channels * 4)
        self.merge3 = ConvBlock(base_channels * 4 * 2, base_channels * 4)

        # Level 2: process + upsample
        self.res2 = ResidualBlock(base_channels * 4)
        self.up2 = TransposedConvUpsample(base_channels * 4, base_channels * 2)
        self.skip2 = ConvBlock(in_channels[3], base_channels * 2)
        self.merge2 = ConvBlock(base_channels * 2 * 2, base_channels * 2)

        # Level 1: upsample to 1/2 resolution
        self.res1 = ResidualBlock(base_channels * 2)
        self.up1 = TransposedConvUpsample(base_channels * 2, base_channels)

        # Final: upsample to full resolution + 1x1 conv
        self.up_final = TransposedConvUpsample(base_channels, base_channels)
        self.head = nn.Sequential(
            nn.Conv2d(base_channels, output_channels, 1),
            nn.Softplus(),  # Reflectance non-negative, approximately linear
        )

        # Multi-scale feature projections for semantic decoder
        self.ms_proj4 = nn.Conv2d(base_channels * 8, 128, 1)
        self.ms_proj3 = nn.Conv2d(base_channels * 4, 128, 1)
        self.ms_proj2 = nn.Conv2d(base_channels * 2, 128, 1)
        self.ms_proj1 = nn.Conv2d(base_channels, 128, 1)

    def forward(
        self, features: Dict[str, Tensor]
    ) -> Tuple[Tensor, List[Tensor]]:
        """Decode reflectance from encoder features.

        Args:
            features: Dict from encoder with f1-f4.

        Returns:
            Tuple of:
                reflectance: (B, 3, H, W) in [0, 1]
                multi_scale_features: list of 4 feature tensors for semantic decoder
        """
        f1, f2, f3, f4 = features["f1"], features["f2"], features["f3"], features["f4"]

        # Level 4: deepest
        x = self.res4(f4)
        x = self.up4(x)  # (B, 512, H/16, W/16)
        s4 = self.skip4(f3)  # (B, 512, H/16, W/16)
        x = self.merge4(torch.cat([x, s4], dim=1))
        ms_feat4 = self.ms_proj4(x)

        # Level 3
        x = self.res3(x)
        x = self.up3(x)  # (B, 256, H/8, W/8)
        s3 = self.skip3(f2)
        x = self.merge3(torch.cat([x, s3], dim=1))
        ms_feat3 = self.ms_proj3(x)

        # Level 2
        x = self.res2(x)
        x = self.up2(x)  # (B, 128, H/4, W/4)
        s2 = self.skip2(f1)
        x = self.merge2(torch.cat([x, s2], dim=1))
        ms_feat2 = self.ms_proj2(x)

        # Level 1
        x = self.res1(x)
        x = self.up1(x)  # (B, 64, H/2, W/2)
        ms_feat1 = self.ms_proj1(x)

        # Final upsample to full resolution
        x = self.up_final(x)  # (B, 64, H, W)
        reflectance = self.head(x)  # (B, 3, H, W)

        multi_scale_features = [ms_feat1, ms_feat2, ms_feat3, ms_feat4]
        return reflectance, multi_scale_features
