"""Shading decoder -- identical architecture to ReflectanceDecoder but separate weights."""
import torch
import torch.nn as nn
from typing import Dict, Tuple
from torch import Tensor

from .decoder_blocks import ConvBlock, ResidualBlock, TransposedConvUpsample

__all__ = ["ShadingDecoder"]


class ShadingDecoder(nn.Module):
    """4-level progressive decoder for shading estimation.

    Identical architecture to ReflectanceDecoder but with independent weights.
    Output is NOT passed through Sigmoid -- shading is unbounded
    (or use Softplus for positivity).

    Args:
        in_channels: Channel counts for encoder features (f4, f3, f2, f1).
        base_channels: Base channel count for decoder.
        output_channels: Number of output channels (3 for RGB shading).
        use_softplus: Apply softplus activation for positive shading.
    """

    def __init__(
        self,
        in_channels: Tuple[int, ...] = (1024, 512, 256, 128),
        base_channels: int = 64,
        output_channels: int = 3,
        use_softplus: bool = False,
    ) -> None:
        super().__init__()

        # Same architecture as ReflectanceDecoder
        self.res4 = ResidualBlock(in_channels[0])
        self.up4 = TransposedConvUpsample(in_channels[0], base_channels * 8)
        self.skip4 = ConvBlock(in_channels[1], base_channels * 8)
        self.merge4 = ConvBlock(base_channels * 8 * 2, base_channels * 8)

        self.res3 = ResidualBlock(base_channels * 8)
        self.up3 = TransposedConvUpsample(base_channels * 8, base_channels * 4)
        self.skip3 = ConvBlock(in_channels[2], base_channels * 4)
        self.merge3 = ConvBlock(base_channels * 4 * 2, base_channels * 4)

        self.res2 = ResidualBlock(base_channels * 4)
        self.up2 = TransposedConvUpsample(base_channels * 4, base_channels * 2)
        self.skip2 = ConvBlock(in_channels[3], base_channels * 2)
        self.merge2 = ConvBlock(base_channels * 2 * 2, base_channels * 2)

        self.res1 = ResidualBlock(base_channels * 2)
        self.up1 = TransposedConvUpsample(base_channels * 2, base_channels)

        self.up_final = TransposedConvUpsample(base_channels, base_channels)

        head_layers = [nn.Conv2d(base_channels, output_channels, 1)]
        if use_softplus:
            head_layers.append(nn.Softplus())
        self.head = nn.Sequential(*head_layers)

    def forward(self, features: Dict[str, Tensor]) -> Tensor:
        """Decode shading from encoder features.

        Args:
            features: Dict from encoder with f1-f4.

        Returns:
            shading: (B, 3, H, W) -- unbounded or positive depending on use_softplus.
        """
        f1, f2, f3, f4 = features["f1"], features["f2"], features["f3"], features["f4"]

        x = self.res4(f4)
        x = self.up4(x)
        x = self.merge4(torch.cat([x, self.skip4(f3)], dim=1))

        x = self.res3(x)
        x = self.up3(x)
        x = self.merge3(torch.cat([x, self.skip3(f2)], dim=1))

        x = self.res2(x)
        x = self.up2(x)
        x = self.merge2(torch.cat([x, self.skip2(f1)], dim=1))

        x = self.res1(x)
        x = self.up1(x)
        x = self.up_final(x)

        return self.head(x)
