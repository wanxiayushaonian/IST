"""Decoder building blocks: ConvBlock, ResidualBlock, TransposedConvUpsample."""
import torch
import torch.nn as nn
from torch import Tensor

__all__ = ["ConvBlock", "ResidualBlock", "TransposedConvUpsample"]


class ConvBlock(nn.Module):
    """3x3 Conv + GroupNorm + GELU.

    Uses GroupNorm instead of BatchNorm for better stability with varying batch sizes
    and more suitable for image reconstruction tasks.
    """

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        # Use GroupNorm with 32 groups (or fewer if out_ch < 32)
        num_groups = min(32, out_ch)
        # Ensure num_groups divides out_ch
        while out_ch % num_groups != 0:
            num_groups -= 1

        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups=num_groups, num_channels=out_ch),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class ResidualBlock(nn.Module):
    """Two ConvBlocks with skip connection."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = ConvBlock(channels, channels)

        # Use GroupNorm with 32 groups (or fewer if channels < 32)
        num_groups = min(32, channels)
        while channels % num_groups != 0:
            num_groups -= 1

        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups=num_groups, num_channels=channels),
        )
        self.act = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.conv2(self.conv1(x)) + x)


class TransposedConvUpsample(nn.Module):
    """Transposed convolution upsampling: ConvTranspose2d(k=4, s=2, p=1)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False
        )

        # Use GroupNorm with 32 groups (or fewer if out_ch < 32)
        num_groups = min(32, out_ch)
        while out_ch % num_groups != 0:
            num_groups -= 1

        self.bn = nn.GroupNorm(num_groups=num_groups, num_channels=out_ch)
        self.act = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.bn(self.up(x)))
