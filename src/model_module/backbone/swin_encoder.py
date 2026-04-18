"""Swin-Base encoder with multi-scale feature extraction."""
import logging
import torch
import torch.nn as nn
import timm
from typing import Dict, List
from torch import Tensor

logger = logging.getLogger(__name__)
__all__ = ["SwinEncoder"]


class SwinEncoder(nn.Module):
    """Swin-Base encoder producing multi-scale features.

    Uses timm's swin_base_patch4_window12_384.ms_in21k pretrained weights.
    Extracts features at 4 scales plus a half-resolution intermediate.

    Args:
        backbone: timm model name.
        pretrained: Use pretrained weights.
        out_indices: Feature stage indices to extract.
        extra_half: Whether to add 1/2 scale feature via extra conv.
    """

    # Swin-Base feature channels per stage
    FEATURE_CHANNELS = (128, 256, 512, 1024)

    def __init__(
        self,
        backbone: str = "swin_base_patch4_window12_384",
        pretrained: bool = True,
        pretrained_path: str = None,
        out_indices: tuple = (0, 1, 2, 3),
        extra_half: bool = True,
    ) -> None:
        super().__init__()
        logger.info(f"Creating Swin encoder: {backbone} (pretrained={pretrained})")

        # Convert list to tuple if needed
        if isinstance(out_indices, list):
            out_indices = tuple(out_indices)

        # Load from local path if provided
        if pretrained_path:
            logger.info(f"Loading pretrained weights from: {pretrained_path}")
            self.backbone = timm.create_model(
                backbone,
                pretrained=False,
                features_only=True,
                out_indices=out_indices,
            )
            # Load local weights
            state_dict = torch.load(f"{pretrained_path}/pytorch_model.bin", map_location="cpu")
            self.backbone.load_state_dict(state_dict, strict=False)
            logger.info("Local pretrained weights loaded successfully")
        else:
            self.backbone = timm.create_model(
                backbone,
                pretrained=pretrained,
                features_only=True,
                out_indices=out_indices,
            )

        # Feature channels from the backbone
        self.channels = self.backbone.feature_info.channels()  # [128, 256, 512, 1024]

        # Extra conv to produce half-resolution feature (64 channels)
        self.extra_half = extra_half
        if extra_half:
            # Input: patch embedding output at 1/4 resolution (128ch)
            # Output: 64 channels at 1/2 resolution via transposed conv
            self.half_conv = nn.Sequential(
                nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.GELU(),
            )

    def forward(self, x: Tensor) -> Dict[str, Tensor]:
        """Extract multi-scale features.

        Args:
            x: Input image (B, 3, H, W). Best with H,W divisible by 384.

        Returns:
            Dict with:
                f_half: (B, 64, H/2, W/2) - extra half-res feature
                f1: (B, 128, H/4, W/4)    - stage 1
                f2: (B, 256, H/8, W/8)    - stage 2
                f3: (B, 512, H/16, W/16)  - stage 3
                f4: (B, 1024, H/32, W/32) - stage 4
        """
        features = self.backbone(x)  # list of 4 tensors in (B, H, W, C) format

        # Convert from (B, H, W, C) to (B, C, H, W)
        features = [f.permute(0, 3, 1, 2).contiguous() for f in features]

        result = {
            "f1": features[0],  # (B, 128, H/4, W/4)
            "f2": features[1],  # (B, 256, H/8, W/8)
            "f3": features[2],  # (B, 512, H/16, W/16)
            "f4": features[3],  # (B, 1024, H/32, W/32)
        }

        if self.extra_half:
            result["f_half"] = self.half_conv(features[0])  # (B, 64, H/2, W/2)

        return result
