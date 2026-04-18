"""Cross-exposure feature fusion via deformable alignment and attention.

Per-scale alignment of two exposure feature maps, followed by attention-weighted
merging to produce a single fused feature representation.
"""

import torch
import torch.nn as nn
from typing import Dict
from torch import Tensor

from .deformable_alignment import DeformableAlignment

__all__ = ["CrossExposureFusion"]


class _ScaleFusionBlock(nn.Module):
    """Per-scale alignment + attention-weighted merge.

    Args:
        channels: Number of channels in the feature maps at this scale.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.aligner = DeformableAlignment(
            in_channels=channels * 2,
            mid_channels=max(channels // 4, 16),
        )
        # Attention gate for weighted fusion
        self.attn = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 2, 1),
            nn.Softmax(dim=1),
        )

    def forward(
        self,
        feat_a: Tensor,
        feat_b: Tensor,
    ) -> Dict[str, Tensor]:
        """Align feat_b to feat_a, then attention-weighted fuse.

        Args:
            feat_a: Feature map A (B, C, H, W).
            feat_b: Feature map B (B, C, H, W) to align.

        Returns:
            Dict with:
                fused: Attention-weighted fusion (B, C, H, W).
                alignment_confidence: From deformable alignment (B, 1, H, W).
                offsets: Predicted offsets (B, 2, H, W).
        """
        align_result = self.aligner(feat_b, feat_a)
        aligned_b = align_result["aligned"]
        confidence = align_result["confidence"]
        offsets = align_result["offsets"]

        # Attention-weighted fusion
        concat = torch.cat([feat_a, aligned_b], dim=1)
        weights = self.attn(concat)  # (B, 2, H, W)

        w_a = weights[:, 0:1, :, :]  # (B, 1, H, W)
        w_b = weights[:, 1:2, :, :]  # (B, 1, H, W)

        fused = w_a * feat_a + w_b * aligned_b

        return {
            "fused": fused,
            "alignment_confidence": confidence,
            "offsets": offsets,
        }


class CrossExposureFusion(nn.Module):
    """Multi-scale cross-exposure feature fusion.

    Operates on encoder feature pyramids from two exposures. For each scale:
    1. Align the high-exposure features to low-exposure via deformable alignment
    2. Attention-weighted merge

    Args:
        feature_channels: Tuple of channel counts per scale (from coarse to fine).
            Default matches SwinEncoder output: (1024, 512, 256, 128).
    """

    def __init__(
        self,
        feature_channels: tuple = (1024, 512, 256, 128),
    ) -> None:
        super().__init__()
        self.feature_channels = feature_channels

        # Per-scale fusion blocks (coarse to fine)
        self.scale_blocks = nn.ModuleList([
            _ScaleFusionBlock(ch) for ch in feature_channels
        ])

    def forward(
        self,
        features_L: Dict[str, Tensor],
        features_H: Dict[str, Tensor],
    ) -> Dict[str, Tensor]:
        """Fuse low and high exposure feature pyramids.

        Args:
            features_L: Low-exposure encoder features with keys f1..f4.
            features_H: High-exposure encoder features with keys f1..f4.

        Returns:
            Dict with:
                fused_features: Dict of fused features per scale (f1..f4).
                alignment_confidences: Dict of confidence maps per scale.
                offsets: Dict of offset maps per scale.
        """
        scale_keys = ["f1", "f2", "f3", "f4"]
        fused_features: Dict[str, Tensor] = {}
        alignment_confidences: Dict[str, Tensor] = {}
        offsets: Dict[str, Tensor] = {}

        # Pass through f_half unchanged (no fusion needed at half-resolution)
        if "f_half" in features_L:
            fused_features["f_half"] = features_L["f_half"]

        for i, key in enumerate(scale_keys):
            feat_L = features_L[key]
            feat_H = features_H[key]

            result = self.scale_blocks[i](feat_L, feat_H)
            fused_features[key] = result["fused"]
            alignment_confidences[key] = result["alignment_confidence"]
            offsets[key] = result["offsets"]

        return {
            "fused_features": fused_features,
            "alignment_confidences": alignment_confidences,
            "offsets": offsets,
        }
