"""Intrinsic Semantic Transformer -- full pipeline."""
import logging
import torch
import torch.nn as nn
from typing import Dict, List, Optional
from torch import Tensor
from omegaconf import DictConfig

from .backbone.swin_encoder import SwinEncoder
from .decoders.reflectance_decoder import ReflectanceDecoder
from .decoders.shading_decoder import ShadingDecoder
from .decoders.semantic_decoder import SemanticDecoder

logger = logging.getLogger(__name__)
__all__ = ["IntrinsicSemanticTransformer"]


class IntrinsicSemanticTransformer(nn.Module):
    """IST pipeline: Swin encoder + dual decoders + optional semantic decoder.

    Args:
        cfg: Model configuration with fields:
            encoder: backbone name, pretrained flag
            reflectance: decoder params
            shading: decoder params
            semantic: decoder params (num_classes, enabled)
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()

        # Encoder
        enc_cfg = cfg.encoder
        self.encoder = SwinEncoder(
            backbone=enc_cfg.get("backbone", "swin_base_patch4_window12_384.ms_in21k"),
            pretrained=enc_cfg.get("pretrained", True),
        )

        # Dual decoders
        ref_cfg = cfg.reflectance
        self.reflectance_decoder = ReflectanceDecoder(
            in_channels=tuple(ref_cfg.get("in_channels", [1024, 512, 256, 128])),
            base_channels=ref_cfg.get("base_channels", 64),
            output_channels=ref_cfg.get("output_channels", 3),
        )

        sha_cfg = cfg.shading
        self.shading_decoder = ShadingDecoder(
            in_channels=tuple(sha_cfg.get("in_channels", [1024, 512, 256, 128])),
            base_channels=sha_cfg.get("base_channels", 64),
            output_channels=sha_cfg.get("output_channels", 3),
            use_softplus=sha_cfg.get("use_softplus", False),
        )

        # Semantic decoder (training only, detachable)
        sem_cfg = cfg.get("semantic", {})
        self.semantic_decoder = SemanticDecoder(
            in_channels=sem_cfg.get("in_channels", 128),
            num_classes=sem_cfg.get("num_classes", 40),
            enabled=sem_cfg.get("enabled", True),
        )

    def forward(
        self,
        image: Tensor,
        return_semantic: bool = True,
    ) -> Dict[str, Tensor]:
        """Forward pass through the full pipeline.

        Args:
            image: Input image (B, 3, H, W).
            return_semantic: Whether to compute semantic segmentation.

        Returns:
            Dict with:
                reflectance: (B, 3, H, W) in [0, 1]
                shading: (B, 3, H, W)
                reconstructed: (B, 3, H, W) = R * S
                segmentation: (B, C, H, W) or None
                encoder_features: Dict of multi-scale features
        """
        # Encode
        features = self.encoder(image)

        # Decode reflectance (also returns multi-scale features for semantic)
        reflectance, multi_scale_features = self.reflectance_decoder(features)

        # Decode shading
        shading = self.shading_decoder(features)

        # Reconstruct: R * S
        reconstructed = reflectance * shading

        result = {
            "reflectance": reflectance,
            "shading": shading,
            "reconstructed": reconstructed,
            "encoder_features": features,
            "segmentation": None,
        }

        # Semantic decoder (training only)
        if return_semantic and self.semantic_decoder.enabled:
            seg = self.semantic_decoder(
                multi_scale_features,
                target_size=(image.shape[2], image.shape[3]),
            )
            result["segmentation"] = seg
            result["multi_scale_features"] = multi_scale_features

        return result

    def freeze_encoder(self) -> None:
        """Freeze encoder weights (for Phase 1 training)."""
        for param in self.encoder.parameters():
            param.requires_grad = False
        logger.info("Encoder frozen")

    def unfreeze_encoder(self) -> None:
        """Unfreeze encoder weights (for Phase 2 fine-tuning)."""
        for param in self.encoder.parameters():
            param.requires_grad = True
        logger.info("Encoder unfrozen")

    def disable_semantic(self) -> None:
        """Disable semantic decoder for inference."""
        self.semantic_decoder.enabled = False
        logger.info("Semantic decoder disabled")

    def get_encoder_params(self):
        """Return encoder parameters for separate optimizer groups."""
        return self.encoder.parameters()

    def get_decoder_params(self):
        """Return decoder parameters (reflectance + shading) for optimizer groups."""
        params = list(self.reflectance_decoder.parameters())
        params += list(self.shading_decoder.parameters())
        return params
