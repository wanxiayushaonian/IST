"""MEF-IST Pipeline: Multi-Exposure Fusion Intrinsic Semantic Transformer.

Assembles a shared Swin encoder, cross-exposure fusion module, and
exposure-conditioned shading decoder into a single pipeline for self-supervised
intrinsic image decomposition from paired exposure images.
"""

import logging
import torch.nn as nn
from typing import Dict, Iterator
from torch import Tensor
from torch.nn.parameter import Parameter
from omegaconf import DictConfig

from ..backbone.swin_encoder import SwinEncoder
from ..decoders.reflectance_decoder import ReflectanceDecoder
from ..decoders.shading_decoder import ShadingDecoder
from ..decoders.semantic_decoder import SemanticDecoder
from .cross_exposure_fusion import CrossExposureFusion
from .exposure_conditioning import ExposureConditioning

logger = logging.getLogger(__name__)
__all__ = ["MEFISTPipeline"]


class MEFISTPipeline(nn.Module):
    """Multi-Exposure Fusion IST pipeline.

    Architecture:
        1. Shared Swin encoder processes I_L and I_H sequentially
        2. CrossExposureFusion aligns and merges multi-scale features
        3. ReflectanceDecoder produces shared reflectance R
        4. ShadingDecoder + ExposureConditioning produces S_L and S_H
        5. Optional SemanticDecoder for segmentation

    Args:
        cfg: Model configuration with encoder, reflectance, shading,
             semantic, and fusion sub-configs.
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()

        # Shared encoder
        enc_cfg = cfg.encoder
        self.encoder = SwinEncoder(
            backbone=enc_cfg.get("backbone", "swin_base_patch4_window12_384.ms_in21k"),
            pretrained=enc_cfg.get("pretrained", True),
            pretrained_path=enc_cfg.get("pretrained_path", None),
        )

        # Feature channels from encoder
        feat_channels = tuple(enc_cfg.get("in_channels", [1024, 512, 256, 128]))

        # Cross-exposure fusion
        fusion_cfg = cfg.get("fusion", {})
        self.fusion = CrossExposureFusion(
            feature_channels=tuple(
                fusion_cfg.get("feature_channels", feat_channels)
            ),
        )

        # Reflectance decoder (shared across exposures)
        ref_cfg = cfg.reflectance
        self.reflectance_decoder = ReflectanceDecoder(
            in_channels=tuple(ref_cfg.get("in_channels", list(feat_channels))),
            base_channels=ref_cfg.get("base_channels", 64),
            output_channels=ref_cfg.get("output_channels", 3),
        )

        # Shading decoder (produces canonical shading, then conditioned)
        sha_cfg = cfg.shading
        self.shading_decoder = ShadingDecoder(
            in_channels=tuple(sha_cfg.get("in_channels", list(feat_channels))),
            base_channels=sha_cfg.get("base_channels", 64),
            output_channels=sha_cfg.get("output_channels", 3),
            use_softplus=sha_cfg.get("use_softplus", False),
        )

        # Exposure conditioning for shading
        cond_cfg = cfg.get("exposure_conditioning", {})
        self.exposure_condition_L = ExposureConditioning(
            num_features=sha_cfg.get("output_channels", 3),
            hidden_dim=cond_cfg.get("hidden_dim", 32),
        )
        self.exposure_condition_H = ExposureConditioning(
            num_features=sha_cfg.get("output_channels", 3),
            hidden_dim=cond_cfg.get("hidden_dim", 32),
        )

        # Semantic decoder (optional, detachable)
        sem_cfg = cfg.get("semantic", {})
        self.semantic_decoder = SemanticDecoder(
            in_channels=sem_cfg.get("in_channels", 128),
            num_classes=sem_cfg.get("num_classes", 40),
            enabled=sem_cfg.get("enabled", True),
        )

    def forward(
        self,
        image_L: Tensor,
        image_H: Tensor,
        delta_t_L: Tensor,
        delta_t_H: Tensor,
        return_semantic: bool = True,
    ) -> Dict[str, Tensor]:
        """Forward pass for dual-exposure intrinsic decomposition.

        Args:
            image_L: Low-exposure image (B, 3, H, W).
            image_H: High-exposure image (B, 3, H, W).
            delta_t_L: Low exposure time (B,) or (B, 1).
            delta_t_H: High exposure time (B,) or (B, 1).
            return_semantic: Whether to compute segmentation.

        Returns:
            Dict with reflectance, shading_L, shading_h, recon_L, recon_H,
            hdr_recon, encoder_features_L, encoder_features_H,
            alignment_confidences, segmentation (optional).

        Raises:
            ValueError: If input shapes don't match or exposure times are invalid.
        """
        # Input validation
        if image_L.shape != image_H.shape:
            raise ValueError(
                f"Image shapes must match: image_L {image_L.shape} != image_H {image_H.shape}"
            )
        if image_L.dim() != 4 or image_L.shape[1] != 3:
            raise ValueError(
                f"Images must be (B, 3, H, W), got {image_L.shape}"
            )
        if delta_t_L.min() <= 0 or delta_t_H.min() <= 0:
            raise ValueError(
                f"Exposure times must be positive: delta_t_L min={delta_t_L.min().item():.2e}, "
                f"delta_t_H min={delta_t_H.min().item():.2e}"
            )

        # Shared encoder: process both exposures sequentially
        features_L = self.encoder(image_L)
        features_H = self.encoder(image_H)

        # Cross-exposure fusion
        fusion_result = self.fusion(features_L, features_H)
        fused_features = fusion_result["fused_features"]
        alignment_confidences = fusion_result["alignment_confidences"]

        # Decode reflectance from fused features
        reflectance, multi_scale_features = self.reflectance_decoder(fused_features)

        # Decode canonical shading from fused features
        shading_raw = self.shading_decoder(fused_features)

        # Apply exposure conditioning to get exposure-specific shading
        shading_L = self.exposure_condition_L(shading_raw, delta_t_L)
        shading_H = self.exposure_condition_H(shading_raw, delta_t_H)

        # Reconstructions
        recon_L = reflectance * shading_L
        recon_H = reflectance * shading_H

        # HDR reconstruction (canonical: use geometric mean of exposure times)
        # S_canonical = shading_raw (unconditioned)
        hdr_recon = reflectance * shading_raw

        result: Dict[str, Tensor] = {
            "reflectance": reflectance,
            "shading_raw": shading_raw,
            "shading_L": shading_L,
            "shading_H": shading_H,
            "reconstructed_L": recon_L,
            "reconstructed_H": recon_H,
            "hdr_recon": hdr_recon,
            "encoder_features_L": features_L,
            "encoder_features_H": features_H,
            "alignment_confidences": alignment_confidences,
            "segmentation": None,
        }

        # Semantic decoder (training only)
        if return_semantic and self.semantic_decoder.enabled:
            seg = self.semantic_decoder(
                multi_scale_features,
                target_size=(image_L.shape[2], image_L.shape[3]),
            )
            result["segmentation"] = seg
            result["multi_scale_features"] = multi_scale_features

        return result

    def freeze_encoder(self) -> None:
        """Freeze encoder weights."""
        for param in self.encoder.parameters():
            param.requires_grad = False
        logger.info("MEF encoder frozen")

    def unfreeze_encoder(self) -> None:
        """Unfreeze encoder weights."""
        for param in self.encoder.parameters():
            param.requires_grad = True
        logger.info("MEF encoder unfrozen")

    def disable_semantic(self) -> None:
        """Disable semantic decoder."""
        self.semantic_decoder.enabled = False
        logger.info("MEF semantic decoder disabled")

    def get_encoder_params(self) -> Iterator[Parameter]:
        """Return encoder parameters.

        Returns:
            Iterator over encoder parameters.
        """
        return self.encoder.parameters()

    def get_decoder_params(self) -> list[Parameter]:
        """Return decoder + fusion + conditioning parameters.

        Returns:
            List of all decoder, fusion, and conditioning parameters.
        """
        params = list(self.reflectance_decoder.parameters())
        params += list(self.shading_decoder.parameters())
        params += list(self.fusion.parameters())
        params += list(self.exposure_condition_L.parameters())
        params += list(self.exposure_condition_H.parameters())
        if self.semantic_decoder.enabled:
            params += list(self.semantic_decoder.parameters())
        return params
