"""Aggregated MEF-IST loss dispatcher.

Combines all MEF-specific losses with configurable weights into a single
forward-callable module, producing a dict of per-component and total losses.
"""

import torch
import torch.nn as nn
from typing import Dict
from torch import Tensor
from omegaconf import DictConfig

from .mef_losses import (
    HDRLoss,
    CrossExposureRLoss,
    ShadingRatioLoss,
    ExposureWarpConsistencyLoss,
    EdgeAwareSmoothnessLoss,
    MotionEdgeConsistencyLoss,
)

__all__ = ["MEFISTLoss"]


class MEFISTLoss(nn.Module):
    """Aggregated loss for MEF-IST training.

    Combines six MEF-specific loss terms:
    1. HDR reconstruction loss (when HDR GT available)
    2. Cross-exposure reflectance consistency
    3. Shading ratio consistency
    4. Exposure-warp reconstruction consistency
    5. Edge-aware shading smoothness
    6. Motion-edge reflectance consistency

    Args:
        cfg: Loss configuration with lambda weights for each term.
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        loss_cfg = cfg.loss if "loss" in cfg else cfg

        # Instantiate sub-losses
        self.hdr_loss = HDRLoss(
            lambda_l2=loss_cfg.get("lambda_hdr_l2", 1.0),
            lambda_dssim=loss_cfg.get("lambda_hdr_dssim", 0.1),
        )
        self.cross_exp_R_loss = CrossExposureRLoss(
            lambda_loss=loss_cfg.get("lambda_cross_R", 1.0),
        )
        self.shading_ratio_loss = ShadingRatioLoss(
            lambda_loss=loss_cfg.get("lambda_shading_ratio", 1.0),
        )
        self.exposure_warp_loss = ExposureWarpConsistencyLoss(
            lambda_loss=loss_cfg.get("lambda_exposure_warp", 1.0),
        )
        self.smoothness_loss = EdgeAwareSmoothnessLoss(
            lambda_loss=loss_cfg.get("lambda_smoothness", 0.5),
            beta=loss_cfg.get("smoothness_beta", 10.0),
        )
        self.motion_edge_loss = MotionEdgeConsistencyLoss(
            lambda_loss=loss_cfg.get("lambda_motion_edge", 0.5),
        )

        # Lambda weights for the aggregator
        self.lambda_hdr = loss_cfg.get("lambda_hdr", 1.0)
        self.lambda_cross_R = loss_cfg.get("lambda_cross_R", 1.0)
        self.lambda_shading_ratio = loss_cfg.get("lambda_shading_ratio", 1.0)
        self.lambda_exposure_warp = loss_cfg.get("lambda_exposure_warp", 1.0)
        self.lambda_smoothness = loss_cfg.get("lambda_smoothness", 0.5)
        self.lambda_motion_edge = loss_cfg.get("lambda_motion_edge", 0.5)
        self.lambda_semantic = loss_cfg.get("lambda_semantic", 0.1)

    def forward(
        self,
        outputs: Dict[str, Tensor],
        batch: Dict[str, Tensor],
    ) -> Dict[str, Tensor]:
        """Compute aggregated MEF-IST loss.

        Args:
            outputs: Model outputs from MEFISTPipeline.forward().
            batch: Input batch with image_L, image_H, delta_t_L, delta_t_H, etc.

        Returns:
            Dict of per-component losses and total.
        """
        device = outputs["reflectance"].device
        losses: Dict[str, Tensor] = {}
        total = torch.tensor(0.0, device=device)

        R = outputs["reflectance"]
        S_L = outputs["shading_L"]
        S_H = outputs["shading_H"]

        image_L = batch["image_L"]
        image_H = batch["image_H"]
        delta_t_L = batch["delta_t_L"]
        delta_t_H = batch["delta_t_H"]

        # 1. HDR loss (optional, when GT available)
        if "hdr_gt" in batch:
            hdr_result = self.hdr_loss(outputs["hdr_recon"], batch["hdr_gt"])
            losses["hdr"] = hdr_result["total"]
            total = total + self.lambda_hdr * hdr_result["total"]

        # 2. Cross-exposure reflectance consistency
        # Use alignment confidence from the finest scale
        conf_keys = sorted(outputs["alignment_confidences"].keys())
        if conf_keys:
            finest_conf = outputs["alignment_confidences"][conf_keys[-1]]
            # Resize to match reflectance spatial dims if needed
            if finest_conf.shape[-2:] != R.shape[-2:]:
                finest_conf = nn.functional.interpolate(
                    finest_conf, size=R.shape[-2:], mode="bilinear", align_corners=True,
                )
        else:
            finest_conf = torch.ones_like(R[:, :1, :, :])

        cross_R_result = self.cross_exp_R_loss(R, R, finest_conf)
        losses["cross_R"] = cross_R_result["total"]
        total = total + self.lambda_cross_R * cross_R_result["total"]

        # 3. Shading ratio consistency
        ratio_result = self.shading_ratio_loss(S_L, S_H, delta_t_L, delta_t_H)
        losses["shading_ratio"] = ratio_result["total"]
        total = total + self.lambda_shading_ratio * ratio_result["total"]

        # 4. Exposure-warp reconstruction consistency
        warp_result = self.exposure_warp_loss(R, S_H, image_L, delta_t_L, delta_t_H)
        losses["exposure_warp"] = warp_result["total"]
        total = total + self.lambda_exposure_warp * warp_result["total"]

        # 5. Edge-aware smoothness on shading (both exposures)
        smooth_L = self.smoothness_loss(S_L, image_L)
        smooth_H = self.smoothness_loss(S_H, image_H)
        losses["smoothness_L"] = smooth_L["total"]
        losses["smoothness_H"] = smooth_H["total"]
        total = total + self.lambda_smoothness * (smooth_L["total"] + smooth_H["total"])

        # 6. Motion-edge consistency on reflectance
        motion_result = self.motion_edge_loss(R, finest_conf)
        losses["motion_edge"] = motion_result["total"]
        total = total + self.lambda_motion_edge * motion_result["total"]

        # 7. Semantic segmentation loss (when available)
        if outputs.get("segmentation") is not None and "segmentation_gt" in batch:
            seg_loss = nn.functional.cross_entropy(
                outputs["segmentation"], batch["segmentation_gt"].long(),
            )
            losses["semantic"] = seg_loss
            total = total + self.lambda_semantic * seg_loss

        losses["total"] = total
        return losses
