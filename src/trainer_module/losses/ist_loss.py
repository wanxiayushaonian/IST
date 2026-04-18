"""Aggregated loss selector for IST training.

Routes to appropriate losses based on dataset_name:
- hypersim: DenseLoss + ReconstructionLoss
- iiw: OrderLoss + ReconstructionLoss
- saw: ConstantShadingLoss + ReconstructionLoss
- combined: All losses weighted
"""
import logging
import torch
import torch.nn as nn
from typing import Dict, Optional
from torch import Tensor
from omegaconf import DictConfig

from .dense_loss import DenseLoss
from .reconstruction_loss import ReconstructionLoss
from .order_loss import OrderLoss
from .constant_shading_loss import ConstantShadingLoss

logger = logging.getLogger(__name__)
__all__ = ["ISTLoss"]


class ISTLoss(nn.Module):
    """Aggregated loss for Intrinsic Semantic Transformer.

    Selects and combines losses based on the dataset being used.

    Args:
        cfg: Loss configuration.
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()

        loss_cfg = cfg.loss if "loss" in cfg else cfg

        self.dense_loss = DenseLoss(
            lambda_l2=loss_cfg.get("lambda_l2", 1.0),
            lambda_msg=loss_cfg.get("lambda_msg", 0.5),
        )
        self.recon_loss = ReconstructionLoss(
            lambda_l2=loss_cfg.get("lambda_recon_l2", 1.0),
            lambda_dssim=loss_cfg.get("lambda_dssim", 0.1),
        )
        self.order_loss = OrderLoss(
            margin=loss_cfg.get("order_margin", 0.2),
        )
        self.constant_shading_loss = ConstantShadingLoss(
            lambda_const=loss_cfg.get("lambda_const", 1.0),
            lambda_shadow=loss_cfg.get("lambda_shadow", 0.5),
        )

        # Dataset-specific weights
        self.lambda_dense = loss_cfg.get("lambda_dense", 1.0)
        self.lambda_recon = loss_cfg.get("lambda_recon", 1.0)
        self.lambda_order = loss_cfg.get("lambda_order", 1.0)
        self.lambda_saw = loss_cfg.get("lambda_saw", 1.0)
        self.lambda_semantic = loss_cfg.get("lambda_semantic", 0.1)

    def forward(
        self,
        outputs: Dict[str, Tensor],
        batch: Dict[str, Tensor],
        dataset_name: str = "hypersim",
    ) -> Dict[str, Tensor]:
        """Compute total loss based on dataset.

        Args:
            outputs: Model outputs with reflectance, shading, reconstructed, etc.
            batch: Ground truth batch data.
            dataset_name: Which dataset this batch comes from.

        Returns:
            Dict of all loss components and total.
        """
        losses = {}
        total = torch.tensor(0.0, device=outputs["reflectance"].device)

        # Reconstruction loss (always computed)
        if "image" in batch:
            recon = self.recon_loss(outputs["reconstructed"], batch["image"])
            losses["recon"] = recon["total"]
            losses["recon_l2"] = recon["l2"]
            losses["recon_dssim"] = recon["dssim"]
            total = total + self.lambda_recon * recon["total"]

        # Dataset-specific losses
        if dataset_name == "hypersim":
            if "reflectance_gt" in batch and "shading_gt" in batch:
                dense = self.dense_loss(
                    outputs["reflectance"], batch["reflectance_gt"],
                    outputs["shading"], batch["shading_gt"],
                )
                losses["dense"] = dense["total"]
                losses["r_l2"] = dense["r_l2"]
                losses["s_l2"] = dense["s_l2"]
                total = total + self.lambda_dense * dense["total"]

        elif dataset_name == "iiw":
            if "points_i" in batch:
                order = self.order_loss(
                    outputs["reflectance"],
                    batch["points_i"], batch["points_j"],
                    batch["comparisons"], batch["pair_weights"],
                )
                losses["order"] = order["total"]
                total = total + self.lambda_order * order["total"]

        elif dataset_name == "saw":
            if "material_mask" in batch:
                saw = self.constant_shading_loss(
                    outputs["shading"],
                    batch["material_mask"],
                    batch.get("shadow_mask", None),
                )
                losses["saw"] = saw["total"]
                losses["saw_const"] = saw["const"]
                losses["saw_shadow"] = saw["shadow"]
                total = total + self.lambda_saw * saw["total"]

        elif dataset_name == "combined":
            # Apply all available losses
            if "reflectance_gt" in batch:
                dense = self.dense_loss(
                    outputs["reflectance"], batch["reflectance_gt"],
                    outputs["shading"], batch["shading_gt"],
                )
                losses["dense"] = dense["total"]
                total = total + self.lambda_dense * dense["total"]

            if "points_i" in batch:
                order = self.order_loss(
                    outputs["reflectance"],
                    batch["points_i"], batch["points_j"],
                    batch["comparisons"], batch["pair_weights"],
                )
                losses["order"] = order["total"]
                total = total + self.lambda_order * order["total"]

            if "material_mask" in batch:
                saw = self.constant_shading_loss(
                    outputs["shading"],
                    batch["material_mask"],
                    batch.get("shadow_mask", None),
                )
                losses["saw"] = saw["total"]
                total = total + self.lambda_saw * saw["total"]

        # Semantic segmentation loss (when available)
        if outputs.get("segmentation") is not None and "segmentation_gt" in batch:
            seg_loss = nn.functional.cross_entropy(
                outputs["segmentation"], batch["segmentation_gt"].long(),
            )
            losses["semantic"] = seg_loss
            total = total + self.lambda_semantic * seg_loss

        losses["total"] = total
        return losses
