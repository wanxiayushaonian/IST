"""Dense supervision loss for intrinsic decomposition (Hypersim dataset).

L_dense = L2(R_pred, R_gt) + MSG_L1(R_pred, R_gt) + L2(S_pred, S_gt) + MSG_L1(S_pred, S_gt)
"""
import torch
import torch.nn as nn
from torch import Tensor

from .msg_loss import MSGLoss

__all__ = ["DenseLoss"]


class DenseLoss(nn.Module):
    """Dense pixel-wise supervision loss with multi-scale gradient penalties.

    Args:
        lambda_l2: Weight for L2 loss.
        lambda_msg: Weight for MSG (multi-scale gradient) loss.
    """

    def __init__(self, lambda_l2: float = 1.0, lambda_msg: float = 0.5) -> None:
        super().__init__()
        self.lambda_l2 = lambda_l2
        self.lambda_msg = lambda_msg
        self.msg_loss = MSGLoss(scales=4)

    def forward(
        self,
        pred_reflectance: Tensor,
        gt_reflectance: Tensor,
        pred_shading: Tensor,
        gt_shading: Tensor,
    ) -> dict[str, Tensor]:
        """Compute dense loss.

        Args:
            pred_reflectance: (B, 3, H, W)
            gt_reflectance: (B, 3, H, W)
            pred_shading: (B, 3, H, W)
            gt_shading: (B, 3, H, W)

        Returns:
            Dict with total, r_l2, r_msg, s_l2, s_msg losses.
        """
        # Reflectance losses
        r_l2 = torch.nn.functional.mse_loss(pred_reflectance, gt_reflectance)
        r_msg = self.msg_loss(pred_reflectance, gt_reflectance)

        # Shading losses
        s_l2 = torch.nn.functional.mse_loss(pred_shading, gt_shading)
        s_msg = self.msg_loss(pred_shading, gt_shading)

        total = (
            self.lambda_l2 * (r_l2 + s_l2)
            + self.lambda_msg * (r_msg + s_msg)
        )

        return {
            "total": total,
            "r_l2": r_l2,
            "r_msg": r_msg,
            "s_l2": s_l2,
            "s_msg": s_msg,
        }
