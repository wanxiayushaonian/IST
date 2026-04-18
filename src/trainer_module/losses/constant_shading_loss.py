"""Constant shading loss for SAW dataset.

Penalizes shading variation within same-material regions and
enforces shadow boundary consistency.
"""
import torch
import torch.nn as nn
from torch import Tensor

__all__ = ["ConstantShadingLoss"]


class ConstantShadingLoss(nn.Module):
    """SAW constant shading loss + shadow boundary consistency.

    Args:
        lambda_const: Weight for constant shading within materials.
        lambda_shadow: Weight for shadow boundary consistency.
    """

    def __init__(
        self,
        lambda_const: float = 1.0,
        lambda_shadow: float = 0.5,
    ) -> None:
        super().__init__()
        self.lambda_const = lambda_const
        self.lambda_shadow = lambda_shadow

    def forward(
        self,
        shading: Tensor,
        material_mask: Tensor,
        shadow_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute SAW loss.

        Args:
            shading: (B, 3, H, W) predicted shading.
            material_mask: (B, K, H, W) one-hot material segmentation.
            shadow_mask: (B, 1, H, W) optional binary shadow mask.

        Returns:
            Dict with total, const, shadow losses.
        """
        # Grayscale shading for material regions
        S = 0.2126 * shading[:, 0] + 0.7152 * shading[:, 1] + 0.0722 * shading[:, 2]
        S = S.unsqueeze(1)  # (B, 1, H, W)

        # Constant shading within each material
        const_loss = self._constant_shading_loss(S, material_mask)

        result = {
            "total": self.lambda_const * const_loss,
            "const": const_loss,
            "shadow": torch.tensor(0.0, device=shading.device),
        }

        # Shadow boundary consistency
        if shadow_mask is not None:
            shadow_loss = self._shadow_boundary_loss(S, shadow_mask)
            result["shadow"] = shadow_loss
            result["total"] = self.lambda_const * const_loss + self.lambda_shadow * shadow_loss

        return result

    def _constant_shading_loss(
        self, shading: Tensor, material_mask: Tensor,
    ) -> Tensor:
        """Variance of shading within each material region."""
        B, K, H, W = material_mask.shape

        # Weighted mean shading per material
        mask_sum = material_mask.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
        mean_S = (shading * material_mask).sum(dim=(2, 3), keepdim=True) / mask_sum

        # Weighted variance
        var_S = (material_mask * (shading - mean_S) ** 2).sum(dim=(2, 3)) / mask_sum.squeeze(-1).squeeze(-1)

        # Average over materials and batch
        return var_S.mean()

    def _shadow_boundary_loss(
        self, shading: Tensor, shadow_mask: Tensor,
    ) -> Tensor:
        """Shadow boundary: shading should be smooth across non-shadow boundaries."""
        # Gradient of shading
        s_grad_x = torch.abs(shading[:, :, :, 1:] - shading[:, :, :, :-1])
        s_grad_y = torch.abs(shading[:, :, 1:, :] - shading[:, :, :-1, :])

        # Gradient of shadow mask (boundary indicator)
        m_grad_x = torch.abs(shadow_mask[:, :, :, 1:] - shadow_mask[:, :, :, :-1])
        m_grad_y = torch.abs(shadow_mask[:, :, 1:, :] - shadow_mask[:, :, :-1, :])

        # Penalize shading gradient at non-shadow boundaries
        boundary_weight = 1.0 - m_grad_x
        loss_x = (s_grad_x * boundary_weight).mean()

        boundary_weight = 1.0 - m_grad_y
        loss_y = (s_grad_y * boundary_weight).mean()

        return loss_x + loss_y
