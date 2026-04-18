"""Reconstruction loss: R * S ~ diffuse image.

L_recon = ||R*S - diffuse||_2 + lambda_dssim * DSSIM(R*S, diffuse)
"""
import torch
import torch.nn as nn
from torch import Tensor

__all__ = ["ReconstructionLoss"]


class ReconstructionLoss(nn.Module):
    """Reconstruction loss combining L2 and DSSIM.

    Ensures reflectance * shading ~ diffuse (or input) image.

    Args:
        lambda_l2: Weight for L2 loss.
        lambda_dssim: Weight for DSSIM loss.
        window_size: Window size for SSIM computation.
    """

    def __init__(
        self,
        lambda_l2: float = 1.0,
        lambda_dssim: float = 0.1,
        window_size: int = 11,
    ) -> None:
        super().__init__()
        self.lambda_l2 = lambda_l2
        self.lambda_dssim = lambda_dssim
        self.window_size = window_size

    def _ssim(
        self,
        pred: Tensor,
        target: Tensor,
    ) -> Tensor:
        """Compute SSIM between two images.

        Args:
            pred: (B, C, H, W)
            target: (B, C, H, W)

        Returns:
            Scalar SSIM value.
        """
        C = pred.shape[1]

        # Create Gaussian window
        sigma = 1.5
        coords = torch.arange(self.window_size, dtype=pred.dtype, device=pred.device) - self.window_size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()

        # Outer product for 2D kernel
        kernel = g.unsqueeze(1) @ g.unsqueeze(0)
        kernel = kernel.unsqueeze(0).unsqueeze(0).expand(C, 1, -1, -1)

        pad = self.window_size // 2

        mu_pred = nn.functional.conv2d(pred, kernel, padding=pad, groups=C)
        mu_target = nn.functional.conv2d(target, kernel, padding=pad, groups=C)

        mu_pred_sq = mu_pred ** 2
        mu_target_sq = mu_target ** 2
        mu_cross = mu_pred * mu_target

        sigma_pred_sq = nn.functional.conv2d(pred ** 2, kernel, padding=pad, groups=C) - mu_pred_sq
        sigma_target_sq = nn.functional.conv2d(target ** 2, kernel, padding=pad, groups=C) - mu_target_sq
        sigma_cross = nn.functional.conv2d(pred * target, kernel, padding=pad, groups=C) - mu_cross

        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        ssim_map = ((2 * mu_cross + C1) * (2 * sigma_cross + C2)) / (
            (mu_pred_sq + mu_target_sq + C1) * (sigma_pred_sq + sigma_target_sq + C2)
        )

        return ssim_map.mean()

    def forward(
        self,
        reconstructed: Tensor,
        target: Tensor,
    ) -> dict[str, Tensor]:
        """Compute reconstruction loss.

        Args:
            reconstructed: R * S (B, 3, H, W).
            target: Diffuse/target image (B, 3, H, W).

        Returns:
            Dict with total, l2, dssim losses.
        """
        l2 = nn.functional.mse_loss(reconstructed, target)

        ssim_val = self._ssim(reconstructed, target)
        dssim = (1.0 - ssim_val) / 2.0

        total = self.lambda_l2 * l2 + self.lambda_dssim * dssim

        return {
            "total": total,
            "l2": l2,
            "dssim": dssim,
        }
