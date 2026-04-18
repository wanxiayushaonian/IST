"""MEF-specific loss functions for self-supervised intrinsic decomposition.

Provides six loss classes that exploit multi-exposure physical constraints:
1. HDRLoss                 - HDR reconstruction quality
2. CrossExposureRLoss      - Reflectance consistency across exposures
3. ShadingRatioLoss        - Physical shading-exposure ratio constraint
4. ExposureWarpConsistencyLoss - Cross-exposure reconstruction
5. EdgeAwareSmoothnessLoss - Smooth shading prior
6. MotionEdgeConsistencyLoss - Motion-aware reflectance regularization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict
from torch import Tensor

__all__ = [
    "HDRLoss",
    "CrossExposureRLoss",
    "ShadingRatioLoss",
    "ExposureWarpConsistencyLoss",
    "EdgeAwareSmoothnessLoss",
    "MotionEdgeConsistencyLoss",
]


class HDRLoss(nn.Module):
    """HDR reconstruction loss: ||I_HDR - R * S_canonical|| + DSSIM.

    Compares predicted HDR (R * S_canonical) against ground-truth HDR.
    S_canonical is the shading at a canonical exposure time.

    Args:
        lambda_l2: Weight for L2 term.
        lambda_dssim: Weight for DSSIM term.
    """

    def __init__(
        self,
        lambda_l2: float = 1.0,
        lambda_dssim: float = 0.1,
    ) -> None:
        super().__init__()
        self.lambda_l2 = lambda_l2
        self.lambda_dssim = lambda_dssim

    def forward(
        self,
        hdr_recon: Tensor,
        hdr_gt: Tensor,
    ) -> Dict[str, Tensor]:
        """Compute HDR reconstruction loss.

        Args:
            hdr_recon: Predicted HDR image R * S_canonical (B, 3, H, W).
            hdr_gt: Ground-truth HDR image (B, 3, H, W).

        Returns:
            Dict with total, l2, dssim losses.
        """
        l2 = F.mse_loss(hdr_recon, hdr_gt)
        dssim = self._dssim(hdr_recon, hdr_gt)
        total = self.lambda_l2 * l2 + self.lambda_dssim * dssim

        return {"total": total, "l2": l2, "dssim": dssim}

    @staticmethod
    def _dssim(pred: Tensor, target: Tensor, window_size: int = 11) -> Tensor:
        """Compute DSSIM between two images."""
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        channels = pred.shape[1]
        sigma = 1.5

        coords = torch.arange(window_size, dtype=pred.dtype, device=pred.device)
        coords = coords - window_size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        kernel = g.unsqueeze(1) @ g.unsqueeze(0)
        kernel = kernel.unsqueeze(0).unsqueeze(0).expand(channels, 1, -1, -1)

        pad = window_size // 2
        mu_p = F.conv2d(pred, kernel, padding=pad, groups=channels)
        mu_t = F.conv2d(target, kernel, padding=pad, groups=channels)

        sigma_p = F.conv2d(pred ** 2, kernel, padding=pad, groups=channels) - mu_p ** 2
        sigma_t = F.conv2d(target ** 2, kernel, padding=pad, groups=channels) - mu_t ** 2
        sigma_cross = F.conv2d(pred * target, kernel, padding=pad, groups=channels) - mu_p * mu_t

        ssim = ((2 * mu_p * mu_t + C1) * (2 * sigma_cross + C2)) / (
            (mu_p ** 2 + mu_t ** 2 + C1) * (sigma_p + sigma_t + C2)
        )
        return (1.0 - ssim.mean()) / 2.0


class CrossExposureRLoss(nn.Module):
    """Cross-exposure reflectance consistency loss.

    Physics constraint: reflectance is invariant to exposure changes.
    Loss = ||R_pred - R_aligned_other||_1 * confidence

    Args:
        lambda_loss: Weight for this loss term.
    """

    def __init__(self, lambda_loss: float = 1.0) -> None:
        super().__init__()
        self.lambda_loss = lambda_loss

    def forward(
        self,
        reflectance: Tensor,
        reflectance_aligned: Tensor,
        alignment_confidence: Tensor,
    ) -> Dict[str, Tensor]:
        """Compute cross-exposure reflectance consistency loss.

        Args:
            reflectance: Fused reflectance R (B, 3, H, W).
            reflectance_aligned: R from other exposure, aligned (B, 3, H, W).
            alignment_confidence: Confidence in alignment (B, 1, H, W).

        Returns:
            Dict with total and raw loss.
        """
        diff = torch.abs(reflectance - reflectance_aligned)
        weighted = diff * alignment_confidence
        raw = weighted.mean()
        total = self.lambda_loss * raw
        return {"total": total, "raw": raw}


class ShadingRatioLoss(nn.Module):
    """Shading-exposure ratio consistency loss.

    Physics constraint: S_L * delta_t_H ≈ S_H * delta_t_L.
    Shading should scale linearly with exposure time.

    Args:
        lambda_loss: Weight for this loss term.
    """

    def __init__(self, lambda_loss: float = 1.0) -> None:
        super().__init__()
        self.lambda_loss = lambda_loss

    def forward(
        self,
        shading_L: Tensor,
        shading_H: Tensor,
        delta_t_L: Tensor,
        delta_t_H: Tensor,
    ) -> Dict[str, Tensor]:
        """Compute shading ratio consistency loss.

        Args:
            shading_L: Predicted shading for low exposure (B, 3, H, W).
            shading_H: Predicted shading for high exposure (B, 3, H, W).
            delta_t_L: Low exposure time (B,) or (B, 1).
            delta_t_H: High exposure time (B,) or (B, 1).

        Returns:
            Dict with total and raw loss.
        """
        if delta_t_L.dim() == 1:
            delta_t_L = delta_t_L.unsqueeze(-1)  # (B, 1)
        if delta_t_H.dim() == 1:
            delta_t_H = delta_t_H.unsqueeze(-1)  # (B, 1)

        # S_L * delta_t_H should approximate S_H * delta_t_L
        ratio_L = shading_L * delta_t_H.unsqueeze(-1).unsqueeze(-1)
        ratio_H = shading_H * delta_t_L.unsqueeze(-1).unsqueeze(-1)

        raw = F.mse_loss(ratio_L, ratio_H)
        total = self.lambda_loss * raw
        return {"total": total, "raw": raw}


class ExposureWarpConsistencyLoss(nn.Module):
    """Cross-exposure reconstruction consistency loss.

    Verifies: R * S_H * (delta_t_L / delta_t_H) ≈ I_L.
    Uses the predicted shading ratio to reconstruct the other exposure.

    Args:
        lambda_loss: Weight for this loss term.
    """

    def __init__(self, lambda_loss: float = 1.0) -> None:
        super().__init__()
        self.lambda_loss = lambda_loss

    def forward(
        self,
        reflectance: Tensor,
        shading_H: Tensor,
        image_L: Tensor,
        delta_t_L: Tensor,
        delta_t_H: Tensor,
    ) -> Dict[str, Tensor]:
        """Compute exposure warp consistency loss.

        Args:
            reflectance: Fused reflectance R (B, 3, H, W).
            shading_H: Predicted shading for high exposure (B, 3, H, W).
            image_L: Low exposure input image (B, 3, H, W).
            delta_t_L: Low exposure time (B,) or (B, 1).
            delta_t_H: High exposure time (B,) or (B, 1).

        Returns:
            Dict with total and raw loss.
        """
        if delta_t_L.dim() == 1:
            delta_t_L = delta_t_L.unsqueeze(-1)
        if delta_t_H.dim() == 1:
            delta_t_H = delta_t_H.unsqueeze(-1)

        ratio = (delta_t_L / delta_t_H.clamp(min=1e-8)).unsqueeze(-1).unsqueeze(-1)
        recon_L = reflectance * shading_H * ratio

        raw = F.l1_loss(recon_L, image_L)
        total = self.lambda_loss * raw
        return {"total": total, "raw": raw}


class EdgeAwareSmoothnessLoss(nn.Module):
    """Edge-aware smoothness loss for shading.

    Encourages smooth shading where image gradients are small:
    sum(|grad S| * exp(-beta * |grad I|))

    Args:
        lambda_loss: Weight for this loss term.
        beta: Edge sensitivity parameter.
    """

    def __init__(
        self,
        lambda_loss: float = 1.0,
        beta: float = 10.0,
    ) -> None:
        super().__init__()
        self.lambda_loss = lambda_loss
        self.beta = beta

    def forward(
        self,
        shading: Tensor,
        image: Tensor,
    ) -> Dict[str, Tensor]:
        """Compute edge-aware smoothness loss.

        Args:
            shading: Predicted shading (B, 3, H, W).
            image: Input image for edge computation (B, 3, H, W).

        Returns:
            Dict with total and raw loss.
        """
        # Shading gradients
        grad_s_x = torch.abs(shading[:, :, :, 1:] - shading[:, :, :, :-1])
        grad_s_y = torch.abs(shading[:, :, 1:, :] - shading[:, :, :-1, :])

        # Image gradients (grayscale for edge detection)
        gray = image.mean(dim=1, keepdim=True)
        grad_i_x = torch.abs(gray[:, :, :, 1:] - gray[:, :, :, :-1])
        grad_i_y = torch.abs(gray[:, :, 1:, :] - gray[:, :, :-1, :])

        # Edge-aware weighting
        weight_x = torch.exp(-self.beta * grad_i_x)
        weight_y = torch.exp(-self.beta * grad_i_y)

        smooth_x = (grad_s_x * weight_x).mean()
        smooth_y = (grad_s_y * weight_y).mean()

        raw = smooth_x + smooth_y
        total = self.lambda_loss * raw
        return {"total": total, "raw": raw}


class MotionEdgeConsistencyLoss(nn.Module):
    """Motion-edge consistency loss for reflectance regularization.

    Reflectance edges should be suppressed where alignment confidence is low
    (indicating motion / occlusion boundaries):
    |grad R| * (1 - alignment_confidence)

    Args:
        lambda_loss: Weight for this loss term.
    """

    def __init__(self, lambda_loss: float = 1.0) -> None:
        super().__init__()
        self.lambda_loss = lambda_loss

    def forward(
        self,
        reflectance: Tensor,
        alignment_confidence: Tensor,
    ) -> Dict[str, Tensor]:
        """Compute motion-edge consistency loss.

        Args:
            reflectance: Predicted reflectance (B, 3, H, W).
            alignment_confidence: Alignment confidence (B, 1, H, W).

        Returns:
            Dict with total and raw loss.
        """
        # Reflectance gradients
        grad_r_x = torch.abs(reflectance[:, :, :, 1:] - reflectance[:, :, :, :-1])
        grad_r_y = torch.abs(reflectance[:, :, 1:, :] - reflectance[:, :, :-1, :])

        # Low confidence mask: (1 - confidence) highlights uncertain regions
        low_conf = 1.0 - alignment_confidence

        # Crop confidence to match gradient spatial dims
        conf_x = low_conf[:, :, :, 1:]
        conf_y = low_conf[:, :, 1:, :]

        motion_x = (grad_r_x * conf_x).mean()
        motion_y = (grad_r_y * conf_y).mean()

        raw = motion_x + motion_y
        total = self.lambda_loss * raw
        return {"total": total, "raw": raw}
