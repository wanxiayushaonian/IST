"""Multi-Scale Gradient (MSG) loss for image reconstruction."""

import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
import kornia.morphology as kn_morph

from .image_derivative import ImageDerivative

__all__ = ["MSGLoss"]


class MSGLoss(nn.Module):
    """Multi-Scale Gradient loss.

    Args:
        scales: Number of spatial scales.
        taps: Derivative tap radius per scale.
        k_size: Gaussian blur kernel size per scale.
        eps: Small constant for numerical stability.
    """

    def __init__(
        self,
        scales: int = 4,
        taps: list[int] | None = None,
        k_size: list[int] | None = None,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.n_scale = scales
        self.taps = taps or [1] * scales
        self.k_size = k_size or [3] * scales
        self.eps = eps

        if len(self.taps) != self.n_scale:
            raise ValueError(
                f"taps length {len(self.taps)} must equal n_scale {self.n_scale}"
            )
        if len(self.k_size) != self.n_scale:
            raise ValueError(
                f"k_size length {len(self.k_size)} must equal n_scale {self.n_scale}"
            )

        self.img_derivative = ImageDerivative()

        # Register erosion kernels as buffers for automatic device management
        for i, tap in enumerate(self.taps):
            kernel = torch.ones(2 * tap + 1, 2 * tap + 1)
            self.register_buffer(f'erod_kernel_{i}', kernel)

    def forward(
        self,
        output: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        device = output.device

        diff = output - target

        if mask is None:
            mask = torch.ones(
                diff.shape[0], 1, diff.shape[2], diff.shape[3],
                device=device,
            )

        loss = torch.tensor(0.0, device=device)
        for i in range(self.n_scale):
            mask_resized = torch.floor(self._resize_aa(mask, i) + 0.001)
            erod_kernel = getattr(self, f'erod_kernel_{i}')
            mask_eroded = kn_morph.erosion(mask_resized, erod_kernel)
            diff_resized = self._resize_aa(diff, i)
            grad_mag = self._gradient_mag(diff_resized, i)
            grad_mag_mean = torch.mean(grad_mag, dim=1, keepdim=True)
            weighted = mask_eroded * grad_mag_mean
            loss = loss + torch.sum(weighted) / (
                torch.sum(mask_eroded) * grad_mag.shape[1] + self.eps
            )

        return loss / self.n_scale

    def _resize_aa(self, img: torch.Tensor, scale: int) -> torch.Tensor:
        if scale == 0:
            return img
        blurred = TF.gaussian_blur(img, self.k_size[scale])
        return blurred[:, :, :: 2 ** scale, :: 2 ** scale]

    def _gradient_mag(self, diff: torch.Tensor, scale: int) -> torch.Tensor:
        grad_x, grad_y = self.img_derivative(diff, self.taps[scale])
        grad_magnitude = torch.sqrt(grad_x.pow(2) + grad_y.pow(2) + self.eps)
        return torch.nan_to_num(grad_magnitude)
