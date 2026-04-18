"""Image derivative computation using separable filter kernels.

Provides gradient computation with multiple tap sizes (3, 5, 7, 9, 13)
using kornia's separable 2D filtering.
"""

import torch
import torch.nn as nn
import kornia.filters as kn_filters

__all__ = ["ImageDerivative"]


class ImageDerivative(nn.Module):
    """Compute image gradients using separable derivative kernels.

    Each tap kernel consists of two rows:
      - Row 0: derivative kernel (1st-order finite difference)
      - Row 1: prefilter kernel (smoothing)

    Kernels are registered as buffers for automatic device management.
    """

    def __init__(self) -> None:
        super().__init__()

        tap_3 = torch.tensor([
            [0.425287, -0.0000, -0.425287],
            [0.229879, 0.540242, 0.229879],
        ])
        tap_5 = torch.tensor([
            [0.109604, 0.276691, 0.000000, -0.276691, -0.109604],
            [0.037659, 0.249153, 0.426375, 0.249153, 0.037659],
        ])
        tap_7 = torch.tensor([
            [0.018708, 0.125376, 0.193091, 0.000000,
             -0.193091, -0.125376, -0.018708],
            [0.004711, 0.069321, 0.245410, 0.361117,
             0.245410, 0.069321, 0.004711],
        ])
        tap_9 = torch.tensor([
            [0.0032, 0.0350, 0.1190, 0.1458, -0.0000,
             -0.1458, -0.1190, -0.0350, -0.0032],
            [0.0009, 0.0151, 0.0890, 0.2349, 0.3201,
             0.2349, 0.0890, 0.0151, 0.0009],
        ])
        tap_11 = torch.tensor([0])
        tap_13 = torch.tensor([
            [0.0001, 0.0019, 0.0142, 0.0509, 0.0963, 0.0878, 0.0000,
             -0.0878, -0.0963, -0.0509, -0.0142, -0.0019, -0.0001],
            [0.0000, 0.0007, 0.0071, 0.0374, 0.1126, 0.2119, 0.2605,
             0.2119, 0.1126, 0.0374, 0.0071, 0.0007, 0.0000],
        ])

        # Register kernels as buffers for automatic device management
        self.register_buffer('kernel_0', tap_3)
        self.register_buffer('kernel_1', tap_5)
        self.register_buffer('kernel_2', tap_7)
        self.register_buffer('kernel_3', tap_9)
        self.register_buffer('kernel_4', tap_11)
        self.register_buffer('kernel_5', tap_13)

    def forward(
        self, img: torch.Tensor, t_id: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute image gradients.

        Args:
            img: Input image tensor of shape (B, C, H, W).
            t_id: Tap radius index. 1->tap_3, 2->tap_5, etc.

        Returns:
            Tuple of (grad_x, grad_y), each with same shape as input.

        Raises:
            NotImplementedError: If t_id=5 (tap_11 not implemented).
            ValueError: If t_id is out of valid range [1, 6].
        """
        if t_id == 5:
            raise NotImplementedError("tap_11 is not implemented")
        if not 1 <= t_id <= 6:
            raise ValueError(f"t_id must be in range [1, 6], got {t_id}")

        # Get kernel from registered buffer
        kernel = getattr(self, f'kernel_{t_id - 1}')
        prefilter = kernel[1:2, ...]
        derivative = kernel[0:1, ...]

        grad_x = kn_filters.filter2d_separable(
            img, prefilter, derivative,
            border_type="reflect", normalized=False, padding="same",
        )
        grad_y = kn_filters.filter2d_separable(
            img, derivative, prefilter,
            border_type="reflect", normalized=False, padding="same",
        )
        return grad_x, grad_y
