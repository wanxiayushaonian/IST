"""Image processing utilities for intrinsic image decomposition.

Provides color space conversions, tonemapping, brightness computation,
and normalization helpers. All functions operate on torch.Tensor with
shapes (B, C, H, W) or (C, H, W).
"""

from typing import Sequence, Union

import torch
from torch import Tensor

Number = Union[float, Tensor]


def srgb_to_linear(x: Tensor) -> Tensor:
    """Convert sRGB values to linear RGB via inverse gamma correction.

    Applies x^2.2 after clamping input to [0, 1].

    Args:
        x: sRGB tensor of shape (B, C, H, W) or (C, H, W).

    Returns:
        Linear RGB tensor with the same shape as input.
    """
    x = x.clamp(0.0, 1.0)
    return x.pow(2.2)


def linear_to_srgb(x: Tensor) -> Tensor:
    """Convert linear RGB values to sRGB via gamma correction.

    Applies x^(1/2.2) and clamps output to [0, 1].

    Args:
        x: Linear RGB tensor of shape (B, C, H, W) or (C, H, W).

    Returns:
        sRGB tensor with the same shape as input.
    """
    x = x.clamp(0.0, 1.0)
    return x.pow(1.0 / 2.2)


def gamma_correct(x: Tensor, gamma: float = 2.2) -> Tensor:
    """Apply general gamma correction.

    Computes x^(1/gamma) after clamping to [0, 1].

    Args:
        x: Input tensor of shape (B, C, H, W) or (C, H, W).
        gamma: Gamma value. Defaults to 2.2.

    Returns:
        Gamma-corrected tensor with the same shape as input.
    """
    x = x.clamp(0.0, 1.0)
    return x.pow(1.0 / gamma)


def tonemap_reinhard(x: Tensor, key: float = 0.18) -> Tensor:
    """Apply Reinhard tonemapping.

    Uses the extended Reinhard operator: L_out = L_white * (key * L) / (1 + key * L).

    Args:
        x: HDR input tensor of shape (B, C, H, W) or (C, H, W).
            Assumed to be in linear space with values >= 0.
        key: Scene key controlling overall brightness. Defaults to 0.18.

    Returns:
        Tonemapped tensor in [0, 1] range with the same shape as input.
    """
    x = x.clamp(min=0.0)
    mapped = (key * x) / (1.0 + key * x)
    return mapped.clamp(0.0, 1.0)


def compute_brightness(image: Tensor) -> Tensor:
    """Compute perceived brightness from an RGB image.

    Uses the standard CIE luminance weights [0.2126, 0.7152, 0.0722].

    Args:
        image: RGB tensor of shape (B, 3, H, W) or (3, H, W).

    Returns:
        Grayscale brightness tensor of shape (B, 1, H, W) or (1, H, W).
    """
    weights = torch.tensor([0.2126, 0.7152, 0.0722], device=image.device, dtype=image.dtype)
    # Handle both (B,3,H,W) and (3,H,W) inputs
    if image.dim() == 4:
        return torch.einsum("bchw,c->bhw", image, weights).unsqueeze(1)
    elif image.dim() == 3:
        return torch.einsum("chw,c->hw", image, weights).unsqueeze(0)
    else:
        raise ValueError(f"Expected 3D or 4D tensor, got {image.dim()}D")


def normalize_image(
    img: Tensor,
    mean: Sequence[float],
    std: Sequence[float],
) -> Tensor:
    """Normalize an image with given mean and standard deviation.

    Applies (img - mean) / std per channel.

    Args:
        img: Image tensor of shape (B, C, H, W) or (C, H, W).
        mean: Per-channel mean values.
        std: Per-channel standard deviation values.

    Returns:
        Normalized image tensor with the same shape as input.
    """
    mean_t = torch.tensor(mean, device=img.device, dtype=img.dtype)
    std_t = torch.tensor(std, device=img.device, dtype=img.dtype)
    if img.dim() == 4:
        mean_t = mean_t.view(1, -1, 1, 1)
        std_t = std_t.view(1, -1, 1, 1)
    elif img.dim() == 3:
        mean_t = mean_t.view(-1, 1, 1)
        std_t = std_t.view(-1, 1, 1)
    else:
        raise ValueError(f"Expected 3D or 4D tensor, got {img.dim()}D")
    return (img - mean_t) / std_t


def denormalize_image(
    img: Tensor,
    mean: Sequence[float],
    std: Sequence[float],
) -> Tensor:
    """Reverse normalization: apply std * img + mean per channel.

    Args:
        img: Normalized image tensor of shape (B, C, H, W) or (C, H, W).
        mean: Per-channel mean values used during normalization.
        std: Per-channel standard deviation values used during normalization.

    Returns:
        Denormalized image tensor with the same shape as input.
    """
    mean_t = torch.tensor(mean, device=img.device, dtype=img.dtype)
    std_t = torch.tensor(std, device=img.device, dtype=img.dtype)
    if img.dim() == 4:
        mean_t = mean_t.view(1, -1, 1, 1)
        std_t = std_t.view(1, -1, 1, 1)
    elif img.dim() == 3:
        mean_t = mean_t.view(-1, 1, 1)
        std_t = std_t.view(-1, 1, 1)
    else:
        raise ValueError(f"Expected 3D or 4D tensor, got {img.dim()}D")
    return img * std_t + mean_t
