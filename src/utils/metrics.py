"""Evaluation metrics for intrinsic image decomposition.

Provides WHDR for IIW comparisons, average precision for SAW evaluation,
and standard image quality metrics (PSNR, SSIM, DSSIM). All functions
accept torch.Tensor inputs and return scalar tensors.
"""

from typing import Dict

import torch
from torch import Tensor


def whdr(predictions: Tensor, labels: Tensor, weights: Tensor) -> Tensor:
    """Compute Weighted Human Disagreement Rate for IIW dataset.

    Measures the fraction of human judgments that the predictions disagree
    with, weighted by confidence.

    Args:
        predictions: Predicted pairwise comparisons, shape (N,).
            Values > 0 indicate first is brighter, < 0 second is brighter,
            0 means equal.
        labels: Ground-truth human judgments, shape (N,).
            Encoded as: 1 = first brighter, -1 = second brighter, 0 = equal.
        weights: Confidence weights per comparison, shape (N,).
            Higher values indicate more confident human judgments.

    Returns:
        Scalar tensor with the weighted disagreement rate in [0, 1].
    """
    # Binirize predictions: sign of prediction determines the predicted label
    pred_sign = torch.sign(predictions)
    label_sign = torch.sign(labels)

    # Agreement occurs when signs match (including both being zero)
    agreement = pred_sign == label_sign
    disagreement = ~agreement

    total_weight = weights.sum().clamp(min=1e-8)
    whdr_value = (weights * disagreement.float()).sum() / total_weight
    return whdr_value


def average_precision(predictions: Tensor, targets: Tensor) -> Tensor:
    """Compute Average Precision for binary classification (SAW metric).

    Args:
        predictions: Predicted scores, shape (N,).
            Higher values indicate positive class.
        targets: Binary ground-truth labels, shape (N,).
            Values should be 0 or 1.

    Returns:
        Scalar tensor with the average precision value.
    """
    # Sort by descending prediction score
    sorted_indices = predictions.argsort(descending=True)
    sorted_targets = targets[sorted_indices]

    # Cumulative true positives and false positives
    cum_tp = sorted_targets.cumsum(0)
    cum_fp = (1 - sorted_targets).cumsum(0)

    total_positives = targets.sum().clamp(min=1e-8)
    precision = cum_tp / (cum_tp + cum_fp).clamp(min=1e-8)
    recall = cum_tp / total_positives

    # Prepend sentinel values
    precision = torch.cat([torch.tensor([1.0], device=predictions.device), precision])
    recall = torch.cat([torch.tensor([0.0], device=predictions.device), recall])

    # Compute area under precision-recall curve via rectangle rule
    ap = torch.sum((recall[1:] - recall[:-1]) * precision[1:])
    return ap


def psnr(pred: Tensor, target: Tensor, max_val: float = 1.0) -> Tensor:
    """Compute Peak Signal-to-Noise Ratio.

    Args:
        pred: Predicted image tensor, shape (B, C, H, W) or (C, H, W).
        target: Ground-truth image tensor, same shape as pred.
        max_val: Maximum possible pixel value. Defaults to 1.0.

    Returns:
        Scalar tensor with the PSNR value in dB.
    """
    mse = torch.mean((pred - target) ** 2)
    if mse < 1e-10:
        return torch.tensor(float("inf"), device=pred.device)
    return 10.0 * torch.log10(torch.tensor(max_val ** 2, device=pred.device, dtype=pred.dtype) / mse)


def _gaussian_kernel_1d(size: int, sigma: float, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Create a 1D Gaussian kernel.

    Args:
        size: Kernel size (odd).
        sigma: Standard deviation of the Gaussian.
        device: Torch device.
        dtype: Torch dtype.

    Returns:
        1D Gaussian kernel of shape (size,).
    """
    coords = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2.0
    kernel = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    return kernel / kernel.sum()


def _gaussian_kernel_2d(
    channels: int,
    size: int,
    sigma: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Create a 2D Gaussian kernel for depthwise convolution.

    Args:
        channels: Number of input channels.
        size: Kernel size (odd).
        sigma: Standard deviation of the Gaussian.
        device: Torch device.
        dtype: Torch dtype.

    Returns:
        2D Gaussian kernel of shape (channels, 1, size, size).
    """
    k1d = _gaussian_kernel_1d(size, sigma, device, dtype)
    k2d = k1d.unsqueeze(1) * k1d.unsqueeze(0)  # (size, size)
    kernel = k2d.expand(channels, 1, size, size).contiguous()
    return kernel


def ssim(pred: Tensor, target: Tensor, window_size: int = 11) -> Tensor:
    """Compute Structural Similarity Index.

    Uses a Gaussian weighting window and the standard SSIM formulation
    with C1 = (0.01 * L)^2 and C2 = (0.03 * L)^2 where L = 1.0.

    Args:
        pred: Predicted image tensor, shape (B, C, H, W).
        target: Ground-truth image tensor, same shape as pred.
        window_size: Size of the Gaussian window. Defaults to 11.

    Returns:
        Scalar tensor with the mean SSIM value over the batch.
    """
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    channels = pred.shape[1]
    sigma = 1.5

    kernel = _gaussian_kernel_2d(channels, window_size, sigma, pred.device, pred.dtype)
    pad = window_size // 2

    mu_pred = torch.nn.functional.conv2d(pred, kernel, padding=pad, groups=channels)
    mu_target = torch.nn.functional.conv2d(target, kernel, padding=pad, groups=channels)

    mu_pred_sq = mu_pred ** 2
    mu_target_sq = mu_target ** 2
    mu_cross = mu_pred * mu_target

    sigma_pred_sq = torch.nn.functional.conv2d(pred ** 2, kernel, padding=pad, groups=channels) - mu_pred_sq
    sigma_target_sq = torch.nn.functional.conv2d(target ** 2, kernel, padding=pad, groups=channels) - mu_target_sq
    sigma_cross = torch.nn.functional.conv2d(pred * target, kernel, padding=pad, groups=channels) - mu_cross

    numerator = (2 * mu_cross + C1) * (2 * sigma_cross + C2)
    denominator = (mu_pred_sq + mu_target_sq + C1) * (sigma_pred_sq + sigma_target_sq + C2)

    ssim_map = numerator / denominator
    return ssim_map.mean()


def dssim(pred: Tensor, target: Tensor, window_size: int = 11) -> Tensor:
    """Compute Dissimilarity Structural Similarity: (1 - SSIM) / 2.

    A distance metric derived from SSIM where 0 means identical images.

    Args:
        pred: Predicted image tensor, shape (B, C, H, W).
        target: Ground-truth image tensor, same shape as pred.
        window_size: Size of the Gaussian window. Defaults to 11.

    Returns:
        Scalar tensor with the DSSIM value in [0, 1].
    """
    return (1.0 - ssim(pred, target, window_size)) / 2.0


def compute_all_metrics(
    pred_dict: Dict[str, Tensor],
    gt_dict: Dict[str, Tensor],
) -> Dict[str, Tensor]:
    """Compute all intrinsic decomposition metrics from prediction and GT dicts.

    Expects keys 'shading', 'reflectance', and optionally 'brightness'.
    If pairwise comparison data is present ('predictions', 'labels', 'weights'),
    WHDR is also computed.

    Args:
        pred_dict: Dictionary with predicted components.
            Expected keys: 'shading' (B,C,H,W), 'reflectance' (B,C,H,W),
            optionally 'predictions' (N,) for WHDR.
        gt_dict: Dictionary with ground-truth components.
            Expected keys: 'shading' (B,C,H,W), 'reflectance' (B,C,H,W),
            optionally 'labels' (N,) and 'weights' (N,) for WHDR,
            'targets' (N,) for AP.

    Returns:
        Dictionary mapping metric names to scalar tensor values.
    """
    results: Dict[str, Tensor] = {}

    # Shading metrics
    if "shading" in pred_dict and "shading" in gt_dict:
        results["shading_psnr"] = psnr(pred_dict["shading"], gt_dict["shading"])
        results["shading_ssim"] = ssim(pred_dict["shading"], gt_dict["shading"])
        results["shading_dssim"] = dssim(pred_dict["shading"], gt_dict["shading"])

    # Reflectance metrics
    if "reflectance" in pred_dict and "reflectance" in gt_dict:
        results["reflectance_psnr"] = psnr(pred_dict["reflectance"], gt_dict["reflectance"])
        results["reflectance_ssim"] = ssim(pred_dict["reflectance"], gt_dict["reflectance"])
        results["reflectance_dssim"] = dssim(pred_dict["reflectance"], gt_dict["reflectance"])

    # WHDR for IIW-style pairwise comparisons
    if all(k in pred_dict for k in ("predictions",)) and all(k in gt_dict for k in ("labels", "weights")):
        results["whdr"] = whdr(pred_dict["predictions"], gt_dict["labels"], gt_dict["weights"])

    # Average precision for SAW-style binary classification
    if "predictions" in pred_dict and "targets" in gt_dict:
        results["average_precision"] = average_precision(pred_dict["predictions"], gt_dict["targets"])

    return results
