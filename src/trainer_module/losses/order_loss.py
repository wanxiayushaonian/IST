"""Pairwise reflectance ordering loss for IIW dataset.

Weighted hinge loss on reflectance comparisons:
  L_order = sum w_ij * max(0, -d_ij * (log(R_i) - log(R_j)) + margin)
where d_ij in {+1, -1} indicates which point is brighter.
"""
import torch
import torch.nn as nn
from torch import Tensor

__all__ = ["OrderLoss"]


class OrderLoss(nn.Module):
    """Weighted pairwise reflectance ordering loss (IIW).

    Args:
        margin: Hinge margin.
        use_log: Whether to compare in log-space (recommended).
    """

    def __init__(self, margin: float = 0.2, use_log: bool = True) -> None:
        super().__init__()
        self.margin = margin
        self.use_log = use_log

    def forward(
        self,
        reflectance: Tensor,
        points_i: Tensor,
        points_j: Tensor,
        comparisons: Tensor,
        weights: Tensor,
    ) -> dict[str, Tensor]:
        """Compute pairwise ordering loss.

        Args:
            reflectance: (B, 3, H, W) predicted reflectance.
            points_i: (B, N, 2) coordinates of first points in each pair.
            points_j: (B, N, 2) coordinates of second points in each pair.
            comparisons: (B, N) comparison labels (+1: i brighter, -1: j brighter, 0: equal).
            weights: (B, N) per-pair confidence weights.

        Returns:
            Dict with total, hinge, count losses.
        """
        B, _, H, W = reflectance.shape
        device = reflectance.device

        if self.use_log:
            R = torch.log(reflectance.clamp(min=1e-6))
        else:
            R = reflectance

        # Sample reflectance at point locations
        # Normalize coordinates to [-1, 1] for grid_sample
        grid_i = self._normalize_coords(points_i, H, W)  # (B, N, 2)
        grid_j = self._normalize_coords(points_j, H, W)  # (B, N, 2)

        # Convert to grayscale for comparison
        R_gray = 0.2126 * R[:, 0] + 0.7152 * R[:, 1] + 0.0722 * R[:, 2]  # (B, H, W)
        R_gray = R_gray.unsqueeze(1)  # (B, 1, H, W)

        r_i = nn.functional.grid_sample(
            R_gray, grid_i, align_corners=True, mode="bilinear", padding_mode="border"
        ).squeeze(1)  # (B, N)

        r_j = nn.functional.grid_sample(
            R_gray, grid_j, align_corners=True, mode="bilinear", padding_mode="border"
        ).squeeze(1)  # (B, N)

        # Hinge loss: max(0, -d_ij * (r_i - r_j) + margin)
        diff = r_i - r_j
        valid_mask = comparisons != 0  # Only use non-equal comparisons
        hinge = torch.clamp(-comparisons * diff + self.margin, min=0.0)

        # Weight by confidence and valid mask
        weighted_hinge = (hinge * weights * valid_mask.float()).sum()
        count = valid_mask.float().sum().clamp(min=1.0)

        total = weighted_hinge / count

        return {
            "total": total,
            "hinge": weighted_hinge / count,
            "count": count,
        }

    @staticmethod
    def _normalize_coords(points: Tensor, H: int, W: int) -> Tensor:
        """Normalize pixel coordinates to [-1, 1] for grid_sample.

        Args:
            points: (B, N, 2) in (y, x) pixel coordinates.
            H, W: Image dimensions.

        Returns:
            (B, 1, N, 2) in [-1, 1] format for grid_sample.
        """
        # points are (y, x)
        grid = points.clone().float()
        grid[..., 0] = 2.0 * grid[..., 0] / (H - 1) - 1.0  # y -> [-1, 1]
        grid[..., 1] = 2.0 * grid[..., 1] / (W - 1) - 1.0  # x -> [-1, 1]
        # grid_sample expects (x, y) order
        grid = grid.flip(-1)  # (B, N, 2) now (x, y)
        return grid.unsqueeze(1)  # (B, 1, N, 2)
