"""Visualization for intrinsic image decomposition results."""
import logging
from pathlib import Path
from typing import Dict, Optional

import torch
from torch import Tensor
import torchvision.utils as vutils

logger = logging.getLogger(__name__)
__all__ = ["ISTVisualizer"]


class ISTVisualizer:
    """Visualization for intrinsic decomposition outputs.

    Creates comparison grids showing: input | reflectance | shading | reconstructed.

    Args:
        output_dir: Directory to save visualization images.
        max_samples: Maximum number of samples per visualization.
    """

    def __init__(self, output_dir: Path, max_samples: int = 4) -> None:
        self.vis_dir = output_dir / "visualizations"
        self.vis_dir.mkdir(parents=True, exist_ok=True)
        self.max_samples = max_samples

    @torch.no_grad()
    def visualize_batch(
        self,
        epoch: int,
        outputs: Dict[str, Tensor],
        batch: Dict[str, Tensor],
        prefix: str = "train",
    ) -> None:
        """Create visualization grid for a batch.

        Args:
            epoch: Current epoch number.
            outputs: Model outputs.
            batch: Input batch.
            prefix: 'train' or 'val'.
        """
        n = min(self.max_samples, outputs["reflectance"].shape[0])

        images: list[Tensor] = []
        titles = ["Input", "Reflectance", "Shading", "Reconstructed"]

        for i in range(n):
            row = [
                batch["image"][i],
                outputs["reflectance"][i],
                self._normalize_shading(outputs["shading"][i]),
                outputs["reconstructed"][i],
            ]

            # Add GT if available
            if "reflectance_gt" in batch:
                row.append(batch["reflectance_gt"][i])
                if i == 0:
                    titles.append("GT Reflectance")
            if "shading_gt" in batch:
                row.append(self._normalize_shading(batch["shading_gt"][i]))
                if i == 0:
                    titles.append("GT Shading")

            images.extend(row)

        n_cols = len(titles)
        grid = vutils.make_grid(
            images, nrow=n_cols, padding=2, normalize=False
        )

        # Clamp for saving
        grid = grid.clamp(0, 1)

        save_path = self.vis_dir / f"{prefix}_epoch_{epoch:04d}.png"
        vutils.save_image(grid, save_path)
        logger.info(f"Visualization saved: {save_path}")

    @staticmethod
    def _normalize_shading(shading: Tensor) -> Tensor:
        """Normalize shading for visualization using Reinhard tone mapping.

        For HDR content, applies tone mapping to preserve dynamic range.
        For LDR content (max < 2.0), uses simple min-max normalization.
        """
        s_min = shading.min()
        s_max = shading.max()
        s_mean = shading.mean()

        # Log statistics for debugging
        logger.debug(f"Shading stats: min={s_min:.4f}, max={s_max:.4f}, mean={s_mean:.4f}")

        # Check if this is HDR content (values > 2.0)
        if s_max > 2.0:
            logger.debug(f"Applying Reinhard tone mapping (max={s_max:.4f})")
            # Reinhard tone mapping: L_out = L_in / (1 + L_in)
            # This preserves relative brightness while compressing high values
            shading_tm = shading / (1.0 + shading)
            # Apply gamma correction for display
            shading_tm = torch.pow(shading_tm.clamp(min=0), 1.0 / 2.2)
            return shading_tm
        else:
            logger.debug(f"Applying min-max normalization (max={s_max:.4f})")
            # LDR content: simple min-max normalization
            if s_max - s_min > 1e-6:
                return (shading - s_min) / (s_max - s_min)
            return torch.zeros_like(shading)
