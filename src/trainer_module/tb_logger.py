"""TensorBoard logger for IST training diagnostics."""
import logging
from pathlib import Path
from typing import Dict, Optional

import torch
from torch import Tensor

logger = logging.getLogger(__name__)
__all__ = ["TBLogger"]


class TBLogger:
    """TensorBoard diagnostic logger.

    Args:
        log_dir: Directory for TensorBoard event files.
        enabled: Whether TB logging is active.
    """

    def __init__(self, log_dir: Path, enabled: bool = True) -> None:
        self.enabled = enabled
        if not enabled:
            return
        try:
            from torch.utils.tensorboard import SummaryWriter

            self._writer = SummaryWriter(log_dir=str(log_dir))
            logger.info(f"TensorBoard logging to {log_dir}")
        except ImportError:
            self.enabled = False
            logger.warning("tensorboard not installed - TB logging disabled")

    def log_scalars(
        self,
        tag_value_pairs: Dict[str, float],
        step: int,
        prefix: str = "",
    ) -> None:
        """Log scalar values."""
        if not self.enabled:
            return
        for tag, value in tag_value_pairs.items():
            full_tag = f"{prefix}/{tag}" if prefix else tag
            self._writer.add_scalar(full_tag, value, step)

    def log_histograms(
        self,
        tag_tensor_pairs: Dict[str, Tensor],
        step: int,
        prefix: str = "",
    ) -> None:
        """Log tensor histograms."""
        if not self.enabled:
            return
        for tag, tensor in tag_tensor_pairs.items():
            full_tag = f"{prefix}/{tag}" if prefix else tag
            self._writer.add_histogram(
                full_tag, tensor.detach().cpu().float(), step
            )

    def log_images(
        self,
        tag_image_pairs: Dict[str, Tensor],
        step: int,
        prefix: str = "",
    ) -> None:
        """Log image tensors."""
        if not self.enabled:
            return
        for tag, tensor in tag_image_pairs.items():
            full_tag = f"{prefix}/{tag}" if prefix else tag
            img = tensor.detach().cpu().float()
            if img.dim() == 3:
                img = img.unsqueeze(0)
            self._writer.add_images(full_tag, img, step)

    def close(self) -> None:
        """Close the TensorBoard writer."""
        if self.enabled:
            self._writer.close()
