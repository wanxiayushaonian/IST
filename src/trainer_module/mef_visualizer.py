"""MEF-specific visualization for dual-exposure decomposition results.

Extends ISTVisualizer to show paired exposures: I_L, I_H, R, S_L, S_H, HDR.
"""

import logging
from pathlib import Path
from typing import Dict

import torch
from torch import Tensor
import torchvision.utils as vutils
from PIL import Image, ImageDraw, ImageFont
import numpy as np

from .visualizer import ISTVisualizer

logger = logging.getLogger(__name__)
__all__ = ["MEFVisualizer"]


class MEFVisualizer(ISTVisualizer):
    """Visualization for MEF-IST outputs.

    Creates comparison grids showing:
    I_L | I_H | R | S_L | S_H | recon_L | recon_H | HDR

    Args:
        output_dir: Directory to save visualization images.
        max_samples: Maximum number of samples per visualization.
    """

    def __init__(self, output_dir: Path, max_samples: int = 4) -> None:
        super().__init__(output_dir, max_samples)

    def _add_text_to_image(self, img_tensor: Tensor, text: str) -> Tensor:
        """Add text label to the top of an image tensor.

        Args:
            img_tensor: (C, H, W) image tensor in [0, 1]
            text: Text to add

        Returns:
            Image tensor with text label added
        """
        # Convert to PIL
        img_np = (img_tensor.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        img_pil = Image.fromarray(img_np)

        # Create a new image with space for text
        text_height = 30
        new_img = Image.new('RGB', (img_pil.width, img_pil.height + text_height), color='white')
        new_img.paste(img_pil, (0, text_height))

        # Add text
        draw = ImageDraw.Draw(new_img)
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        except:
            font = ImageFont.load_default()

        # Center text
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        x = (new_img.width - text_width) // 2
        draw.text((x, 5), text, fill='black', font=font)

        # Convert back to tensor
        new_img_np = np.array(new_img).transpose(2, 0, 1) / 255.0
        return torch.from_numpy(new_img_np).float()

    @torch.no_grad()
    def visualize_batch(
        self,
        epoch: int,
        outputs: Dict[str, Tensor],
        batch: Dict[str, Tensor],
        prefix: str = "train",
    ) -> None:
        """Create visualization grid for a dual-exposure batch.

        Args:
            epoch: Current epoch number.
            outputs: MEFISTPipeline model outputs.
            batch: Input batch from MEFDataset.
            prefix: 'train' or 'val'.
        """
        n = min(self.max_samples, outputs["reflectance"].shape[0])

        # Define columns with labels
        columns = [
            ("Input L", batch["image_L"]),
            ("Input H", batch["image_H"]),
            ("Reflectance", outputs["reflectance"]),
            ("Shading L", outputs["shading_L"]),
            ("Shading H", outputs["shading_H"]),
            ("Recon L", outputs["reconstructed_L"]),
            ("Recon H", outputs["reconstructed_H"]),
            ("HDR Pred", outputs["hdr_recon"]),
        ]

        # Add HDR GT if available
        if "hdr_gt" in batch:
            columns.append(("HDR GT", batch["hdr_gt"]))

        # Build grid with labels
        images_with_labels = []
        for i in range(n):
            for label, tensor in columns:
                img = tensor[i]
                # Apply tone mapping to HDR content, normalize shading
                if "HDR" in label:
                    # Always apply Reinhard tone mapping for HDR
                    img = img / (1.0 + img)
                    img = torch.pow(img.clamp(min=0), 1.0 / 2.2)
                elif "Shading" in label:
                    # Normalize shading to [0,1]
                    img = self._normalize_shading(img)
                # Expand 1-channel to 3-channel for visualization
                if img.shape[0] == 1:
                    img = img.expand(3, -1, -1)
                # Add label
                img_labeled = self._add_text_to_image(img, label)
                images_with_labels.append(img_labeled)

        n_cols = len(columns)
        grid = vutils.make_grid(
            images_with_labels, nrow=n_cols, padding=4, normalize=False,
        )

        grid = grid.clamp(0, 1)
        save_path = self.vis_dir / f"{prefix}_epoch_{epoch:04d}.png"
        vutils.save_image(grid, save_path)
        logger.info(f"MEF visualization saved: {save_path}")
