#!/usr/bin/env python3
"""Inference script for Intrinsic Semantic Transformer.

Loads a trained model and performs intrinsic decomposition.
The semantic decoder is automatically detached during inference.
"""
import argparse
import logging
from pathlib import Path

import torch
import torchvision.transforms.functional as TF
from PIL import Image
from omegaconf import OmegaConf

from src.model_module import IntrinsicSemanticTransformer

logger = logging.getLogger(__name__)


def load_model(checkpoint_path: str, device: str = "cuda") -> IntrinsicSemanticTransformer:
    """Load trained model from checkpoint, disabling semantic decoder."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cfg = checkpoint["config"]

    model = IntrinsicSemanticTransformer(cfg.model)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.disable_semantic()
    model.eval()
    model.to(device)

    logger.info(f"Model loaded from {checkpoint_path} (semantic decoder detached)")
    return model


def decompose(
    model: IntrinsicSemanticTransformer,
    image_path: str,
    output_dir: str,
    device: str = "cuda",
    image_size: int = 384,
) -> None:
    """Run intrinsic decomposition on a single image."""
    import torchvision.utils as vutils

    # Load and preprocess
    img = Image.open(image_path).convert("RGB")
    img = TF.resize(img, [image_size, image_size])
    img_tensor = TF.to_tensor(img).unsqueeze(0).to(device)

    # Forward
    with torch.no_grad():
        outputs = model(img_tensor, return_semantic=False)

    # Save results
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    stem = Path(image_path).stem
    vutils.save_image(outputs["reflectance"], out_path / f"{stem}_reflectance.png")

    # Normalize shading for visualization
    shading = outputs["shading"]
    s_min, s_max = shading.min(), shading.max()
    shading_vis = (shading - s_min) / (s_max - s_min + 1e-8)
    vutils.save_image(shading_vis, out_path / f"{stem}_shading.png")
    vutils.save_image(outputs["reconstructed"], out_path / f"{stem}_reconstructed.png")

    logger.info(f"Results saved to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="IST Inference")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--image", type=str, required=True, help="Input image path")
    parser.add_argument("--output_dir", type=str, default="./results", help="Output directory")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    parser.add_argument("--image_size", type=int, default=384, help="Input image size")
    args = parser.parse_args()

    model = load_model(args.checkpoint, args.device)
    decompose(model, args.image, args.output_dir, args.device, args.image_size)


if __name__ == "__main__":
    main()
