"""Prepare Real-HDRV dataset for MEF-IST training.

Converts Real-HDRV multi-frame sequences into paired low/high exposure samples
with synchronized augmentation and HDR ground truth.

Dataset structure:
    Real-HDRV-Training/TIFF_7frames/
    ├── scene_000/
    │   ├── frame_00/
    │   │   ├── 546A4330.tif  (low exposure)
    │   │   ├── 546A4333.tif  (high exposure)
    │   │   └── frame_00.hdr  (HDR GT)
    │   ├── frame_01/
    │   └── ...
    └── scene_001/
        └── ...

Output structure (inter-frame pairs with motion):
    mef_data/
    ├── pairs/
    │   ├── scene_000_frame_00_01_L.png      (frame_00 low exposure)
    │   ├── scene_000_frame_00_01_H.png      (frame_01 high exposure)
    │   ├── scene_000_frame_00_01_exposure.json
    │   └── ...
    ├── hdr/
    │   ├── scene_000_frame_00_01_hdr.npy    (frame_00 HDR GT)
    │   └── ...
    ├── train.txt
    └── val.txt
"""

import json
import logging
import shutil
from pathlib import Path
from typing import Tuple, Dict, Optional
import numpy as np
from PIL import Image
import cv2
import imageio

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

__all__ = ["prepare_real_hdrv_dataset"]


def load_hdr(hdr_path: str) -> np.ndarray:
    """Load HDR image from .hdr file.

    Args:
        hdr_path: Path to .hdr file.

    Returns:
        HDR image as (H, W, 3) float32 array.
    """
    try:
        # Try OpenCV first (faster)
        hdr = cv2.imread(hdr_path, cv2.IMREAD_ANYDEPTH)
        if hdr is not None:
            return cv2.cvtColor(hdr, cv2.COLOR_BGR2RGB).astype(np.float32)
    except Exception as e:
        logger.warning(f"OpenCV failed for {hdr_path}: {e}")

    # Fallback: use imageio
    try:
        import imageio
        hdr = imageio.imread(hdr_path)
        return hdr.astype(np.float32)
    except Exception as e:
        logger.error(f"Failed to load HDR {hdr_path}: {e}")
        return None


def load_tiff(tiff_path: str) -> np.ndarray:
    """Load TIFF image (16-bit or 32-bit).

    Args:
        tiff_path: Path to TIFF file.

    Returns:
        Image as (H, W, 3) float32 array, normalized to [0, 1].
    """
    try:
        # Load with both ANYDEPTH and COLOR flags to preserve bit depth and color
        img = cv2.imread(tiff_path, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Failed to read {tiff_path}")

        # Check if image is already RGB (3 channels)
        if len(img.shape) == 2:
            # Grayscale, convert to RGB
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 3:
            # BGR to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        elif img.shape[2] == 4:
            # BGRA to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        else:
            logger.warning(f"Unexpected number of channels: {img.shape[2]}")

        # Normalize to [0, 1]
        if img.dtype == np.uint16:
            img = img.astype(np.float32) / 65535.0
        elif img.dtype == np.uint8:
            img = img.astype(np.float32) / 255.0
        else:
            img = img.astype(np.float32)

        return img
    except Exception as e:
        logger.error(f"Failed to load TIFF {tiff_path}: {e}")
        return None


def find_tiff_files(frame_dir: Path) -> tuple[Optional[Path], Optional[Path]]:
    """Find low and high exposure TIFF files in a frame directory.

    Sorts alphabetically: first = low exposure (lower shot number),
    second = high exposure (higher shot number).

    Args:
        frame_dir: Path to frame directory.

    Returns:
        Tuple of (low_exposure_path, high_exposure_path) or (None, None) if not found.
    """
    tiff_files = sorted(frame_dir.glob("*.tif"))
    if len(tiff_files) < 2:
        return None, None
    return tiff_files[0], tiff_files[1]


def estimate_exposure_ratio(img_L: np.ndarray, img_H: np.ndarray) -> float:
    """Estimate exposure time ratio from image statistics.

    Assumes: img_H = img_L * (delta_t_H / delta_t_L)

    Args:
        img_L: Low exposure image (H, W, 3).
        img_H: High exposure image (H, W, 3).

    Returns:
        Estimated ratio delta_t_H / delta_t_L.
    """
    # Use median of non-saturated pixels
    mask_L = (img_L > 0.05) & (img_L < 0.95)
    mask_H = (img_H > 0.05) & (img_H < 0.95)
    mask = mask_L & mask_H

    if mask.sum() < 100:
        # Fallback: use mean
        return img_H.mean() / (img_L.mean() + 1e-8)

    ratio = (img_H[mask].mean() + 1e-8) / (img_L[mask].mean() + 1e-8)
    return np.clip(ratio, 1.0, 20.0)  # Reasonable range


def save_16bit_png(img: np.ndarray, path: Path) -> None:
    """Save 16-bit RGB image as PNG using pypng.

    Args:
        img: Float32 image in [0, 1] range, shape (H, W, 3).
        path: Output path.
    """
    import png
    # Convert to uint16
    img_uint16 = (np.clip(img, 0, 1) * 65535).astype(np.uint16)
    # pypng expects list of rows, each row is flat list of R,G,B values
    rows = [row.flatten().tolist() for row in img_uint16]
    # Write 16-bit RGB PNG
    with open(str(path), 'wb') as f:
        writer = png.Writer(width=img.shape[1], height=img.shape[0],
                           greyscale=False, bitdepth=16)
        writer.write(f, rows)


def prepare_real_hdrv_dataset(
    source_root: str,
    output_root: str,
    train_ratio: float = 0.8,
    motion_offset: int = 1,
    max_scenes: Optional[int] = None,
) -> None:
    """Prepare Real-HDRV dataset for MEF-IST training with inter-frame pairs.

    Creates pairs with motion: frame_i_L paired with frame_{i+motion_offset}_H.
    This enables training on dynamic multi-exposure fusion.

    Args:
        source_root: Path to Real-HDRV-Training/TIFF_7frames.
        output_root: Output directory for MEF dataset.
        train_ratio: Fraction of data for training (rest for validation).
        motion_offset: Frame offset for pairing (default 1 = consecutive frames).
        max_scenes: Limit number of scenes (for testing).
    """
    source_root = Path(source_root)
    output_root = Path(output_root)

    pairs_dir = output_root / "pairs"
    hdr_dir = output_root / "hdr"
    pairs_dir.mkdir(parents=True, exist_ok=True)
    hdr_dir.mkdir(parents=True, exist_ok=True)

    # Collect all scenes
    scenes = sorted([d for d in source_root.iterdir() if d.is_dir() and d.name.startswith("scene_")])
    if max_scenes:
        scenes = scenes[:max_scenes]

    logger.info(f"Found {len(scenes)} scenes")
    logger.info(f"Using motion_offset={motion_offset} (frame_i_L paired with frame_{{i+{motion_offset}}}_H)")

    train_ids = []
    val_ids = []
    pair_count = 0

    for scene_idx, scene_dir in enumerate(scenes):
        scene_name = scene_dir.name

        # Collect frames in this scene
        frames = sorted([d for d in scene_dir.iterdir() if d.is_dir() and d.name.startswith("frame_")])

        if len(frames) == 0:
            logger.warning(f"Scene {scene_name}: no frames found")
            continue

        if len(frames) <= motion_offset:
            logger.debug(f"Scene {scene_name}: only {len(frames)} frames, need at least {motion_offset+1} for offset={motion_offset}")
            continue

        # Create inter-frame pairs with motion
        for frame_i_idx in range(len(frames) - motion_offset):
            frame_i_dir = frames[frame_i_idx]
            frame_j_dir = frames[frame_i_idx + motion_offset]

            frame_i_name = frame_i_dir.name
            frame_j_name = frame_j_dir.name
            pair_id = f"{scene_name}_{frame_i_name}_{frame_j_name}"

            # Find TIFF files dynamically (file names vary per frame)
            tiff_L_path, _ = find_tiff_files(frame_i_dir)
            _, tiff_H_path = find_tiff_files(frame_j_dir)
            hdr_path = frame_i_dir / f"{frame_i_name}.hdr"

            if tiff_L_path is None or tiff_H_path is None:
                logger.debug(f"Missing TIFF files in {frame_i_name} or {frame_j_name}")
                continue

            # Load images
            img_L = load_tiff(str(tiff_L_path))
            img_H = load_tiff(str(tiff_H_path))

            if img_L is None or img_H is None:
                logger.debug(f"Failed to load images for pair {pair_id}")
                continue

            # Validate image shapes
            if img_L.shape[0] < 10 or img_L.shape[1] < 10:
                logger.warning(f"Image too small: {pair_id} L shape {img_L.shape}")
                continue
            if img_H.shape[0] < 10 or img_H.shape[1] < 10:
                logger.warning(f"Image too small: {pair_id} H shape {img_H.shape}")
                continue

            # Estimate exposure ratio
            ratio = estimate_exposure_ratio(img_L, img_H)
            delta_t_L = 0.01  # Arbitrary baseline
            delta_t_H = delta_t_L * ratio

            # Save low exposure as 16-bit PNG (RGB)
            img_L_path = pairs_dir / f"{pair_id}_L.png"
            save_16bit_png(img_L, img_L_path)

            # Save high exposure as 16-bit PNG (RGB)
            img_H_path = pairs_dir / f"{pair_id}_H.png"
            save_16bit_png(img_H, img_H_path)

            # Save exposure metadata with motion information
            exp_data = {
                "delta_t_L": float(delta_t_L),
                "delta_t_H": float(delta_t_H),
                "ratio": float(ratio),
                "motion_offset": int(motion_offset),
                "frame_i": int(frame_i_idx),
                "frame_j": int(frame_i_idx + motion_offset),
            }
            exp_path = pairs_dir / f"{pair_id}_exposure.json"
            with open(exp_path, "w") as f:
                json.dump(exp_data, f, indent=2)

            # Save HDR GT (use frame_i as reference)
            # Copy original .hdr file directly to preserve compression
            if hdr_path.exists():
                hdr_hdr_path = hdr_dir / f"{pair_id}_hdr.hdr"
                shutil.copy(str(hdr_path), str(hdr_hdr_path))

            # Track for train/val split
            if np.random.random() < train_ratio:
                train_ids.append(pair_id)
            else:
                val_ids.append(pair_id)

            pair_count += 1

            if pair_count % 100 == 0:
                logger.info(f"Processed {pair_count} pairs")

        if (scene_idx + 1) % 50 == 0:
            logger.info(f"Processed {scene_idx + 1}/{len(scenes)} scenes")

    # Save split files
    with open(output_root / "train.txt", "w") as f:
        for pair_id in train_ids:
            f.write(f"{pair_id}\n")

    with open(output_root / "val.txt", "w") as f:
        for pair_id in val_ids:
            f.write(f"{pair_id}\n")

    logger.info(f"✓ Dataset prepared: {pair_count} pairs")
    if pair_count > 0:
        logger.info(f"  Train: {len(train_ids)} pairs ({100*len(train_ids)/pair_count:.1f}%)")
        logger.info(f"  Val: {len(val_ids)} pairs ({100*len(val_ids)/pair_count:.1f}%)")
    else:
        logger.warning(f"  ⚠ No pairs generated! Check if source directory is correct.")
    logger.info(f"  Output: {output_root}")
    logger.info(f"  Format: 16-bit PNG (precision preserved)")
    logger.info(f"  Motion: offset={motion_offset} (frame_i_L + frame_{{i+{motion_offset}}}_H)")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare Real-HDRV dataset for MEF-IST")
    parser.add_argument(
        "--source",
        type=str,
        default="/home/ljb/program/paper_study/dataset/one/real_hdrv/Real-HDRV-Training/TIFF_7frames",
        help="Path to Real-HDRV TIFF_7frames directory",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="/home/ljb/program/python/strategyTwo/intrinsic_semantic_transformer/mef_data",
        help="Output directory for MEF dataset",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Fraction of data for training",
    )
    parser.add_argument(
        "--motion-offset",
        type=int,
        default=1,
        help="Frame offset for inter-frame pairing (default 1 = consecutive frames)",
    )
    parser.add_argument(
        "--max-scenes",
        type=int,
        default=None,
        help="Limit number of scenes (for testing)",
    )

    args = parser.parse_args()

    prepare_real_hdrv_dataset(
        source_root=args.source,
        output_root=args.output,
        train_ratio=args.train_ratio,
        motion_offset=args.motion_offset,
        max_scenes=args.max_scenes,
    )
