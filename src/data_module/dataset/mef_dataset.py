"""Multi-Exposure Fusion dataset for self-supervised intrinsic decomposition.

Loads paired low/high exposure images directly from Real-HDRV TIFF_7frames
with synchronized augmentation, returning batch dicts compatible with
MEFISTPipeline and MEFISTLoss.

Supports configurable cross-frame motion_offset for inter-frame pairing.
"""

import logging
import random
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .registry import register_dataset
from .base_dataset import BaseDataset

logger = logging.getLogger(__name__)
__all__ = ["MEFDataset"]


class _SynchronizedTransform:
    """Apply the same random augmentations to paired images.

    Ensures spatial transforms (flip, crop) are identical for I_L and I_H.
    """

    def __init__(self, image_size: int = 384, augment: bool = True) -> None:
        self.image_size = image_size
        self.augment = augment

    def __call__(
        self,
        image_L: Tensor,
        image_H: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Apply synchronized transforms to paired images.

        Args:
            image_L: Low exposure image (3, H, W).
            image_H: High exposure image (3, H, W).

        Returns:
            Tuple of transformed (image_L, image_H).
        """
        _, H, W = image_L.shape

        if self.augment:
            # Random horizontal flip
            if random.random() > 0.5:
                image_L = torch.flip(image_L, [-1])
                image_H = torch.flip(image_H, [-1])

            # Random vertical flip
            if random.random() > 0.5:
                image_L = torch.flip(image_L, [-2])
                image_H = torch.flip(image_H, [-2])

        # Center crop / resize to target size
        if H != self.image_size or W != self.image_size:
            image_L = F.interpolate(
                image_L.unsqueeze(0),
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=True,
            ).squeeze(0)
            image_H = F.interpolate(
                image_H.unsqueeze(0),
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=True,
            ).squeeze(0)

        return image_L, image_H


@register_dataset("mef")
class MEFDataset(BaseDataset):
    """Multi-Exposure Fusion dataset loading directly from TIFF_7frames.

    Expects Real-HDRV directory layout:

        root/
        ├── scene_000/
        │   ├── frame_00/
        │   │   ├── 546A4330.tif  (low exposure, lower shot number)
        │   │   ├── 546A4333.tif  (high exposure, higher shot number)
        │   │   └── frame_00.hdr  (HDR reference)
        │   ├── frame_01/
        │   └── ...
        └── scene_001/

    Cross-frame pairing: frame_i LE + frame_{i+offset} HE.
    LE/HE identification: alphabetical sort of *.tif files in each frame dir.

    Args:
        root: Path to TIFF_7frames directory.
        split: 'train' or 'val'.
        image_size: Target image size for resizing.
        augment: Whether to apply data augmentation.
        motion_offset: Frame offset for cross-frame pairing (default 1).
        train_ratio: Fraction of data for training (default 0.8).
        seed: Random seed for deterministic split.
        max_scenes: Limit number of scenes (for debugging).
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        image_size: int = 384,
        augment: bool = True,
        motion_offset: int = 1,
        train_ratio: float = 0.8,
        seed: int = 42,
        max_scenes: Optional[int] = None,
        **kwargs,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.image_size = image_size
        self.motion_offset = motion_offset
        self.transform = _SynchronizedTransform(image_size, augment and split == "train")
        self._exposure_cache: Dict[tuple, float] = {}

        # Enumerate all cross-frame pairs
        all_pairs = self._enumerate_pairs(max_scenes)

        # Deterministic train/val split
        all_pairs_sorted = sorted(
            all_pairs,
            key=lambda p: f"{p['scene_name']}_{p['frame_i_idx']}_{p['frame_j_idx']}",
        )
        rng = random.Random(seed)
        rng.shuffle(all_pairs_sorted)

        split_idx = int(len(all_pairs_sorted) * train_ratio)
        if split == "train":
            self.pairs = all_pairs_sorted[:split_idx]
        else:
            self.pairs = all_pairs_sorted[split_idx:]

        logger.info(f"MEFDataset({split}): {len(self.pairs)} samples "
                     f"(motion_offset={motion_offset}, {len(all_pairs)} total)")

    def _enumerate_pairs(self, max_scenes: Optional[int] = None) -> List[dict]:
        """Enumerate cross-frame pairs from TIFF_7frames directory."""
        pairs = []

        scenes = sorted(
            d for d in self.root.iterdir()
            if d.is_dir() and d.name.startswith("scene_")
        )
        if max_scenes is not None:
            scenes = scenes[:max_scenes]

        for scene_dir in scenes:
            frames = sorted(
                d for d in scene_dir.iterdir()
                if d.is_dir() and d.name.startswith("frame_")
            )

            # Validate frames have TIFF files
            valid_frames = []
            for frame_dir in frames:
                tiffs = sorted(frame_dir.glob("*.tif"))
                if len(tiffs) >= 2:
                    valid_frames.append(frame_dir)

            # Create cross-frame pairs
            for i in range(len(valid_frames) - self.motion_offset):
                frame_i_dir = valid_frames[i]
                frame_j_dir = valid_frames[i + self.motion_offset]

                pairs.append({
                    "scene_dir": scene_dir,
                    "scene_name": scene_dir.name,
                    "frame_i_dir": frame_i_dir,
                    "frame_j_dir": frame_j_dir,
                    "frame_i_idx": int(frame_i_dir.name.split("_")[1]),
                    "frame_j_idx": int(frame_j_dir.name.split("_")[1]),
                })

        logger.info(f"Enumerated {len(pairs)} pairs from {len(scenes)} scenes")
        return pairs

    @staticmethod
    def _find_le_he_tiffs(frame_dir: Path) -> tuple[Path, Path]:
        """Return (le_path, he_path) sorted alphabetically.

        First TIFF = low exposure (lower shot number).
        Second TIFF = high exposure (higher shot number).
        """
        tiffs = sorted(frame_dir.glob("*.tif"))
        return tiffs[0], tiffs[1]

    @staticmethod
    def _load_tiff(tiff_path: Path) -> Tensor:
        """Load TIFF file as (3, H, W) float32 tensor in [0, 1]."""
        img = cv2.imread(str(tiff_path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"Failed to read TIFF: {tiff_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if img.dtype == np.uint16:
            return torch.from_numpy(img).permute(2, 0, 1).float() / 65535.0
        elif img.dtype == np.uint8:
            return torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        else:
            return torch.from_numpy(img.astype(np.float32)).permute(2, 0, 1)

    def _estimate_exposure_ratio(self, img_L: Tensor, img_H: Tensor) -> float:
        """Estimate delta_t_H / delta_t_L from non-saturated pixels."""
        np_L = img_L.numpy()
        np_H = img_H.numpy()

        mask = (np_L > 0.05) & (np_L < 0.95) & (np_H > 0.05) & (np_H < 0.95)
        if mask.sum() < 100:
            ratio = float(np_H.mean() / (np_L.mean() + 1e-8))
        else:
            ratio = float(np_H[mask].mean() / (np_L[mask].mean() + 1e-8))

        return max(1.0, min(ratio, 20.0))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, Tensor]:
        """Load a cross-frame paired exposure sample.

        Returns:
            Dict with image_L, image_H, delta_t_L, delta_t_H,
            optional hdr_gt, and dataset_name.
        """
        pair = self.pairs[idx]
        frame_i_dir = pair["frame_i_dir"]
        frame_j_dir = pair["frame_j_dir"]

        # LE from frame_i, HE from frame_j
        le_path, _ = self._find_le_he_tiffs(frame_i_dir)
        _, he_path = self._find_le_he_tiffs(frame_j_dir)

        image_L = self._load_tiff(le_path)
        image_H = self._load_tiff(he_path)

        # Estimate exposure ratio with caching
        cache_key = (pair["scene_name"], pair["frame_i_idx"], pair["frame_j_idx"])
        if cache_key not in self._exposure_cache:
            self._exposure_cache[cache_key] = self._estimate_exposure_ratio(image_L, image_H)
        ratio = self._exposure_cache[cache_key]

        delta_t_L = 0.01
        delta_t_H = delta_t_L * ratio

        # Apply synchronized transforms
        image_L, image_H = self.transform(image_L, image_H)

        batch: Dict[str, Tensor] = {
            "image_L": image_L,
            "image_H": image_H,
            "delta_t_L": torch.tensor([delta_t_L], dtype=torch.float32),
            "delta_t_H": torch.tensor([delta_t_H], dtype=torch.float32),
            "motion_offset": torch.tensor([self.motion_offset], dtype=torch.int32),
            "frame_i": torch.tensor([pair["frame_i_idx"]], dtype=torch.int32),
            "frame_j": torch.tensor([pair["frame_j_idx"]], dtype=torch.int32),
            "dataset_name": "mef",
        }

        # Load HDR GT from frame_i
        hdr_path = frame_i_dir / f"{frame_i_dir.name}.hdr"
        if hdr_path.exists():
            try:
                import imageio.v3 as iio
                hdr_np = iio.imread(str(hdr_path))
                hdr = torch.from_numpy(hdr_np.astype(np.float32)).permute(2, 0, 1)
                if hdr.shape[-2:] != image_L.shape[-2:]:
                    hdr = F.interpolate(
                        hdr.unsqueeze(0),
                        size=image_L.shape[-2:],
                        mode="bilinear",
                        align_corners=True,
                    ).squeeze(0)
                batch["hdr_gt"] = hdr
            except Exception as e:
                logger.warning(f"Cannot load HDR {hdr_path}: {e}")

        return batch
