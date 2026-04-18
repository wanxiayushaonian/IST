#!/usr/bin/env python3
"""Hydra entry point for Intrinsic Semantic Transformer training."""
import logging
import sys
from pathlib import Path

import torch
import hydra
from omegaconf import DictConfig, OmegaConf

from src.model_module import IntrinsicSemanticTransformer
from src.data_module.dataset import DatasetFactory
from src.trainer_module import ISTTrainer

logger = logging.getLogger(__name__)


def setup_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_dataloader(cfg: DictConfig, split: str = "train") -> torch.utils.data.DataLoader:
    """Build DataLoader from config."""
    from torch.utils.data import DataLoader

    data_cfg = cfg.data
    ds_cfg = data_cfg.dataset

    dataset = DatasetFactory(ds_cfg.name)(
        root=ds_cfg.root,
        split=split,
        image_size=ds_cfg.get("image_size", 384),
        augment=(split == "train"),
    )

    dl_cfg = data_cfg.dataloader
    return DataLoader(
        dataset,
        batch_size=dl_cfg.batch_size,
        shuffle=(split == "train"),
        num_workers=dl_cfg.num_workers,
        pin_memory=dl_cfg.pin_memory,
        drop_last=dl_cfg.drop_last,
    )


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main training entry point."""
    logger.info(f"Configuration:\n{OmegaConf.to_yaml(cfg)}")

    # Seed
    setup_seed(cfg.seed)

    # Model
    model = IntrinsicSemanticTransformer(cfg.model)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")

    # Data
    train_loader = build_dataloader(cfg, split="train")
    val_loader = None
    try:
        val_loader = build_dataloader(cfg, split="val")
    except Exception:
        logger.warning("No validation set found, skipping validation")

    # Trainer
    trainer = ISTTrainer(cfg, model, train_loader, val_loader)

    # Resume if specified
    resume_path = cfg.train.get("resume", None)
    if resume_path:
        trainer.load_checkpoint(resume_path)

    # Train
    trainer.train()


if __name__ == "__main__":
    main()
