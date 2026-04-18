"""Hydra entry point for MEF-IST training."""

import logging
import hydra
import torch
from omegaconf import DictConfig

from src.model_module.mef.mef_ist_pipeline import MEFISTPipeline
from src.data_module.dataset import DatasetFactory
from src.trainer_module.mef_ist_trainer import MEFISTTrainer
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


@hydra.main(config_path="configs", config_name="mef_config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Train MEF-IST model with dual-exposure data."""
    logger.info(f"Config:\n{cfg}")

    # Set seed
    if "seed" in cfg:
        torch.manual_seed(cfg.seed)

    # Build model
    model = MEFISTPipeline(cfg.model)
    logger.info(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    # Build datasets
    ds_cfg = cfg.data.dataset
    extra_kwargs = {k: v for k, v in ds_cfg.items() if k not in {"name", "root", "image_size"}}
    train_dataset = DatasetFactory(ds_cfg.name)(
        root=ds_cfg.root,
        split="train",
        image_size=ds_cfg.get("image_size", 384),
        augment=True,
        **extra_kwargs,
    )
    val_dataset = DatasetFactory(ds_cfg.name)(
        root=ds_cfg.root,
        split="val",
        image_size=ds_cfg.get("image_size", 384),
        augment=False,
        **extra_kwargs,
    )

    dl_cfg = cfg.data.dataloader
    train_loader = DataLoader(
        train_dataset,
        batch_size=dl_cfg.batch_size,
        shuffle=dl_cfg.get("shuffle", True),
        num_workers=dl_cfg.get("num_workers", 4),
        pin_memory=dl_cfg.get("pin_memory", True),
        drop_last=dl_cfg.get("drop_last", True),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=dl_cfg.batch_size,
        shuffle=False,
        num_workers=dl_cfg.get("num_workers", 4),
        pin_memory=dl_cfg.get("pin_memory", True),
    )

    # Train
    trainer = MEFISTTrainer(cfg, model, train_loader, val_loader)
    trainer.train()


if __name__ == "__main__":
    main()
