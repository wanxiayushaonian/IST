"""MEF-IST Trainer: extends ISTTrainer for dual-exposure training.

Overrides model input building and loss computation to handle paired
exposure batches while inheriting the two-phase training loop, optimizer
setup, checkpointing, and logging from ISTTrainer.
"""

import logging
from pathlib import Path
from typing import Dict, Optional

import torch
from torch import Tensor
from torch.utils.data import DataLoader
from omegaconf import DictConfig

from src.model_module.mef.mef_ist_pipeline import MEFISTPipeline
from src.trainer_module.ist_trainer import ISTTrainer
from src.trainer_module.losses.mef_ist_loss import MEFISTLoss
from src.trainer_module.mef_visualizer import MEFVisualizer
from src.trainer_module.tb_logger import TBLogger

logger = logging.getLogger(__name__)
__all__ = ["MEFISTTrainer"]


class MEFISTTrainer(ISTTrainer):
    """Trainer for MEF-IST dual-exposure intrinsic decomposition.

    Inherits the two-phase training loop from ISTTrainer and overrides:
    - _build_model_inputs: to extract dual-exposure fields from batch
    - _compute_losses: to use MEFISTLoss instead of ISTLoss

    Args:
        cfg: Training configuration.
        model: MEFISTPipeline model instance.
        train_loader: Training data loader returning MEF batches.
        val_loader: Optional validation data loader.
    """

    def __init__(
        self,
        cfg: DictConfig,
        model: MEFISTPipeline,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> None:
        # Override loss and visualizer before calling super().__init__
        # We need to initialize selectively since ISTTrainer creates ISTLoss
        self.cfg = cfg
        self.train_cfg = cfg.train
        self.device = torch.device(
            cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        )

        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader

        # MEF-specific loss
        self.loss_fn = MEFISTLoss(cfg).to(self.device)

        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")

        self.total_epochs = self.train_cfg.epochs
        self.phase1_epochs = self.train_cfg.get("phase1_epochs", 10)
        self._phase2_started = False

        self._setup_optimizer(phase=1)

        # Output directories (use Hydra's working directory)
        from hydra.core.hydra_config import HydraConfig
        try:
            # Get Hydra's output directory
            hydra_cfg = HydraConfig.get()
            self.output_dir = Path(hydra_cfg.runtime.output_dir)
        except:
            # Fallback to current directory if not running under Hydra
            import os
            self.output_dir = Path(cfg.get("output_dir", os.getcwd()))

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = self.output_dir / "checkpoints"
        self.ckpt_dir.mkdir(exist_ok=True)

        # MEF-specific visualizer
        self.visualizer = MEFVisualizer(self.output_dir, max_samples=4)
        self.tb_logger = TBLogger(self.output_dir / "tb", enabled=True)

        # Phase 1: freeze encoder
        self.model.freeze_encoder()

        logger.info(f"MEFISTTrainer initialized on {self.device}")
        logger.info(f"Phase 1: {self.phase1_epochs} epochs (encoder frozen)")
        logger.info(f"Phase 2: {self.total_epochs - self.phase1_epochs} epochs (fine-tune)")

    def _build_model_inputs(
        self,
        batch: Dict[str, Tensor],
    ) -> tuple:
        """Extract MEF-specific model inputs from batch.

        Args:
            batch: Input batch dict from MEFDataset.

        Returns:
            Tuple of (image_L, image_H, delta_t_L, delta_t_H) tensors.
        """
        return (
            batch["image_L"],
            batch["image_H"],
            batch["delta_t_L"].squeeze(-1) if batch["delta_t_L"].dim() == 2 else batch["delta_t_L"],
            batch["delta_t_H"].squeeze(-1) if batch["delta_t_H"].dim() == 2 else batch["delta_t_H"],
        )

    def _compute_losses(
        self,
        outputs: Dict[str, Tensor],
        batch: Dict[str, Tensor],
    ) -> Dict[str, Tensor]:
        """Compute MEF-specific losses.

        Args:
            outputs: Model outputs from MEFISTPipeline.
            batch: Input batch with image_L, image_H, etc.

        Returns:
            Dict of loss components and total.
        """
        return self.loss_fn(outputs, batch)

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch with dual-exposure batches."""
        self.model.train()
        self._maybe_switch_phase()

        epoch_losses: Dict[str, float] = {}
        num_batches = 0

        for batch_idx, batch in enumerate(self.train_loader):
            batch = {
                k: v.to(self.device) if isinstance(v, Tensor) else v
                for k, v in batch.items()
            }

            # Build inputs and forward pass
            model_inputs = self._build_model_inputs(batch)
            outputs = self.model(*model_inputs, return_semantic=True)

            # Compute losses
            losses = self._compute_losses(outputs, batch)

            self.optimizer.zero_grad()
            losses["total"].backward()

            if self.train_cfg.get("grad_clip", 0) > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.train_cfg.grad_clip
                )

            self.optimizer.step()

            for key, val in losses.items():
                epoch_losses[key] = epoch_losses.get(key, 0.0) + val.item()
            num_batches += 1
            self.global_step += 1

            if batch_idx % self.train_cfg.get("log_interval", 50) == 0:
                loss_parts = " ".join(
                    f"{k}={v.item():.4f}" for k, v in losses.items() if k != "total"
                )
                logger.info(
                    f"Epoch {self.current_epoch} "
                    f"[{batch_idx}/{len(self.train_loader)}] "
                    f"total={losses['total'].item():.4f} | {loss_parts}"
                )

            # Visualize first batch immediately to check layout
            if batch_idx == 0 and self.val_loader is not None:
                logger.info(f"Creating visualization for epoch {self.current_epoch}, batch {batch_idx}")
                self.model.eval()
                with torch.no_grad():
                    val_batch = next(iter(self.val_loader))
                    # Log scene info
                    for b in range(val_batch["frame_i"].shape[0]):
                        fi = val_batch["frame_i"][b].item()
                        fj = val_batch["frame_j"][b].item()
                        dt_l = val_batch["delta_t_L"][b].item()
                        dt_h = val_batch["delta_t_H"][b].item()
                        il_mean = val_batch["image_L"][b].mean().item()
                        ih_mean = val_batch["image_H"][b].mean().item()
                        logger.info(
                            f"  [vis sample {b}] frame {fi}->{fj}, "
                            f"dt_L={dt_l:.4f} dt_H={dt_h:.4f}, "
                            f"L_mean={il_mean:.3f} H_mean={ih_mean:.3f}"
                        )
                    val_batch = {
                        k: v.to(self.device) if isinstance(v, Tensor) else v
                        for k, v in val_batch.items()
                    }
                    model_inputs = self._build_model_inputs(val_batch)
                    val_outputs = self.model(*model_inputs, return_semantic=True)
                    self.visualizer.visualize_batch(
                        self.current_epoch, val_outputs, val_batch, prefix="train"
                    )
                self.model.train()

        # Also visualize at epoch end
        if self.current_epoch % 1 == 0 and self.val_loader is not None:
            logger.info(f"Creating end-of-epoch visualization for epoch {self.current_epoch}")
            self.model.eval()
            with torch.no_grad():
                val_batch = next(iter(self.val_loader))
                val_batch = {
                    k: v.to(self.device) if isinstance(v, Tensor) else v
                    for k, v in val_batch.items()
                }
                model_inputs = self._build_model_inputs(val_batch)
                val_outputs = self.model(*model_inputs, return_semantic=True)
                self.visualizer.visualize_batch(
                    self.current_epoch, val_outputs, val_batch, prefix="train"
                )
            self.model.train()

        for key in epoch_losses:
            epoch_losses[key] /= max(num_batches, 1)

        return epoch_losses

    def validate(self) -> Dict[str, float]:
        """Validate on val_loader with MEF batches."""
        if self.val_loader is None:
            return {}

        self.model.eval()
        val_losses: Dict[str, float] = {}
        num_batches = 0

        with torch.no_grad():
            for batch in self.val_loader:
                batch = {
                    k: v.to(self.device) if isinstance(v, Tensor) else v
                    for k, v in batch.items()
                }

                model_inputs = self._build_model_inputs(batch)
                outputs = self.model(*model_inputs, return_semantic=True)
                losses = self._compute_losses(outputs, batch)

                for key, val in losses.items():
                    val_losses[key] = val_losses.get(key, 0.0) + val.item()
                num_batches += 1

        for key in val_losses:
            val_losses[key] /= max(num_batches, 1)

        return val_losses
