"""Two-phase trainer for Intrinsic Semantic Transformer."""
import logging
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader
from omegaconf import DictConfig

from src.model_module.ist_pipeline import IntrinsicSemanticTransformer
from src.trainer_module.losses.ist_loss import ISTLoss
from src.trainer_module.tb_logger import TBLogger
from src.trainer_module.visualizer import ISTVisualizer

logger = logging.getLogger(__name__)
__all__ = ["ISTTrainer"]


class ISTTrainer:
    """Two-phase trainer for IST.

    Phase 1: Freeze encoder, train decoders only.
    Phase 2: Unfreeze encoder, fine-tune entire network with lower LR.

    Args:
        cfg: Training configuration.
        model: IST model instance.
        train_loader: Training data loader.
        val_loader: Optional validation data loader.
    """

    def __init__(
        self,
        cfg: DictConfig,
        model: IntrinsicSemanticTransformer,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> None:
        self.cfg = cfg
        self.train_cfg = cfg.train
        self.device = torch.device(
            cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        )

        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.loss_fn = ISTLoss(cfg).to(self.device)

        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")

        self.total_epochs = self.train_cfg.epochs
        self.phase1_epochs = self.train_cfg.get("phase1_epochs", 10)
        self._phase2_started = False

        self._setup_optimizer(phase=1)

        # Output directory (use Hydra's working directory)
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

        self.visualizer = ISTVisualizer(self.output_dir, max_samples=4)
        self.tb_logger = TBLogger(self.output_dir / "tb", enabled=True)

        # Phase 1: freeze encoder
        self.model.freeze_encoder()

        logger.info(f"ISTTrainer initialized on {self.device}")
        logger.info(
            f"Phase 1: {self.phase1_epochs} epochs (encoder frozen)"
        )
        logger.info(
            f"Phase 2: {self.total_epochs - self.phase1_epochs} epochs (fine-tune)"
        )

    def _setup_optimizer(self, phase: int = 1) -> None:
        """Setup Adam optimizer with StepLR scheduler."""
        lr = self.train_cfg.optimizer.get("lr", 1e-4)

        if phase == 2:
            lr = lr * self.train_cfg.get("phase2_lr_scale", 0.1)

        self.optimizer = Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=lr,
            betas=tuple(
                self.train_cfg.optimizer.get("betas", [0.9, 0.999])
            ),
            weight_decay=self.train_cfg.optimizer.get("weight_decay", 0),
        )

        self.scheduler = StepLR(
            self.optimizer,
            step_size=1,
            gamma=self.train_cfg.scheduler.get("gamma", 0.9),
        )

        logger.info(f"Optimizer: Adam(lr={lr:.2e}, phase={phase})")

    def _maybe_switch_phase(self) -> None:
        """Switch to Phase 2: unfreeze encoder."""
        if self.current_epoch < self.phase1_epochs or self._phase2_started:
            return

        self._phase2_started = True
        logger.info(
            f"Epoch {self.current_epoch}: Switching to Phase 2 "
            f"(unfreezing encoder)"
        )

        self.model.unfreeze_encoder()
        self._setup_optimizer(phase=2)

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        self._maybe_switch_phase()

        epoch_losses: Dict[str, float] = {}
        num_batches = 0

        for batch_idx, batch in enumerate(self.train_loader):
            batch = {
                k: v.to(self.device) if isinstance(v, Tensor) else v
                for k, v in batch.items()
            }

            dataset_name = batch.get("dataset_name", "hypersim")
            if isinstance(dataset_name, list):
                dataset_name = dataset_name[0]

            outputs = self.model(batch["image"], return_semantic=True)
            losses = self.loss_fn(
                outputs, batch, dataset_name=dataset_name
            )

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
                logger.info(
                    f"Epoch {self.current_epoch} "
                    f"[{batch_idx}/{len(self.train_loader)}] "
                    f"Loss: {losses['total'].item():.4f}"
                )

            # Visualize first batch periodically
            if batch_idx == 0 and self.current_epoch % 5 == 0:
                self.visualizer.visualize_batch(
                    self.current_epoch, outputs, batch, prefix="train"
                )

        for key in epoch_losses:
            epoch_losses[key] /= max(num_batches, 1)

        return epoch_losses

    def validate(self) -> Dict[str, float]:
        """Validate on val_loader."""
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

                dataset_name = batch.get("dataset_name", "hypersim")
                if isinstance(dataset_name, list):
                    dataset_name = dataset_name[0]

                outputs = self.model(batch["image"], return_semantic=True)
                losses = self.loss_fn(
                    outputs, batch, dataset_name=dataset_name
                )

                for key, val in losses.items():
                    val_losses[key] = val_losses.get(key, 0.0) + val.item()
                num_batches += 1

        for key in val_losses:
            val_losses[key] /= max(num_batches, 1)

        return val_losses

    def train(self) -> None:
        """Full training loop."""
        logger.info("Starting IST training...")

        for epoch in range(self.current_epoch, self.total_epochs):
            self.current_epoch = epoch
            phase = (
                "Phase 1 (frozen)"
                if epoch < self.phase1_epochs
                else "Phase 2 (fine-tune)"
            )

            train_losses = self.train_epoch()
            loss_parts = " ".join(
                f"{k}={v:.4f}" for k, v in train_losses.items() if k != "total"
            )
            logger.info(
                f"[{phase}] Epoch {epoch} - "
                f"total={train_losses.get('total', 0):.4f} | {loss_parts}"
            )

            self.tb_logger.log_scalars(
                train_losses, step=epoch, prefix="train/epoch"
            )

            val_interval = self.train_cfg.get("val_interval", 5)
            if (
                self.val_loader is not None
                and epoch % val_interval == 0
            ):
                val_results = self.validate()
                logger.info(
                    f"Epoch {epoch} Validation - "
                    f"Total: {val_results.get('total', 0):.4f}"
                )
                self.tb_logger.log_scalars(
                    val_results, step=epoch, prefix="val/epoch"
                )

                if (
                    val_results.get("total", float("inf"))
                    < self.best_val_loss
                ):
                    self.best_val_loss = val_results["total"]
                    self.save_checkpoint(
                        epoch, train_losses, val_results, is_best=True
                    )

            save_interval = self.train_cfg.get("save_interval", 10)
            if epoch % save_interval == 0:
                self.save_checkpoint(epoch, train_losses, {})

            self.scheduler.step()
            lr = self.scheduler.get_last_lr()[0]
            self.tb_logger.log_scalars(
                {"lr": lr}, step=epoch, prefix="train"
            )

        self.tb_logger.close()
        logger.info("Training complete!")

    def save_checkpoint(
        self,
        epoch: int,
        train_losses: Dict[str, float],
        val_losses: Dict[str, float],
        is_best: bool = False,
    ) -> None:
        """Save training checkpoint."""
        checkpoint = {
            "epoch": epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "train_losses": train_losses,
            "val_losses": val_losses,
            "best_val_loss": self.best_val_loss,
            "config": self.cfg,
        }

        if is_best:
            best_path = self.ckpt_dir / "best_model.pt"
            torch.save(checkpoint, best_path)
            logger.info(f"Best model saved: {best_path}")

        latest_path = self.ckpt_dir / "latest.pt"
        torch.save(checkpoint, latest_path)

        if not is_best:
            ckpt_path = (
                self.ckpt_dir / f"checkpoint_epoch_{epoch:04d}.pt"
            )
            torch.save(checkpoint, ckpt_path)

    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load checkpoint and resume training."""
        checkpoint = torch.load(
            checkpoint_path, map_location=self.device
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.current_epoch = checkpoint["epoch"] + 1
        self.global_step = checkpoint["global_step"]
        self.best_val_loss = checkpoint.get(
            "best_val_loss", float("inf")
        )
        logger.info(
            f"Checkpoint loaded from {checkpoint_path}, "
            f"resuming from epoch {self.current_epoch}"
        )
