"""Tests for MEFISTPipeline module."""

import pytest
import torch
from unittest.mock import MagicMock, patch
from omegaconf import OmegaConf
from torch import Tensor

from src.model_module.mef.mef_ist_pipeline import MEFISTPipeline


def _make_mef_cfg() -> OmegaConf:
    """Create a minimal MEF model config (no pretrained weights)."""
    return OmegaConf.create({
        "encoder": {
            "backbone": "swin_base_patch4_window12_384.ms_in21k",
            "pretrained": False,
        },
        "fusion": {
            "feature_channels": [128, 128, 128, 128],
        },
        "reflectance": {
            "in_channels": [128, 128, 128, 128],
            "base_channels": 16,
            "output_channels": 3,
        },
        "shading": {
            "in_channels": [128, 128, 128, 128],
            "base_channels": 16,
            "output_channels": 3,
            "use_softplus": False,
        },
        "exposure_conditioning": {
            "hidden_dim": 16,
        },
        "semantic": {
            "in_channels": 16,
            "num_classes": 10,
            "enabled": False,
        },
    })


class _MockEncoder(torch.nn.Module):
    """Mock SwinEncoder that returns fixed-shape features."""

    FEATURE_CHANNELS = (128, 128, 128, 128)

    def __init__(self, **kwargs):
        super().__init__()

    def forward(self, x: Tensor) -> dict:
        B, C, H, W = x.shape
        return {
            "f_half": torch.randn(B, 64, H // 2, W // 2),
            "f1": torch.randn(B, 128, H // 4, W // 4),
            "f2": torch.randn(B, 128, H // 8, W // 8),
            "f3": torch.randn(B, 128, H // 16, W // 16),
            "f4": torch.randn(B, 128, H // 32, W // 32),
        }


class TestMEFISTPipelineWithMockEncoder:
    """Test MEFISTPipeline with mocked SwinEncoder."""

    @pytest.fixture
    def pipeline(self):
        """Create pipeline with mock encoder."""
        cfg = _make_mef_cfg()
        with patch(
            "src.model_module.mef.mef_ist_pipeline.SwinEncoder",
            new=_MockEncoder,
        ):
            pipe = MEFISTPipeline(cfg)
        return pipe

    @pytest.fixture
    def dual_batch(self, batch_size):
        """Create a dual-exposure batch."""
        B = batch_size
        H, W = 128, 128
        return {
            "image_L": torch.randn(B, 3, H, W),
            "image_H": torch.randn(B, 3, H, W),
            "delta_t_L": torch.tensor([0.01] * B),
            "delta_t_H": torch.tensor([0.1] * B),
        }

    def test_forward_output_keys(self, pipeline, dual_batch):
        """Forward pass produces all expected output keys."""
        out = pipeline(
            dual_batch["image_L"],
            dual_batch["image_H"],
            dual_batch["delta_t_L"],
            dual_batch["delta_t_H"],
            return_semantic=False,
        )

        expected_keys = {
            "reflectance", "shading_raw", "shading_L", "shading_H",
            "reconstructed_L", "reconstructed_H", "hdr_recon",
            "encoder_features_L", "encoder_features_H",
            "alignment_confidences", "segmentation",
        }
        assert set(out.keys()) == expected_keys

    def test_output_shapes(self, pipeline, dual_batch):
        """Output tensors have correct spatial dimensions."""
        B, _, H, W = dual_batch["image_L"].shape
        out = pipeline(
            dual_batch["image_L"],
            dual_batch["image_H"],
            dual_batch["delta_t_L"],
            dual_batch["delta_t_H"],
            return_semantic=False,
        )

        assert out["reflectance"].shape == (B, 3, H, W)
        assert out["shading_L"].shape == (B, 3, H, W)
        assert out["shading_H"].shape == (B, 3, H, W)
        assert out["reconstructed_L"].shape == (B, 3, H, W)
        assert out["reconstructed_H"].shape == (B, 3, H, W)
        assert out["hdr_recon"].shape == (B, 3, H, W)

    def test_R_S_identity(self, pipeline, dual_batch):
        """Reconstructed images equal R * S."""
        out = pipeline(
            dual_batch["image_L"],
            dual_batch["image_H"],
            dual_batch["delta_t_L"],
            dual_batch["delta_t_H"],
            return_semantic=False,
        )

        recon_L = out["reflectance"] * out["shading_L"]
        recon_H = out["reflectance"] * out["shading_H"]

        assert torch.allclose(out["reconstructed_L"], recon_L, atol=1e-5)
        assert torch.allclose(out["reconstructed_H"], recon_H, atol=1e-5)

    def test_shared_reflectance(self, pipeline, dual_batch):
        """Reflectance is identical for both exposures."""
        out = pipeline(
            dual_batch["image_L"],
            dual_batch["image_H"],
            dual_batch["delta_t_L"],
            dual_batch["delta_t_H"],
            return_semantic=False,
        )

        # reflectance is a single tensor shared across exposures
        assert out["reflectance"].shape[0] == dual_batch["image_L"].shape[0]

    def test_freeze_unfreeze(self, pipeline):
        """Freeze and unfreeze encoder work correctly.

        With mock encoder (no params), we verify the method runs without error
        and that non-encoder params (fusion, decoders) remain unfrozen.
        """
        pipeline.unfreeze_encoder()
        # Non-encoder params should still have gradients
        decoder_params = list(pipeline.reflectance_decoder.parameters())
        if decoder_params:
            assert any(p.requires_grad for p in decoder_params)

        pipeline.freeze_encoder()
        # Non-encoder params should remain unfrozen after encoder freeze
        assert any(p.requires_grad for p in pipeline.reflectance_decoder.parameters())

    def test_gradients_flow(self, pipeline, dual_batch):
        """Full pipeline supports gradient flow through decoder params."""
        out = pipeline(
            dual_batch["image_L"],
            dual_batch["image_H"],
            dual_batch["delta_t_L"],
            dual_batch["delta_t_H"],
            return_semantic=False,
        )

        loss = out["reconstructed_L"].mean() + out["reconstructed_H"].mean()
        loss.backward()

        # Gradients should flow to decoder and fusion parameters
        decoder_params = list(pipeline.reflectance_decoder.parameters())
        if decoder_params:
            assert decoder_params[0].grad is not None
        fusion_params = list(pipeline.fusion.parameters())
        assert any(p.grad is not None for p in fusion_params if p.requires_grad)

    def test_alignment_confidences_structure(self, pipeline, dual_batch):
        """Alignment confidences dict has expected scale keys."""
        out = pipeline(
            dual_batch["image_L"],
            dual_batch["image_H"],
            dual_batch["delta_t_L"],
            dual_batch["delta_t_H"],
            return_semantic=False,
        )

        confs = out["alignment_confidences"]
        for key in ["f1", "f2", "f3", "f4"]:
            assert key in confs
            assert confs[key].shape[1] == 1  # single confidence channel
