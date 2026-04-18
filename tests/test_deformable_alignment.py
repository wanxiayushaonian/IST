"""Tests for DeformableAlignment module."""

import pytest
import torch
from src.model_module.mef.deformable_alignment import DeformableAlignment


class TestDeformableAlignment:
    """Tests for DeformableAlignment."""

    @pytest.fixture
    def aligner(self):
        """Create aligner with small channel count for testing."""
        # in_channels = 2 * C (concatenated source + reference)
        return DeformableAlignment(in_channels=64, mid_channels=16)

    def test_output_shapes(self, aligner):
        """Aligned features and confidence have correct shapes."""
        B, C, H, W = 2, 32, 64, 64
        source = torch.randn(B, C, H, W)
        reference = torch.randn(B, C, H, W)

        result = aligner(source, reference)

        assert result["aligned"].shape == (B, C, H, W)
        assert result["confidence"].shape == (B, 1, H, W)
        assert result["offsets"].shape == (B, 2, H, W)

    def test_confidence_range(self, aligner):
        """Confidence values are in [0, 1]."""
        B, C, H, W = 2, 32, 48, 48
        source = torch.randn(B, C, H, W)
        reference = torch.randn(B, C, H, W)

        result = aligner(source, reference)
        conf = result["confidence"]

        assert conf.min() >= 0.0
        assert conf.max() <= 1.0

    def test_gradients_flow(self, aligner):
        """Gradients flow through both source and reference."""
        B, C, H, W = 2, 32, 32, 32
        source = torch.randn(B, C, H, W, requires_grad=True)
        reference = torch.randn(B, C, H, W, requires_grad=True)

        result = aligner(source, reference)
        loss = result["aligned"].mean() + result["confidence"].mean()
        loss.backward()

        assert source.grad is not None
        assert reference.grad is not None
        assert source.grad.shape == source.shape

    def test_identity_initialization(self):
        """With zero-init biases, offsets should be near-zero."""
        aligner = DeformableAlignment(in_channels=64, mid_channels=16)
        B, C, H, W = 2, 32, 32, 32
        source = torch.randn(B, C, H, W)
        reference = torch.randn(B, C, H, W)

        result = aligner(source, reference)

        # Offsets should be close to zero at initialization
        assert result["offsets"].abs().max() < 0.1

    def test_different_spatial_sizes(self, aligner):
        """Module works with different spatial resolutions."""
        for H, W in [(32, 32), (48, 64), (16, 24)]:
            source = torch.randn(1, 32, H, W)
            reference = torch.randn(1, 32, H, W)
            result = aligner(source, reference)
            assert result["aligned"].shape == (1, 32, H, W)
