"""Tests for ExposureConditioning module."""

import pytest
import torch
from src.model_module.mef.exposure_conditioning import ExposureConditioning


class TestExposureConditioning:
    """Tests for ExposureConditioning."""

    @pytest.fixture
    def cond(self):
        """Create conditioning module for testing."""
        return ExposureConditioning(num_features=32, hidden_dim=16)

    def test_shape_preserved(self, cond):
        """Output shape matches input shape."""
        B, C, H, W = 2, 32, 64, 64
        features = torch.randn(B, C, H, W)
        delta_t = torch.tensor([0.01, 0.1])

        out = cond(features, delta_t)
        assert out.shape == (B, C, H, W)

    def test_different_exposures_different_outputs(self, cond):
        """Different exposure times produce different modulations."""
        features = torch.randn(2, 32, 32, 32)
        dt_short = torch.tensor([0.001, 0.002])
        dt_long = torch.tensor([1.0, 2.0])

        out_short = cond(features, dt_short)
        out_long = cond(features, dt_long)

        # Outputs should differ significantly
        assert not torch.allclose(out_short, out_long, atol=1e-3)

    def test_gradients_flow(self, cond):
        """Gradients flow through features and delta_t."""
        features = torch.randn(2, 32, 16, 16, requires_grad=True)
        delta_t = torch.tensor([0.01, 0.1], requires_grad=True)

        out = cond(features, delta_t)
        loss = out.mean()
        loss.backward()

        assert features.grad is not None
        assert delta_t.grad is not None

    def test_batch_independence(self, cond):
        """Each batch element is conditioned independently."""
        features = torch.randn(4, 32, 16, 16)
        delta_t = torch.tensor([0.001, 0.01, 0.1, 1.0])

        out = cond(features, delta_t)

        # Different delta_t should give different per-sample outputs
        for i in range(3):
            assert not torch.allclose(out[i], out[i + 1], atol=1e-4)
