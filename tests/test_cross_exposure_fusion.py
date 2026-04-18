"""Tests for CrossExposureFusion module."""

import pytest
import torch
from src.model_module.mef.cross_exposure_fusion import CrossExposureFusion


class TestCrossExposureFusion:
    """Tests for CrossExposureFusion."""

    @pytest.fixture
    def fusion(self):
        """Create fusion module with small channel counts."""
        return CrossExposureFusion(feature_channels=(64, 32, 16, 8))

    @pytest.fixture
    def features_pair(self, batch_size):
        """Mock encoder feature pairs at 4 scales."""
        B = batch_size
        H, W = 64, 64
        features_L = {
            "f_half": torch.randn(B, 32, H // 2, W // 2),
            "f1": torch.randn(B, 64, H // 4, W // 4),
            "f2": torch.randn(B, 32, H // 8, W // 8),
            "f3": torch.randn(B, 16, H // 16, W // 16),
            "f4": torch.randn(B, 8, H // 32, W // 32),
        }
        features_H = {
            "f_half": torch.randn(B, 32, H // 2, W // 2),
            "f1": torch.randn(B, 64, H // 4, W // 4),
            "f2": torch.randn(B, 32, H // 8, W // 8),
            "f3": torch.randn(B, 16, H // 16, W // 16),
            "f4": torch.randn(B, 8, H // 32, W // 32),
        }
        return features_L, features_H

    def test_fused_shapes(self, fusion, features_pair):
        """Fused features have correct shapes."""
        fL, fH = features_pair
        result = fusion(fL, fH)

        fused = result["fused_features"]
        assert "f1" in fused
        assert "f2" in fused
        assert "f3" in fused
        assert "f4" in fused
        assert fused["f1"].shape == fL["f1"].shape

    def test_alignment_info_keys(self, fusion, features_pair):
        """Alignment confidence and offsets are returned per scale."""
        fL, fH = features_pair
        result = fusion(fL, fH)

        for key in ["f1", "f2", "f3", "f4"]:
            assert key in result["alignment_confidences"]
            assert key in result["offsets"]

    def test_confidence_range(self, fusion, features_pair):
        """Alignment confidences are in [0, 1]."""
        fL, fH = features_pair
        result = fusion(fL, fH)

        for key, conf in result["alignment_confidences"].items():
            assert conf.min() >= 0.0
            assert conf.max() <= 1.0

    def test_gradients_flow(self, fusion, features_pair):
        """Gradients flow through the fusion module."""
        fL, fH = features_pair
        for key in fL:
            fL[key].requires_grad_(True)
            fH[key].requires_grad_(True)

        result = fusion(fL, fH)
        loss = sum(v.sum() for v in result["fused_features"].values())
        loss.backward()

        # Check that at least f4 (finest) has gradients
        assert fL["f4"].grad is not None

    def test_f_half_passthrough(self, fusion, features_pair):
        """f_half is passed through unchanged."""
        fL, fH = features_pair
        result = fusion(fL, fH)
        assert "f_half" in result["fused_features"]
        assert torch.equal(result["fused_features"]["f_half"], fL["f_half"])
