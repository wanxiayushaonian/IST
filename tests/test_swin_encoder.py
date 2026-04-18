"""Tests for Swin encoder module.

NOTE: These tests verify the module structure without loading the actual
Swin-Base model (too large for CI). The real encoder test runs in a
dedicated GPU environment.
"""
import torch
import pytest
from unittest.mock import patch, MagicMock

from src.model_module.backbone.swin_encoder import SwinEncoder


class TestSwinEncoderStructure:
    """Tests for SwinEncoder class attributes and mocked forward pass."""

    def test_feature_channels_constant(self):
        """Verify the documented channel counts."""
        assert SwinEncoder.FEATURE_CHANNELS == (128, 256, 512, 1024)

    @patch("src.model_module.backbone.swin_encoder.timm.create_model")
    def test_forward_shape(self, mock_create):
        """Test forward pass with a mocked timm backbone."""
        batch_size = 2
        image_size = 384

        # Mock the backbone to return features with correct shapes
        mock_backbone = MagicMock()
        mock_backbone.feature_info.channels.return_value = [128, 256, 512, 1024]
        mock_backbone.return_value = [
            torch.randn(batch_size, 128, image_size // 4, image_size // 4),
            torch.randn(batch_size, 256, image_size // 8, image_size // 8),
            torch.randn(batch_size, 512, image_size // 16, image_size // 16),
            torch.randn(batch_size, 1024, image_size // 32, image_size // 32),
        ]
        mock_create.return_value = mock_backbone

        encoder = SwinEncoder(pretrained=False, extra_half=True)

        x = torch.randn(batch_size, 3, image_size, image_size)
        features = encoder(x)

        # Check all expected keys
        assert "f1" in features
        assert "f2" in features
        assert "f3" in features
        assert "f4" in features
        assert "f_half" in features

        # Check shapes
        assert features["f1"].shape == (
            batch_size, 128, image_size // 4, image_size // 4,
        )
        assert features["f2"].shape == (
            batch_size, 256, image_size // 8, image_size // 8,
        )
        assert features["f3"].shape == (
            batch_size, 512, image_size // 16, image_size // 16,
        )
        assert features["f4"].shape == (
            batch_size, 1024, image_size // 32, image_size // 32,
        )
        assert features["f_half"].shape == (
            batch_size, 64, image_size // 2, image_size // 2,
        )

    @patch("src.model_module.backbone.swin_encoder.timm.create_model")
    def test_no_extra_half(self, mock_create):
        """Test without extra half-resolution feature."""
        mock_backbone = MagicMock()
        mock_backbone.feature_info.channels.return_value = [128, 256, 512, 1024]
        mock_backbone.return_value = [
            torch.randn(2, 128, 96, 96),
            torch.randn(2, 256, 48, 48),
            torch.randn(2, 512, 24, 24),
            torch.randn(2, 1024, 12, 12),
        ]
        mock_create.return_value = mock_backbone

        encoder = SwinEncoder(pretrained=False, extra_half=False)
        features = encoder(torch.randn(2, 3, 384, 384))

        assert "f_half" not in features
        assert len(features) == 4  # Only f1-f4

    @patch("src.model_module.backbone.swin_encoder.timm.create_model")
    def test_channels_stored(self, mock_create):
        """Encoder should store backbone channel info."""
        mock_backbone = MagicMock()
        mock_backbone.feature_info.channels.return_value = [128, 256, 512, 1024]
        mock_backbone.return_value = [
            torch.randn(2, 128, 96, 96),
            torch.randn(2, 256, 48, 48),
            torch.randn(2, 512, 24, 24),
            torch.randn(2, 1024, 12, 12),
        ]
        mock_create.return_value = mock_backbone

        encoder = SwinEncoder(pretrained=False)
        assert encoder.channels == [128, 256, 512, 1024]

    @patch("src.model_module.backbone.swin_encoder.timm.create_model")
    def test_forward_uses_backbone(self, mock_create):
        """Forward pass should call the backbone with the input tensor."""
        mock_backbone = MagicMock()
        mock_backbone.feature_info.channels.return_value = [128, 256, 512, 1024]
        mock_backbone.return_value = [
            torch.randn(2, 128, 96, 96),
            torch.randn(2, 256, 48, 48),
            torch.randn(2, 512, 24, 24),
            torch.randn(2, 1024, 12, 12),
        ]
        mock_create.return_value = mock_backbone

        encoder = SwinEncoder(pretrained=False)
        x = torch.randn(2, 3, 384, 384)
        encoder(x)

        mock_backbone.assert_called_once_with(x)

    @patch("src.model_module.backbone.swin_encoder.timm.create_model")
    def test_extra_half_conv_produces_64_channels(self, mock_create):
        """The half_conv should produce 64-channel output."""
        mock_backbone = MagicMock()
        mock_backbone.feature_info.channels.return_value = [128, 256, 512, 1024]
        mock_backbone.return_value = [
            torch.randn(2, 128, 96, 96),
            torch.randn(2, 256, 48, 48),
            torch.randn(2, 512, 24, 24),
            torch.randn(2, 1024, 12, 12),
        ]
        mock_create.return_value = mock_backbone

        encoder = SwinEncoder(pretrained=False, extra_half=True)
        assert encoder.half_conv is not None

        features = encoder(torch.randn(2, 3, 384, 384))
        assert features["f_half"].shape[1] == 64
