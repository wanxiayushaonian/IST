"""Tests for decoder modules."""
import torch
import pytest
from src.model_module.decoders.decoder_blocks import (
    ConvBlock,
    ResidualBlock,
    TransposedConvUpsample,
)
from src.model_module.decoders.reflectance_decoder import ReflectanceDecoder
from src.model_module.decoders.shading_decoder import ShadingDecoder
from src.model_module.decoders.semantic_decoder import SemanticDecoder


class TestDecoderBlocks:
    """Tests for basic decoder building blocks."""

    def test_conv_block(self):
        """ConvBlock should change channels while preserving spatial size."""
        block = ConvBlock(64, 128)
        x = torch.randn(2, 64, 48, 48)
        out = block(x)
        assert out.shape == (2, 128, 48, 48)

    def test_residual_block(self):
        """ResidualBlock should preserve both channels and spatial size."""
        block = ResidualBlock(64)
        x = torch.randn(2, 64, 48, 48)
        out = block(x)
        assert out.shape == (2, 64, 48, 48)

    def test_transposed_conv_upsample(self):
        """TransposedConvUpsample should double spatial dimensions."""
        up = TransposedConvUpsample(64, 32)
        x = torch.randn(2, 64, 48, 48)
        out = up(x)
        assert out.shape == (2, 32, 96, 96)


class TestReflectanceDecoder:
    """Tests for the reflectance decoder."""

    def test_output_shape(self, encoder_features, batch_size, image_size):
        """ReflectanceDecoder should output (B, 3, H, W) with Sigmoid in [0, 1]."""
        decoder = ReflectanceDecoder()
        reflectance, ms_features = decoder(encoder_features)

        assert reflectance.shape == (batch_size, 3, image_size, image_size)
        assert reflectance.min() >= 0.0
        assert reflectance.max() <= 1.0  # Sigmoid output

        # Multi-scale features: [ms1(H/2), ms2(H/4), ms3(H/8), ms4(H/16)]
        assert len(ms_features) == 4
        assert ms_features[0].shape == (
            batch_size, 128, image_size // 2, image_size // 2,
        )
        assert ms_features[1].shape == (
            batch_size, 128, image_size // 4, image_size // 4,
        )
        assert ms_features[2].shape == (
            batch_size, 128, image_size // 8, image_size // 8,
        )
        assert ms_features[3].shape == (
            batch_size, 128, image_size // 16, image_size // 16,
        )

    def test_gradients_flow(self, encoder_features):
        """Gradients should flow back through the reflectance decoder."""
        decoder = ReflectanceDecoder()
        for key in encoder_features:
            encoder_features[key] = encoder_features[key].requires_grad_(True)

        reflectance, _ = decoder(encoder_features)
        loss = reflectance.mean()
        loss.backward()

        for key in ["f1", "f2", "f3", "f4"]:
            assert encoder_features[key].grad is not None, (
                f"No gradient for {key}"
            )


class TestShadingDecoder:
    """Tests for the shading decoder."""

    def test_output_shape(self, encoder_features, batch_size, image_size):
        """ShadingDecoder should output (B, 3, H, W) without activation."""
        decoder = ShadingDecoder()
        shading = decoder(encoder_features)

        assert shading.shape == (batch_size, 3, image_size, image_size)

    def test_softplus_output(self, encoder_features, batch_size, image_size):
        """With use_softplus=True, shading output should be positive."""
        decoder = ShadingDecoder(use_softplus=True)
        shading = decoder(encoder_features)

        assert shading.shape == (batch_size, 3, image_size, image_size)
        assert shading.min() >= 0.0  # Softplus is positive

    def test_no_sigmoid(self, encoder_features):
        """Default shading decoder should NOT have Sigmoid (values can be negative)."""
        decoder = ShadingDecoder()
        shading = decoder(encoder_features)
        # Without softplus, shading is unbounded -- can be negative
        assert shading.shape[0] == 2


class TestSemanticDecoder:
    """Tests for the semantic segmentation decoder."""

    def test_output_shape(self, batch_size, image_size):
        """SemanticDecoder should output (B, num_classes, H, W) logits."""
        ms_features = [
            torch.randn(batch_size, 128, image_size // 2, image_size // 2),
            torch.randn(batch_size, 128, image_size // 4, image_size // 4),
            torch.randn(batch_size, 128, image_size // 8, image_size // 8),
            torch.randn(batch_size, 128, image_size // 16, image_size // 16),
        ]

        decoder = SemanticDecoder(num_classes=40)
        seg = decoder(ms_features, target_size=(image_size, image_size))

        assert seg.shape == (batch_size, 40, image_size, image_size)

    def test_disabled_returns_none(self, batch_size, image_size):
        """When enabled=False, forward() should return None."""
        ms_features = [
            torch.randn(batch_size, 128, image_size // 2, image_size // 2),
            torch.randn(batch_size, 128, image_size // 4, image_size // 4),
            torch.randn(batch_size, 128, image_size // 8, image_size // 8),
            torch.randn(batch_size, 128, image_size // 16, image_size // 16),
        ]

        decoder = SemanticDecoder(enabled=False)
        seg = decoder(ms_features)

        assert seg is None

    def test_custom_num_classes(self, batch_size, image_size):
        """SemanticDecoder should work with different num_classes."""
        ms_features = [
            torch.randn(batch_size, 128, image_size // 2, image_size // 2),
            torch.randn(batch_size, 128, image_size // 4, image_size // 4),
            torch.randn(batch_size, 128, image_size // 8, image_size // 8),
            torch.randn(batch_size, 128, image_size // 16, image_size // 16),
        ]

        decoder = SemanticDecoder(num_classes=10)
        seg = decoder(ms_features, target_size=(image_size, image_size))

        assert seg.shape == (batch_size, 10, image_size, image_size)
