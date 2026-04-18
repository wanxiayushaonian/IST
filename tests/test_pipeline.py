"""Tests for the full IST pipeline (with mocked encoder)."""
import torch
import pytest
from unittest.mock import patch, MagicMock
from omegaconf import OmegaConf

from src.model_module.decoders.reflectance_decoder import ReflectanceDecoder
from src.model_module.decoders.shading_decoder import ShadingDecoder
from src.model_module.decoders.semantic_decoder import SemanticDecoder
from src.model_module.ist_pipeline import IntrinsicSemanticTransformer


class TestPipelineWithMockEncoder:
    """Test the pipeline by manually wiring encoder -> decoders."""

    def test_full_forward_pass(self, encoder_features, batch_size, image_size):
        """End-to-end: features -> reflectance + shading + semantic."""
        ref_decoder = ReflectanceDecoder()
        sha_decoder = ShadingDecoder()
        sem_decoder = SemanticDecoder(num_classes=40)

        # Decode
        reflectance, ms_features = ref_decoder(encoder_features)
        shading = sha_decoder(encoder_features)
        reconstructed = reflectance * shading
        segmentation = sem_decoder(ms_features, target_size=(image_size, image_size))

        # Shape checks
        assert reflectance.shape == (batch_size, 3, image_size, image_size)
        assert shading.shape == (batch_size, 3, image_size, image_size)
        assert reconstructed.shape == (batch_size, 3, image_size, image_size)
        assert segmentation.shape == (batch_size, 40, image_size, image_size)

        # Value range checks
        assert reflectance.min() >= 0.0
        assert reflectance.max() <= 1.0

    def test_semantic_disabled(self, encoder_features, batch_size, image_size):
        """When disabled, semantic decoder should return None."""
        ref_decoder = ReflectanceDecoder()
        sem_decoder = SemanticDecoder(enabled=False)

        _, ms_features = ref_decoder(encoder_features)
        seg = sem_decoder(ms_features)

        assert seg is None

    def test_gradients_flow(self, encoder_features, batch_size, image_size):
        """Verify gradients flow through the pipeline."""
        ref_decoder = ReflectanceDecoder()
        sha_decoder = ShadingDecoder()

        # Make features require grad
        for key in encoder_features:
            encoder_features[key] = encoder_features[key].requires_grad_(True)

        reflectance, _ = ref_decoder(encoder_features)
        shading = sha_decoder(encoder_features)

        loss = reflectance.mean() + shading.mean()
        loss.backward()

        # Check gradients exist on input features
        for key in ["f1", "f2", "f3", "f4"]:
            assert encoder_features[key].grad is not None, (
                f"No gradient for {key}"
            )

    def test_reconstruction_identity(self, encoder_features, batch_size, image_size):
        """R * S should equal element-wise product of reflectance and shading."""
        ref_decoder = ReflectanceDecoder()
        sha_decoder = ShadingDecoder()

        reflectance, _ = ref_decoder(encoder_features)
        shading = sha_decoder(encoder_features)
        reconstructed = reflectance * shading

        expected = reflectance.detach() * shading.detach()
        torch.testing.assert_close(reconstructed.detach(), expected)

    def test_independent_decoder_weights(self, encoder_features):
        """Reflectance and shading decoders should have independent weights."""
        ref_decoder = ReflectanceDecoder()
        sha_decoder = ShadingDecoder()

        ref_params = set(id(p) for p in ref_decoder.parameters())
        sha_params = set(id(p) for p in sha_decoder.parameters())

        assert ref_params.isdisjoint(sha_params), "Decoders share parameters!"

    def test_pipeline_with_mock_encoder(self, model_cfg, batch_size, image_size):
        """Test IntrinsicSemanticTransformer.forward with mocked encoder."""
        with patch(
            "src.model_module.ist_pipeline.SwinEncoder"
        ) as MockEncoder:
            mock_encoder = MagicMock()
            mock_encoder.return_value = {
                "f_half": torch.randn(batch_size, 64, image_size // 2, image_size // 2),
                "f1": torch.randn(batch_size, 128, image_size // 4, image_size // 4),
                "f2": torch.randn(batch_size, 256, image_size // 8, image_size // 8),
                "f3": torch.randn(batch_size, 512, image_size // 16, image_size // 16),
                "f4": torch.randn(batch_size, 1024, image_size // 32, image_size // 32),
            }
            mock_encoder.parameters.return_value = iter([])
            MockEncoder.return_value = mock_encoder

            model = IntrinsicSemanticTransformer(model_cfg)
            model.encoder = mock_encoder

            x = torch.randn(batch_size, 3, image_size, image_size)
            result = model(x, return_semantic=True)

            assert "reflectance" in result
            assert "shading" in result
            assert "reconstructed" in result
            assert "segmentation" in result
            assert result["reflectance"].shape == (batch_size, 3, image_size, image_size)
            assert result["shading"].shape == (batch_size, 3, image_size, image_size)
            assert result["reconstructed"].shape == (batch_size, 3, image_size, image_size)
            assert result["segmentation"].shape == (batch_size, 40, image_size, image_size)
