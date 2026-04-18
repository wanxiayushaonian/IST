"""Shared test fixtures for IST tests."""
import pytest
import torch
from omegaconf import OmegaConf


@pytest.fixture
def device():
    return torch.device("cpu")


@pytest.fixture
def batch_size():
    return 2


@pytest.fixture
def image_size():
    return 384


@pytest.fixture
def sample_image(batch_size, image_size):
    """Random input image (B, 3, 384, 384)."""
    return torch.randn(batch_size, 3, image_size, image_size)


@pytest.fixture
def encoder_features(batch_size, image_size):
    """Mock encoder features at correct scales."""
    H, W = image_size, image_size
    return {
        "f_half": torch.randn(batch_size, 64, H // 2, W // 2),
        "f1": torch.randn(batch_size, 128, H // 4, W // 4),
        "f2": torch.randn(batch_size, 256, H // 8, W // 8),
        "f3": torch.randn(batch_size, 512, H // 16, W // 16),
        "f4": torch.randn(batch_size, 1024, H // 32, W // 32),
    }


@pytest.fixture
def model_cfg():
    """Model config matching ist.yaml."""
    return OmegaConf.create({
        "encoder": {
            "backbone": "swin_base_patch4_window12_384.ms_in21k",
            "pretrained": False,
        },
        "reflectance": {
            "in_channels": [1024, 512, 256, 128],
            "base_channels": 64,
            "output_channels": 3,
        },
        "shading": {
            "in_channels": [1024, 512, 256, 128],
            "base_channels": 64,
            "output_channels": 3,
            "use_softplus": False,
        },
        "semantic": {
            "in_channels": 128,
            "num_classes": 40,
            "enabled": True,
        },
    })


@pytest.fixture
def loss_cfg():
    """Loss config matching phase1.yaml."""
    return OmegaConf.create({
        "loss": {
            "lambda_l2": 1.0,
            "lambda_msg": 0.5,
            "lambda_recon_l2": 1.0,
            "lambda_dssim": 0.1,
            "lambda_dense": 1.0,
            "lambda_recon": 1.0,
            "lambda_order": 1.0,
            "lambda_saw": 1.0,
            "lambda_semantic": 0.1,
            "order_margin": 0.2,
            "lambda_const": 1.0,
            "lambda_shadow": 0.5,
        },
    })


# ── MEF-specific fixtures ──


@pytest.fixture
def dual_exposure_batch(batch_size, image_size):
    """Dual-exposure input batch for MEF pipeline testing."""
    B = batch_size
    H, W = image_size, image_size
    return {
        "image_L": torch.randn(B, 3, H, W),
        "image_H": torch.randn(B, 3, H, W),
        "delta_t_L": torch.tensor([0.01] * B, dtype=torch.float32),
        "delta_t_H": torch.tensor([0.1] * B, dtype=torch.float32),
    }


@pytest.fixture
def mef_model_cfg():
    """MEF model config for testing (small, no pretrained weights)."""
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
