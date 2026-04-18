"""Tests for MEF loss functions."""

import pytest
import torch
from src.trainer_module.losses.mef_losses import (
    HDRLoss,
    CrossExposureRLoss,
    ShadingRatioLoss,
    ExposureWarpConsistencyLoss,
    EdgeAwareSmoothnessLoss,
    MotionEdgeConsistencyLoss,
)


class TestHDRLoss:
    """Tests for HDRLoss."""

    @pytest.fixture
    def loss_fn(self):
        return HDRLoss(lambda_l2=1.0, lambda_dssim=0.1)

    def test_zero_on_identical(self, loss_fn):
        """Loss is zero when prediction matches GT exactly."""
        x = torch.rand(2, 3, 64, 64)
        result = loss_fn(x, x)
        assert result["l2"].item() == pytest.approx(0.0, abs=1e-6)

    def test_nonzero_on_different(self, loss_fn):
        """Loss is positive when prediction differs from GT."""
        pred = torch.rand(2, 3, 64, 64)
        gt = torch.rand(2, 3, 64, 64)
        result = loss_fn(pred, gt)
        assert result["total"].item() > 0.0

    def test_output_keys(self, loss_fn):
        """Returns expected output keys."""
        pred = torch.rand(2, 3, 64, 64)
        gt = torch.rand(2, 3, 64, 64)
        result = loss_fn(pred, gt)
        assert set(result.keys()) == {"total", "l2", "dssim"}

    def test_gradients(self, loss_fn):
        """Loss supports gradient computation."""
        pred = torch.rand(2, 3, 32, 32, requires_grad=True)
        gt = torch.rand(2, 3, 32, 32)
        result = loss_fn(pred, gt)
        result["total"].backward()
        assert pred.grad is not None


class TestCrossExposureRLoss:
    """Tests for CrossExposureRLoss."""

    @pytest.fixture
    def loss_fn(self):
        return CrossExposureRLoss(lambda_loss=1.0)

    def test_zero_on_identical(self, loss_fn):
        """Loss approaches zero when reflectances are identical."""
        R = torch.rand(2, 3, 64, 64)
        conf = torch.ones(2, 1, 64, 64)
        result = loss_fn(R, R, conf)
        assert result["total"].item() == pytest.approx(0.0, abs=1e-6)

    def test_nonzero_on_different(self, loss_fn):
        """Loss is positive when reflectances differ."""
        R1 = torch.rand(2, 3, 64, 64)
        R2 = torch.rand(2, 3, 64, 64)
        conf = torch.ones(2, 1, 64, 64)
        result = loss_fn(R1, R2, conf)
        assert result["total"].item() > 0.0

    def test_confidence_weighting(self, loss_fn):
        """Zero confidence should zero out the loss."""
        R1 = torch.rand(2, 3, 64, 64)
        R2 = torch.rand(2, 3, 64, 64)
        conf = torch.zeros(2, 1, 64, 64)
        result = loss_fn(R1, R2, conf)
        assert result["total"].item() == pytest.approx(0.0, abs=1e-6)

    def test_output_keys(self, loss_fn):
        """Returns expected output keys."""
        R = torch.rand(2, 3, 32, 32)
        conf = torch.ones(2, 1, 32, 32)
        result = loss_fn(R, R, conf)
        assert set(result.keys()) == {"total", "raw"}


class TestShadingRatioLoss:
    """Tests for ShadingRatioLoss."""

    @pytest.fixture
    def loss_fn(self):
        return ShadingRatioLoss(lambda_loss=1.0)

    def test_zero_on_consistent(self, loss_fn):
        """Loss is zero when shading scales correctly with exposure."""
        S_L = torch.ones(2, 3, 32, 32) * 0.5
        S_H = torch.ones(2, 3, 32, 32) * 5.0
        dt_L = torch.tensor([0.01, 0.01])
        dt_H = torch.tensor([0.1, 0.1])
        # S_L * dt_H = 0.05, S_H * dt_L = 0.05 -> consistent
        result = loss_fn(S_L, S_H, dt_L, dt_H)
        assert result["total"].item() == pytest.approx(0.0, abs=1e-5)

    def test_nonzero_on_inconsistent(self, loss_fn):
        """Loss is positive when shading ratio is violated."""
        S_L = torch.rand(2, 3, 32, 32)
        S_H = torch.rand(2, 3, 32, 32)
        dt_L = torch.tensor([0.01, 0.01])
        dt_H = torch.tensor([0.1, 0.1])
        result = loss_fn(S_L, S_H, dt_L, dt_H)
        assert result["total"].item() > 0.0

    def test_output_keys(self, loss_fn):
        """Returns expected output keys."""
        S = torch.rand(2, 3, 16, 16)
        dt = torch.tensor([0.01, 0.1])
        result = loss_fn(S, S, dt, dt)
        assert set(result.keys()) == {"total", "raw"}


class TestExposureWarpConsistencyLoss:
    """Tests for ExposureWarpConsistencyLoss."""

    @pytest.fixture
    def loss_fn(self):
        return ExposureWarpConsistencyLoss(lambda_loss=1.0)

    def test_nonzero_on_mismatch(self, loss_fn):
        """Loss is positive when cross-exposure reconstruction is wrong."""
        R = torch.rand(2, 3, 32, 32)
        S_H = torch.rand(2, 3, 32, 32)
        I_L = torch.rand(2, 3, 32, 32)
        dt_L = torch.tensor([0.01, 0.01])
        dt_H = torch.tensor([0.1, 0.1])
        result = loss_fn(R, S_H, I_L, dt_L, dt_H)
        assert result["total"].item() > 0.0

    def test_output_keys(self, loss_fn):
        """Returns expected output keys."""
        R = torch.rand(2, 3, 16, 16)
        S_H = torch.rand(2, 3, 16, 16)
        I_L = torch.rand(2, 3, 16, 16)
        dt_L = torch.tensor([0.01, 0.01])
        dt_H = torch.tensor([0.1, 0.1])
        result = loss_fn(R, S_H, I_L, dt_L, dt_H)
        assert set(result.keys()) == {"total", "raw"}

    def test_gradients(self, loss_fn):
        """Loss supports gradient computation."""
        R = torch.rand(2, 3, 16, 16, requires_grad=True)
        S_H = torch.rand(2, 3, 16, 16, requires_grad=True)
        I_L = torch.rand(2, 3, 16, 16)
        dt_L = torch.tensor([0.01, 0.01])
        dt_H = torch.tensor([0.1, 0.1])
        result = loss_fn(R, S_H, I_L, dt_L, dt_H)
        result["total"].backward()
        assert R.grad is not None
        assert S_H.grad is not None


class TestEdgeAwareSmoothnessLoss:
    """Tests for EdgeAwareSmoothnessLoss."""

    @pytest.fixture
    def loss_fn(self):
        return EdgeAwareSmoothnessLoss(lambda_loss=1.0, beta=10.0)

    def test_zero_on_constant_shading(self, loss_fn):
        """Constant shading should give near-zero loss."""
        S = torch.ones(2, 3, 32, 32)
        I = torch.rand(2, 3, 32, 32)
        result = loss_fn(S, I)
        assert result["total"].item() == pytest.approx(0.0, abs=1e-6)

    def test_nonzero_on_varying_shading(self, loss_fn):
        """Non-constant shading gives positive loss."""
        S = torch.rand(2, 3, 32, 32)
        I = torch.rand(2, 3, 32, 32)
        result = loss_fn(S, I)
        assert result["total"].item() > 0.0

    def test_output_keys(self, loss_fn):
        """Returns expected output keys."""
        S = torch.rand(2, 3, 16, 16)
        I = torch.rand(2, 3, 16, 16)
        result = loss_fn(S, I)
        assert set(result.keys()) == {"total", "raw"}


class TestMotionEdgeConsistencyLoss:
    """Tests for MotionEdgeConsistencyLoss."""

    @pytest.fixture
    def loss_fn(self):
        return MotionEdgeConsistencyLoss(lambda_loss=1.0)

    def test_zero_on_constant_R(self, loss_fn):
        """Constant reflectance gives zero loss."""
        R = torch.ones(2, 3, 32, 32) * 0.5
        conf = torch.rand(2, 1, 32, 32)
        result = loss_fn(R, conf)
        assert result["total"].item() == pytest.approx(0.0, abs=1e-6)

    def test_zero_on_full_confidence(self, loss_fn):
        """Full confidence zeros out the motion weighting."""
        R = torch.rand(2, 3, 32, 32)
        conf = torch.ones(2, 1, 32, 32)
        result = loss_fn(R, conf)
        assert result["total"].item() == pytest.approx(0.0, abs=1e-6)

    def test_nonzero_on_R_edges_low_conf(self, loss_fn):
        """R edges + low confidence gives positive loss."""
        R = torch.zeros(2, 3, 32, 32)
        R[:, :, :, 16:] = 1.0  # Sharp edge in reflectance
        conf = torch.zeros(2, 1, 32, 32)  # Low confidence everywhere
        result = loss_fn(R, conf)
        assert result["total"].item() > 0.0

    def test_output_keys(self, loss_fn):
        """Returns expected output keys."""
        R = torch.rand(2, 3, 16, 16)
        conf = torch.rand(2, 1, 16, 16)
        result = loss_fn(R, conf)
        assert set(result.keys()) == {"total", "raw"}
