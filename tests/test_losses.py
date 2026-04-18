"""Tests for loss functions."""
import torch
import pytest
from omegaconf import OmegaConf

from src.trainer_module.losses import (
    DenseLoss,
    ReconstructionLoss,
    OrderLoss,
    ConstantShadingLoss,
    ISTLoss,
)


class TestDenseLoss:
    """Tests for the dense supervision loss (Hypersim)."""

    def test_zero_loss_on_identical(self):
        """When pred == gt, dense loss should be near zero."""
        loss_fn = DenseLoss()
        x = torch.randn(2, 3, 64, 64).sigmoid()
        result = loss_fn(x, x, x, x)
        assert result["r_l2"].item() < 1e-6
        assert result["s_l2"].item() < 1e-6
        assert result["total"].item() < 1e-2  # MSG loss has floating-point tolerance

    def test_nonzero_on_different(self):
        """When pred != gt, dense loss should be positive."""
        loss_fn = DenseLoss()
        a = torch.randn(2, 3, 64, 64).sigmoid()
        b = torch.randn(2, 3, 64, 64).sigmoid()
        result = loss_fn(a, b, a, b)
        assert result["total"].item() > 0

    def test_output_keys(self):
        """DenseLoss should return the expected set of keys."""
        loss_fn = DenseLoss()
        a = torch.randn(2, 3, 64, 64).sigmoid()
        b = torch.randn(2, 3, 64, 64).sigmoid()
        result = loss_fn(a, b, a, b)
        assert set(result.keys()) == {"total", "r_l2", "r_msg", "s_l2", "s_msg"}

    def test_reflectance_and_shading_components(self):
        """Reflectance and shading losses should each be non-negative."""
        loss_fn = DenseLoss()
        r_pred = torch.randn(2, 3, 64, 64).sigmoid()
        r_gt = torch.randn(2, 3, 64, 64).sigmoid()
        s_pred = torch.randn(2, 3, 64, 64)
        s_gt = torch.randn(2, 3, 64, 64)
        result = loss_fn(r_pred, r_gt, s_pred, s_gt)

        assert result["r_l2"].item() >= 0
        assert result["r_msg"].item() >= 0
        assert result["s_l2"].item() >= 0
        assert result["s_msg"].item() >= 0


class TestReconstructionLoss:
    """Tests for the reconstruction loss (R * S ~ image)."""

    def test_zero_l2_on_identical(self):
        """L2 component should be near zero for identical inputs."""
        loss_fn = ReconstructionLoss()
        x = torch.randn(2, 3, 64, 64)
        result = loss_fn(x, x)
        assert result["l2"].item() < 1e-8

    def test_nonzero_on_different(self):
        """Total loss should be positive for different inputs."""
        loss_fn = ReconstructionLoss()
        a = torch.randn(2, 3, 64, 64)
        b = torch.randn(2, 3, 64, 64)
        result = loss_fn(a, b)
        assert result["total"].item() > 0

    def test_dssim_range(self):
        """DSSIM should be non-negative."""
        loss_fn = ReconstructionLoss()
        a = torch.randn(2, 3, 64, 64)
        b = torch.randn(2, 3, 64, 64)
        result = loss_fn(a, b)
        assert result["dssim"].item() >= 0

    def test_output_keys(self):
        """ReconstructionLoss should return total, l2, dssim."""
        loss_fn = ReconstructionLoss()
        a = torch.randn(2, 3, 64, 64)
        b = torch.randn(2, 3, 64, 64)
        result = loss_fn(a, b)
        assert set(result.keys()) == {"total", "l2", "dssim"}


class TestOrderLoss:
    """Tests for the pairwise reflectance ordering loss (IIW)."""

    def test_output_keys(self):
        """OrderLoss should return total, hinge, count."""
        loss_fn = OrderLoss()
        R = torch.randn(2, 3, 64, 64).sigmoid()
        points_i = torch.rand(2, 5, 2) * 63
        points_j = torch.rand(2, 5, 2) * 63
        comparisons = torch.tensor([[1, -1, 1, -1, 1]] * 2, dtype=torch.float32)
        weights = torch.ones(2, 5)

        result = loss_fn(R, points_i, points_j, comparisons, weights)
        assert "total" in result
        assert "hinge" in result
        assert "count" in result
        assert result["total"].item() >= 0

    def test_correct_order_zero_loss(self):
        """When predicted reflectance matches comparison direction, loss should be small."""
        loss_fn = OrderLoss(margin=0.0)
        R = torch.ones(1, 3, 64, 64) * 0.5
        R[0, :, 10, 10] = 0.9  # Point i is brighter
        R[0, :, 20, 20] = 0.1  # Point j is dimmer

        points_i = torch.tensor([[[10.0, 10.0]]])  # (1, 1, 2)
        points_j = torch.tensor([[[20.0, 20.0]]])  # (1, 1, 2)
        comparisons = torch.tensor([[1.0]])  # i is brighter (correct)
        weights = torch.tensor([[1.0]])

        result = loss_fn(R, points_i, points_j, comparisons, weights)
        assert result["total"].item() < 0.1

    def test_wrong_order_nonzero_loss(self):
        """When predicted reflectance opposes comparison direction, loss should be positive."""
        loss_fn = OrderLoss(margin=0.0)
        R = torch.ones(1, 3, 64, 64) * 0.5
        R[0, :, 10, 10] = 0.9  # Point i is brighter
        R[0, :, 20, 20] = 0.1  # Point j is dimmer

        points_i = torch.tensor([[[10.0, 10.0]]])
        points_j = torch.tensor([[[20.0, 20.0]]])
        comparisons = torch.tensor([[-1.0]])  # j is brighter (wrong)
        weights = torch.tensor([[1.0]])

        result = loss_fn(R, points_i, points_j, comparisons, weights)
        assert result["total"].item() > 0

    def test_margin_effect(self):
        """Higher margin should produce higher or equal loss."""
        R = torch.ones(1, 3, 64, 64) * 0.5
        R[0, :, 10, 10] = 0.6
        R[0, :, 20, 20] = 0.4

        points_i = torch.tensor([[[10.0, 10.0]]])
        points_j = torch.tensor([[[20.0, 20.0]]])
        comparisons = torch.tensor([[1.0]])
        weights = torch.tensor([[1.0]])

        loss_small = OrderLoss(margin=0.0)(R, points_i, points_j, comparisons, weights)
        loss_large = OrderLoss(margin=1.0)(R, points_i, points_j, comparisons, weights)

        assert loss_large["total"].item() >= loss_small["total"].item()


class TestConstantShadingLoss:
    """Tests for the constant shading loss (SAW)."""

    def test_zero_loss_constant_shading(self):
        """Constant shading within material regions should yield near-zero loss."""
        loss_fn = ConstantShadingLoss()
        S = torch.ones(2, 3, 64, 64) * 0.5
        mask = torch.zeros(2, 3, 64, 64)
        mask[:, 0, :, :32] = 1.0
        mask[:, 1, :, 32:] = 1.0

        result = loss_fn(S, mask)
        assert result["const"].item() < 1e-6

    def test_nonzero_on_varying_shading(self):
        """Varying shading within a material region should produce positive loss."""
        loss_fn = ConstantShadingLoss()
        S = torch.randn(2, 3, 64, 64)
        mask = torch.zeros(2, 3, 64, 64)
        mask[:, 0, :, :] = 1.0

        result = loss_fn(S, mask)
        assert result["const"].item() > 0

    def test_output_keys(self):
        """ConstantShadingLoss should return total, const, shadow."""
        loss_fn = ConstantShadingLoss()
        S = torch.randn(2, 3, 64, 64)
        mask = torch.zeros(2, 3, 64, 64)
        mask[:, 0, :, :] = 1.0

        result = loss_fn(S, mask)
        assert "total" in result
        assert "const" in result
        assert "shadow" in result


class TestISTLoss:
    """Tests for the aggregated IST loss."""

    def test_hypersim_loss(self, loss_cfg):
        """ISTLoss should compute dense + recon for Hypersim dataset."""
        loss_fn = ISTLoss(loss_cfg)

        outputs = {
            "reflectance": torch.randn(2, 3, 64, 64).sigmoid(),
            "shading": torch.randn(2, 3, 64, 64),
            "reconstructed": torch.randn(2, 3, 64, 64),
            "segmentation": None,
        }
        batch = {
            "image": torch.randn(2, 3, 64, 64),
            "reflectance_gt": torch.randn(2, 3, 64, 64).sigmoid(),
            "shading_gt": torch.randn(2, 3, 64, 64),
        }

        losses = loss_fn(outputs, batch, dataset_name="hypersim")
        assert "total" in losses
        assert losses["total"].item() > 0
        assert "dense" in losses
        assert "recon" in losses

    def test_iiw_loss(self, loss_cfg):
        """ISTLoss should compute order + recon for IIW dataset."""
        loss_fn = ISTLoss(loss_cfg)

        outputs = {
            "reflectance": torch.randn(2, 3, 64, 64).sigmoid(),
            "shading": torch.randn(2, 3, 64, 64),
            "reconstructed": torch.randn(2, 3, 64, 64),
            "segmentation": None,
        }
        batch = {
            "image": torch.randn(2, 3, 64, 64),
            "points_i": torch.rand(2, 5, 2) * 63,
            "points_j": torch.rand(2, 5, 2) * 63,
            "comparisons": torch.tensor([[1, -1, 1, -1, 1]] * 2, dtype=torch.float32),
            "pair_weights": torch.ones(2, 5),
        }

        losses = loss_fn(outputs, batch, dataset_name="iiw")
        assert "total" in losses
        assert "order" in losses
        assert "recon" in losses

    def test_saw_loss(self, loss_cfg):
        """ISTLoss should compute saw + recon for SAW dataset."""
        loss_fn = ISTLoss(loss_cfg)

        outputs = {
            "reflectance": torch.randn(2, 3, 64, 64).sigmoid(),
            "shading": torch.randn(2, 3, 64, 64),
            "reconstructed": torch.randn(2, 3, 64, 64),
            "segmentation": None,
        }
        batch = {
            "image": torch.randn(2, 3, 64, 64),
            "material_mask": torch.zeros(2, 3, 64, 64),
        }
        batch["material_mask"][:, 0, :, :] = 1.0

        losses = loss_fn(outputs, batch, dataset_name="saw")
        assert "total" in losses
        assert "saw" in losses
        assert "recon" in losses
