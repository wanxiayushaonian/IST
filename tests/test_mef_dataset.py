"""Tests for MEFDataset class structure and registry."""

import pytest
from src.data_module.dataset.registry import DATASET_FACTORY, DatasetFactory
from src.data_module.dataset.mef_dataset import MEFDataset


class TestMEFDatasetRegistry:
    """Test MEFDataset is properly registered."""

    def test_registered_in_factory(self):
        """MEFDataset is registered under 'mef' key."""
        assert "mef" in DATASET_FACTORY

    def test_factory_returns_correct_class(self):
        """DatasetFactory('mef') returns MEFDataset."""
        cls = DatasetFactory("mef")
        assert cls is MEFDataset


class TestMEFDatasetStructure:
    """Test MEFDataset class structure without requiring data files."""

    def test_inherits_base_dataset(self):
        """MEFDataset inherits from BaseDataset."""
        from src.data_module.dataset.base_dataset import BaseDataset
        assert issubclass(MEFDataset, BaseDataset)

    def test_has_required_methods(self):
        """MEFDataset has __len__ and __getitem__ methods."""
        assert hasattr(MEFDataset, "__len__")
        assert hasattr(MEFDataset, "__getitem__")

    def test_constructor_signature(self):
        """MEFDataset constructor accepts expected arguments."""
        import inspect
        sig = inspect.signature(MEFDataset.__init__)
        params = set(sig.parameters.keys())
        assert "root" in params
        assert "split" in params
        assert "image_size" in params
        assert "augment" in params
