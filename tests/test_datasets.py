"""Tests for dataset modules."""
import torch
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from src.data_module.dataset import DATASET_FACTORY, DatasetFactory, register_dataset


class TestDatasetRegistry:
    """Tests for the dataset factory and registration mechanism."""

    def test_all_datasets_registered(self):
        """Verify all 4 datasets are registered in the factory."""
        assert "hypersim" in DATASET_FACTORY
        assert "iiw" in DATASET_FACTORY
        assert "saw" in DATASET_FACTORY
        assert "combined" in DATASET_FACTORY

    def test_factory_raises_on_unknown(self):
        """DatasetFactory should raise ValueError for unknown dataset name."""
        with pytest.raises(ValueError, match="not found"):
            DatasetFactory("nonexistent_dataset")

    def test_factory_returns_correct_class(self):
        """DatasetFactory should return the registered class for a known name."""
        from src.data_module.dataset.hypersim_dataset import HypersimDataset
        assert DatasetFactory("hypersim") is HypersimDataset

    def test_register_decorator(self):
        """register_dataset should add a new class to the factory."""
        @register_dataset("test_dummy")
        class DummyDataset:
            pass

        assert "test_dummy" in DATASET_FACTORY
        assert DATASET_FACTORY["test_dummy"] is DummyDataset

        # Cleanup
        del DATASET_FACTORY["test_dummy"]

    def test_factory_returns_none_for_missing(self):
        """Unregistered name should not be in DATASET_FACTORY."""
        assert DATASET_FACTORY.get("imaginary_dataset") is None


class TestDatasetStructure:
    """Tests that verify dataset class definitions exist and are importable."""

    def test_hypersim_class_exists(self):
        from src.data_module.dataset.hypersim_dataset import HypersimDataset
        assert HypersimDataset is not None

    def test_iiw_class_exists(self):
        from src.data_module.dataset.iiw_dataset import IIWDataset
        assert IIWDataset is not None

    def test_saw_class_exists(self):
        from src.data_module.dataset.saw_dataset import SAWDataset
        assert SAWDataset is not None

    def test_combined_class_exists(self):
        from src.data_module.dataset.combined_dataset import CombinedDataset
        assert CombinedDataset is not None

    def test_base_dataset_class_exists(self):
        from src.data_module.dataset.base_dataset import BaseDataset
        assert BaseDataset is not None

    def test_hypersim_inherits_base(self):
        from src.data_module.dataset.hypersim_dataset import HypersimDataset
        from src.data_module.dataset.base_dataset import BaseDataset
        assert issubclass(HypersimDataset, BaseDataset)

    def test_iiw_inherits_base(self):
        from src.data_module.dataset.iiw_dataset import IIWDataset
        from src.data_module.dataset.base_dataset import BaseDataset
        assert issubclass(IIWDataset, BaseDataset)

    def test_saw_inherits_base(self):
        from src.data_module.dataset.saw_dataset import SAWDataset
        from src.data_module.dataset.base_dataset import BaseDataset
        assert issubclass(SAWDataset, BaseDataset)

    def test_combined_inherits_base(self):
        from src.data_module.dataset.combined_dataset import CombinedDataset
        from src.data_module.dataset.base_dataset import BaseDataset
        assert issubclass(CombinedDataset, BaseDataset)
