"""Abstract base class for intrinsic image decomposition datasets."""

from abc import ABC, abstractmethod
from typing import Dict

import torch
from torch import Tensor
from torch.utils.data import Dataset


class BaseDataset(Dataset, ABC):
    """Abstract base class for intrinsic image decomposition datasets.

    All dataset implementations should inherit from this class and
    implement the __getitem__ and __len__ methods.
    """

    @abstractmethod
    def __getitem__(self, idx: int) -> Dict[str, Tensor]:
        """Return a sample dictionary at the given index.

        Args:
            idx: Sample index.

        Returns:
            Dictionary mapping component names to tensors (e.g., 'image',
            'shading', 'reflectance', 'brightness').
        """
        ...

    @abstractmethod
    def __len__(self) -> int:
        """Return the total number of samples in the dataset."""
        ...
