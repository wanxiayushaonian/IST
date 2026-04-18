"""Dataset registry and factory for intrinsic image decomposition."""

from typing import Dict, Type

from torch.utils.data import Dataset

DATASET_FACTORY: Dict[str, Type[Dataset]] = {}


def register_dataset(name: str):
    """Decorator to register a dataset class in the factory.

    Args:
        name: Unique name for the dataset.

    Returns:
        Decorator function that registers the class.
    """
    def decorator(cls):
        DATASET_FACTORY[name] = cls
        return cls
    return decorator


def DatasetFactory(name: str) -> Type[Dataset]:
    """Retrieve a registered dataset class by name.

    Args:
        name: Dataset name used during registration.

    Returns:
        The registered dataset class.

    Raises:
        ValueError: If the dataset name is not found in the registry.
    """
    dataset = DATASET_FACTORY.get(name, None)
    if dataset is None:
        raise ValueError(
            f"Dataset '{name}' not found. Available: {list(DATASET_FACTORY.keys())}"
        )
    return dataset
