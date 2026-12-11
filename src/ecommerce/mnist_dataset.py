
"""MNIST dataset loading and validation for Day 16."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def load_mnist_datasets(settings, project_root="."):
    """Load a reproducible MNIST training subset and full test dataset."""

    if not isinstance(settings, dict):
        raise TypeError("Settings must be a dictionary.")

    dataset_config = settings.get("dataset", {})
    training_config = settings.get("training", {})

    train_samples = dataset_config.get("train_samples")
    test_samples = dataset_config.get("test_samples")
    batch_size = training_config.get("batch_size")
    num_workers = training_config.get("num_workers", 0)

    if not isinstance(train_samples, int) or isinstance(train_samples, bool):
        raise ValueError("train_samples must be an integer.")

    if not isinstance(test_samples, int) or isinstance(test_samples, bool):
        raise ValueError("test_samples must be an integer.")

    if train_samples <= 0 or test_samples <= 0:
        raise ValueError("Dataset sample counts must be positive.")

    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    if not isinstance(num_workers, int) or isinstance(num_workers, bool) or num_workers < 0:
        raise ValueError("num_workers must be a non-negative integer.")

    if not isinstance(dataset_config.get("download"), bool):
        raise ValueError("download must be a boolean.")

    mean = dataset_config.get("normalize_mean")
    std = dataset_config.get("normalize_std")

    if (
        not isinstance(mean, (int, float))
        or isinstance(mean, bool)
        or not isinstance(std, (int, float))
        or isinstance(std, bool)
        or std <= 0
    ):
        raise ValueError("Normalization mean and standard deviation are invalid.")

    root = Path(project_root).resolve()
    data_root = (root / dataset_config.get("data_root", "data/mnist")).resolve()

    # Prevent dataset paths from escaping the project directory.
    if not data_root.is_relative_to(root):
        raise ValueError("Dataset path must remain inside the project directory.")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((float(mean),), (float(std),))
    ])

    train_dataset = datasets.MNIST(
        root=str(data_root),
        train=True,
        download=dataset_config["download"],
        transform=transform
    )

    test_dataset = datasets.MNIST(
        root=str(data_root),
        train=False,
        download=dataset_config["download"],
        transform=transform
    )

    if train_samples > len(train_dataset):
        raise ValueError(
            f"Requested {train_samples} training records, "
            f"but only {len(train_dataset)} are available."
        )

    if test_samples > len(test_dataset):
        raise ValueError(
            f"Requested {test_samples} test records, "
            f"but only {len(test_dataset)} are available."
        )

    generator = torch.Generator().manual_seed(
        settings.get("project", {}).get("seed", 42)
    )

    train_indices = torch.randperm(
        len(train_dataset),
        generator=generator
    )[:train_samples].tolist()

    test_indices = list(range(test_samples))

    train_subset = Subset(train_dataset, train_indices)
    test_subset = Subset(test_dataset, test_indices)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator
    )

    test_loader = DataLoader(
        test_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, test_loader
