
"""MNIST dataset loading and preprocessing."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_mnist_loaders(
    data_dir="data/mnist",
    batch_size=64,
    download=True,
):
    """Download MNIST and return training and testing DataLoaders."""

    if not isinstance(batch_size, int) or isinstance(batch_size, bool):
        raise TypeError("Batch size must be an integer.")

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    train_dataset = datasets.MNIST(
        root=str(data_path),
        train=True,
        download=download,
        transform=transform,
    )

    test_dataset = datasets.MNIST(
        root=str(data_path),
        train=False,
        download=download,
        transform=transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    return train_loader, test_loader
