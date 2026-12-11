
"""PyTorch MLP for e-commerce product category classification."""

import torch
from torch import nn


class ProductCategoryMLP(nn.Module):
    """Classify e-commerce products into eight categories."""

    def __init__(
        self,
        input_size: int,
        num_classes: int = 8,
        hidden_sizes: tuple = (64, 32),
        dropout: float = 0.2,
    ):
        super().__init__()

        if input_size <= 0:
            raise ValueError("input_size must be positive.")
        if num_classes <= 1:
            raise ValueError("num_classes must be greater than 1.")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be between 0 and 1.")

        layers = []
        previous_size = input_size

        for hidden_size in hidden_sizes:
            if hidden_size <= 0:
                raise ValueError("Hidden sizes must be positive.")

            layers.extend([
                nn.Linear(previous_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            previous_size = hidden_size

        layers.append(nn.Linear(previous_size, num_classes))

        self.network = nn.Sequential(*layers)
        self.input_size = input_size
        self.num_classes = num_classes

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2:
            raise ValueError("Input must be a 2D tensor.")

        if features.shape[1] != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} features, "
                f"received {features.shape[1]}."
            )

        return self.network(features)
