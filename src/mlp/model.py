
"""Lightweight MLP model for MNIST digit classification."""

import torch
import torch.nn as nn


class MNISTMLP(nn.Module):
    """Fully connected neural network for handwritten digit classification."""

    def __init__(
        self,
        input_size=784,
        hidden_size_1=128,
        hidden_size_2=64,
        output_size=10,
        dropout=0.2,
    ):
        super().__init__()

        if min(input_size, hidden_size_1, hidden_size_2, output_size) <= 0:
            raise ValueError("Layer sizes must be positive.")

        if not 0 <= dropout < 1:
            raise ValueError("Dropout must be between 0 and 1.")

        if input_size != 784 or output_size != 10:
            raise ValueError("MNIST requires 784 inputs and 10 outputs.")

        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size_1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size_1, hidden_size_2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size_2, output_size),
        )

    def forward(self, x):
        """Accept flattened or image-shaped MNIST batches."""

        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be a PyTorch tensor.")

        if x.ndim == 4 and tuple(x.shape[1:]) == (1, 28, 28):
            x = torch.flatten(x, start_dim=1)

        elif x.ndim == 2 and x.shape[1] == 784:
            pass

        else:
            raise ValueError(
                "Expected input shape [batch, 784] "
                "or [batch, 1, 28, 28]."
            )

        return self.network(x)
