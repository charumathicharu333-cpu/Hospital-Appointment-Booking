
"""PyTorch MLP training and evaluation for Day 16."""

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class EcommerceMLP(nn.Module):
    """Lightweight multilayer perceptron for MNIST classification."""

    def __init__(
        self,
        input_size=784,
        hidden_sizes=(128, 64),
        output_size=10,
        dropout=0.2
    ):
        super().__init__()

        if input_size != 784:
            raise ValueError("MNIST input_size must be 784.")

        if output_size != 10:
            raise ValueError("MNIST output_size must be 10.")

        if (
            not isinstance(hidden_sizes, (list, tuple))
            or not hidden_sizes
            or any(
                not isinstance(size, int)
                or isinstance(size, bool)
                or size <= 0
                for size in hidden_sizes
            )
        ):
            raise ValueError("Hidden sizes must be positive integers.")

        if (
            not isinstance(dropout, (int, float))
            or isinstance(dropout, bool)
            or not 0 <= dropout < 1
        ):
            raise ValueError("Dropout must be between 0 and 1.")

        layers = []
        previous_size = input_size

        for size in hidden_sizes:
            layers.extend([
                nn.Linear(previous_size, size),
                nn.ReLU(),
                nn.Dropout(float(dropout))
            ])
            previous_size = size

        layers.append(nn.Linear(previous_size, output_size))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs):
        if inputs.ndim != 2 or inputs.shape[1] != 784:
            raise ValueError("Input must have shape (batch_size, 784).")

        return self.network(inputs)


def set_seed(seed):
    """Set random seeds for reproducibility."""

    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("Seed must be a non-negative integer.")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_model(model, train_loader, optimizer, criterion, device, epochs):
    """Train the MLP and return history and training duration."""

    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs <= 0:
        raise ValueError("Epochs must be a positive integer.")

    if len(train_loader.dataset) == 0:
        raise ValueError("Training dataset cannot be empty.")

    model.to(device)
    history = []

    start_time = time.perf_counter()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device).view(images.size(0), -1)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        if total == 0:
            raise RuntimeError("No training records were processed.")

        history.append({
            "epoch": epoch + 1,
            "loss": total_loss / total,
            "accuracy": correct / total
        })

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Loss: {history[-1]['loss']:.4f} | "
            f"Accuracy: {history[-1]['accuracy']:.4f}"
        )

    training_time = time.perf_counter() - start_time

    return history, training_time


def evaluate_model(model, test_loader, criterion, device):
    """Evaluate accuracy, loss and confusion matrix."""

    if len(test_loader.dataset) == 0:
        raise ValueError("Test dataset cannot be empty.")

    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    confusion = torch.zeros(10, 10, dtype=torch.int64)

    start_time = time.perf_counter()

    with torch.inference_mode():
        for images, labels in test_loader:
            images = images.to(device).view(images.size(0), -1)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)

            total_loss += loss.item() * labels.size(0)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            indices = labels * 10 + predictions
            confusion += torch.bincount(
                indices.cpu(),
                minlength=100
            ).reshape(10, 10)

    evaluation_time = time.perf_counter() - start_time

    if total == 0:
        raise RuntimeError("No test records were processed.")

    return {
        "test_loss": total_loss / total,
        "accuracy": correct / total,
        "correct_predictions": correct,
        "total_records": total,
        "confusion_matrix": confusion.tolist(),
        "evaluation_time_seconds": evaluation_time,
        "records_per_second": total / evaluation_time
        if evaluation_time > 0 else None
    }


def save_report(report, report_path):
    """Save training and evaluation metrics as JSON."""

    path = Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_name(path.name + ".tmp")

    try:
        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=4, allow_nan=False)

        temporary_path.replace(path)

    except (OSError, TypeError, ValueError):
        temporary_path.unlink(missing_ok=True)
        raise
