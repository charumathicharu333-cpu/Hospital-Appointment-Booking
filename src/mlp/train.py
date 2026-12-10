
"""Train the MNIST multilayer perceptron."""

import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn

from src.mlp.dataset import get_mnist_loaders
from src.mlp.model import MNISTMLP


ROOT = Path(__file__).resolve().parents[2]


def load_settings():
    """Load model and training settings from JSON."""

    settings_path = ROOT / "config" / "mlp_settings.json"

    if not settings_path.is_file():
        raise FileNotFoundError(f"Settings not found: {settings_path}")

    with settings_path.open("r", encoding="utf-8") as file:
        settings = json.load(file)

    model_config = settings["model"]
    training_config = settings["training"]
    dataset_config = settings["dataset"]

    epochs = training_config["epochs"]
    learning_rate = training_config["learning_rate"]
    batch_size = training_config["batch_size"]

    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs <= 0:
        raise ValueError("Epochs must be a positive integer.")

    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError("Batch size must be a positive integer.")

    if not isinstance(learning_rate, (int, float)) or isinstance(learning_rate, bool) or learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")

    return model_config, training_config, dataset_config


def train():
    """Train and save the MNIST MLP model."""

    model_config, training_config, dataset_config = load_settings()

    seed = training_config["random_seed"]
    random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training device:", device)

    train_loader, _ = get_mnist_loaders(
        data_dir=ROOT / "data" / "mnist",
        batch_size=training_config["batch_size"],
        download=dataset_config["download"],
    )

    model = MNISTMLP(**model_config).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training_config["learning_rate"],
    )

    epochs = training_config["epochs"]
    history = []

    start_time = time.perf_counter()

    for epoch in range(epochs):
        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        epoch_start = time.perf_counter()

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        average_loss = total_loss / total
        accuracy = 100.0 * correct / total
        epoch_time = time.perf_counter() - epoch_start

        history.append({
            "epoch": epoch + 1,
            "loss": round(average_loss, 5),
            "accuracy": round(accuracy, 2),
            "time_seconds": round(epoch_time, 2),
        })

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Loss: {average_loss:.4f} "
            f"Accuracy: {accuracy:.2f}% "
            f"Time: {epoch_time:.2f}s"
        )

    total_time = time.perf_counter() - start_time

    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / "mnist_mlp.pth"

    torch.save({
        "model_state_dict": model.state_dict(),
        "model_config": model_config,
        "training_config": training_config,
    }, model_path)

    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    history_path = reports_dir / "day12_training_history.json"

    with history_path.open("w", encoding="utf-8") as file:
        json.dump({
            "history": history,
            "total_training_time_seconds": round(total_time, 2),
            "device": str(device),
        }, file, indent=4)

    print("\nTraining completed successfully!")
    print(f"Model saved: {model_path}")
    print(f"History saved: {history_path}")
    print(f"Total training time: {total_time:.2f} seconds")


if __name__ == "__main__":
    train()
