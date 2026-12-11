
"""End-to-end Day 16 MNIST MLP training pipeline."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from src.ecommerce.mlp import (
    EcommerceMLP,
    evaluate_model,
    save_report,
    set_seed,
    train_model,
)
from src.ecommerce.mnist_dataset import load_mnist_datasets


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_settings(config_path):
    """Load and validate project configuration."""

    path = Path(config_path).resolve()

    if not path.is_relative_to(PROJECT_ROOT):
        raise ValueError("Configuration must be inside the project directory.")

    with path.open("r", encoding="utf-8-sig") as file:
        settings = json.load(file)

    if not isinstance(settings, dict):
        raise ValueError("Configuration must contain a JSON object.")

    for section in ("project", "dataset", "model", "training", "output"):
        if not isinstance(settings.get(section), dict):
            raise ValueError(f"Missing or invalid configuration section: {section}")

    training = settings["training"]
    model = settings["model"]
    dataset = settings["dataset"]

    if training.get("optimizer") != "Adam":
        raise ValueError("Only the Adam optimizer is supported.")

    if training.get("loss") != "CrossEntropyLoss":
        raise ValueError("Only CrossEntropyLoss is supported.")

    epochs = training.get("epochs")
    batch_size = training.get("batch_size")
    learning_rate = training.get("learning_rate")

    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs <= 0:
        raise ValueError("epochs must be a positive integer.")

    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    if (
        not isinstance(learning_rate, (int, float))
        or isinstance(learning_rate, bool)
        or learning_rate <= 0
    ):
        raise ValueError("learning_rate must be positive.")

    if training.get("device") != "cpu":
        raise ValueError("This project configuration requires CPU execution.")

    if model.get("input_size") != 784 or model.get("output_size") != 10:
        raise ValueError("Invalid MNIST model input or output dimensions.")

    if dataset.get("name") != "MNIST":
        raise ValueError("Only the MNIST dataset is supported.")

    seed = settings["project"].get("seed")

    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("project.seed must be a non-negative integer.")

    for key in ("model_path", "report_path"):
        value = settings["output"].get(key)

        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"output.{key} must be a non-empty path.")

        output_path = (PROJECT_ROOT / value).resolve()

        if not output_path.is_relative_to(PROJECT_ROOT):
            raise ValueError(f"output.{key} must remain inside the project.")

    return settings


def save_model(model, model_path):
    """Save model weights atomically."""

    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_name(path.name + ".tmp")

    try:
        with temporary_path.open("wb") as file:
            torch.save(model.state_dict(), file)

        temporary_path.replace(path)

    except OSError:
        temporary_path.unlink(missing_ok=True)
        raise


def run_pipeline(config_path):
    """Run the complete training and evaluation pipeline."""

    pipeline_start = time.perf_counter()

    settings = load_settings(config_path)

    set_seed(settings["project"]["seed"])

    device = torch.device("cpu")

    print("=" * 55)
    print("DAY 16 - E-COMMERCE MNIST MLP")
    print("=" * 55)

    print("Dataset: MNIST")
    print("Device:", device)
    print("Training records:", settings["dataset"]["train_samples"])
    print("Epochs:", settings["training"]["epochs"])

    train_loader, test_loader = load_mnist_datasets(
        settings,
        project_root=PROJECT_ROOT
    )

    model_config = settings["model"]

    model = EcommerceMLP(
        input_size=model_config["input_size"],
        hidden_sizes=model_config["hidden_sizes"],
        output_size=model_config["output_size"],
        dropout=model_config["dropout"]
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=settings["training"]["learning_rate"]
    )

    print("\nStarting training...\n")

    history, training_time = train_model(
        model,
        train_loader,
        optimizer,
        criterion,
        device,
        settings["training"]["epochs"]
    )

    print("\nEvaluating model...\n")

    evaluation = evaluate_model(
        model,
        test_loader,
        criterion,
        device
    )

    output_config = settings["output"]

    model_path = (PROJECT_ROOT / output_config["model_path"]).resolve()
    report_path = (PROJECT_ROOT / output_config["report_path"]).resolve()

    save_model(model, model_path)

    training_records = len(train_loader.dataset)
    test_records = evaluation["total_records"]
    epochs = settings["training"]["epochs"]

    total_training_records = training_records * epochs

    report = {
        "project": "Day 16 - E-commerce MNIST MLP",
        "dataset": "MNIST",
        "training_records": training_records,
        "test_records": test_records,
        "epochs": epochs,
        "batch_size": settings["training"]["batch_size"],
        "model_parameters": sum(
            parameter.numel() for parameter in model.parameters()
        ),
        "architecture": {
            "input": 784,
            "hidden": model_config["hidden_sizes"],
            "output": 10,
            "dropout": model_config["dropout"]
        },
        "epoch_history": history,
        "final_training_loss": history[-1]["loss"],
        "final_training_accuracy": history[-1]["accuracy"],
        "training_time_seconds": training_time,
        "training_records_processed": total_training_records,
        "training_records_per_second": (
            total_training_records / training_time
            if training_time > 0 else None
        ),
        **evaluation,
        "model_path": str(model_path.relative_to(PROJECT_ROOT)),
        "model_size_bytes": model_path.stat().st_size,
        "total_pipeline_time_seconds": time.perf_counter() - pipeline_start
    }

    save_report(report, report_path)

    print("=" * 55)
    print("TRAINING COMPLETED")
    print("=" * 55)
    print(f"Test accuracy: {evaluation['accuracy'] * 100:.2f}%")
    print(f"Training time: {training_time:.2f} seconds")
    print(
        f"Evaluation time: "
        f"{evaluation['evaluation_time_seconds']:.2f} seconds"
    )
    print(
        f"Training throughput: "
        f"{report['training_records_per_second']:.2f} records/second"
    )
    print("Model saved:", model_path)
    print("Report saved:", report_path)
    print("=" * 55)

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Train the Day 16 MNIST MLP model."
    )

    parser.add_argument(
        "--config",
        default="config/ecommerce/mlp_settings.json",
        help="Path to the training configuration."
    )

    args = parser.parse_args()

    try:
        run_pipeline(args.config)
    except (ValueError, TypeError, OSError, RuntimeError) as error:
        parser.exit(1, f"\nERROR: {error}\n")


if __name__ == "__main__":
    main()
