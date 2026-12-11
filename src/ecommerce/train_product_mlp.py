
"""Train and evaluate the e-commerce product category MLP."""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.ecommerce.product_mlp import ProductCategoryMLP
from src.ecommerce.product_preprocessing import ProductPreprocessor


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config/ecommerce/product_mlp_settings.json"


def main():
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = json.load(file)

    seed = config["project"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    dataset_path = ROOT / config["dataset"]["path"]
    report_path = ROOT / config["output"]["report_path"]
    model_path = ROOT / config["output"]["model_path"]

    report_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("DAY 16 - E-COMMERCE PRODUCT CATEGORY CLASSIFICATION")
    print("=" * 65)

    frame = pd.read_csv(dataset_path)
    print(f"\nDataset shape: {frame.shape}")

    preprocessor = ProductPreprocessor(
        test_size=config["dataset"]["test_size"],
        random_state=seed,
    )
    data = preprocessor.fit_transform(frame)

    print(f"Training samples: {len(data.X_train)}")
    print(f"Testing samples: {len(data.X_test)}")
    print(f"Input features: {data.input_size}")
    print(f"Categories: {data.class_names}")

    train_dataset = TensorDataset(
        torch.tensor(data.X_train, dtype=torch.float32),
        torch.tensor(data.y_train, dtype=torch.long),
    )

    test_dataset = TensorDataset(
        torch.tensor(data.X_test, dtype=torch.float32),
        torch.tensor(data.y_test, dtype=torch.long),
    )

    training = config["training"]
    batch_size = training["batch_size"]

    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    model_settings = config["model"]

    model = ProductCategoryMLP(
        input_size=data.input_size,
        num_classes=len(data.class_names),
        hidden_sizes=tuple(model_settings["hidden_sizes"]),
        dropout=model_settings["dropout"],
    )

    device = torch.device(
        "cuda" if (
            training["device"] == "cuda"
            and torch.cuda.is_available()
        ) else "cpu"
    )
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training["learning_rate"],
    )

    history = []

    print(f"\nTraining device: {device}")
    print(f"Epochs: {training['epochs']}")
    print("\nTraining started...\n")

    for epoch in range(training["epochs"]):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        epoch_loss = total_loss / total
        epoch_accuracy = correct / total

        history.append({
            "epoch": epoch + 1,
            "loss": round(epoch_loss, 6),
            "accuracy": round(epoch_accuracy, 6),
        })

        print(
            f"Epoch [{epoch + 1:02d}/{training['epochs']}] "
            f"Loss: {epoch_loss:.4f} "
            f"Accuracy: {epoch_accuracy:.4f}"
        )

    model.eval()
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for features, labels in test_loader:
            features = features.to(device)
            outputs = model(features)
            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().numpy().tolist()
            )
            all_labels.extend(labels.numpy().tolist())

    test_accuracy = accuracy_score(
        all_labels, all_predictions
    )

    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(data.class_names))),
        target_names=data.class_names,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(len(data.class_names))),
    )

    checkpoint = {
        "model_state_dict": model.cpu().state_dict(),
        "input_size": data.input_size,
        "num_classes": len(data.class_names),
        "class_names": data.class_names,
        "hidden_sizes": model_settings["hidden_sizes"],
        "dropout": model_settings["dropout"],
    }

    torch.save(checkpoint, model_path)

    report_data = {
        "project": config["project"]["name"],
        "dataset": str(config["dataset"]["path"]),
        "total_samples": len(frame),
        "training_samples": len(data.X_train),
        "testing_samples": len(data.X_test),
        "input_features": data.input_size,
        "categories": data.class_names,
        "test_accuracy": round(float(test_accuracy), 6),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "training_history": history,
        "model_path": str(model_path.relative_to(ROOT)),
    }

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report_data, file, indent=4)

    print("\n" + "=" * 65)
    print("FINAL TEST RESULTS")
    print("=" * 65)
    print(f"Test accuracy: {test_accuracy:.4f}")
    print("\nClassification report:")
    print(classification_report(
        all_labels,
        all_predictions,
        target_names=data.class_names,
        zero_division=0,
    ))
    print("Confusion matrix:")
    print(matrix)
    print(f"\nModel saved: {model_path}")
    print(f"Report saved: {report_path}")


if __name__ == "__main__":
    main()