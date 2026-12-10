
"""Evaluate the trained MNIST MLP on unseen test data."""

import json
from pathlib import Path

import torch
from src.mlp.dataset import get_mnist_loaders
from src.mlp.model import MNISTMLP


ROOT = Path(__file__).resolve().parents[2]


def calculate_metrics(confusion):
    """Calculate macro precision, recall and F1-score."""

    precision_values = []
    recall_values = []
    f1_values = []

    for digit in range(10):
        tp = confusion[digit][digit]
        fp = sum(confusion[row][digit] for row in range(10)) - tp
        fn = sum(confusion[digit]) - tp

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)

    return {
        "macro_precision": sum(precision_values) / 10,
        "macro_recall": sum(recall_values) / 10,
        "macro_f1": sum(f1_values) / 10,
    }


def evaluate():
    """Load saved model and evaluate test performance."""

    model_path = ROOT / "models" / "mnist_mlp.pth"

    if not model_path.is_file():
        raise FileNotFoundError("Trained model not found. Train first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True,
    )

    model = MNISTMLP(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    _, test_loader = get_mnist_loaders(
        data_dir=ROOT / "data" / "mnist",
        batch_size=64,
        download=False,
    )

    confusion = [[0] * 10 for _ in range(10)]
    correct = 0
    total = 0

    with torch.inference_mode():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            for actual, predicted in zip(
                labels.cpu().tolist(),
                predictions.cpu().tolist(),
            ):
                confusion[actual][predicted] += 1

    if total == 0:
        raise RuntimeError("Test dataset is empty.")

    accuracy = correct / total
    metrics = calculate_metrics(confusion)

    results = {
        "test_samples": total,
        "correct_predictions": correct,
        "incorrect_predictions": total - correct,
        "accuracy": accuracy,
        **metrics,
        "confusion_matrix": confusion,
    }

    report_path = ROOT / "reports" / "day12_evaluation.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\n========== MNIST EVALUATION ==========")
    print(f"Test samples: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Incorrect predictions: {total - correct}")
    print(f"Test accuracy: {accuracy * 100:.2f}%")
    print(f"Macro precision: {metrics['macro_precision'] * 100:.2f}%")
    print(f"Macro recall: {metrics['macro_recall'] * 100:.2f}%")
    print(f"Macro F1-score: {metrics['macro_f1'] * 100:.2f}%")
    print("\nEvaluation report saved:", report_path)


if __name__ == "__main__":
    evaluate()
