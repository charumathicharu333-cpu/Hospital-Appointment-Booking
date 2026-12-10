
"""Predict handwritten digits using the trained MLP."""

import argparse
from pathlib import Path

import torch

from src.mlp.dataset import get_mnist_loaders
from src.mlp.model import MNISTMLP


ROOT = Path(__file__).resolve().parents[2]


def predict_digit(image, model_path=None):
    """Predict a digit from a normalized MNIST image tensor."""

    if not isinstance(image, torch.Tensor):
        raise TypeError("Image must be a PyTorch tensor.")

    if tuple(image.shape) not in ((1, 28, 28), (784,)):
        raise ValueError("Expected image shape [1, 28, 28] or [784].")

    if not torch.isfinite(image).all():
        raise ValueError("Image contains invalid numeric values.")

    model_path = Path(model_path or ROOT / "models" / "mnist_mlp.pth")

    if not model_path.is_file():
        raise FileNotFoundError("Trained model not found.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True,
    )

    model = MNISTMLP(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    image = image.reshape(1, 1, 28, 28).to(device)

    with torch.inference_mode():
        output = model(image)
        probabilities = torch.softmax(output, dim=1)
        confidence, prediction = probabilities.max(dim=1)

    return {
        "predicted_digit": prediction.item(),
        "confidence": round(confidence.item() * 100, 2),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Predict a handwritten MNIST digit."
    )
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Index of the test image (0 to 9999).",
    )
    args = parser.parse_args()

    if not 0 <= args.index < 10000:
        parser.error("Index must be between 0 and 9999.")

    _, test_loader = get_mnist_loaders(
        data_dir=ROOT / "data" / "mnist",
        download=False,
    )

    image, actual_label = test_loader.dataset[args.index]
    result = predict_digit(image)

    print("\n========== DIGIT PREDICTION ==========")
    print("Image index:", args.index)
    print("Actual digit:", actual_label)
    print("Predicted digit:", result["predicted_digit"])
    print("Confidence:", str(result["confidence"]) + "%")
    print(
        "Result:",
        "CORRECT" if result["predicted_digit"] == actual_label else "INCORRECT",
    )


if __name__ == "__main__":
    main()
