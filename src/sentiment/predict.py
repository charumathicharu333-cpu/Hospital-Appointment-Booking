
"""Predict sentiment from fictional appointment feedback."""

import json
from pathlib import Path

import joblib


ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_FILE = ROOT_DIR / "config" / "sentiment_settings.json"


def load_model_and_settings():
    with CONFIG_FILE.open("r", encoding="utf-8") as file:
        settings = json.load(file)

    model_path = (ROOT_DIR / settings["model_path"]).resolve()

    if not model_path.is_relative_to(ROOT_DIR):
        raise ValueError("Model path must remain inside the project.")

    if not model_path.is_file():
        raise FileNotFoundError(
            "Model not found. Run: python -m src.sentiment.train"
        )

    model = joblib.load(model_path)
    return model, settings


def predict_sentiment(text, model, settings):
    if not isinstance(text, str):
        raise ValueError("Feedback must be text.")

    text = text.strip()

    if not text:
        raise ValueError("Feedback cannot be empty.")

    if len(text) > settings["max_text_length"]:
        raise ValueError("Feedback is too long.")

    prediction = model.predict([text])[0]

    if prediction not in settings["allowed_labels"]:
        raise ValueError("Unsupported prediction.")

    return prediction


def main():
    model, settings = load_model_and_settings()

    print("=" * 50)
    print("HOSPITAL APPOINTMENT SENTIMENT PREDICTOR")
    print("=" * 50)
    print("Type exit to close.")

    while True:
        feedback = input("\nEnter feedback: ")

        if feedback.strip().lower() == "exit":
            print("Predictor closed.")
            break

        try:
            result = predict_sentiment(feedback, model, settings)
            print("Predicted sentiment:", result)
        except ValueError as error:
            print("Input error:", error)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print("ERROR:", error)
        raise SystemExit(1)
