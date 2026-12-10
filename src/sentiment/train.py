
"""Train and evaluate the hospital appointment sentiment classifier."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_FILE = ROOT_DIR / "config" / "sentiment_settings.json"


def safe_project_path(relative_path):
    """Allow file paths only inside the project directory."""
    path = (ROOT_DIR / relative_path).resolve()

    if not path.is_relative_to(ROOT_DIR):
        raise ValueError("Configured path must remain inside the project.")

    return path


def load_settings():
    """Read and validate model settings."""
    with CONFIG_FILE.open("r", encoding="utf-8") as file:
        settings = json.load(file)

    required = {
        "dataset_path",
        "model_path",
        "test_size",
        "random_state",
        "max_features",
        "ngram_range",
        "max_text_length",
        "allowed_labels",
    }

    if not isinstance(settings, dict) or not required.issubset(settings):
        raise ValueError("Configuration is missing required settings.")

    test_size = settings["test_size"]
    if (
        isinstance(test_size, bool)
        or not isinstance(test_size, (int, float))
        or not 0 < test_size < 1
    ):
        raise ValueError("test_size must be between 0 and 1.")

    for key in ("random_state", "max_features", "max_text_length"):
        if type(settings[key]) is not int or settings[key] <= 0:
            raise ValueError(f"{key} must be a positive integer.")

    ngram = settings["ngram_range"]
    if (
        not isinstance(ngram, list)
        or len(ngram) != 2
        or any(type(value) is not int or value < 1 for value in ngram)
        or ngram[0] > ngram[1]
    ):
        raise ValueError("Invalid ngram_range configuration.")

    labels = settings["allowed_labels"]
    if (
        not isinstance(labels, list)
        or len(labels) < 2
        or any(not isinstance(label, str) or not label for label in labels)
        or len(set(labels)) != len(labels)
    ):
        raise ValueError("Invalid allowed_labels configuration.")

    safe_project_path(settings["dataset_path"])
    safe_project_path(settings["model_path"])

    return settings


def load_dataset(settings):
    """Load and validate fictional feedback records."""
    dataset_path = safe_project_path(settings["dataset_path"])

    if not dataset_path.is_file():
        raise FileNotFoundError("Sentiment dataset was not found.")

    df = pd.read_csv(dataset_path)

    required_columns = {"feedback", "sentiment"}
    if not required_columns.issubset(df.columns):
        raise ValueError("Dataset must contain feedback and sentiment columns.")

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    df = df[["feedback", "sentiment"]].copy()

    if df.isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    if not df["feedback"].map(lambda value: isinstance(value, str)).all():
        raise ValueError("Feedback must contain text.")

    if not df["sentiment"].map(lambda value: isinstance(value, str)).all():
        raise ValueError("Sentiment labels must be text.")

    df["feedback"] = df["feedback"].str.strip()
    df["sentiment"] = df["sentiment"].str.strip()

    if (df["feedback"] == "").any():
        raise ValueError("Blank feedback is not allowed.")

    max_length = settings["max_text_length"]
    if (df["feedback"].str.len() > max_length).any():
        raise ValueError("Feedback exceeds the maximum text length.")

    allowed_labels = set(settings["allowed_labels"])
    actual_labels = set(df["sentiment"].unique())

    if not actual_labels.issubset(allowed_labels):
        raise ValueError("Dataset contains unsupported sentiment labels.")

    if actual_labels != allowed_labels:
        raise ValueError("Dataset must contain every configured sentiment class.")

    counts = df["sentiment"].value_counts()
    if (counts < 2).any():
        raise ValueError("Each sentiment class needs at least two examples.")

    return df


def train_and_evaluate():
    """Train, evaluate, and save the sentiment model."""
    settings = load_settings()
    df = load_dataset(settings)

    X_train, X_test, y_train, y_test = train_test_split(
        df["feedback"],
        df["sentiment"],
        test_size=settings["test_size"],
        random_state=settings["random_state"],
        stratify=df["sentiment"],
    )

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                max_features=settings["max_features"],
                ngram_range=tuple(settings["ngram_range"]),
            ),
        ),
        ("svm", LinearSVC(random_state=settings["random_state"])),
    ])

    print("\nTraining the TF-IDF + Linear SVM model...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\n" + "=" * 55)
    print("HOSPITAL APPOINTMENT SENTIMENT CLASSIFICATION")
    print("=" * 55)
    print(f"Total records : {len(df)}")
    print(f"Training rows : {len(X_train)}")
    print(f"Testing rows  : {len(X_test)}")
    print(f"Accuracy      : {accuracy:.4f} ({accuracy * 100:.2f}%)")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=settings["allowed_labels"],
            zero_division=0,
        )
    )

    print("Confusion Matrix:")
    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=settings["allowed_labels"],
        )
    )

    model_path = safe_project_path(settings["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    print("\nModel saved successfully:", model_path.relative_to(ROOT_DIR))
    print("\nNote: Results use a small synthetic dataset.")
    print("This model is for educational demonstration only.")

    return model, accuracy


if __name__ == "__main__":
    try:
        train_and_evaluate()
    except (ValueError, FileNotFoundError, OSError, json.JSONDecodeError) as error:
        print(f"\nERROR: {error}")
        raise SystemExit(1)
