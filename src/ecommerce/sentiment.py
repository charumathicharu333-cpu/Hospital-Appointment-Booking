
"""E-commerce product review sentiment classification using Linear SVM."""

import json
import time
from pathlib import Path

import joblib
import pandas as pd
from pandas.errors import EmptyDataError

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config/ecommerce/sentiment_settings.json"

EXPECTED_LABELS = {"positive", "negative", "neutral"}

REQUIRED_COLUMNS = {
    "review_id",
    "review_text",
    "sentiment"
}


def safe_path(relative_path):
    """Resolve paths without allowing project-directory traversal."""

    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ValueError("Configured path must be a non-empty string.")

    path = (ROOT / relative_path).resolve()

    if not path.is_relative_to(ROOT):
        raise ValueError(
            "Configured path must remain inside project root."
        )

    return path


def load_configuration():
    """Load and validate JSON configuration."""

    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {CONFIG_PATH}"
        )

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = json.load(file)

    required_sections = {
        "dataset",
        "preprocessing",
        "model",
        "training",
        "paths"
    }

    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON object.")

    if not required_sections.issubset(config):
        raise ValueError("Missing configuration sections.")

    return config


def load_dataset(input_path):
    """Load and validate product review data."""

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {input_path}"
        )

    try:
        dataframe = pd.read_csv(input_path)
    except EmptyDataError as exc:
        raise ValueError("Dataset is empty.") from exc

    if dataframe.empty:
        raise ValueError("Dataset is empty.")

    if not REQUIRED_COLUMNS.issubset(dataframe.columns):
        raise ValueError(
            "Dataset is missing required columns."
        )

    if dataframe[list(REQUIRED_COLUMNS)].isnull().any().any():
        raise ValueError(
            "Dataset contains missing required values."
        )

    if dataframe["review_id"].duplicated().any():
        raise ValueError("Duplicate review IDs detected.")

    dataframe["review_text"] = (
        dataframe["review_text"].astype(str).str.strip()
    )

    dataframe["sentiment"] = (
        dataframe["sentiment"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    if dataframe["review_text"].eq("").any():
        raise ValueError("Empty review text detected.")

    if not set(dataframe["sentiment"].unique()).issubset(
        EXPECTED_LABELS
    ):
        raise ValueError(
            "Dataset contains unsupported sentiment labels."
        )

    if set(dataframe["sentiment"].unique()) != EXPECTED_LABELS:
        raise ValueError(
            "All three sentiment classes are required."
        )

    if (dataframe["sentiment"].value_counts() < 2).any():
        raise ValueError(
            "Each sentiment class needs at least two records."
        )

    return dataframe


def train_sentiment_model():
    """Train, evaluate and save the Linear SVM pipeline."""

    start_time = time.perf_counter()

    config = load_configuration()

    dataset_settings = config["dataset"]
    preprocessing = config["preprocessing"]
    model_settings = config["model"]
    training = config["training"]
    paths = config["paths"]

    input_path = safe_path(paths["input"])
    model_path = safe_path(paths["model"])
    report_path = safe_path(paths["report"])

    dataframe = load_dataset(input_path)

    expected_records = int(
        dataset_settings["target_records"]
    )

    if len(dataframe) != expected_records:
        raise ValueError(
            f"Expected {expected_records} records, "
            f"got {len(dataframe)}."
        )

    test_size = float(training["test_size"])

    if not 0 < test_size < 1:
        raise ValueError(
            "test_size must be between 0 and 1."
        )

    ngram_range = tuple(preprocessing["ngram_range"])

    if (
        len(ngram_range) != 2
        or ngram_range[0] < 1
        or ngram_range[1] < ngram_range[0]
    ):
        raise ValueError(
            "Invalid ngram_range configuration."
        )

    if int(preprocessing["max_features"]) < 1:
        raise ValueError(
            "max_features must be positive."
        )

    if int(preprocessing["min_df"]) < 1:
        raise ValueError(
            "min_df must be positive."
        )

    if float(model_settings["C"]) <= 0:
        raise ValueError(
            "SVM C must be positive."
        )

    if int(model_settings["max_iter"]) < 1:
        raise ValueError(
            "max_iter must be positive."
        )

    X = dataframe["review_text"]
    y = dataframe["sentiment"]

    stratify_labels = y if training["stratify"] else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=int(model_settings["random_state"]),
        stratify=stratify_labels
    )

    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=bool(preprocessing["lowercase"]),
                stop_words=preprocessing["remove_stop_words"],
                max_features=int(preprocessing["max_features"]),
                ngram_range=ngram_range,
                min_df=int(preprocessing["min_df"])
            )
        ),
        (
            "classifier",
            LinearSVC(
                C=float(model_settings["C"]),
                max_iter=int(model_settings["max_iter"]),
                random_state=int(model_settings["random_state"])
            )
        )
    ])

    training_start = time.perf_counter()

    pipeline.fit(X_train, y_train)

    training_time = time.perf_counter() - training_start

    evaluation_start = time.perf_counter()

    predictions = pipeline.predict(X_test)

    evaluation_time = time.perf_counter() - evaluation_start

    accuracy = accuracy_score(y_test, predictions)

    labels = ["negative", "neutral", "positive"]

    metrics = classification_report(
        y_test,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    # Save trained model.
    model_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(pipeline, model_path)

    total_time = time.perf_counter() - start_time

    class_distribution = {
        str(label): int(count)
        for label, count in (
            dataframe["sentiment"].value_counts().items()
        )
    }

    report = {
        "project": "E-commerce Sentiment Classification",
        "algorithm": "TF-IDF + LinearSVC",
        "dataset_records": len(dataframe),
        "training_records": len(X_train),
        "testing_records": len(X_test),
        "class_distribution": class_distribution,
        "accuracy": round(float(accuracy), 6),
        "metrics": metrics,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": labels,
        "timings_seconds": {
            "training": round(training_time, 6),
            "evaluation": round(evaluation_time, 6),
            "total_execution": round(total_time, 6)
        },
        "model_path": str(
            model_path.relative_to(ROOT)
        )
    }

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 55)
    print(" E-COMMERCE SENTIMENT CLASSIFICATION RESULTS")
    print("=" * 55)

    print("Algorithm          : TF-IDF + LinearSVC")
    print(f"Dataset records    : {len(dataframe)}")
    print(f"Training records   : {len(X_train)}")
    print(f"Testing records    : {len(X_test)}")
    print(f"Accuracy           : {accuracy:.4f}")
    print(f"Training time      : {training_time:.6f} seconds")
    print(f"Evaluation time    : {evaluation_time:.6f} seconds")
    print(f"Total execution    : {total_time:.6f} seconds")

    print("\nClassification report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=labels,
            zero_division=0
        )
    )

    print("Confusion matrix:")
    print(matrix)

    print(f"\nModel saved: {model_path}")
    print(f"Report saved: {report_path}")

    return report


def predict_sentiment(review):
    """Predict sentiment for a new product review."""

    if not isinstance(review, str) or not review.strip():
        raise ValueError(
            "Review must be a non-empty string."
        )

    config = load_configuration()

    model_path = safe_path(
        config["paths"]["model"]
    )

    if not model_path.is_file():
        raise FileNotFoundError(
            "Train the model before making predictions."
        )

    model = joblib.load(model_path)

    return str(
        model.predict([review.strip()])[0]
    )


if __name__ == "__main__":
    train_sentiment_model()
