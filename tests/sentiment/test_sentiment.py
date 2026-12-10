
import pandas as pd
import pytest

from src.sentiment.predict import predict_sentiment
from src.sentiment.train import load_dataset, load_settings, safe_project_path


class DummyModel:
    """A lightweight model for testing prediction input validation."""

    def predict(self, texts):
        return ["Positive"]


@pytest.fixture
def settings():
    return {
        "dataset_path": "data/sentiment/appointment_feedback.csv",
        "model_path": "models/appointment_sentiment_svm.pkl",
        "test_size": 0.25,
        "random_state": 42,
        "max_features": 1000,
        "ngram_range": [1, 2],
        "max_text_length": 2000,
        "allowed_labels": ["Positive", "Negative", "Neutral"],
    }


def test_configuration_loads():
    config = load_settings()

    assert config["allowed_labels"] == [
        "Positive",
        "Negative",
        "Neutral",
    ]


def test_valid_prediction(settings):
    result = predict_sentiment(
        "The doctor was helpful.",
        DummyModel(),
        settings,
    )

    assert result == "Positive"


def test_empty_feedback_rejected(settings):
    with pytest.raises(ValueError, match="cannot be empty"):
        predict_sentiment("", DummyModel(), settings)


def test_whitespace_feedback_rejected(settings):
    with pytest.raises(ValueError, match="cannot be empty"):
        predict_sentiment("   ", DummyModel(), settings)


def test_non_text_feedback_rejected(settings):
    with pytest.raises(ValueError, match="must be text"):
        predict_sentiment(123, DummyModel(), settings)


def test_oversized_feedback_rejected(settings):
    long_text = "a" * 2001

    with pytest.raises(ValueError, match="too long"):
        predict_sentiment(long_text, DummyModel(), settings)


def test_unsupported_prediction_rejected(settings):
    class InvalidModel:
        def predict(self, texts):
            return ["Unknown"]

    with pytest.raises(ValueError, match="Unsupported prediction"):
        predict_sentiment(
            "Appointment feedback",
            InvalidModel(),
            settings,
        )


def test_dataset_loads_successfully(settings, tmp_path, monkeypatch):
    import src.sentiment.train as training

    data_dir = tmp_path / "data" / "sentiment"
    data_dir.mkdir(parents=True)

    dataset = pd.DataFrame({
        "feedback": [
            "Very helpful doctor",
            "Excellent hospital service",
            "Terrible waiting time",
            "Rude hospital staff",
            "Appointment scheduled Monday",
            "Consultation next week",
        ],
        "sentiment": [
            "Positive",
            "Positive",
            "Negative",
            "Negative",
            "Neutral",
            "Neutral",
        ],
    })

    dataset.to_csv(
        data_dir / "appointment_feedback.csv",
        index=False,
    )

    monkeypatch.setattr(training, "ROOT_DIR", tmp_path)

    df = load_dataset(settings)

    assert len(df) == 6

    assert set(df["sentiment"]) == {
        "Positive",
        "Negative",
        "Neutral",
    }


def test_missing_dataset_rejected(settings, tmp_path, monkeypatch):
    import src.sentiment.train as training

    monkeypatch.setattr(training, "ROOT_DIR", tmp_path)

    with pytest.raises(FileNotFoundError):
        load_dataset(settings)


def test_invalid_dataset_label_rejected(settings, tmp_path, monkeypatch):
    import src.sentiment.train as training

    data_dir = tmp_path / "data" / "sentiment"
    data_dir.mkdir(parents=True)

    dataset = pd.DataFrame({
        "feedback": [
            "Helpful service",
            "Bad service",
            "Scheduled Monday",
        ],
        "sentiment": [
            "Positive",
            "Negative",
            "Unknown",
        ],
    })

    dataset.to_csv(
        data_dir / "appointment_feedback.csv",
        index=False,
    )

    monkeypatch.setattr(training, "ROOT_DIR", tmp_path)

    with pytest.raises(ValueError, match="unsupported"):
        load_dataset(settings)


def test_blank_dataset_feedback_rejected(settings, tmp_path, monkeypatch):
    import src.sentiment.train as training

    data_dir = tmp_path / "data" / "sentiment"
    data_dir.mkdir(parents=True)

    dataset = pd.DataFrame({
        "feedback": [
            "Helpful service",
            "   ",
            "Scheduled Monday",
        ],
        "sentiment": [
            "Positive",
            "Negative",
            "Neutral",
        ],
    })

    dataset.to_csv(
        data_dir / "appointment_feedback.csv",
        index=False,
    )

    monkeypatch.setattr(training, "ROOT_DIR", tmp_path)

    with pytest.raises(ValueError, match="Blank feedback"):
        load_dataset(settings)


def test_path_traversal_rejected(tmp_path, monkeypatch):
    import src.sentiment.train as training

    monkeypatch.setattr(training, "ROOT_DIR", tmp_path)

    with pytest.raises(ValueError, match="inside the project"):
        safe_project_path("../outside.txt")
