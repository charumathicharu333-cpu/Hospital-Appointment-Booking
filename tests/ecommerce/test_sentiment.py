
"""Tests for e-commerce sentiment classification."""

import pandas as pd
import pytest

from src.ecommerce.sentiment import (
    EXPECTED_LABELS,
    load_configuration,
    load_dataset,
    predict_sentiment,
    safe_path
)


def test_configuration_loads():
    config = load_configuration()

    assert config["dataset"]["target_records"] == 15000
    assert config["model"]["algorithm"] == "LinearSVC"


def test_dataset_has_15000_records():
    config = load_configuration()
    dataframe = load_dataset(
        safe_path(config["paths"]["input"])
    )

    assert len(dataframe) == 15000
    assert set(dataframe["sentiment"].unique()) == EXPECTED_LABELS


def test_dataset_has_no_missing_values():
    config = load_configuration()
    dataframe = load_dataset(
        safe_path(config["paths"]["input"])
    )

    assert not dataframe.isnull().any().any()


def test_dataset_has_unique_ids():
    config = load_configuration()
    dataframe = load_dataset(
        safe_path(config["paths"]["input"])
    )

    assert dataframe["review_id"].is_unique


def test_dataset_has_three_sentiments():
    config = load_configuration()
    dataframe = load_dataset(
        safe_path(config["paths"]["input"])
    )

    counts = dataframe["sentiment"].value_counts()

    assert counts["positive"] == 6000
    assert counts["negative"] == 5250
    assert counts["neutral"] == 3750


def test_empty_dataset_raises_error(tmp_path):
    file_path = tmp_path / "empty.csv"
    pd.DataFrame().to_csv(file_path, index=False)

    with pytest.raises(ValueError, match="empty"):
        load_dataset(file_path)


def test_missing_columns_raise_error(tmp_path):
    file_path = tmp_path / "invalid.csv"

    pd.DataFrame({
        "review_id": ["R001"],
        "review_text": ["Good product"]
    }).to_csv(file_path, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        load_dataset(file_path)


def test_duplicate_ids_raise_error(tmp_path):
    file_path = tmp_path / "duplicates.csv"

    pd.DataFrame({
        "review_id": ["R001", "R001"],
        "review_text": ["Good product", "Bad product"],
        "sentiment": ["positive", "negative"]
    }).to_csv(file_path, index=False)

    with pytest.raises(ValueError, match="Duplicate"):
        load_dataset(file_path)


def test_missing_values_raise_error(tmp_path):
    file_path = tmp_path / "missing.csv"

    pd.DataFrame({
        "review_id": ["R001"],
        "review_text": [None],
        "sentiment": ["positive"]
    }).to_csv(file_path, index=False)

    with pytest.raises(ValueError, match="missing"):
        load_dataset(file_path)


def test_empty_review_raises_error(tmp_path):
    file_path = tmp_path / "blank.csv"

    pd.DataFrame({
        "review_id": ["R001"],
        "review_text": ["   "],
        "sentiment": ["positive"]
    }).to_csv(file_path, index=False)

    with pytest.raises(ValueError, match="Empty review"):
        load_dataset(file_path)


def test_invalid_sentiment_raises_error(tmp_path):
    file_path = tmp_path / "invalid_label.csv"

    pd.DataFrame({
        "review_id": ["R001", "R002"],
        "review_text": ["Good", "Bad"],
        "sentiment": ["positive", "unknown"]
    }).to_csv(file_path, index=False)

    with pytest.raises(ValueError, match="unsupported"):
        load_dataset(file_path)


def test_missing_file_raises_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.csv")


@pytest.mark.parametrize("review", ["", "   ", None, 123])
def test_invalid_prediction_input(review):
    with pytest.raises(ValueError):
        predict_sentiment(review)


def test_path_traversal_is_rejected():
    with pytest.raises(ValueError):
        safe_path("../../outside.txt")


def test_prediction_returns_valid_label():
    result = predict_sentiment(
        "Excellent quality and amazing product"
    )

    assert result in EXPECTED_LABELS
