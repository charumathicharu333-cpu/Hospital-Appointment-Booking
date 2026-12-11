
import json

import numpy as np
import pandas as pd
import pytest

from src.ecommerce.visualizations import (
    generate_visualizations,
    validate_data,
)


@pytest.fixture
def sample_data():
    """Create 10,000 valid product records."""
    rng = np.random.default_rng(42)

    return pd.DataFrame({
        "product_id": [
            f"P{i:05d}" for i in range(10000)
        ],
        "price": rng.uniform(100, 5000, 10000),
        "stock": rng.integers(1, 500, 10000),
        "rating": rng.uniform(1, 5, 10000),
    })


@pytest.fixture
def settings():
    return {
        "minimum_records": 10000,
        "numeric_features": [
            "price",
            "stock",
            "rating"
        ],
        "charts": {
            "correlation_heatmap": True,
            "feature_correlation": True,
            "distribution_curves": True,
            "dpi": 50,
            "figure_size": [6, 4]
        }
    }


def test_valid_data(sample_data, settings):
    assert validate_data(sample_data, settings) is True


def test_empty_dataframe_rejected(settings):
    with pytest.raises(ValueError, match="empty"):
        validate_data(pd.DataFrame(), settings)


def test_non_dataframe_rejected(settings):
    with pytest.raises(TypeError):
        validate_data([], settings)


def test_missing_column_rejected(sample_data, settings):
    data = sample_data.drop(columns=["price"])

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_data(data, settings)


def test_insufficient_records_rejected(sample_data, settings):
    data = sample_data.iloc[:100]

    with pytest.raises(ValueError, match="Expected at least"):
        validate_data(data, settings)


def test_missing_values_rejected(sample_data, settings):
    data = sample_data.copy()
    data.loc[0, "rating"] = np.nan

    with pytest.raises(ValueError, match="Invalid or missing"):
        validate_data(data, settings)


def test_infinite_values_rejected(sample_data, settings):
    data = sample_data.copy()
    data.loc[0, "price"] = np.inf

    with pytest.raises(ValueError, match="Infinite values"):
        validate_data(data, settings)


def test_non_numeric_feature_rejected(sample_data, settings):
    data = sample_data.copy()
    data["price"] = data["price"].astype(str)

    with pytest.raises(ValueError, match="must be numeric"):
        validate_data(data, settings)


def test_missing_product_id_rejected(sample_data, settings):
    data = sample_data.copy()
    data.loc[0, "product_id"] = None

    with pytest.raises(ValueError, match="Missing product IDs"):
        validate_data(data, settings)


def test_end_to_end_visualization(tmp_path, sample_data):
    train = sample_data.iloc[:8000]
    test = sample_data.iloc[8000:]

    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"

    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)

    output_dir = tmp_path / "charts"
    report_path = tmp_path / "report.json"

    config = {
        "input_files": [
            str(train_path),
            str(test_path)
        ],
        "output_directory": str(output_dir),
        "report_file": str(report_path),
        "minimum_records": 10000,
        "expected_records": 10000,
        "numeric_features": [
            "price",
            "stock",
            "rating"
        ],
        "charts": {
            "correlation_heatmap": True,
            "feature_correlation": True,
            "distribution_curves": True,
            "dpi": 50,
            "figure_size": [6, 4]
        },
        "performance": {
            "measure_execution_time": True
        }
    }

    config_path = tmp_path / "settings.json"

    config_path.write_text(
        json.dumps(config),
        encoding="utf-8"
    )

    report = generate_visualizations(config_path)

    assert report["records_processed"] == 10000
    assert report["charts_generated"] == 5
    assert report["validation_status"] == "passed"

    assert report_path.exists()

    for chart in report["chart_files"]:
        assert (output_dir / chart.split("/")[-1]).exists()
