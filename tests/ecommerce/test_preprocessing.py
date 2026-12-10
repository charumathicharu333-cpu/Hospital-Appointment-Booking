
import json

import numpy as np
import pandas as pd
import pytest

from src.ecommerce import preprocessing


@pytest.fixture
def sample_data():
    """Create a sample e-commerce dataset."""

    df = pd.DataFrame({
        "product_id": [f"P{i:05d}" for i in range(20)],
        "product_name": [
            "Laptop", "Mouse", "Keyboard", "Monitor"
        ] * 5,
        "category": [
            "Electronics", "Accessories", "Electronics", "Office"
        ] * 5,
        "price": [1000 + i * 100 for i in range(20)],
        "stock": [100 + i for i in range(20)],
        "rating": [3.0, 4.0, 5.0, 2.0] * 5,
        "brand": ["TechOne", "FitZone", "StyleHub", "DailyNeeds"] * 5
    })

    df.loc[0, "rating"] = np.nan
    df.loc[1, "brand"] = np.nan

    return df


def test_valid_dataset(sample_data):
    assert preprocessing.validate_dataset(sample_data, 20) is True


def test_non_dataframe_input_rejected():
    with pytest.raises(TypeError):
        preprocessing.validate_dataset(["invalid"], 1)


def test_empty_dataset_rejected():
    df = pd.DataFrame(columns=preprocessing.REQUIRED_COLUMNS)

    with pytest.raises(ValueError, match="empty"):
        preprocessing.validate_dataset(df, 0)


def test_missing_columns_rejected(sample_data):
    df = sample_data.drop(columns=["price"])

    with pytest.raises(ValueError, match="Missing required columns"):
        preprocessing.validate_dataset(df, 20)


def test_missing_product_id_rejected(sample_data):
    df = sample_data.copy()
    df.loc[0, "product_id"] = None

    with pytest.raises(ValueError, match="Product IDs"):
        preprocessing.validate_dataset(df, 20)


def test_duplicate_product_ids_rejected(sample_data):
    df = sample_data.copy()
    df.loc[1, "product_id"] = df.loc[0, "product_id"]

    with pytest.raises(ValueError, match="Duplicate"):
        preprocessing.validate_dataset(df, 20)


def test_wrong_record_count_rejected(sample_data):
    with pytest.raises(ValueError, match="Expected"):
        preprocessing.validate_dataset(sample_data, 100)


def test_preprocessing_creates_outputs(
    sample_data,
    tmp_path,
    monkeypatch
):
    """Verify the complete preprocessing pipeline."""

    # Use a temporary project directory for this test.
    monkeypatch.setattr(preprocessing, "ROOT", tmp_path)

    config_path = (
        tmp_path / "config" / "ecommerce" /
        "preprocessing_settings.json"
    )

    config_path.parent.mkdir(parents=True)

    monkeypatch.setattr(
        preprocessing,
        "CONFIG_PATH",
        config_path
    )

    input_path = tmp_path / "data" / "ecommerce" / "products.csv"
    input_path.parent.mkdir(parents=True)

    sample_data.to_csv(input_path, index=False)

    settings = {
        "dataset": {
            "target_records": 20,
            "input_file": "data/ecommerce/products.csv",
            "train_file": "data/ecommerce/train.csv",
            "test_file": "data/ecommerce/test.csv",
            "report_file": "reports/ecommerce/preprocessing_report.json"
        },
        "split": {
            "test_size": 0.2,
            "random_seed": 42
        },
        "outliers": {
            "iqr_multiplier": 1.5
        }
    }

    config_path.write_text(
        json.dumps(settings),
        encoding="utf-8"
    )

    # Run the complete pipeline.
    preprocessing.preprocess()

    train_path = tmp_path / "data/ecommerce/train.csv"
    test_path = tmp_path / "data/ecommerce/test.csv"
    report_path = (
        tmp_path / "reports/ecommerce/preprocessing_report.json"
    )

    assert train_path.is_file()
    assert test_path.is_file()
    assert report_path.is_file()

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    assert len(train) == 16
    assert len(test) == 4

    assert train.isna().sum().sum() == 0
    assert test.isna().sum().sum() == 0

    assert list(train.columns) == list(test.columns)

    assert "product_id" in train.columns

    report = json.loads(
        report_path.read_text(encoding="utf-8")
    )

    assert report["input_records"] == 20
    assert report["training_records"] == 16
    assert report["testing_records"] == 4
    assert report["missing_values_after_processing"] == 0
