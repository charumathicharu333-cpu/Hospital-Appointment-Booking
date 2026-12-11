
import numpy as np
import pandas as pd
import pytest

from src.ecommerce import regression


def sample_data(records=200):
    rng = np.random.default_rng(42)

    return pd.DataFrame({
        "product_name": rng.choice(
            ["Laptop Stand", "Python Guide", "Face Cream"], records
        ),
        "category": rng.choice(
            ["Electronics", "Books", "Beauty"], records
        ),
        "stock": rng.integers(0, 1000, records),
        "rating": rng.uniform(1, 5, records),
        "brand": rng.choice(
            ["TechPro", "BookWorld", "SmartLife"], records
        ),
        "price": rng.uniform(49, 99999, records)
    })


@pytest.fixture
def settings():
    return {
        "project_name": "Regression Test",
        "target_column": "price",
        "feature_columns": [
            "product_name", "category", "stock", "rating", "brand"
        ],
        "test_size": 0.2,
        "random_state": 42,
        "minimum_records": 100,
        "maximum_missing_fraction": 0.5,
        "model_file": "models/ecommerce/test_model.joblib",
        "report_file": "reports/ecommerce/test_report.json"
    }


def test_valid_dataset_passes_validation(settings):
    df = sample_data()
    regression.validate_data(df, settings)


def test_empty_dataset_rejected(settings):
    with pytest.raises(ValueError, match="empty"):
        regression.validate_data(pd.DataFrame(), settings)


def test_missing_column_rejected(settings):
    df = sample_data().drop(columns=["brand"])

    with pytest.raises(ValueError, match="Missing columns"):
        regression.validate_data(df, settings)


def test_insufficient_records_rejected(settings):
    df = sample_data(50)

    with pytest.raises(ValueError, match="Insufficient"):
        regression.validate_data(df, settings)


def test_missing_target_rejected(settings):
    df = sample_data()
    df.loc[0, "price"] = np.nan

    with pytest.raises(ValueError, match="missing or invalid"):
        regression.validate_data(df, settings)


def test_non_positive_price_rejected(settings):
    df = sample_data()
    df.loc[0, "price"] = 0

    with pytest.raises(ValueError, match="positive"):
        regression.validate_data(df, settings)


def test_non_finite_price_rejected(settings):
    df = sample_data()
    df.loc[0, "price"] = np.inf

    with pytest.raises(ValueError, match="non-finite"):
        regression.validate_data(df, settings)


def test_missing_feature_values_are_handled(settings):
    df = sample_data()
    df.loc[0:10, "rating"] = np.nan
    df.loc[11:20, "brand"] = None

    regression.validate_data(df, settings)


def test_model_training_and_report(
    settings, tmp_path, monkeypatch
):
    monkeypatch.setattr(regression, "ROOT", tmp_path)

    df = sample_data()
    model, report = regression.train_regression(df, settings)

    assert model is not None
    assert report["total_records"] == 200
    assert report["training_records"] == 160
    assert report["testing_records"] == 40

    for metric in ["mse", "rmse", "mae", "r2_score"]:
        assert np.isfinite(report["metrics"][metric])

    assert (
        tmp_path / settings["model_file"]
    ).is_file()

    assert (
        tmp_path / settings["report_file"]
    ).is_file()


def test_real_dataset_contains_15000_records():
    dataset_path = regression.ROOT / "data" / "ecommerce" / "products.csv"

    df = pd.read_csv(dataset_path)

    assert len(df) == 15000
    assert "price" in df.columns
