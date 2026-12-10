
import json
from pathlib import Path

import pandas as pd
import pytest

from src.ecommerce.validate import validate_input, clean_products

ROOT = Path(__file__).resolve().parents[2]

with (ROOT / "config" / "ecommerce" / "settings.json").open(
    encoding="utf-8"
) as file:
    SETTINGS = json.load(file)


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "product_id": ["P001", "P002", "P003"],
        "product_name": ["Laptop", "Book", "Shoes"],
        "category": ["Electronics", "Books", "Sports"],
        "price": [50000, 500, 2000],
        "stock": [10, 20, 15],
        "rating": [4.5, None, 3.8],
        "brand": ["TechPro", None, "FitZone"]
    })


def test_valid_input(sample_data):
    assert validate_input(sample_data) is True


def test_empty_dataset_rejected():
    with pytest.raises(ValueError):
        validate_input(pd.DataFrame())


def test_missing_column_rejected(sample_data):
    data = sample_data.drop(columns=["price"])

    with pytest.raises(ValueError):
        validate_input(data)


def test_missing_product_id_rejected(sample_data):
    data = sample_data.copy()
    data.loc[0, "product_id"] = None

    with pytest.raises(ValueError):
        validate_input(data)


def test_missing_values_are_cleaned(sample_data):
    cleaned, report = clean_products(sample_data, SETTINGS)

    assert cleaned.isna().sum().sum() == 0
    assert report["missing_values_after_cleaning"] == 0


def test_duplicate_products_are_removed(sample_data):
    duplicate = pd.concat(
        [sample_data, sample_data.iloc[[0]]],
        ignore_index=True
    )

    cleaned, report = clean_products(duplicate, SETTINGS)

    assert len(cleaned) == 3
    assert report["removed_records"] == 1
    assert cleaned["product_id"].is_unique


def test_all_missing_ratings_are_handled(sample_data):
    data = sample_data.copy()
    data["rating"] = None

    cleaned, report = clean_products(data, SETTINGS)

    assert cleaned["rating"].notna().all()
    assert report["missing_values_after_cleaning"] == 0


def test_non_dataframe_input_rejected():
    with pytest.raises(TypeError):
        validate_input(["not", "a", "dataframe"])
