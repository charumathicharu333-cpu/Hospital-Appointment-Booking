
import numpy as np
import pandas as pd
import pytest

from src.ecommerce.numpy_engine import calculate_numpy_metrics

MATRIX = [
    [1.0, 0.2, 0.0],
    [0.1, 1.0, 0.2],
    [0.0, 0.1, 1.0],
]


@pytest.fixture
def sample_products():
    return pd.DataFrame({
        "price": [100.0, 200.0, 300.0],
        "stock": [10, 20, 30],
        "rating": [4.0, 3.5, 5.0],
    })


def test_valid_numpy_calculation(sample_products):
    result = calculate_numpy_metrics(sample_products, 0.10, MATRIX)
    assert result["total_products"] == 3
    assert result["average_price"] == pytest.approx(200.0)
    assert result["average_discounted_price"] == pytest.approx(180.0)


def test_discount_calculation(sample_products):
    result = calculate_numpy_metrics(sample_products, 0.20, MATRIX)
    assert result["average_discounted_price"] == pytest.approx(160.0)


def test_dot_product_calculation(sample_products):
    result = calculate_numpy_metrics(sample_products, 0.10, MATRIX)
    expected = np.dot(
        sample_products["price"].to_numpy(),
        sample_products["stock"].to_numpy()
    )
    assert result["dot_product"] == pytest.approx(expected)
    assert result["total_inventory_value"] == pytest.approx(expected)


def test_feature_matrix_shape(sample_products):
    result = calculate_numpy_metrics(sample_products, 0.10, MATRIX)
    assert result["feature_matrix_shape"] == [3, 3]


def test_transformed_matrix_shape(sample_products):
    result = calculate_numpy_metrics(sample_products, 0.10, MATRIX)
    assert result["transformed_matrix_shape"] == [3, 3]


def test_tensor_shape(sample_products):
    result = calculate_numpy_metrics(sample_products, 0.10, MATRIX)
    assert result["tensor_shape"] == [3, 1, 3]


def test_empty_dataset_rejected():
    df = pd.DataFrame(columns=["price", "stock", "rating"])
    with pytest.raises(ValueError):
        calculate_numpy_metrics(df, 0.10, MATRIX)


def test_missing_column_rejected():
    df = pd.DataFrame({"price": [100.0], "stock": [10]})
    with pytest.raises(ValueError):
        calculate_numpy_metrics(df, 0.10, MATRIX)


def test_invalid_discount_rejected(sample_products):
    with pytest.raises(ValueError):
        calculate_numpy_metrics(sample_products, 1.0, MATRIX)


def test_negative_price_rejected(sample_products):
    sample_products.loc[0, "price"] = -100.0
    with pytest.raises(ValueError):
        calculate_numpy_metrics(sample_products, 0.10, MATRIX)


def test_invalid_rating_rejected(sample_products):
    sample_products.loc[0, "rating"] = 6.0
    with pytest.raises(ValueError):
        calculate_numpy_metrics(sample_products, 0.10, MATRIX)


def test_invalid_matrix_shape_rejected(sample_products):
    invalid_matrix = [[1.0, 0.0], [0.0, 1.0]]
    with pytest.raises(ValueError):
        calculate_numpy_metrics(sample_products, 0.10, invalid_matrix)


def test_non_dataframe_input_rejected():
    with pytest.raises(TypeError):
        calculate_numpy_metrics(
            [{"price": 100, "stock": 10, "rating": 4}],
            0.10,
            MATRIX
        )


def test_numpy_handles_5000_products():
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "price": rng.uniform(10, 100000, 5000),
        "stock": rng.integers(0, 1000, 5000),
        "rating": rng.uniform(1, 5, 5000),
    })

    result = calculate_numpy_metrics(df, 0.10, MATRIX)

    assert result["total_products"] == 5000
    assert result["feature_matrix_shape"] == [5000, 3]
    assert result["transformed_matrix_shape"] == [5000, 3]
    assert result["tensor_shape"] == [5000, 1, 3]
    assert result["execution_time_seconds"] >= 0


def test_infinite_values_rejected():
    df = pd.DataFrame({
        "price": [100.0, 200.0, np.inf],
        "stock": [10, 20, 30],
        "rating": [4.0, 3.5, 5.0],
    })

    with pytest.raises(ValueError):
        calculate_numpy_metrics(df, 0.10, MATRIX)


def test_non_finite_matrix_rejected():
    df = pd.DataFrame({
        "price": [100.0, 200.0],
        "stock": [10, 20],
        "rating": [4.0, 3.5],
    })

    invalid_matrix = [
        [1.0, 0.0, 0.0],
        [0.0, np.inf, 0.0],
        [0.0, 0.0, 1.0],
    ]

    with pytest.raises(ValueError):
        calculate_numpy_metrics(df, 0.10, invalid_matrix)
