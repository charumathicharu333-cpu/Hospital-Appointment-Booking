
import numpy as np
import pandas as pd
import pytest
import torch

from src.ecommerce.product_mlp import ProductCategoryMLP
from src.ecommerce.product_preprocessing import ProductPreprocessor


def test_model_output_shape():
    model = ProductCategoryMLP(input_size=24, num_classes=8)
    inputs = torch.randn(16, 24)

    outputs = model(inputs)

    assert outputs.shape == (16, 8)


def test_model_rejects_wrong_input_size():
    model = ProductCategoryMLP(input_size=24)

    with pytest.raises(ValueError):
        model(torch.randn(4, 23))


def test_model_rejects_non_2d_input():
    model = ProductCategoryMLP(input_size=24)

    with pytest.raises(ValueError):
        model(torch.randn(24))


def test_model_rejects_invalid_input_size():
    with pytest.raises(ValueError):
        ProductCategoryMLP(input_size=0)


def test_model_rejects_invalid_dropout():
    with pytest.raises(ValueError):
        ProductCategoryMLP(input_size=24, dropout=1.0)


def test_model_produces_finite_values():
    model = ProductCategoryMLP(input_size=24)
    outputs = model(torch.randn(8, 24))

    assert torch.isfinite(outputs).all()


def test_preprocessing_shapes_and_missing_values():
    frame = pd.read_csv("data/ecommerce/products.csv")

    processor = ProductPreprocessor()
    result = processor.fit_transform(frame)

    assert result.X_train.shape == (12000, 24)
    assert result.X_test.shape == (3000, 24)
    assert result.y_train.shape == (12000,)
    assert result.y_test.shape == (3000,)
    assert len(result.class_names) == 8
    assert np.isfinite(result.X_train).all()
    assert np.isfinite(result.X_test).all()


def test_preprocessing_rejects_missing_columns():
    frame = pd.DataFrame({
        "price": [100, 200],
        "stock": [10, 20],
    })

    processor = ProductPreprocessor()

    with pytest.raises(ValueError, match="Missing required columns"):
        processor.fit_transform(frame)
