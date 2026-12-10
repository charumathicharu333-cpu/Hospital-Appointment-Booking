
import pytest
import torch

from src.mlp.predict import predict_digit


def test_prediction_rejects_non_tensor():
    with pytest.raises((TypeError, ValueError)):
        predict_digit([[1, 2, 3]])


def test_prediction_rejects_wrong_shape():
    with pytest.raises(ValueError):
        predict_digit(torch.randn(100))


def test_prediction_rejects_nan_values():
    image = torch.zeros(1, 28, 28)
    image[0, 0, 0] = float("nan")

    with pytest.raises(ValueError):
        predict_digit(image)
