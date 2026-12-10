
import pytest
import torch

from src.mlp.model import MNISTMLP


def test_model_output_shape():
    model = MNISTMLP()
    x = torch.randn(4, 1, 28, 28)
    output = model(x)
    assert output.shape == (4, 10)


def test_model_accepts_flattened_input():
    model = MNISTMLP()
    x = torch.randn(4, 784)
    output = model(x)
    assert output.shape == (4, 10)


def test_model_parameter_count():
    model = MNISTMLP()
    assert sum(p.numel() for p in model.parameters()) == 109386


@pytest.mark.parametrize(
    "input_size, hidden_size_1, hidden_size_2, output_size",
    [
        (100, 128, 64, 10),
        (784, 128, 64, 5),
        (784, 0, 64, 10),
    ],
)
def test_model_rejects_invalid_architecture(
    input_size, hidden_size_1, hidden_size_2, output_size
):
    with pytest.raises(ValueError):
        MNISTMLP(
            input_size=input_size,
            hidden_size_1=hidden_size_1,
            hidden_size_2=hidden_size_2,
            output_size=output_size,
        )


def test_model_rejects_invalid_dropout():
    with pytest.raises(ValueError):
        MNISTMLP(dropout=1.0)


def test_model_rejects_wrong_input_shape():
    model = MNISTMLP()
    with pytest.raises(ValueError):
        model(torch.randn(4, 100))


def test_model_rejects_non_tensor_input():
    model = MNISTMLP()
    with pytest.raises((TypeError, ValueError)):
        model([[1, 2, 3]])
