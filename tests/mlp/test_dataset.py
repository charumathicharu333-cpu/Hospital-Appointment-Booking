
import pytest

from src.mlp.dataset import get_mnist_loaders


@pytest.mark.parametrize("batch_size", [0, -1, 1.5, "64", None])
def test_dataset_rejects_invalid_batch_size(batch_size):
    with pytest.raises((ValueError, TypeError)):
        get_mnist_loaders(batch_size=batch_size)
