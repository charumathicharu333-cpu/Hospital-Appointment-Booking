
"""Unit and edge-case tests for the Day 16 MLP."""

import json

import pytest
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from src.ecommerce.mlp import (
    EcommerceMLP,
    evaluate_model,
    save_report,
    set_seed,
    train_model,
)
from src.ecommerce.mnist_dataset import load_mnist_datasets
from src.ecommerce.train_mlp import load_settings


@pytest.fixture
def sample_model():
    return EcommerceMLP()


@pytest.fixture
def sample_loader():
    torch.manual_seed(42)

    images = torch.randn(32, 1, 28, 28)
    labels = torch.randint(0, 10, (32,))

    dataset = TensorDataset(images, labels)

    return DataLoader(dataset, batch_size=8, shuffle=False)


def test_model_output_shape(sample_model):
    inputs = torch.randn(4, 784)

    outputs = sample_model(inputs)

    assert outputs.shape == (4, 10)


def test_model_parameter_count(sample_model):
    parameters = sum(
        parameter.numel()
        for parameter in sample_model.parameters()
    )

    assert parameters == 109386


def test_invalid_input_dimensions(sample_model):
    with pytest.raises(ValueError):
        sample_model(torch.randn(4, 100))


def test_invalid_input_rank(sample_model):
    with pytest.raises(ValueError):
        sample_model(torch.randn(4, 1, 28, 28))


@pytest.mark.parametrize(
    "hidden_sizes",
    [[], [128, 0], [-10], [128, 64.5], "128"]
)
def test_invalid_hidden_sizes(hidden_sizes):
    with pytest.raises(ValueError):
        EcommerceMLP(hidden_sizes=hidden_sizes)


@pytest.mark.parametrize("dropout", [-0.1, 1.0, 1.5, "invalid"])
def test_invalid_dropout(dropout):
    with pytest.raises(ValueError):
        EcommerceMLP(dropout=dropout)


def test_training_completes(sample_model, sample_loader):
    optimizer = torch.optim.Adam(
        sample_model.parameters(),
        lr=0.001
    )

    history, duration = train_model(
        sample_model,
        sample_loader,
        optimizer,
        nn.CrossEntropyLoss(),
        torch.device("cpu"),
        epochs=2
    )

    assert len(history) == 2
    assert history[-1]["loss"] >= 0
    assert 0 <= history[-1]["accuracy"] <= 1
    assert duration >= 0


def test_training_invalid_epochs(sample_model, sample_loader):
    optimizer = torch.optim.Adam(sample_model.parameters())

    with pytest.raises(ValueError):
        train_model(
            sample_model,
            sample_loader,
            optimizer,
            nn.CrossEntropyLoss(),
            torch.device("cpu"),
            epochs=0
        )


def test_empty_training_dataset(sample_model):
    empty_dataset = TensorDataset(
        torch.empty(0, 1, 28, 28),
        torch.empty(0, dtype=torch.long)
    )

    loader = DataLoader(empty_dataset, batch_size=8)

    optimizer = torch.optim.Adam(sample_model.parameters())

    with pytest.raises(ValueError):
        train_model(
            sample_model,
            loader,
            optimizer,
            nn.CrossEntropyLoss(),
            torch.device("cpu"),
            epochs=1
        )


def test_model_evaluation(sample_model, sample_loader):
    result = evaluate_model(
        sample_model,
        sample_loader,
        nn.CrossEntropyLoss(),
        torch.device("cpu")
    )

    assert result["total_records"] == 32
    assert 0 <= result["accuracy"] <= 1
    assert result["test_loss"] >= 0
    assert len(result["confusion_matrix"]) == 10
    assert all(len(row) == 10 for row in result["confusion_matrix"])
    assert sum(map(sum, result["confusion_matrix"])) == 32


def test_empty_test_dataset(sample_model):
    empty_dataset = TensorDataset(
        torch.empty(0, 1, 28, 28),
        torch.empty(0, dtype=torch.long)
    )

    loader = DataLoader(empty_dataset, batch_size=8)

    with pytest.raises(ValueError):
        evaluate_model(
            sample_model,
            loader,
            nn.CrossEntropyLoss(),
            torch.device("cpu")
        )


def test_report_saved_successfully(tmp_path):
    report_path = tmp_path / "reports" / "report.json"

    report = {
        "accuracy": 0.96,
        "training_time_seconds": 28.68,
        "training_records": 20000
    }

    save_report(report, report_path)

    assert report_path.exists()

    with report_path.open(encoding="utf-8") as file:
        saved = json.load(file)

    assert saved == report


def test_invalid_report_data(tmp_path):
    report_path = tmp_path / "invalid.json"

    with pytest.raises(ValueError):
        save_report(
            {"accuracy": float("nan")},
            report_path
        )

    assert not report_path.exists()


def test_seed_validation():
    with pytest.raises(ValueError):
        set_seed(-1)


def test_dataset_invalid_settings():
    with pytest.raises(ValueError):
        load_mnist_datasets(
            {
                "dataset": {
                    "train_samples": -1,
                    "test_samples": 100,
                    "download": False,
                    "normalize_mean": 0.1307,
                    "normalize_std": 0.3081
                },
                "training": {
                    "batch_size": 128,
                    "num_workers": 0
                }
            }
        )


def test_invalid_configuration_path():
    with pytest.raises(ValueError):
        load_settings("../../outside.json")


def test_configuration_loads():
    config_path = "config/ecommerce/mlp_settings.json"

    settings = load_settings(config_path)

    assert settings["dataset"]["train_samples"] == 20000
    assert settings["training"]["epochs"] == 5
    assert settings["model"]["output_size"] == 10
