
import pytest
import pandas as pd
from pathlib import Path
from unittest.mock import patch

from src.regression.linear_regression import train_model


def test_training_creates_model():
    train_model()
    assert Path("models/hospital_regression.pkl").is_file()


def test_missing_dataset():
    with patch(
        "src.regression.linear_regression.DATA_PATH",
        Path("data/regression/missing.csv")
    ):
        with pytest.raises(FileNotFoundError):
            train_model()


def test_invalid_age():
    df = pd.read_csv("data/regression/regression_appointments.csv")
    df.loc[0, "age"] = 150

    with patch(
        "src.regression.linear_regression.pd.read_csv",
        return_value=df
    ):
        with pytest.raises(ValueError, match="Invalid patient age"):
            train_model()


def test_missing_values():
    df = pd.read_csv("data/regression/regression_appointments.csv")
    df.loc[0, "age"] = None

    with patch(
        "src.regression.linear_regression.pd.read_csv",
        return_value=df
    ):
        with pytest.raises(ValueError, match="missing values"):
            train_model()
