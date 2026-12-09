import pytest
import pandas as pd

from src.visualizations.exploratory_analysis import load_data


def test_load_data_successfully():
    df = load_data()

    assert not df.empty
    assert len(df) == 10
    assert "age" in df.columns
    assert "department" in df.columns


def test_age_values_are_valid():
    df = load_data()

    assert df["age"].between(1, 120).all()


def test_required_columns_exist():
    df = load_data()

    required_columns = [
        "patient_name",
        "age",
        "department",
        "doctor",
        "appointment_date",
        "appointment_time",
        "status"
    ]

    for column in required_columns:
        assert column in df.columns