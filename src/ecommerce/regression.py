
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "ecommerce" / "regression_settings.json"


def load_settings():
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def validate_data(df, settings):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    if df.empty:
        raise ValueError("Dataset is empty")

    required = settings["feature_columns"] + [settings["target_column"]]
    missing_columns = [col for col in required if col not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    if len(df) < settings["minimum_records"]:
        raise ValueError("Insufficient records for regression")

    missing_fraction = df[required].isna().mean().mean()
    if missing_fraction > settings["maximum_missing_fraction"]:
        raise ValueError("Too many missing values")

    target = pd.to_numeric(df[settings["target_column"]], errors="coerce")

    if target.isna().any():
        raise ValueError("Target column contains missing or invalid values")

    if not np.isfinite(target.to_numpy()).all():
        raise ValueError("Target column contains non-finite values")

    if (target <= 0).any():
        raise ValueError("Product prices must be positive")


def train_regression(df, settings):
    validate_data(df, settings)

    start_time = time.perf_counter()

    features = df[settings["feature_columns"]].copy()
    target = pd.to_numeric(
        df[settings["target_column"]],
        errors="raise"
    )

    numeric_features = features.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = [
        col for col in features.columns
        if col not in numeric_features
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []

    if numeric_features:
        transformers.append(
            ("numeric", numeric_pipeline, numeric_features)
        )

    if categorical_features:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )

    preprocessor = ColumnTransformer(transformers=transformers)

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=settings["test_size"],
        random_state=settings["random_state"]
    )

    training_start = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - training_start

    prediction_start = time.perf_counter()
    predictions = model.predict(X_test)
    prediction_time = time.perf_counter() - prediction_start

    mse = mean_squared_error(y_test, predictions)

    metrics = {
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "r2_score": float(r2_score(y_test, predictions))
    }

    total_time = time.perf_counter() - start_time

    model_path = ROOT / settings["model_file"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    report = {
        "project": settings["project_name"],
        "algorithm": "Linear Regression",
        "target": settings["target_column"],
        "total_records": int(len(df)),
        "training_records": int(len(X_train)),
        "testing_records": int(len(X_test)),
        "feature_columns": settings["feature_columns"],
        "missing_values_in_dataset": int(df.isna().sum().sum()),
        "metrics": metrics,
        "timing_seconds": {
            "training": float(training_time),
            "prediction": float(prediction_time),
            "total": float(total_time)
        },
        "model_file": settings["model_file"]
    }

    report_path = ROOT / settings["report_file"]
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    return model, report


def main():
    settings = load_settings()
    data_path = ROOT / settings["input_file"]

    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path)

    if len(df) != settings["expected_records"]:
        raise ValueError(
            f"Expected {settings['expected_records']} records, "
            f"but found {len(df)}"
        )

    _, report = train_regression(df, settings)

    print("\n" + "=" * 55)
    print("E-COMMERCE LINEAR REGRESSION SUCCESSFUL")
    print("=" * 55)
    print("Records:", report["total_records"])
    print("Training records:", report["training_records"])
    print("Testing records:", report["testing_records"])

    print("\nMODEL METRICS")
    for name, value in report["metrics"].items():
        print(f"{name.upper()}: {value:.4f}")

    print("\nEXECUTION TIME")
    for name, value in report["timing_seconds"].items():
        print(f"{name}: {value:.6f} seconds")

    print("\nModel saved:", settings["model_file"])
    print("Report saved:", settings["report_file"])
    print("=" * 55)


if __name__ == "__main__":
    main()
