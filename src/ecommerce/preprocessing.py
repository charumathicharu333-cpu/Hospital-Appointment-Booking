
"""Day 14: Pandas Data Pre-processing for E-commerce Catalogue."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = (
    ROOT / "config" / "ecommerce" / "preprocessing_settings.json"
)

REQUIRED_COLUMNS = [
    "product_id",
    "product_name",
    "category",
    "price",
    "stock",
    "rating",
    "brand",
]

NUMERIC_COLUMNS = ["price", "stock", "rating"]

CATEGORICAL_COLUMNS = [
    "product_name",
    "category",
    "brand",
]


def load_settings():
    """Load preprocessing configuration."""

    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(
            f"Settings file not found: {CONFIG_PATH}"
        )

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        settings = json.load(file)

    if not isinstance(settings, dict):
        raise ValueError("Settings must be a JSON object.")

    return settings


def validate_dataset(df, expected_records):
    """Validate the input dataset."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df["product_id"].isna().any():
        raise ValueError("Product IDs cannot be missing.")

    if df["product_id"].duplicated().any():
        raise ValueError("Duplicate product IDs detected.")

    if len(df) != expected_records:
        raise ValueError(
            f"Expected {expected_records} records, "
            f"received {len(df)}."
        )

    return True


def preprocess():
    """Run the complete Pandas preprocessing pipeline."""

    settings = load_settings()

    dataset_settings = settings["dataset"]

    input_path = ROOT / dataset_settings["input_file"]
    train_path = ROOT / dataset_settings["train_file"]
    test_path = ROOT / dataset_settings["test_file"]
    report_path = ROOT / dataset_settings["report_file"]

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {input_path}"
        )

    process = psutil.Process()

    memory_before = (
        process.memory_info().rss / (1024 ** 2)
    )

    start_time = time.perf_counter()

    # 1. Load dataset
    df = pd.read_csv(input_path)

    validate_dataset(
        df,
        dataset_settings["target_records"]
    )

    original_missing = int(df.isna().sum().sum())

    # 2. Convert numeric columns safely
    for column in NUMERIC_COLUMNS:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        df[column] = df[column].replace(
            [np.inf, -np.inf],
            np.nan
        )

    # 3. Split dataset into training and testing sets
    train_df, test_df = train_test_split(
        df,
        test_size=settings["split"]["test_size"],
        random_state=settings["split"]["random_seed"],
        shuffle=True
    )

    train_df = train_df.copy()
    test_df = test_df.copy()

    # Preserve IDs in exactly the same row order
    train_ids = train_df["product_id"].reset_index(drop=True)
    test_ids = test_df["product_id"].reset_index(drop=True)

    # 4. Handle missing numeric values
    numeric_imputers = {}

    for column in NUMERIC_COLUMNS:

        median = train_df[column].median()

        if pd.isna(median):
            raise ValueError(
                f"Cannot impute entirely missing column: {column}"
            )

        numeric_imputers[column] = float(median)

        train_df[column] = train_df[column].fillna(median)
        test_df[column] = test_df[column].fillna(median)

    # 5. Handle missing categorical values
    categorical_imputers = {}

    for column in CATEGORICAL_COLUMNS:

        modes = train_df[column].dropna().mode()

        fill_value = (
            str(modes.iloc[0])
            if not modes.empty
            else "Unknown"
        )

        categorical_imputers[column] = fill_value

        train_df[column] = (
            train_df[column]
            .fillna(fill_value)
            .astype(str)
        )

        test_df[column] = (
            test_df[column]
            .fillna(fill_value)
            .astype(str)
        )

    # 6. Detect and cap outliers using training-set IQR
    outlier_counts = {}
    iqr_bounds = {}

    multiplier = settings["outliers"]["iqr_multiplier"]

    for column in NUMERIC_COLUMNS:

        q1 = train_df[column].quantile(0.25)
        q3 = train_df[column].quantile(0.75)

        iqr = q3 - q1

        lower = float(q1 - multiplier * iqr)
        upper = float(q3 + multiplier * iqr)

        train_outliers = (
            (train_df[column] < lower)
            | (train_df[column] > upper)
        )

        test_outliers = (
            (test_df[column] < lower)
            | (test_df[column] > upper)
        )

        outlier_counts[column] = int(
            train_outliers.sum() + test_outliers.sum()
        )

        iqr_bounds[column] = {
            "lower": lower,
            "upper": upper
        }

        train_df[column] = train_df[column].clip(
            lower=lower,
            upper=upper
        )

        test_df[column] = test_df[column].clip(
            lower=lower,
            upper=upper
        )

    # 7. Remove product ID before encoding
    train_features = train_df.drop(
        columns=["product_id"]
    )

    test_features = test_df.drop(
        columns=["product_id"]
    )

    # 8. One-hot encode categorical columns
    train_encoded = pd.get_dummies(
        train_features,
        columns=CATEGORICAL_COLUMNS,
        dtype=int
    )

    test_encoded = pd.get_dummies(
        test_features,
        columns=CATEGORICAL_COLUMNS,
        dtype=int
    )

    # 9. Align training and testing feature columns
    train_encoded, test_encoded = train_encoded.align(
        test_encoded,
        join="outer",
        axis=1,
        fill_value=0
    )

    # IMPORTANT FIX:
    # Reset indexes before inserting product IDs.
    train_encoded = train_encoded.reset_index(drop=True)
    test_encoded = test_encoded.reset_index(drop=True)

    train_encoded.insert(
        0,
        "product_id",
        train_ids
    )

    test_encoded.insert(
        0,
        "product_id",
        test_ids
    )

    # 10. Validate final datasets
    if train_encoded.isna().any().any():
        raise ValueError(
            "Missing values remain in training data."
        )

    if test_encoded.isna().any().any():
        raise ValueError(
            "Missing values remain in testing data."
        )

    train_values = train_encoded.drop(
        columns=["product_id"]
    ).to_numpy(dtype=float)

    test_values = test_encoded.drop(
        columns=["product_id"]
    ).to_numpy(dtype=float)

    if not np.isfinite(train_values).all():
        raise ValueError(
            "Non-finite values in training data."
        )

    if not np.isfinite(test_values).all():
        raise ValueError(
            "Non-finite values in testing data."
        )

    if list(train_encoded.columns) != list(test_encoded.columns):
        raise ValueError(
            "Training and testing columns do not match."
        )

    # 11. Save processed datasets
    train_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    test_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    train_encoded.to_csv(
        train_path,
        index=False
    )

    test_encoded.to_csv(
        test_path,
        index=False
    )

    # 12. Measure performance
    elapsed = time.perf_counter() - start_time

    memory_after = (
        process.memory_info().rss / (1024 ** 2)
    )

    records_per_second = (
        len(df) / elapsed
        if elapsed > 0
        else None
    )

    # 13. Generate preprocessing report
    report = {
        "task": "Day 14 Pandas Data Pre-processing",
        "input_records": len(df),
        "training_records": len(train_encoded),
        "testing_records": len(test_encoded),
        "feature_columns": len(train_encoded.columns) - 1,
        "original_missing_values": original_missing,
        "missing_values_after_processing": 0,
        "numeric_imputation_medians": numeric_imputers,
        "categorical_imputation_values": categorical_imputers,
        "outliers_detected_by_column": outlier_counts,
        "iqr_bounds": iqr_bounds,
        "encoding": "Pandas One-Hot Encoding",
        "test_size": settings["split"]["test_size"],
        "random_seed": settings["split"]["random_seed"],
        "execution_time_seconds": round(elapsed, 6),
        "records_per_second": round(records_per_second, 2)
        if records_per_second is not None else None,
        "memory_before_mb": round(memory_before, 2),
        "memory_after_mb": round(memory_after, 2),
        "memory_change_mb": round(
            memory_after - memory_before,
            2
        )
    }

    with report_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    # 14. Display final results
    print("\n" + "=" * 50)
    print("DAY 14 PREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 50)

    print(f"Input records       : {len(df)}")
    print(f"Training records    : {len(train_encoded)}")
    print(f"Testing records     : {len(test_encoded)}")
    print(f"Original missing    : {original_missing}")
    print(f"Remaining missing   : 0")
    print(f"Outliers detected   : {sum(outlier_counts.values())}")
    print(f"Encoded features    : {len(train_encoded.columns) - 1}")
    print(f"Execution time      : {elapsed:.6f} seconds")
    print(f"Records per second  : {records_per_second:.2f}")
    print(f"Memory change       : {memory_after - memory_before:.2f} MB")

    print("\nOUTPUT FILES")
    print("-" * 50)
    print(f"Training data : {train_path}")
    print(f"Testing data  : {test_path}")
    print(f"Report        : {report_path}")

    print("=" * 50)


if __name__ == "__main__":
    preprocess()
