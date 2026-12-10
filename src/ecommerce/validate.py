
"""Validation and cleaning utilities for the e-commerce catalogue."""

import pandas as pd

REQUIRED_COLUMNS = [
    "product_id", "product_name", "category",
    "price", "stock", "rating", "brand"
]


def validate_input(df):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    missing_columns = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing columns: {sorted(missing_columns)}")

    if df["product_id"].isna().any():
        raise ValueError("Product IDs cannot be missing.")

    return True


def clean_products(df, settings):
    validate_input(df)

    result = df.copy()
    rules = settings["validation"]
    original_count = len(result)

    # Convert numeric columns safely.
    for column in ["price", "stock", "rating"]:
        result[column] = pd.to_numeric(result[column], errors="coerce")

    # Remove duplicate product IDs.
    if settings["processing"]["remove_duplicates"]:
        result = result.drop_duplicates(
            subset=["product_id"], keep="first"
        )

    # Validate price.
    if settings["processing"]["validate_prices"]:
        result = result[
            result["price"].between(
                rules["minimum_price"],
                rules["maximum_price"]
            )
        ]

    # Validate stock.
    if settings["processing"]["validate_stock"]:
        result = result[
            result["stock"].between(
                rules["minimum_stock"],
                rules["maximum_stock"]
            )
        ]

    # Fill missing values.
    if settings["processing"]["handle_missing_values"]:
        if result["rating"].notna().any():
            result["rating"] = result["rating"].fillna(
                result["rating"].median()
            )
        else:
            result["rating"] = result["rating"].fillna(0)

        result["brand"] = result["brand"].fillna("Unknown")

    if result.isna().any().any():
        raise ValueError("Missing values remain after cleaning.")

    report = {
        "original_records": original_count,
        "cleaned_records": len(result),
        "removed_records": original_count - len(result),
        "missing_values_after_cleaning": int(
            result.isna().sum().sum()
        ),
        "duplicate_product_ids": int(
            result["product_id"].duplicated().sum()
        )
    }

    return result.reset_index(drop=True), report
