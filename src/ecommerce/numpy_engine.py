
"""NumPy vector calculations for the e-commerce catalogue."""

import time

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {"price", "stock", "rating"}


def calculate_numpy_metrics(
    df: pd.DataFrame,
    discount_rate: float,
    transformation_matrix: list,
) -> dict:
    """Perform vectorized calculations and linear algebra operations."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Product dataset cannot be empty.")

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if not isinstance(discount_rate, (int, float)):
        raise TypeError("Discount rate must be numeric.")

    if not np.isfinite(discount_rate) or not 0 <= discount_rate < 1:
        raise ValueError("Discount rate must be between 0 and 1.")

    try:
        start_time = time.perf_counter()

        prices = df["price"].to_numpy(dtype=np.float64)
        stocks = df["stock"].to_numpy(dtype=np.float64)
        ratings = df["rating"].to_numpy(dtype=np.float64)

        if not all(
            np.all(np.isfinite(array))
            for array in (prices, stocks, ratings)
        ):
            raise ValueError("Input contains missing or non-finite values.")

        if np.any(prices <= 0):
            raise ValueError("Prices must be greater than zero.")

        if np.any(stocks < 0):
            raise ValueError("Stock cannot be negative.")

        if np.any((ratings < 0) | (ratings > 5)):
            raise ValueError("Ratings must be between 0 and 5.")

        # 1. Vectorized discount calculations
        discounted_prices = prices * (1 - discount_rate)

        # 2. Vectorized inventory calculations
        inventory_values = prices * stocks

        # 3. Dot product: total inventory value
        total_inventory_value = np.dot(prices, stocks)

        # 4. Build a three-feature matrix
        feature_matrix = np.column_stack(
            (prices, stocks, ratings)
        )

        # 5. Standardize features
        means = np.mean(feature_matrix, axis=0)
        stds = np.std(feature_matrix, axis=0)
        safe_stds = np.where(stds == 0, 1.0, stds)

        standardized_matrix = (
            feature_matrix - means
        ) / safe_stds

        # 6. Linear algebra transformation
        transform = np.asarray(
            transformation_matrix,
            dtype=np.float64,
        )

        if transform.shape != (3, 3):
            raise ValueError(
                "Transformation matrix must have shape (3, 3)."
            )

        if not np.all(np.isfinite(transform)):
            raise ValueError(
                "Transformation matrix must contain finite values."
            )

        transformed_matrix = standardized_matrix @ transform

        # 7. Three-dimensional array operation
        tensor = feature_matrix.reshape(
            len(feature_matrix), 1, 3
        )

        tensor_totals = np.sum(tensor, axis=2)

        elapsed = time.perf_counter() - start_time

        return {
            "total_products": int(len(df)),
            "discount_rate": float(discount_rate),
            "average_price": float(np.mean(prices)),
            "average_discounted_price": float(
                np.mean(discounted_prices)
            ),
            "total_inventory_value": float(
                total_inventory_value
            ),
            "average_stock": float(np.mean(stocks)),
            "average_rating": float(np.mean(ratings)),
            "discounted_prices_preview": (
                discounted_prices[:5].tolist()
            ),
            "inventory_values_preview": (
                inventory_values[:5].tolist()
            ),
            "dot_product": float(total_inventory_value),
            "feature_matrix_shape": list(feature_matrix.shape),
            "transformed_matrix_shape": list(
                transformed_matrix.shape
            ),
            "tensor_shape": list(tensor.shape),
            "tensor_totals_preview": tensor_totals[:5].tolist(),
            "execution_time_seconds": round(elapsed, 6),
            "records_per_second": round(
                len(df) / elapsed, 2
            ) if elapsed > 0 else None,
        }

    except (TypeError, ValueError):
        raise
    except Exception as exc:
        raise RuntimeError(
            f"NumPy calculation failed: {exc}"
        ) from exc
