
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[2]


def resolve_path(path):
    """Resolve relative paths from the project root."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_settings(settings_path=None):
    """Load visualization settings."""
    if settings_path is None:
        settings_path = (
            ROOT / "config/ecommerce/visualization_settings.json"
        )

    settings_path = resolve_path(settings_path)

    if not settings_path.is_file():
        raise FileNotFoundError(
            f"Settings file not found: {settings_path}"
        )

    with settings_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_dataset(settings):
    """Load and combine cleaned train and test datasets."""
    input_files = settings.get("input_files")

    if not input_files:
        raise ValueError(
            "Configuration must contain input_files"
        )

    dataframes = []

    for file_name in input_files:
        file_path = resolve_path(file_name)

        if not file_path.is_file():
            raise FileNotFoundError(
                f"Dataset not found: {file_path}"
            )

        dataframes.append(pd.read_csv(file_path))

    data = pd.concat(dataframes, ignore_index=True)

    if "product_id" not in data.columns:
        raise ValueError("Missing required column: product_id")

    if data["product_id"].duplicated().any():
        raise ValueError("Duplicate product IDs detected")

    return data


def validate_data(data, settings):
    """Validate dataset before generating charts."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    if data.empty:
        raise ValueError("Dataset is empty")

    minimum_records = settings.get("minimum_records", 1)

    if len(data) < minimum_records:
        raise ValueError(
            f"Expected at least {minimum_records} records, "
            f"received {len(data)}"
        )

    features = settings["numeric_features"]

    required_columns = ["product_id"] + features

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if data["product_id"].isna().any():
        raise ValueError("Missing product IDs detected")

    for feature in features:
        if not pd.api.types.is_numeric_dtype(data[feature]):
            raise ValueError(
                f"Column must be numeric: {feature}"
            )

        if data[feature].isna().any():
            raise ValueError(
                f"Invalid or missing values: {feature}"
            )

        if not np.isfinite(data[feature].to_numpy()).all():
            raise ValueError(
                f"Infinite values detected: {feature}"
            )

    return True


def save_heatmap(data, output_path, settings):
    """Create a correlation heatmap."""
    charts = settings["charts"]

    plt.figure(figsize=tuple(charts["figure_size"]))

    correlation = data[
        settings["numeric_features"]
    ].corr()

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5
    )

    plt.title("E-commerce Feature Correlation Heatmap")
    plt.tight_layout()

    file_path = output_path / "correlation_heatmap.png"

    plt.savefig(file_path, dpi=charts["dpi"])
    plt.close()

    return file_path


def save_feature_correlation(data, output_path, settings):
    """Create a price versus stock chart."""
    charts = settings["charts"]

    plt.figure(figsize=tuple(charts["figure_size"]))

    sns.regplot(
        data=data,
        x="price",
        y="stock",
        scatter_kws={"alpha": 0.35},
        line_kws={"color": "red"}
    )

    plt.title("Price vs Stock Correlation")
    plt.xlabel("Product Price")
    plt.ylabel("Available Stock")
    plt.tight_layout()

    file_path = output_path / "price_stock_correlation.png"

    plt.savefig(file_path, dpi=charts["dpi"])
    plt.close()

    return file_path


def save_distribution(data, feature, output_path, settings):
    """Create a distribution chart for a numeric feature."""
    charts = settings["charts"]

    plt.figure(figsize=tuple(charts["figure_size"]))

    sns.histplot(
        data=data,
        x=feature,
        kde=True,
        bins=30
    )

    plt.title(f"{feature.title()} Distribution")
    plt.xlabel(feature.title())
    plt.ylabel("Frequency")
    plt.tight_layout()

    file_path = output_path / f"{feature}_distribution.png"

    plt.savefig(file_path, dpi=charts["dpi"])
    plt.close()

    return file_path


def generate_visualizations(settings_path=None):
    """Execute the complete visualization pipeline."""
    start = time.perf_counter()

    settings = load_settings(settings_path)

    data = load_dataset(settings)

    validate_data(data, settings)

    output_path = resolve_path(
        settings["output_directory"]
    )

    report_path = resolve_path(
        settings["report_file"]
    )

    output_path.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    generated_charts = []

    if settings["charts"]["correlation_heatmap"]:
        generated_charts.append(
            save_heatmap(data, output_path, settings)
        )

    if settings["charts"]["feature_correlation"]:
        generated_charts.append(
            save_feature_correlation(data, output_path, settings)
        )

    if settings["charts"]["distribution_curves"]:
        for feature in settings["numeric_features"]:
            generated_charts.append(
                save_distribution(
                    data,
                    feature,
                    output_path,
                    settings
                )
            )

    execution_time = time.perf_counter() - start

    records_per_second = (
        len(data) / execution_time
        if execution_time > 0
        else 0
    )

    report = {
        "task": "Day 14 - Exploratory Data Visualizations",
        "records_processed": int(len(data)),
        "charts_generated": len(generated_charts),
        "chart_files": [
            str(path) for path in generated_charts
        ],
        "numeric_features": settings["numeric_features"],
        "execution_time_seconds": round(
            execution_time, 6
        ),
        "records_per_second": round(
            records_per_second, 2
        ),
        "validation_status": "passed"
    }

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nVISUALIZATION PIPELINE COMPLETED")
    print("--------------------------------")
    print(f"Records processed : {len(data)}")
    print(f"Charts generated  : {len(generated_charts)}")
    print(f"Execution time    : {execution_time:.6f} seconds")
    print(f"Records/second    : {records_per_second:.2f}")
    print(f"Charts directory  : {output_path}")
    print(f"Report file       : {report_path}")

    return report


if __name__ == "__main__":
    generate_visualizations()
