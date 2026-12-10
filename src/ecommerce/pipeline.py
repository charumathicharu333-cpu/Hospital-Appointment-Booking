
"""Run the e-commerce cleaning and NumPy calculation pipeline."""

import json
import time
from pathlib import Path

import pandas as pd
import psutil

from src.ecommerce.validate import clean_products
from src.ecommerce.numpy_engine import calculate_numpy_metrics

ROOT = Path(__file__).resolve().parents[2]


def load_settings():
    config_path = ROOT / "config" / "ecommerce" / "settings.json"

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main():
    settings = load_settings()

    input_path = ROOT / settings["dataset"]["output_file"]
    output_path = ROOT / "data" / "ecommerce" / "cleaned_products.csv"
    report_path = ROOT / "reports" / "ecommerce" / "pipeline_report.json"

    if not input_path.exists():
        raise FileNotFoundError(f"Dataset not found: {input_path}")

    process = psutil.Process()
    memory_before = process.memory_info().rss / (1024 ** 2)

    start_time = time.perf_counter()

    # Step 1: Load and clean the dataset
    df = pd.read_csv(input_path)
    cleaned_df, report = clean_products(df, settings)

    # Step 2: Perform NumPy vector calculations
    numpy_settings = settings["numpy"]

    numpy_report = calculate_numpy_metrics(
        cleaned_df,
        discount_rate=numpy_settings["discount_rate"],
        transformation_matrix=numpy_settings[
            "transformation_matrix"
        ],
    )

    # Step 3: Save cleaned dataset
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    cleaned_df.to_csv(output_path, index=False)

    # Step 4: Measure complete pipeline performance
    elapsed = time.perf_counter() - start_time
    memory_after = process.memory_info().rss / (1024 ** 2)

    report["input_records"] = int(len(df))
    report["output_records"] = int(len(cleaned_df))
    report["numpy_metrics"] = numpy_report

    report["execution_time_seconds"] = round(elapsed, 6)
    report["records_per_second"] = (
        round(len(df) / elapsed, 2) if elapsed > 0 else None
    )

    report["memory_before_mb"] = round(memory_before, 2)
    report["memory_after_mb"] = round(memory_after, 2)
    report["memory_change_mb"] = round(
        memory_after - memory_before, 2
    )

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nE-COMMERCE NUMPY PIPELINE COMPLETED")
    print("-" * 50)

    print(f"Input records: {len(df)}")
    print(f"Cleaned records: {len(cleaned_df)}")
    print(f"Average price: {numpy_report['average_price']:.2f}")
    print(
        "Total inventory value: "
        f"{numpy_report['total_inventory_value']:.2f}"
    )
    print(
        "Average discounted price: "
        f"{numpy_report['average_discounted_price']:.2f}"
    )
    print(
        "NumPy execution time: "
        f"{numpy_report['execution_time_seconds']} seconds"
    )
    print(f"Total pipeline time: {elapsed:.6f} seconds")
    print(f"Memory change: {report['memory_change_mb']} MB")

    print(f"\nCleaned dataset: {output_path}")
    print(f"Pipeline report: {report_path}")


if __name__ == "__main__":
    main()
