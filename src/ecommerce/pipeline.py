
"""Run the e-commerce product cleaning pipeline."""

import json
import time
from pathlib import Path

import pandas as pd
import psutil

from src.ecommerce.validate import clean_products

ROOT = Path(__file__).resolve().parents[2]


def main():
    config_path = ROOT / "config" / "ecommerce" / "settings.json"

    with config_path.open("r", encoding="utf-8") as file:
        settings = json.load(file)

    input_path = ROOT / settings["dataset"]["output_file"]
    output_path = ROOT / "data" / "ecommerce" / "cleaned_products.csv"
    report_path = ROOT / "reports" / "ecommerce" / "pipeline_report.json"

    if not input_path.exists():
        raise FileNotFoundError(f"Dataset not found: {input_path}")

    process = psutil.Process()
    memory_before = process.memory_info().rss / (1024 ** 2)

    start_time = time.perf_counter()

    df = pd.read_csv(input_path)
    cleaned_df, report = clean_products(df, settings)

    elapsed = time.perf_counter() - start_time
    memory_after = process.memory_info().rss / (1024 ** 2)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    cleaned_df.to_csv(output_path, index=False)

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

    print("\nE-COMMERCE PIPELINE COMPLETED SUCCESSFULLY")
    print("-" * 45)

    for key, value in report.items():
        print(f"{key}: {value}")

    print(f"\nCleaned dataset: {output_path}")
    print(f"Pipeline report: {report_path}")


if __name__ == "__main__":
    main()
