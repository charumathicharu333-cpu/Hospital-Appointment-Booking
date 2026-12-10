
"""Benchmark NumPy calculations on the e-commerce catalogue."""

import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.ecommerce.numpy_engine import calculate_numpy_metrics


def main():
    config_path = ROOT / "config/ecommerce/settings.json"
    dataset_path = ROOT / "data/ecommerce/cleaned_products.csv"
    report_path = ROOT / "reports/ecommerce/numpy_benchmark.json"

    with config_path.open("r", encoding="utf-8") as file:
        settings = json.load(file)

    benchmark = settings.get("benchmark", {})
    warmup_runs = int(benchmark.get("warmup_runs", 2))
    repeat_runs = int(benchmark.get("repeat_runs", 10))

    if warmup_runs < 0 or repeat_runs < 1:
        raise ValueError("Invalid benchmark run configuration.")

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    df = pd.read_csv(dataset_path)

    if len(df) != settings["dataset"]["target_records"]:
        raise ValueError(
            "Expected "
            f"{settings['dataset']['target_records']} records, "
            f"found {len(df)}."
        )

    numpy_settings = settings["numpy"]

    def calculate():
        return calculate_numpy_metrics(
            df,
            discount_rate=numpy_settings["discount_rate"],
            transformation_matrix=numpy_settings[
                "transformation_matrix"
            ],
        )

    # Warm-up runs
    for _ in range(warmup_runs):
        calculate()

    # Repeated measurements
    process = psutil.Process()
    memory_before = process.memory_info().rss / (1024 ** 2)

    timings = []
    for _ in range(repeat_runs):
        start = time.perf_counter()
        result = calculate()
        timings.append(time.perf_counter() - start)

    memory_after = process.memory_info().rss / (1024 ** 2)

    median_time = statistics.median(timings)

    report = {
        "project": settings["project_name"],
        "benchmark_type": "NumPy vector calculations",
        "records_processed": len(df),
        "warmup_runs": warmup_runs,
        "benchmark_runs": repeat_runs,
        "execution_time_seconds": {
            "minimum": round(min(timings), 8),
            "maximum": round(max(timings), 8),
            "average": round(statistics.mean(timings), 8),
            "median": round(median_time, 8),
            "standard_deviation": round(
                statistics.pstdev(timings), 8
            ),
        },
        "records_per_second": round(
            len(df) / median_time, 2
        ),
        "memory_before_mb": round(memory_before, 2),
        "memory_after_mb": round(memory_after, 2),
        "memory_change_mb": round(
            memory_after - memory_before, 2
        ),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "python_version": platform.python_version(),
        "average_price": result["average_price"],
        "total_inventory_value": result[
            "total_inventory_value"
        ],
        "status": "completed",
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nNUMPY PERFORMANCE BENCHMARK COMPLETED")
    print("=" * 45)
    print(f"Records: {len(df)}")
    print(f"Warm-up runs: {warmup_runs}")
    print(f"Benchmark runs: {repeat_runs}")
    print(f"Minimum time: {min(timings):.8f} seconds")
    print(f"Maximum time: {max(timings):.8f} seconds")
    print(f"Average time: {statistics.mean(timings):.8f} seconds")
    print(f"Median time: {median_time:.8f} seconds")
    print(f"Throughput: {report['records_per_second']} records/sec")
    print(f"Memory change: {report['memory_change_mb']} MB")
    print(f"\nReport saved: {report_path}")


if __name__ == "__main__":
    main()
