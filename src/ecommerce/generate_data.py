
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "ecommerce" / "settings.json"


def main():
    with open(CONFIG, "r", encoding="utf-8") as file:
        settings = json.load(file)

    count = settings["dataset"]["target_records"]
    rng = np.random.default_rng(settings["dataset"]["random_seed"])

    if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
        raise ValueError("Invalid target record count")

    names = [
        "Wireless Mouse", "Laptop Stand", "Smart Watch",
        "Cotton Shirt", "Running Shoes", "Python Guide",
        "Desk Lamp", "Face Cream", "Football",
        "Building Blocks", "Coffee Maker", "Headphones"
    ]

    brands = [
        "TechPro", "StyleHub", "HomePlus", "DailyNeeds",
        "SmartLife", "UrbanWear", "BookWorld", "FitZone"
    ]

    df = pd.DataFrame({
        "product_id": [f"P{i:05d}" for i in range(1, count + 1)],
        "product_name": rng.choice(names, count),
        "category": rng.choice(settings["categories"], count),
        "price": np.round(rng.uniform(49, 99999, count), 2),
        "stock": rng.integers(0, 1001, count),
        "rating": np.round(rng.uniform(1, 5, count), 1),
        "brand": rng.choice(brands, count)
    })

    missing = max(1, count // 100)
    df.loc[rng.choice(count, missing, replace=False), "rating"] = np.nan
    df.loc[rng.choice(count, missing, replace=False), "brand"] = None

    output = ROOT / settings["dataset"]["output_file"]
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)

    print("E-COMMERCE DATA GENERATION SUCCESSFUL")
    print("Records:", len(df))
    print("Columns:", len(df.columns))
    print("Missing values:", df.isna().sum().sum())
    print("Saved:", output)
    print(df.head())


if __name__ == "__main__":
    main()
