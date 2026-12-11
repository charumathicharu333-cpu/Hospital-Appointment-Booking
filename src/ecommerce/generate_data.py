
"""Generate a synthetic e-commerce catalogue with meaningful category labels."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "ecommerce" / "settings.json"

# Each product name belongs to its intended category.
CATEGORY_PRODUCTS = {
    "Electronics": [
        "Wireless Mouse", "Laptop Stand", "Smart Watch",
        "Headphones", "Keyboard", "USB Drive"
    ],
    "Clothing": [
        "Cotton Shirt", "Jeans", "Jacket",
        "T-Shirt", "Formal Trousers", "Dress"
    ],
    "Books": [
        "Python Guide", "Data Science Handbook", "Novel",
        "History Book", "Mathematics Textbook", "Programming Guide"
    ],
    "Home": [
        "Desk Lamp", "Storage Box", "Cushion",
        "Wall Clock", "Bedsheet", "Table Organizer"
    ],
    "Beauty": [
        "Face Cream", "Sunscreen", "Shampoo",
        "Lipstick", "Face Wash", "Body Lotion"
    ],
    "Sports": [
        "Football", "Running Shoes", "Yoga Mat",
        "Cricket Bat", "Skipping Rope", "Sports Bottle"
    ],
    "Toys": [
        "Building Blocks", "Toy Car", "Puzzle",
        "Doll", "Board Game", "Remote Control Toy"
    ],
    "Groceries": [
        "Coffee Beans", "Rice Pack", "Olive Oil",
        "Wheat Flour", "Green Tea", "Breakfast Cereal"
    ]
}

BRANDS = [
    "TechPro", "StyleHub", "HomePlus", "DailyNeeds",
    "SmartLife", "UrbanWear", "BookWorld", "FitZone"
]


def main():
    with open(CONFIG, "r", encoding="utf-8") as file:
        settings = json.load(file)

    count = settings["dataset"]["target_records"]
    seed = settings["dataset"]["random_seed"]
    categories = settings["categories"]

    if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
        raise ValueError("Invalid target record count")

    if set(categories) != set(CATEGORY_PRODUCTS):
        raise ValueError("Configured categories do not match product categories")

    rng = np.random.default_rng(seed)

    # Assign a category first, then select a product name from that category.
    assigned_categories = rng.choice(categories, count)

    product_names = [
        rng.choice(CATEGORY_PRODUCTS[category])
        for category in assigned_categories
    ]

    df = pd.DataFrame({
        "product_id": [f"P{i:05d}" for i in range(1, count + 1)],
        "product_name": product_names,
        "category": assigned_categories,
        "price": np.round(rng.uniform(49, 99999, count), 2),
        "stock": rng.integers(0, 1001, count),
        "rating": np.round(rng.uniform(1, 5, count), 1),
        "brand": rng.choice(BRANDS, count)
    })

    # Add a small amount of missing data for preprocessing practice.
    missing = max(1, count // 100)
    df.loc[rng.choice(count, missing, replace=False), "rating"] = np.nan
    df.loc[rng.choice(count, missing, replace=False), "brand"] = None

    # Keep the original products.csv unchanged.
    output = ROOT / "data" / "ecommerce" / "products_labeled.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)

    print("SYNTHETIC E-COMMERCE DATASET GENERATED")
    print("Records:", len(df))
    print("Columns:", len(df.columns))
    print("Missing values:", df.isna().sum().sum())
    print("Category counts:")
    print(df["category"].value_counts())
    print("Saved:", output)
    print("\nSample records:")
    print(df.head())


if __name__ == "__main__":
    main()
