
import json
import random
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config/ecommerce/sentiment_settings.json"


POSITIVE_REVIEWS = [
    "Excellent quality and value for money.",
    "Very useful product and easy to use.",
    "Amazing quality. I am very satisfied.",
    "Works perfectly and meets my expectations.",
    "Great product. I would recommend it.",
    "Fast delivery and excellent packaging.",
    "Good quality and very comfortable to use.",
    "Worth buying. I am happy with this product.",
    "Fantastic experience and reliable performance.",
    "Excellent product with great features."
]

NEGATIVE_REVIEWS = [
    "Very poor quality and not worth the money.",
    "The product stopped working after a few days.",
    "Disappointed with the quality.",
    "Poor performance and difficult to use.",
    "Not satisfied with this purchase.",
    "The product arrived damaged.",
    "Bad experience. I would not recommend it.",
    "The quality is worse than expected.",
    "Does not work properly.",
    "Waste of money. Very disappointing."
]

NEUTRAL_REVIEWS = [
    "The product is average.",
    "It works as described.",
    "The quality is neither good nor bad.",
    "Received the product on time.",
    "It has basic features.",
    "The product is okay for regular use.",
    "Packaging was normal.",
    "The product matches the description.",
    "Nothing special about this product.",
    "It is an ordinary product."
]

PRODUCTS = [
    "Laptop",
    "Smartphone",
    "Headphones",
    "Wireless Mouse",
    "Keyboard",
    "Smart Watch",
    "Bluetooth Speaker",
    "USB Cable",
    "Power Bank",
    "Tablet",
    "Monitor",
    "Webcam",
    "Printer",
    "External Hard Drive",
    "Gaming Mouse"
]


def load_config():
    """Load and validate sentiment dataset configuration."""

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {CONFIG_PATH}"
        )

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = json.load(file)

    return config


def generate_dataset():
    """Generate a reproducible synthetic e-commerce review dataset."""

    config = load_config()

    dataset_config = config.get("dataset", {})

    total = dataset_config.get("target_records", 15000)
    seed = dataset_config.get("random_seed", 42)

    ratios = {
        "positive": dataset_config.get("positive_ratio", 0.40),
        "negative": dataset_config.get("negative_ratio", 0.35),
        "neutral": dataset_config.get("neutral_ratio", 0.25)
    }

    if not isinstance(total, int) or total <= 0:
        raise ValueError("target_records must be a positive integer.")

    if any(
        not isinstance(value, (int, float))
        or value < 0
        for value in ratios.values()
    ):
        raise ValueError("Sentiment ratios must be non-negative numbers.")

    if abs(sum(ratios.values()) - 1.0) > 0.000001:
        raise ValueError("Sentiment ratios must add up to 1.")

    if not PRODUCTS:
        raise ValueError("Product list cannot be empty.")

    templates = {
        "positive": POSITIVE_REVIEWS,
        "negative": NEGATIVE_REVIEWS,
        "neutral": NEUTRAL_REVIEWS
    }

    if any(not templates[label] for label in templates):
        raise ValueError("Review templates cannot be empty.")

    # Local seeded generator ensures reproducible synthetic data.
    rng = random.Random(seed)  # nosec B311

    counts = {
        label: int(total * ratio)
        for label, ratio in ratios.items()
    }

    # Adjust the final class to ensure the exact target record count.
    difference = total - sum(counts.values())
    counts["positive"] += difference

    records = []

    for sentiment, count in counts.items():
        for _ in range(count):

            # B311: Intentional randomness for synthetic data generation.
            product = rng.choice(PRODUCTS)  # nosec B311
            review = rng.choice(templates[sentiment])  # nosec B311

            records.append({
                "review_id": f"R{len(records) + 1:05d}",
                "product_name": product,
                "review_text": f"{product}: {review}",
                "sentiment": sentiment
            })

    rng.shuffle(records)  # nosec B311

    dataframe = pd.DataFrame(records)

    # Validate dataset structure.
    required_columns = {
        "review_id",
        "product_name",
        "review_text",
        "sentiment"
    }

    if not required_columns.issubset(dataframe.columns):
        raise ValueError("Required dataset columns are missing.")

    if len(dataframe) != total:
        raise ValueError("Generated record count is incorrect.")

    if dataframe.isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    if dataframe["review_id"].duplicated().any():
        raise ValueError("Duplicate review IDs detected.")

    if not dataframe["sentiment"].isin(ratios).all():
        raise ValueError("Invalid sentiment labels detected.")

    if (dataframe["review_text"].str.strip() == "").any():
        raise ValueError("Empty review text detected.")

    # Save generated dataset.
    output_path = ROOT / "data/ecommerce/product_reviews.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dataframe.to_csv(output_path, index=False)

    print("\nE-COMMERCE SENTIMENT DATASET")
    print("-" * 40)
    print(f"Total records : {len(dataframe)}")
    print(f"Positive      : {counts['positive']}")
    print(f"Negative      : {counts['negative']}")
    print(f"Neutral       : {counts['neutral']}")
    print(f"Missing values: {dataframe.isnull().sum().sum()}")
    print(f"Unique IDs    : {dataframe['review_id'].nunique()}")
    print(f"Output file   : {output_path}")

    print("\nSentiment distribution:")
    print(dataframe["sentiment"].value_counts())

    print("\nDataset preview:")
    print(dataframe.head(10).to_string(index=False))

    return dataframe


if __name__ == "__main__":
    generate_dataset()
