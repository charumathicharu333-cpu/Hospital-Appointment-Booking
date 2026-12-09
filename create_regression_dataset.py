
import pandas as pd
from pathlib import Path

SOURCE = Path("data/appointments.csv")
OUTPUT = Path("data/regression/regression_appointments.csv")


def create_dataset():
    df = pd.read_csv(SOURCE)

    required = ["age", "department", "status"]
    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Synthetic demonstration values, not real patient data
    waiting_times = [2, 1, 4, 6, 3, 2, 5, 1, 7, 3]

    regression_df = df[["age", "department", "status"]].copy()
    regression_df["waiting_time_days"] = waiting_times

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    regression_df.to_csv(OUTPUT, index=False)

    print("Regression dataset created successfully!")
    print("Dataset shape:", regression_df.shape)
    print("\nSample data:")
    print(regression_df.head())
    print("\nSaved to:", OUTPUT)


if __name__ == "__main__":
    create_dataset()
