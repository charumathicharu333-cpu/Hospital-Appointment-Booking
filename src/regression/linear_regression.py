
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_PATH = Path("data/regression/regression_appointments.csv")
MODEL_PATH = Path("models/hospital_regression.pkl")

FEATURES = ["age", "department", "status"]
TARGET = "waiting_time_days"


def train_model():
    start_time = time.perf_counter()

    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    required = FEATURES + [TARGET]
    if not set(required).issubset(df.columns):
        raise ValueError("Dataset is missing required columns")

    df = df[required].copy()

    if df.isnull().any().any():
        raise ValueError("Dataset contains missing values")

    if not df["age"].between(0, 120).all():
        raise ValueError("Invalid patient age")

    if not pd.api.types.is_numeric_dtype(df[TARGET]):
        raise ValueError("Target must be numeric")

    if not df[TARGET].between(0, 365).all():
        raise ValueError("Invalid waiting time")

    if len(df) < 5:
        raise ValueError("At least 5 records are required")

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    numeric_features = ["age"]
    categorical_features = ["department", "status"]

    preprocessing = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"),
         categorical_features),
        ("numbers", "passthrough", numeric_features)
    ])

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("regression", LinearRegression())
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mse = mean_squared_error(y_test, predictions)
    rmse = mse ** 0.5
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    elapsed = time.perf_counter() - start_time

    print("\n===== HOSPITAL REGRESSION RESULTS =====")
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print(f"MSE: {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"R2 Score: {r2:.4f}")
    print(f"Execution time: {elapsed:.4f} seconds")
    print("Model saved:", MODEL_PATH)


if __name__ == "__main__":
    train_model()
