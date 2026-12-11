
"""Preprocessing utilities for e-commerce product classification."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler


@dataclass
class ProductData:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    class_names: list
    input_size: int


class ProductPreprocessor:
    """Fit preprocessing on training data and transform test data."""

    NUMERIC_COLUMNS = ["price", "stock", "rating"]
    CATEGORICAL_COLUMNS = ["product_name", "brand"]
    TARGET_COLUMN = "category"

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
            dtype=np.float32,
        )
        self.label_encoder = LabelEncoder()
        self.rating_median = None
        self.input_size = None

    def _prepare_features(self, frame):
        data = frame[
            self.NUMERIC_COLUMNS + self.CATEGORICAL_COLUMNS
        ].copy()

        for column in self.NUMERIC_COLUMNS:
            data[column] = pd.to_numeric(
                data[column], errors="coerce"
            )

        data["rating"] = data["rating"].fillna(
            self.rating_median
        )

        for column in self.CATEGORICAL_COLUMNS:
            data[column] = (
                data[column]
                .fillna("Unknown")
                .astype(str)
            )

        numeric = self.scaler.transform(
            data[self.NUMERIC_COLUMNS]
        ).astype(np.float32)

        categorical = self.encoder.transform(
            data[self.CATEGORICAL_COLUMNS]
        ).astype(np.float32)

        return np.concatenate(
            [numeric, categorical], axis=1
        ).astype(np.float32)

    def fit_transform(self, frame):
        required = (
            self.NUMERIC_COLUMNS
            + self.CATEGORICAL_COLUMNS
            + [self.TARGET_COLUMN]
        )

        missing = set(required) - set(frame.columns)
        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        data = frame[required].copy()
        data = data.dropna(subset=[self.TARGET_COLUMN])

        train_frame, test_frame = train_test_split(
            data,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=data[self.TARGET_COLUMN],
        )

        train_numeric = train_frame[
            self.NUMERIC_COLUMNS
        ].apply(pd.to_numeric, errors="coerce")

        self.rating_median = train_numeric[
            "rating"
        ].median()

        if pd.isna(self.rating_median):
            self.rating_median = 0.0

        train_numeric["rating"] = train_numeric[
            "rating"
        ].fillna(self.rating_median)

        for column in ["price", "stock"]:
            median = train_numeric[column].median()
            train_numeric[column] = train_numeric[
                column
            ].fillna(median)

        train_categories = train_frame[
            self.CATEGORICAL_COLUMNS
        ].copy()

        for column in self.CATEGORICAL_COLUMNS:
            train_categories[column] = (
                train_categories[column]
                .fillna("Unknown")
                .astype(str)
            )

        self.scaler.fit(train_numeric)
        self.encoder.fit(train_categories)

        self.label_encoder.fit(
            train_frame[self.TARGET_COLUMN].astype(str)
        )

        X_train = self._prepare_features(train_frame)
        X_test = self._prepare_features(test_frame)

        y_train = self.label_encoder.transform(
            train_frame[self.TARGET_COLUMN].astype(str)
        ).astype(np.int64)

        y_test = self.label_encoder.transform(
            test_frame[self.TARGET_COLUMN].astype(str)
        ).astype(np.int64)

        self.input_size = X_train.shape[1]

        return ProductData(
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            class_names=self.label_encoder.classes_.tolist(),
            input_size=self.input_size,
        )
