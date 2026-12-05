"""
preprocess.py
-------------
Loads the CSV, checks quality, and builds the sklearn preprocessing object.

KEY CHANGE vs the old version: cleaning (imputation), scaling and one-hot
encoding now live inside a sklearn ColumnTransformer that is part of a
Pipeline. A Pipeline *learns* its settings (medians, categories, scaling)
from the TRAINING rows only and then re-uses them on test/new data. That:
  1. removes test-set leakage from imputation,
  2. means predict.py never has to re-implement the encoding by hand.
"""

from pathlib import Path
import sys

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (CATEGORICAL, FEATURE_SETS, LATE_TARGET, NUMERIC_DISPATCH,  # noqa: E402
                    LEAKY_FEATURES, ON_TIME_COL, RANDOM_STATE, TARGET, TEST_SIZE)
from features import engineer_features  # noqa: E402

REQUIRED_COLUMNS = ["shipment_id", "delivery_date", "day_of_week", "dispatch_hour",
                    "route_type", "weather", "traffic_index", "distance_km",
                    "shipment_volume", "number_of_stops", "fuel_cost", "delay_minutes",
                    "transportation_cost", "promised_time_min", TARGET, ON_TIME_COL]


def load_data(csv_path: Path) -> pd.DataFrame:
    """Read the CSV; parse the date column as real dates."""
    return pd.read_csv(csv_path, parse_dates=["delivery_date"])


def validate_data(df: pd.DataFrame) -> None:
    """Fail early with a clear message if the file is not what we expect."""
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")
    if (df["distance_km"] <= 0).any():
        raise ValueError("distance_km must be positive")
    if (df[TARGET] <= 0).any():
        raise ValueError("delivery_time_min must be positive")


def inspect_data(df: pd.DataFrame) -> None:
    """Print a short data-quality report."""
    print(f"[preprocess] Shape: {df.shape}")
    missing = df.isnull().sum()
    print("[preprocess] Missing values:",
          missing[missing > 0].to_dict() if missing.sum() else "none")
    # shipment_id is unique per row, so a plain df.duplicated() could never fire.
    dupes = df.drop(columns="shipment_id").duplicated().sum()
    print(f"[preprocess] Duplicate records (ignoring shipment_id): {dupes}")


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that are identical in everything except shipment_id."""
    before = len(df)
    out = df.loc[~df.drop(columns="shipment_id").duplicated()].copy()
    if len(out) != before:
        print(f"[preprocess] Dropped {before - len(out)} duplicate rows.")
    return out


def build_preprocessor(feature_set: str = "dispatch") -> ColumnTransformer:
    """Create the (unfitted) preprocessing step for a given feature set.

    numeric columns     -> fill gaps with the median, then standardize
    categorical columns -> fill gaps with the most common value, then one-hot
                           encode with drop='first' (avoids the dummy variable
                           trap) and handle_unknown='ignore' (a new category at
                           prediction time becomes all-zeros instead of crashing).
    """
    cols = FEATURE_SETS[feature_set]
    numeric = [c for c in cols if c in NUMERIC_DISPATCH or c in LEAKY_FEATURES]
    categorical = [c for c in cols if c in CATEGORICAL]

    numeric_pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                             ("scale", StandardScaler())])
    categorical_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                 ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore"))])
    return ColumnTransformer([("num", numeric_pipe, numeric),
                              ("cat", categorical_pipe, categorical)])


def prepare_data(csv_path: Path, random_state: int = RANDOM_STATE, verbose: bool = True) -> dict:
    """Load -> validate -> de-duplicate -> engineer features -> split 80/20.

    The split happens ONCE here; the test set is then left alone until the
    final evaluation of the chosen model.
    """
    df_raw = load_data(csv_path)
    validate_data(df_raw)
    if verbose:
        inspect_data(df_raw)
    df = engineer_features(remove_duplicates(df_raw)).reset_index(drop=True)
    df[LATE_TARGET] = 1 - df[ON_TIME_COL]

    idx_train, idx_test = train_test_split(df.index, test_size=TEST_SIZE, random_state=random_state)
    train_df, test_df = df.loc[idx_train], df.loc[idx_test]
    if verbose:
        print(f"[preprocess] Train: {len(train_df)} rows, Test: {len(test_df)} rows")
    return {"df": df, "train_df": train_df, "test_df": test_df}


def get_xy(df: pd.DataFrame, feature_set: str, target: str = TARGET):
    """Select the feature columns (X) and the target (y) from a table."""
    return df[FEATURE_SETS[feature_set]], df[target]
