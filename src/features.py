"""
Pix Fraud Challenge — Feature Engineering Module
==================================================
Reusable functions for creating derived features and encoding.
Designed to be applied identically across dataset versions.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


# Columns with no predictive value — dropped before modeling
DROP_COLS = ["transaction_id", "internal_code", "transaction_datetime"]

# Columns to one-hot encode (low cardinality)
OHE_COLS = ["pix_key_type", "account_device"]

# Columns to label encode (high cardinality)
LE_COLS = ["org_id", "account_state"]


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extracts time-based features from transaction_datetime."""
    df["transaction_hour"] = df["transaction_datetime"].dt.hour
    df["transaction_dayofweek"] = df["transaction_datetime"].dt.dayofweek
    df["is_night"] = ((df["transaction_hour"] >= 0) & (df["transaction_hour"] < 5)).astype(int)
    df["is_weekend"] = (df["transaction_dayofweek"] >= 5).astype(int)
    return df


def add_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    """Creates amount-derived features."""
    df["amount_ratio"] = df["transaction_amount"] / (df["account_avg_transaction_amount"] + 1)
    df["log_transaction_amount"] = np.log1p(df["transaction_amount"])
    return df


def add_account_features(df: pd.DataFrame) -> pd.DataFrame:
    """Creates account-age derived features."""
    df["is_new_account"] = (df["account_age_days"] < 30).astype(int)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full feature engineering pipeline.
    Adds all derived features to the dataframe.
    """
    df = df.copy()
    df = add_temporal_features(df)
    df = add_amount_features(df)
    df = add_account_features(df)

    new_features = [
        "transaction_hour", "transaction_dayofweek", "is_night",
        "is_weekend", "amount_ratio", "log_transaction_amount", "is_new_account",
    ]
    print(f"Added {len(new_features)} engineered features: {new_features}")
    return df


def prepare_for_modeling(
    df: pd.DataFrame,
    le_org: LabelEncoder = None,
    le_state: LabelEncoder = None,
    fit: bool = True,
    reference_columns: list = None,
) -> tuple:
    """
    Prepares the dataframe for modeling:
    1. Drops non-predictive columns
    2. One-hot encodes low-cardinality categoricals
    3. Label encodes high-cardinality categoricals
    4. Aligns columns with reference (for V2 compatibility)

    Parameters
    ----------
    df : DataFrame with engineered features
    le_org : LabelEncoder for org_id (reused across versions)
    le_state : LabelEncoder for account_state (reused across versions)
    fit : if True, fit the encoders (V1). If False, transform only (V2).
    reference_columns : column list from training set to align V2 columns.

    Returns
    -------
    X : feature matrix
    y : target series
    le_org : fitted LabelEncoder for org_id
    le_state : fitted LabelEncoder for account_state
    """
    df_model = df.drop(columns=DROP_COLS, errors="ignore")

    # One-hot encode
    df_model = pd.get_dummies(df_model, columns=OHE_COLS, drop_first=True)

    # Label encode
    if le_org is None:
        le_org = LabelEncoder()
    if le_state is None:
        le_state = LabelEncoder()

    if fit:
        df_model["org_id"] = le_org.fit_transform(df_model["org_id"])
        df_model["account_state"] = le_state.fit_transform(df_model["account_state"])
    else:
        # Handle unseen labels gracefully
        df_model["org_id"] = df_model["org_id"].map(
            lambda x: x if x in le_org.classes_ else le_org.classes_[0]
        )
        df_model["org_id"] = le_org.transform(df_model["org_id"])

        df_model["account_state"] = df_model["account_state"].map(
            lambda x: x if x in le_state.classes_ else "unknown"
        )
        df_model["account_state"] = le_state.transform(df_model["account_state"])

    # Separate X and y
    y = df_model["is_fraud"]
    X = df_model.drop(columns=["is_fraud"])

    # Align columns with reference (V2 may have extra/missing dummies)
    if reference_columns is not None:
        missing_cols = set(reference_columns) - set(X.columns)
        extra_cols = set(X.columns) - set(reference_columns)

        for col in missing_cols:
            X[col] = 0
        X = X.drop(columns=[c for c in extra_cols if c in X.columns], errors="ignore")
        X = X[reference_columns]

    print(f"Model-ready: {X.shape[0]:,} rows x {X.shape[1]} features")
    return X, y, le_org, le_state
