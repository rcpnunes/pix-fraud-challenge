"""
Pix Fraud Challenge — Data Cleaning Module
============================================
Reusable functions for cleaning raw transaction data.
Handles nulls, duplicates, negative values, and inconsistent strings.
"""

import pandas as pd
import numpy as np


def assess_quality(df: pd.DataFrame) -> dict:
    """
    Runs a full data quality assessment and returns a summary dict.
    Useful for comparing quality issues across dataset versions.
    """
    n = len(df)
    summary = {
        "total_rows": n,
        "null_counts": df.isnull().sum()[df.isnull().sum() > 0].to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "negative_amounts": int((df["transaction_amount"] < 0).sum()),
        "negative_age": int((df["account_age_days"] < 0).sum()),
        "unique_states": int(df["account_state"].nunique()),
    }
    return summary


def print_quality_report(summary: dict) -> None:
    """Prints a formatted data quality report from an assessment dict."""
    print("=" * 50)
    print("DATA QUALITY REPORT")
    print("=" * 50)
    print(f"Total rows: {summary['total_rows']:,}")

    print(f"\n[1] NULLS")
    if summary["null_counts"]:
        for col, count in summary["null_counts"].items():
            pct = count / summary["total_rows"] * 100
            print(f"    {col}: {count:,} ({pct:.2f}%)")
    else:
        print("    None found.")

    print(f"\n[2] EXACT DUPLICATES: {summary['duplicate_rows']:,} "
          f"({summary['duplicate_rows'] / summary['total_rows'] * 100:.2f}%)")

    print(f"\n[3] NEGATIVE AMOUNTS: {summary['negative_amounts']:,} "
          f"({summary['negative_amounts'] / summary['total_rows'] * 100:.2f}%)")

    print(f"\n[4] NEGATIVE ACCOUNT AGE: {summary['negative_age']:,} "
          f"({summary['negative_age'] / summary['total_rows'] * 100:.2f}%)")

    print(f"\n[5] UNIQUE STATE VALUES: {summary['unique_states']}")


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Removes exact duplicate rows."""
    n_before = len(df)
    df = df.drop_duplicates()
    n_removed = n_before - len(df)
    print(f"  Removed {n_removed:,} duplicate rows ({n_removed / n_before * 100:.2f}%)")
    return df


def fix_negative_amounts(df: pd.DataFrame) -> pd.DataFrame:
    """Converts negative transaction amounts to absolute values."""
    mask = df["transaction_amount"] < 0
    n_fixed = mask.sum()
    df.loc[mask, "transaction_amount"] = df.loc[mask, "transaction_amount"].abs()
    print(f"  Fixed {n_fixed:,} negative transaction amounts")
    return df


def fix_negative_age(df: pd.DataFrame) -> pd.DataFrame:
    """Converts negative account_age_days to absolute values."""
    mask = df["account_age_days"] < 0
    n_fixed = mask.sum()
    df.loc[mask, "account_age_days"] = df.loc[mask, "account_age_days"].abs()
    print(f"  Fixed {n_fixed:,} negative account age values")
    return df


def clean_state(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardizes account_state values:
    - Strips whitespace
    - Uppercases
    - Removes trailing punctuation
    - Replaces placeholder values with NaN
    """
    n_unique_before = df["account_state"].nunique()

    df["account_state"] = df["account_state"].str.strip()
    df["account_state"] = df["account_state"].str.upper()
    df["account_state"] = df["account_state"].str.replace(".", "", regex=False)

    placeholders = ["", "N/A", "UNKNOWN", "-"]
    df.loc[df["account_state"].isin(placeholders), "account_state"] = np.nan

    n_unique_after = df["account_state"].nunique()
    n_nulls = df["account_state"].isnull().sum()

    print(f"  State values: {n_unique_before} → {n_unique_after} unique values ({n_nulls} nulls)")
    return df


def fill_nulls(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fills remaining null values with 'unknown'.
    Handles account_device, account_state, and pix_key_type (V2).
    """
    fill_cols = ["account_device", "account_state", "pix_key_type"]
    for col in fill_cols:
        if col in df.columns:
            n_nulls = df[col].isnull().sum()
            if n_nulls > 0:
                df[col] = df[col].fillna("unknown")
                print(f"  Filled {n_nulls:,} nulls in {col}")
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full cleaning pipeline. Applies all cleaning steps in order.
    This is the main entry point — call this on any dataset version.
    """
    print(f"Cleaning dataset ({len(df):,} rows)...")
    df = df.copy()

    df = remove_duplicates(df)
    df = fix_negative_amounts(df)
    df = fix_negative_age(df)
    df = clean_state(df)
    df = fill_nulls(df)

    remaining_nulls = df.isnull().sum().sum()
    print(f"\nCleaning complete: {len(df):,} rows, {remaining_nulls} remaining nulls")
    return df
