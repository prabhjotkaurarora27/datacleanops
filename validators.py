"""
env/validators.py — Data quality metrics + all cleaning action implementations.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd


# ══════════════════════════════════════════════════════════════════════════════
# METRIC FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def count_missing(df: pd.DataFrame) -> int:
    """Total number of NaN / None cells in the DataFrame."""
    return int(df.isnull().sum().sum())


def count_duplicates(df: pd.DataFrame) -> int:
    """Number of fully duplicated rows."""
    return int(df.duplicated().sum())


def count_inconsistent_types(df: pd.DataFrame) -> int:
    """
    Columns stored as object dtype that contain a mix of numeric and
    non-numeric values (more than 0 but fewer than all non-null values
    are numeric).
    """
    count = 0
    for col in df.select_dtypes(include="object").columns:
        try:
            numeric_mask = pd.to_numeric(df[col], errors="coerce").notna()
            non_null     = df[col].notna().sum()
            numeric_ok   = numeric_mask.sum()
            if 0 < numeric_ok < non_null:
                count += 1
        except Exception:
            pass
    return count


def count_outliers(df: pd.DataFrame) -> int:
    """
    Cells in numeric columns that fall outside [Q1 − 1.5·IQR, Q3 + 1.5·IQR].
    Columns with zero IQR (constant) are skipped.
    """
    total = 0
    for col in df.select_dtypes(include=[np.number]).columns:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        total += int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())
    return total


def compute_quality_score(df: pd.DataFrame) -> float:
    """
    Composite quality score in [0, 100].

    Penalises missing values, duplicates, and type inconsistencies
    (rough row-level estimate) relative to total cells.
    """
    if df.empty:
        return 0.0
    total_cells  = df.shape[0] * df.shape[1]
    missing      = df.isnull().sum().sum()
    duplicates   = df.duplicated().sum()
    inconsistent = count_inconsistent_types(df) * df.shape[0]  # column × rows estimate
    issues       = missing + duplicates + inconsistent
    score        = (1 - issues / total_cells) * 100 if total_cells > 0 else 100.0
    return float(max(0.0, min(100.0, round(score, 2))))


def get_column_report(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """Per-column quality summary."""
    report: Dict[str, Dict[str, Any]] = {}
    for col in df.columns:
        missing_n = int(df[col].isnull().sum())
        report[col] = {
            "dtype":        str(df[col].dtype),
            "missing":      missing_n,
            "missing_pct":  round(missing_n / max(len(df), 1) * 100, 2),
            "unique":       int(df[col].nunique()),
            "non_null":     int(df[col].notna().sum()),
        }
    return report


# ══════════════════════════════════════════════════════════════════════════════
# CLEANING ACTIONS
# ══════════════════════════════════════════════════════════════════════════════

def fill_missing(df: pd.DataFrame, strategy: str = "median") -> pd.DataFrame:
    """
    Fill NaN values using the chosen strategy.

    strategy options: median | mean | mode | ffill | bfill | zero
    """
    df = df.copy()
    if strategy in ("median", "mean"):
        for col in df.select_dtypes(include=[np.number]).columns:
            fill_val = getattr(df[col], strategy)()
            df[col]  = df[col].fillna(fill_val)
        for col in df.select_dtypes(include="object").columns:
            mode = df[col].mode()
            df[col] = df[col].fillna(mode[0] if not mode.empty else "UNKNOWN")
    elif strategy == "mode":
        for col in df.columns:
            mode = df[col].mode()
            if not mode.empty:
                df[col] = df[col].fillna(mode[0])
    elif strategy == "ffill":
        df = df.ffill()
    elif strategy == "bfill":
        df = df.bfill()
    elif strategy == "zero":
        df = df.fillna(0)
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop fully duplicated rows and reset index."""
    return df.drop_duplicates().reset_index(drop=True)


def normalize_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Auto-convert object columns to numeric where > 50 % of non-null
    values can be parsed as numbers.
    """
    df = df.copy()
    for col in df.select_dtypes(include="object").columns:
        converted  = pd.to_numeric(df[col], errors="coerce")
        non_null   = df[col].notna().sum()
        numeric_ok = converted.notna().sum()
        if non_null > 0 and numeric_ok / non_null > 0.5:
            df[col] = converted
    return df


def standardize_text(df: pd.DataFrame) -> pd.DataFrame:
    """Strip, lowercase, and collapse whitespace in all string columns."""
    df = df.copy()
    for col in df.select_dtypes(include="object").columns:
        df[col] = (
            df[col]
            .astype(str)
            .str.strip()
            .str.lower()
            .str.replace(r"\s+", " ", regex=True)
        )
        df[col] = df[col].replace("nan", np.nan)
    return df


def handle_outliers(df: pd.DataFrame, method: str = "clip") -> pd.DataFrame:
    """
    Address IQR outliers in numeric columns.

    method: clip  — clamp values to [Q1−1.5·IQR, Q3+1.5·IQR]
            remove — drop rows containing any outlier value
    """
    df = df.copy()
    for col in df.select_dtypes(include=[np.number]).columns:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr     = q3 - q1
        if iqr == 0:
            continue
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        if method == "clip":
            df[col] = df[col].clip(lower=lower, upper=upper)
        elif method == "remove":
            df = df[(df[col] >= lower) & (df[col] <= upper)]
    return df.reset_index(drop=True)


def drop_high_missing_columns(df: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Drop columns where the fraction of missing values exceeds `threshold`."""
    df        = df.copy()
    keep_mask = df.isnull().mean() <= threshold
    return df.loc[:, keep_mask]