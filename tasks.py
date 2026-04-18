"""
tasks.py — Three concrete data-cleaning tasks (easy → medium → hard).

Each task provides:
  • a dirty DataFrame via build_df()
  • a programmatic grader: grade(env) → GraderResult  (score 0.0–1.0)
  • clear, deterministic success / failure criteria

Task design
───────────
EASY   – Small HR dataset: fix missing values + remove duplicates.
          Success: missing == 0 AND duplicates == 0.

MEDIUM – Mid-size sales dataset: fix missing, deduplicate, normalize types,
          handle outliers, standardize text.
          Success: quality_score ≥ 85 within ≤ 8 steps.

HARD   – Large mixed financial dataset: all of the above PLUS drop high-missing
          columns, with a tight step budget (≤ 6) and data-preservation
          constraint (≤ 5 % rows removed).
          Score is graded continuously—partial marks for partial clean-up.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from models import GraderResult

if TYPE_CHECKING:
    from core_env import DataCleanEnv


# ══════════════════════════════════════════════════════════════════════════════
# DATASET BUILDERS
# ══════════════════════════════════════════════════════════════════════════════

def _easy_df() -> pd.DataFrame:
    """
    Small HR dataset (20 rows).
    Issues: ~15 % missing values, 3 duplicate rows, minor text casing.
    """
    rng = np.random.default_rng(42)
    n   = 20

    names  = ["Alice", "Bob", "Charlie", "Diana", "Eve",
              "Frank", "Grace", "Hank", "Iris", "Jack"] * 2
    ages   = rng.integers(22, 55, n).astype(float)
    salary = rng.integers(40_000, 95_000, n).astype(float)
    dept   = rng.choice(["Engineering", "Marketing", "HR", "Finance"], n)

    # inject missing
    for idx in [2, 7, 11, 15]:
        ages[idx] = np.nan
    salary[4] = np.nan

    df = pd.DataFrame({"name": names, "age": ages, "salary": salary, "department": dept})

    # inject duplicates (rows 0, 5, 10 are copies)
    df = pd.concat([df, df.iloc[[0, 5, 10]]], ignore_index=True)
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


def _medium_df() -> pd.DataFrame:
    """
    Mid-size sales dataset (120 rows).
    Issues: ~12 % missing, duplicates, object columns holding numeric data,
            outliers in revenue, text casing inconsistency.
    """
    rng = np.random.default_rng(7)
    n   = 120

    regions   = rng.choice(["North", "South", "East", "West"], n)
    products  = rng.choice(["Widget", "Gadget", "Doohickey", "Thingamajig"], n)
    revenue   = rng.normal(5_000, 800, n).round(2)
    units     = rng.integers(1, 200, n).astype(float)
    rep_names = [f"Rep_{i}" for i in rng.integers(1, 15, n)]

    # inject outliers
    for idx in [10, 45, 90]:
        revenue[idx] = 50_000.0

    # inject missing
    missing_idx = rng.choice(n, size=15, replace=False)
    revenue[missing_idx[:5]]  = np.nan
    units[missing_idx[5:10]]  = np.nan

    # simulate numeric-in-object column
    units_obj = [str(int(u)) if not np.isnan(u) else None for u in units]

    df = pd.DataFrame({
        "region":   regions,
        "product":  [p.lower() if i % 7 == 0 else p for i, p in enumerate(products)],
        "revenue":  revenue,
        "units":    units_obj,
        "rep":      rep_names,
    })

    # duplicate 8 rows
    dup_rows = df.sample(8, random_state=7)
    df = pd.concat([df, dup_rows], ignore_index=True)
    return df.sample(frac=1, random_state=7).reset_index(drop=True)


def _hard_df() -> pd.DataFrame:
    """
    Large mixed financial dataset (350 rows).
    Issues: ~20 % missing (including 2 mostly-empty columns), duplicates,
            numeric-in-object columns, heavy outliers, mixed text casing.
    Tight step budget (6) and data-preservation constraint make it challenging.
    """
    rng = np.random.default_rng(99)
    n   = 350

    accounts  = [f"ACC-{i:04d}" for i in rng.integers(1000, 9999, n)]
    amounts   = rng.normal(10_000, 2_500, n).round(2)
    risk      = rng.choice(["low", "medium", "HIGH", "Medium", "Low"], n)
    category  = rng.choice(["Loan", "deposit", "LOAN", "Deposit", "Credit"], n)
    tenure    = rng.integers(1, 120, n).astype(float)
    credit_sc = rng.integers(300, 850, n).astype(float)

    # heavy outliers
    for idx in [20, 80, 150, 220, 300]:
        amounts[idx] = 999_999.0
    for idx in [30, 100]:
        credit_sc[idx] = 1500.0

    # inject missing (~ 20 %)
    miss_amt = rng.choice(n, size=30, replace=False)
    amounts[miss_amt]    = np.nan
    miss_ten = rng.choice(n, size=25, replace=False)
    tenure[miss_ten]     = np.nan
    miss_csc = rng.choice(n, size=20, replace=False)
    credit_sc[miss_csc]  = np.nan

    # two mostly-empty columns (> 60 % missing)
    sparse_a = [rng.random() if rng.random() > 0.65 else None for _ in range(n)]
    sparse_b = [f"tag_{i}" if rng.random() > 0.70 else None for i in range(n)]

    # numeric-in-object column
    tenure_obj = [str(int(t)) if t is not None and not np.isnan(t) else None for t in tenure]

    df = pd.DataFrame({
        "account":    accounts,
        "amount":     amounts,
        "risk":       risk,
        "category":   category,
        "tenure":     tenure_obj,
        "credit_score": credit_sc,
        "sparse_metric": sparse_a,
        "sparse_tag":    sparse_b,
    })

    # 15 duplicate rows
    dup_rows = df.sample(15, random_state=99)
    df = pd.concat([df, dup_rows], ignore_index=True)
    return df.sample(frac=1, random_state=99).reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
# GRADERS
# ══════════════════════════════════════════════════════════════════════════════

def grade_easy(env: "DataCleanEnv") -> GraderResult:
    """
    EASY grader — binary + partial credit.

    Criteria (each 0 or 1, averaged):
      1. missing_values == 0        (weight 0.5)
      2. duplicates == 0            (weight 0.5)
    Bonus: perfect score if both met within ≤ 3 steps → no deduction.
    Penalty: −0.1 per step over 3 (soft cap at 0).
    """
    obs      = env.get_observation()
    initial  = env._initial_obs

    c_missing    = obs["missing_values"] == 0
    c_duplicates = obs["duplicates"]     == 0

    raw_score = 0.0
    raw_score += 0.5 if c_missing    else (
        0.25 if obs["missing_values"] < initial["missing_values"] else 0.0
    )
    raw_score += 0.5 if c_duplicates else (
        0.25 if obs["duplicates"] < initial["duplicates"] else 0.0
    )

    # step-efficiency penalty
    step_penalty = max(0.0, (env.steps - 3) * 0.05)
    score = max(0.0, min(1.0, raw_score - step_penalty))

    return GraderResult(
        task_level="easy",
        score=round(score, 4),
        passed=(c_missing and c_duplicates),
        criteria={
            "missing_cleared":    c_missing,
            "duplicates_cleared": c_duplicates,
        },
        details={
            "missing_values":  obs["missing_values"],
            "duplicates":      obs["duplicates"],
            "steps":           env.steps,
            "quality_score":   obs["quality_score"],
        },
    )


def grade_medium(env: "DataCleanEnv") -> GraderResult:
    """
    MEDIUM grader — quality-score threshold with step-budget constraint.

    Criteria:
      1. quality_score ≥ 85          (weight 0.4)
      2. missing_values == 0         (weight 0.2)
      3. duplicates == 0             (weight 0.2)
      4. outlier_count reduced ≥ 80% (weight 0.1)
      5. inconsistent_types == 0     (weight 0.1)
    Budget: 8 steps; each step over budget costs 0.03.
    """
    obs     = env.get_observation()
    initial = env._initial_obs
    BUDGET  = 8

    c_quality     = obs["quality_score"]      >= 85.0
    c_missing     = obs["missing_values"]     == 0
    c_duplicates  = obs["duplicates"]         == 0
    c_types       = obs["inconsistent_types"] == 0

    outlier_init  = max(initial["outlier_count"], 1)
    outlier_ratio = 1.0 - obs["outlier_count"] / outlier_init
    c_outliers    = outlier_ratio >= 0.80

    raw_score = (
        (0.40 if c_quality    else 0.40 * obs["quality_score"] / 85.0)
        + (0.20 if c_missing    else 0.0)
        + (0.20 if c_duplicates else 0.0)
        + (0.10 if c_outliers   else 0.10 * outlier_ratio / 0.80)
        + (0.10 if c_types      else 0.0)
    )

    step_penalty = max(0.0, (env.steps - BUDGET) * 0.03)
    score = max(0.0, min(1.0, raw_score - step_penalty))

    return GraderResult(
        task_level="medium",
        score=round(score, 4),
        passed=(c_quality and c_missing and c_duplicates),
        criteria={
            "quality_gte_85":       c_quality,
            "missing_cleared":      c_missing,
            "duplicates_cleared":   c_duplicates,
            "outliers_reduced_80pct": c_outliers,
            "types_consistent":     c_types,
        },
        details={
            "quality_score":      obs["quality_score"],
            "missing_values":     obs["missing_values"],
            "duplicates":         obs["duplicates"],
            "outlier_count":      obs["outlier_count"],
            "outlier_reduction":  round(outlier_ratio, 4),
            "steps":              env.steps,
        },
    )


def grade_hard(env: "DataCleanEnv") -> GraderResult:
    """
    HARD grader — all criteria + data-preservation + tight step budget.

    Criteria:
      1. quality_score ≥ 90              (weight 0.30)
      2. missing_values == 0             (weight 0.15)
      3. duplicates == 0                 (weight 0.15)
      4. outlier_count == 0              (weight 0.10)
      5. inconsistent_types == 0         (weight 0.10)
      6. high-missing columns dropped    (weight 0.10)
      7. ≤ 5 % rows removed              (weight 0.10)
    Budget: 6 steps; each step over costs 0.05.
    """
    obs     = env.get_observation()
    initial = env._initial_obs
    BUDGET  = 6

    c_quality    = obs["quality_score"]      >= 90.0
    c_missing    = obs["missing_values"]     == 0
    c_duplicates = obs["duplicates"]         == 0
    c_outliers   = obs["outlier_count"]      == 0
    c_types      = obs["inconsistent_types"] == 0

    # sparse columns (> 60 % missing) should have been dropped
    original_sparse = sum(
        1 for col in env.original_df.columns
        if env.original_df[col].isnull().mean() > 0.60
    )
    current_sparse = sum(
        1 for col in env.df.columns
        if env.df[col].isnull().mean() > 0.60
    )
    c_sparse_dropped = current_sparse < original_sparse

    # data preservation
    rows_removed_pct = (len(env.original_df) - len(env.df)) / max(len(env.original_df), 1)
    c_preservation   = rows_removed_pct <= 0.05

    raw_score = (
        (0.30 if c_quality       else 0.30 * obs["quality_score"] / 90.0)
        + (0.15 if c_missing       else 0.0)
        + (0.15 if c_duplicates    else 0.0)
        + (0.10 if c_outliers      else 0.0)
        + (0.10 if c_types         else 0.0)
        + (0.10 if c_sparse_dropped else 0.0)
        + (0.10 if c_preservation  else max(0.0, 0.10 * (1.0 - rows_removed_pct / 0.05)))
    )

    step_penalty = max(0.0, (env.steps - BUDGET) * 0.05)
    score = max(0.0, min(1.0, raw_score - step_penalty))

    return GraderResult(
        task_level="hard",
        score=round(score, 4),
        passed=(c_quality and c_missing and c_duplicates and c_outliers and c_preservation),
        criteria={
            "quality_gte_90":      c_quality,
            "missing_cleared":     c_missing,
            "duplicates_cleared":  c_duplicates,
            "outliers_cleared":    c_outliers,
            "types_consistent":    c_types,
            "sparse_cols_dropped": c_sparse_dropped,
            "data_preserved_95pct": c_preservation,
        },
        details={
            "quality_score":      obs["quality_score"],
            "missing_values":     obs["missing_values"],
            "duplicates":         obs["duplicates"],
            "outlier_count":      obs["outlier_count"],
            "rows_removed_pct":   round(rows_removed_pct * 100, 2),
            "sparse_cols_before": original_sparse,
            "sparse_cols_after":  current_sparse,
            "steps":              env.steps,
        },
    )


# ── convenience registry ───────────────────────────────────────────────────

TASK_REGISTRY = {
    "easy":   {"build_df": _easy_df,   "grader": grade_easy,   "max_steps": 5},
    "medium": {"build_df": _medium_df, "grader": grade_medium, "max_steps": 8},
    "hard":   {"build_df": _hard_df,   "grader": grade_hard,   "max_steps": 6},
}