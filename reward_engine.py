"""
env/reward_engine.py — Multi-component reward function with partial-progress signals.

Design goals
────────────
1. Every step yields a non-trivial signal (no sparse end-of-episode only).
2. Partial improvements are rewarded proportionally.
3. Destructive actions (mass row deletion) are penalised.
4. No-ops receive a small penalty to discourage padding.
5. Raw reward is normalised to [−1, 1] for the Reward.value field.
"""

from __future__ import annotations

import numpy as np


# ── component weights ──────────────────────────────────────────────────────
_W_MISSING   = 0.50   # missing-value improvement weight
_W_DUPLICATE = 0.30   # duplicate-row improvement weight
_W_OUTLIER   = 0.20   # outlier improvement weight

_PENALTY_DESTRUCTION = 15.0   # flat penalty when > 10 % of rows removed
_PENALTY_NO_OP       = 1.0    # penalty when absolutely nothing changed
_NORM_SCALE          = 50.0   # divisor used to squash raw → [−1, 1]


def calculate_reward(
    *,
    before_missing:    int,
    after_missing:     int,
    before_duplicates: int,
    after_duplicates:  int,
    before_outliers:   int,
    after_outliers:    int,
    rows_removed:      int,
    original_rows:     int,
) -> tuple[float, dict]:
    """
    Compute step reward and its per-component breakdown.

    Returns
    -------
    (raw_reward: float, breakdown: dict)
    """
    breakdown: dict = {}

    # ── partial-progress signals ───────────────────────────────────────────

    # Missing values: reward proportional to cells fixed
    missing_fixed              = max(0, before_missing - after_missing)
    breakdown["missing_reward"] = round(missing_fixed * _W_MISSING, 4)

    # Duplicates: reward proportional to rows de-duplicated
    dup_fixed                    = max(0, before_duplicates - after_duplicates)
    breakdown["duplicate_reward"] = round(dup_fixed * _W_DUPLICATE, 4)

    # Outliers: reward proportional to outliers resolved
    outlier_fixed               = max(0, before_outliers - after_outliers)
    breakdown["outlier_reward"]  = round(outlier_fixed * _W_OUTLIER, 4)

    gross = (
        breakdown["missing_reward"]
        + breakdown["duplicate_reward"]
        + breakdown["outlier_reward"]
    )

    # ── penalties ──────────────────────────────────────────────────────────

    # Destruction penalty — triggered when > 10 % of rows are removed
    breakdown["removal_penalty"] = 0.0
    if original_rows > 0:
        removal_ratio = rows_removed / original_rows
        if removal_ratio > 0.10:
            # Penalty scales with how destructive the action was
            breakdown["removal_penalty"] = round(
                -_PENALTY_DESTRUCTION * removal_ratio, 4
            )

    # No-op penalty — nothing improved at all
    breakdown["no_op_penalty"] = 0.0
    if gross == 0.0 and breakdown["removal_penalty"] == 0.0:
        breakdown["no_op_penalty"] = -_PENALTY_NO_OP

    raw = gross + breakdown["removal_penalty"] + breakdown["no_op_penalty"]
    breakdown["total_reward"] = round(raw, 4)

    return round(raw, 4), breakdown


def normalise_reward(raw: float, scale: float = _NORM_SCALE) -> float:
    """
    Map raw reward → [−1, 1] via tanh-like soft clamp.
    Keeps the sign and relative magnitude while bounding the range.
    """
    return float(np.tanh(raw / scale))


def compute_episode_summary(reward_history: list[float]) -> dict:
    """Aggregate statistics for a completed episode."""
    if not reward_history:
        return {
            "total_reward": 0.0,
            "mean_reward":  0.0,
            "max_reward":   0.0,
            "num_steps":    0,
        }
    arr = np.array(reward_history, dtype=float)
    return {
        "total_reward": round(float(arr.sum()),  4),
        "mean_reward":  round(float(arr.mean()), 4),
        "max_reward":   round(float(arr.max()),  4),
        "num_steps":    len(reward_history),
    }