"""
core_env.py — DataCleanEnv: full OpenEnv-spec RL environment.
Compatible with Python 3.9+
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from env.action_executor import (
    drop_high_missing_columns,
    fill_missing,
    handle_outliers,
    normalize_types,
    remove_duplicates,
    standardize_text,
)
from env.reward_engine import (
    calculate_reward,
    compute_episode_summary,
    normalise_reward,
)
from env.validators import (
    compute_quality_score,
    count_duplicates,
    count_inconsistent_types,
    count_missing,
    count_outliers,
    get_column_report,
)
from models import (
    ActionType,
    GraderResult,
    TaskLevel,
)

logger = logging.getLogger("DataCleanOps")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


class DataCleanEnv:
    """OpenEnv-compatible RL environment for data cleaning."""

    _DEFAULT_MAX_STEPS: Dict[str, int] = {"easy": 5, "medium": 8, "hard": 6}

    def __init__(
        self,
        df: pd.DataFrame,
        task_level: str = "medium",
        max_steps: Optional[int] = None,
    ):
        if df is None or df.empty:
            raise ValueError("DataFrame must be non-empty.")

        self.original_df: pd.DataFrame = df.copy()
        self.df:          pd.DataFrame = df.copy()
        self.task_level:  str          = TaskLevel(task_level).value
        self.MAX_STEPS:   int          = (
            max_steps
            if max_steps is not None
            else self._DEFAULT_MAX_STEPS.get(task_level, 10)
        )

        self.steps:          int         = 0
        self.reward_history: List[float] = []
        self.step_logs:      List[Dict]  = []

        self._initial_quality: float          = compute_quality_score(self.df)
        self._initial_obs:     Dict[str, Any] = self._build_obs_dict()

        logger.info(
            "DataCleanEnv init | rows=%d cols=%d level=%s max_steps=%d",
            len(df), df.shape[1], task_level, self.MAX_STEPS,
        )

    # ── private ────────────────────────────────────────────────────────────

    def _build_obs_dict(self) -> Dict[str, Any]:
        return {
            "missing_values":     count_missing(self.df),
            "duplicates":         count_duplicates(self.df),
            "inconsistent_types": count_inconsistent_types(self.df),
            "outlier_count":      count_outliers(self.df),
            "quality_score":      compute_quality_score(self.df),
            "row_count":          len(self.df),
            "col_count":          self.df.shape[1],
            "step":               self.steps,
        }

    # ── OpenEnv core API ───────────────────────────────────────────────────

    def reset(self) -> Dict[str, Any]:
        """Reset to original dirty state. Returns initial observation dict."""
        self.df               = self.original_df.copy()
        self.steps            = 0
        self.reward_history   = []
        self.step_logs        = []
        self._initial_quality = compute_quality_score(self.df)
        self._initial_obs     = self._build_obs_dict()
        logger.info("Environment reset.")
        return self._build_obs_dict()

    def get_observation(self) -> Dict[str, Any]:
        """Return current quality metrics as a plain dict."""
        return self._build_obs_dict()

    def step(self, action: Dict[str, Any]) -> Tuple[Dict, float, bool, Dict]:
        """Execute one cleaning action. Returns (obs, reward, done, info)."""
        action_type = action.get("type", "")
        params      = action.get("params", {})

        before_obs = self._build_obs_dict()
        before_df  = self.df.copy()

        try:
            if action_type in (ActionType.FILL_MISSING, "fill_missing"):
                strategy = params.get("strategy", "median")
                self.df  = fill_missing(self.df, strategy=strategy)
                msg      = f"Filled missing values (strategy={strategy})"

            elif action_type in (ActionType.REMOVE_DUPLICATES, "remove_duplicates"):
                self.df = remove_duplicates(self.df)
                msg     = "Removed duplicate rows"

            elif action_type in (ActionType.NORMALIZE_TYPES, "normalize_types"):
                self.df = normalize_types(self.df)
                msg     = "Normalised column types"

            elif action_type in (ActionType.STANDARDIZE_TEXT, "standardize_text"):
                self.df = standardize_text(self.df)
                msg     = "Standardised text values"

            elif action_type in (ActionType.HANDLE_OUTLIERS, "handle_outliers"):
                method  = params.get("method", "clip")
                self.df = handle_outliers(self.df, method=method)
                msg     = f"Handled outliers (method={method})"

            elif action_type in (ActionType.DROP_HIGH_MISSING, "drop_high_missing_columns"):
                threshold = params.get("threshold", 0.5)
                self.df   = drop_high_missing_columns(self.df, threshold=threshold)
                msg       = f"Dropped columns with >{int(threshold * 100)}% missing"

            else:
                msg = f"Unknown action: {action_type}"
                logger.warning(msg)
                return self._build_obs_dict(), -5.0, False, {"message": msg}

        except Exception as exc:
            msg = f"Action '{action_type}' failed: {exc}"
            logger.error(msg)
            return self._build_obs_dict(), -10.0, False, {"message": msg}

        after_obs    = self._build_obs_dict()
        rows_removed = len(before_df) - len(self.df)

        raw_reward, breakdown = calculate_reward(
            before_missing    = before_obs["missing_values"],
            after_missing     = after_obs["missing_values"],
            before_duplicates = before_obs["duplicates"],
            after_duplicates  = after_obs["duplicates"],
            before_outliers   = before_obs["outlier_count"],
            after_outliers    = after_obs["outlier_count"],
            rows_removed      = rows_removed,
            original_rows     = len(before_df),
        )
        norm_reward = normalise_reward(raw_reward)

        self.steps += 1
        self.reward_history.append(raw_reward)
        self.step_logs.append({
            "step":           self.steps,
            "action":         action_type,
            "message":        msg,
            "reward":         raw_reward,
            "reward_norm":    norm_reward,
            "breakdown":      breakdown,
            "metrics_before": before_obs,
            "metrics_after":  after_obs,
        })
        logger.info("Step %d | %s | raw=%.4f norm=%.4f",
                    self.steps, action_type, raw_reward, norm_reward)

        done = self._is_done(after_obs)
        return after_obs, raw_reward, done, {"message": msg, "breakdown": breakdown}

    def _is_done(self, obs: Dict) -> bool:
        clean = (
            obs["missing_values"] == 0
            and obs["duplicates"]  == 0
            and obs["quality_score"] >= 90.0
        )
        return clean or self.steps >= self.MAX_STEPS

    # ── state & render ─────────────────────────────────────────────────────

    def state(self) -> Dict[str, Any]:
        summary = compute_episode_summary(self.reward_history)
        return {
            "observation":     self._build_obs_dict(),
            "steps":           self.steps,
            "max_steps":       self.MAX_STEPS,
            "task_level":      self.task_level,
            "reward_history":  self.reward_history,
            "episode_summary": summary,
            "column_report":   get_column_report(self.df),
            "initial_quality": self._initial_quality,
        }

    def render(self) -> str:
        obs = self._build_obs_dict()
        return (
            f"DataCleanEnv | Level={self.task_level} | "
            f"Step={self.steps}/{self.MAX_STEPS}\n"
            f"  Missing={obs['missing_values']}  "
            f"Duplicates={obs['duplicates']}  "
            f"Outliers={obs['outlier_count']}  "
            f"QualityScore={obs['quality_score']:.1f}/100"
        )

    # ── grader ─────────────────────────────────────────────────────────────

    def grade(self) -> GraderResult:
        from tasks import TASK_REGISTRY
        grader_fn = TASK_REGISTRY[self.task_level]["grader"]
        return grader_fn(self)

    # ── built-in agent ─────────────────────────────────────────────────────

    def run_agent(self) -> Tuple[pd.DataFrame, float, List[Dict]]:
        logger.info("AI Agent started (task=%s).", self.task_level)
        obs  = self._build_obs_dict()
        plan = []

        plan.append({"type": "drop_high_missing_columns", "params": {"threshold": 0.5}})

        if obs["missing_values"] > 0:
            plan.append({"type": "fill_missing", "params": {"strategy": "median"}})

        if obs["duplicates"] > 0:
            plan.append({"type": "remove_duplicates", "params": {}})

        if obs["inconsistent_types"] > 0:
            plan.append({"type": "normalize_types", "params": {}})

        if obs["outlier_count"] > 0:
            plan.append({"type": "handle_outliers", "params": {"method": "clip"}})

        plan.append({"type": "standardize_text", "params": {}})

        total_reward = 0.0
        for action in plan:
            if self.steps >= self.MAX_STEPS:
                break
            _, reward, done, _ = self.step(action)
            total_reward += reward
            if done:
                break

        logger.info("AI Agent done | total_raw=%.4f steps=%d", total_reward, self.steps)
        return self.df.copy(), round(total_reward, 4), self.step_logs