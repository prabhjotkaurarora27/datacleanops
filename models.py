"""
models.py — Typed Pydantic models for the full OpenEnv spec.
All action / observation / reward objects used by DataCleanOps live here.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ── enumerations ───────────────────────────────────────────────────────────

class ActionType(str, Enum):
    FILL_MISSING             = "fill_missing"
    REMOVE_DUPLICATES        = "remove_duplicates"
    NORMALIZE_TYPES          = "normalize_types"
    STANDARDIZE_TEXT         = "standardize_text"
    HANDLE_OUTLIERS          = "handle_outliers"
    DROP_HIGH_MISSING        = "drop_high_missing_columns"


class TaskLevel(str, Enum):
    EASY   = "easy"
    MEDIUM = "medium"
    HARD   = "hard"


class FillStrategy(str, Enum):
    MEDIAN = "median"
    MEAN   = "mean"
    MODE   = "mode"
    FFILL  = "ffill"
    BFILL  = "bfill"
    ZERO   = "zero"


class OutlierMethod(str, Enum):
    CLIP   = "clip"
    REMOVE = "remove"


# ── action ─────────────────────────────────────────────────────────────────

class Action(BaseModel):
    """
    A single cleaning action submitted to the environment.

    type   — one of ActionType
    params — optional key/value parameters, e.g. {"strategy": "median"}
    """
    type:   ActionType
    params: Dict[str, Any] = Field(default_factory=dict)

    model_config = {"use_enum_values": True}


# ── observation ────────────────────────────────────────────────────────────

class Observation(BaseModel):
    """
    Current state of the dataset as seen by the agent after each step.
    All counts refer to the *current* (post-action) DataFrame.
    """
    missing_values:     int   = Field(0,    description="Total missing cells")
    duplicates:         int   = Field(0,    description="Duplicate row count")
    inconsistent_types: int   = Field(0,    description="Columns with mixed numeric/string data")
    outlier_count:      int   = Field(0,    description="Cells flagged as outliers (IQR method)")
    quality_score:      float = Field(0.0,  description="Composite quality score 0–100")
    row_count:          int   = Field(0,    description="Current number of rows")
    col_count:          int   = Field(0,    description="Current number of columns")
    step:               int   = Field(0,    description="Step index within the episode")


# ── reward ─────────────────────────────────────────────────────────────────

class RewardBreakdown(BaseModel):
    """Per-component reward breakdown returned in step info."""
    missing_reward:    float = 0.0
    duplicate_reward:  float = 0.0
    outlier_reward:    float = 0.0
    removal_penalty:   float = 0.0
    no_op_penalty:     float = 0.0
    total:             float = 0.0


class Reward(BaseModel):
    """
    Normalised reward in [0, 1] plus a raw scalar and full breakdown.

    value     — normalised reward (0.0 – 1.0, used by graders)
    raw       — un-normalised scalar returned from calculate_reward()
    breakdown — per-component details
    """
    value:     float           = Field(..., ge=-1.0, le=1.0)
    raw:       float           = 0.0
    breakdown: RewardBreakdown = Field(default_factory=RewardBreakdown)


# ── step result ────────────────────────────────────────────────────────────

class StepResult(BaseModel):
    observation: Observation
    reward:      Reward
    done:        bool
    info:        Dict[str, Any] = Field(default_factory=dict)


# ── per-step log ───────────────────────────────────────────────────────────

class StepLog(BaseModel):
    step:            int
    action:          str
    reward_raw:      float
    reward_norm:     float
    breakdown:       RewardBreakdown
    metrics_before:  Observation
    metrics_after:   Observation
    message:         str = ""


# ── episode summary ────────────────────────────────────────────────────────

class EpisodeSummary(BaseModel):
    total_reward:        float
    normalised_reward:   float          = Field(..., description="Grader score 0.0–1.0")
    steps:               int
    avg_reward:          float
    peak_reward:         float
    final_quality_score: float
    improvement:         float          = Field(..., description="quality_score delta vs initial")
    task_level:          str
    logs:                List[StepLog]  = Field(default_factory=list)


# ── task grader result ─────────────────────────────────────────────────────

class GraderResult(BaseModel):
    task_level:  str
    score:       float = Field(..., ge=0.0, le=1.0, description="Grader score 0.0–1.0")
    passed:      bool
    criteria:    Dict[str, bool]   = Field(default_factory=dict)
    details:     Dict[str, Any]    = Field(default_factory=dict)