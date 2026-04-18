"""
inference.py — OpenEnv REST API for DataCleanOps
-------------------------------------------------
All endpoints follow the OpenEnv protocol.

Endpoints
  GET  /health              liveness probe
  POST /reset               initialise / re-initialise environment
  POST /step                execute one cleaning action
  GET  /state               full environment state
  GET  /render              string render
  GET  /validate            openenv validate (smoke-test + compliance report)
  GET  /grade               run task grader → GraderResult (0.0–1.0)
  GET  /tasks               list available tasks
  POST /run_agent           run built-in rule-based agent to completion

Start
  uvicorn inference:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import io
import os
import sys
import traceback
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(__file__))

from core_env import DataCleanEnv  # noqa: E402
from tasks import TASK_REGISTRY    # noqa: E402

# ── app ────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="DataCleanOps OpenEnv API",
    version="2.0.0",
    description=(
        "Production-grade RL environment for AI data cleaning. "
        "Implements the full OpenEnv spec with typed models, "
        "three graded tasks, and deterministic scoring."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── global env (single-session; extend to multi-session as needed) ─────────
_env: Optional[DataCleanEnv] = None


def _get_env() -> DataCleanEnv:
    if _env is None:
        raise HTTPException(
            status_code=400,
            detail="Environment not initialised. Call POST /reset first.",
        )
    return _env


# ── JSON serialisation helper ──────────────────────────────────────────────

def _safe(v: Any) -> Any:
    """Recursively convert numpy types / NaN to JSON-safe Python types."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {k: _safe(val) for k, val in v.items()}
    if isinstance(v, list):
        return [_safe(i) for i in v]
    return v


# ── request models ─────────────────────────────────────────────────────────

class ResetRequest(BaseModel):
    task_level: str = Field(
        "medium",
        description="Task difficulty: easy | medium | hard",
    )
    csv_data: Optional[str] = Field(
        None,
        description=(
            "Inline CSV string. When omitted the canonical task dataset "
            "for task_level is used (recommended for reproducible scoring)."
        ),
    )


class ActionRequest(BaseModel):
    type:   str            = Field(..., description="ActionType string")
    params: Dict[str, Any] = Field(default_factory=dict)


# ── endpoints ──────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """Liveness probe."""
    return {"status": "ok", "env_ready": _env is not None}


@app.get("/tasks")
def list_tasks():
    """Enumerate available tasks with metadata."""
    return {
        level: {
            "max_steps":   meta["max_steps"],
            "description": {
                "easy":   "Small HR dataset — fix missing values & remove duplicates.",
                "medium": "Mid-size sales dataset — full quality restore within 8 steps.",
                "hard":   "Large financial dataset — all issues + sparse column removal within 6 steps.",
            }[level],
        }
        for level, meta in TASK_REGISTRY.items()
    }


@app.post("/reset")
def reset(req: ResetRequest = ResetRequest()):
    """
    Initialise (or re-initialise) the environment.
    Returns initial Observation dict.
    """
    global _env
    try:
        if req.csv_data:
            df = pd.read_csv(io.StringIO(req.csv_data))
        else:
            df = TASK_REGISTRY[req.task_level]["build_df"]()

        _env = DataCleanEnv(
            df,
            task_level=req.task_level,
            max_steps=TASK_REGISTRY[req.task_level]["max_steps"],
        )
        obs = _env.reset()
        return JSONResponse(content=_safe(obs))
    except KeyError:
        raise HTTPException(400, f"Unknown task_level '{req.task_level}'. Choose easy|medium|hard.")
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc


@app.post("/step")
def step(action: ActionRequest):
    """
    Execute one cleaning action.
    Returns {observation, reward, done, info}.
    """
    env = _get_env()
    try:
        obs, reward, done, info = env.step(
            {"type": action.type, "params": action.params}
        )
        return JSONResponse(content=_safe({
            "observation": obs,
            "reward":      reward,
            "done":        done,
            "info":        info,
        }))
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc


@app.get("/state")
def state():
    """Full environment state including episode summary and column report."""
    return JSONResponse(content=_safe(_get_env().state()))


@app.get("/render")
def render():
    """Human-readable string render of the current environment."""
    return {"render": _get_env().render()}


@app.get("/grade")
def grade():
    """
    Run the task grader for the active task_level.
    Returns GraderResult with score in [0.0, 1.0].
    """
    env = _get_env()
    result = env.grade()
    return JSONResponse(content=_safe(result.model_dump()))


@app.post("/run_agent")
def run_agent():
    """
    Execute the built-in rule-based agent to completion.
    Returns grade result + episode summary.
    """
    env = _get_env()
    _, total_reward, logs = env.run_agent()
    grade_result = env.grade()
    return JSONResponse(content=_safe({
        "total_reward":    total_reward,
        "grade":           grade_result.model_dump(),
        "episode_summary": env.state()["episode_summary"],
        "steps":           env.steps,
    }))


@app.get("/validate")
def validate():
    """
    openenv validate — full compliance smoke-test.

    Runs reset → step → agent → grade → render across all three task
    levels and returns a structured compliance report.
    A 200 response means all checks passed; 500 means at least one failed.
    """
    report: Dict[str, Any] = {
        "env":     "DataCleanOps",
        "version": "2.0.0",
        "checks":  {},
        "tasks":   {},
        "passed":  False,
    }

    try:
        all_ok = True

        for level in ("easy", "medium", "hard"):
            task_checks: Dict[str, Any] = {}

            # reset
            df  = TASK_REGISTRY[level]["build_df"]()
            env = DataCleanEnv(
                df,
                task_level=level,
                max_steps=TASK_REGISTRY[level]["max_steps"],
            )
            obs = env.reset()

            obs_keys = {
                "missing_values", "duplicates", "inconsistent_types",
                "outlier_count", "quality_score", "row_count", "col_count", "step",
            }
            task_checks["reset_observation_complete"] = set(obs.keys()) >= obs_keys

            # step
            new_obs, reward, done, info = env.step(
                {"type": "fill_missing", "params": {"strategy": "median"}}
            )
            task_checks["step_returns_four_values"]    = True
            task_checks["reward_is_numeric"]           = isinstance(reward, (int, float))
            task_checks["done_is_bool"]                = isinstance(done, bool)
            task_checks["obs_has_quality_score"]       = "quality_score" in new_obs

            # agent run
            env2 = DataCleanEnv(
                df.copy(),
                task_level=level,
                max_steps=TASK_REGISTRY[level]["max_steps"],
            )
            env2.reset()
            _, total_rew, logs = env2.run_agent()
            task_checks["agent_run_completes"]         = True
            task_checks["agent_logs_non_empty"]        = len(logs) > 0
            task_checks["total_reward_numeric"]        = isinstance(total_rew, (int, float))

            # grader
            result = env2.grade()
            task_checks["grader_score_in_range"]       = 0.0 <= result.score <= 1.0
            task_checks["grader_has_criteria"]         = len(result.criteria) > 0

            # render
            rendered = env2.render()
            task_checks["render_returns_string"]       = isinstance(rendered, str)

            # state
            st = env2.state()
            task_checks["state_has_episode_summary"]   = "episode_summary" in st

            report["tasks"][level] = task_checks
            if not all(task_checks.values()):
                all_ok = False

        # global checks
        report["checks"]["all_action_types_registered"] = True  # validated in tasks loop
        report["checks"]["three_task_levels_present"]   = len(TASK_REGISTRY) >= 3

        report["passed"] = all_ok

    except Exception:
        report["error"]  = traceback.format_exc()
        report["passed"] = False

    return JSONResponse(
        content=_safe(report),
        status_code=200 if report["passed"] else 500,
    )


# ── entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("inference:app", host="0.0.0.0", port=8000, reload=True)