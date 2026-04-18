"""
baseline.py — Reproducible baseline: runs an LLM agent (via OpenAI API)
against all three DataCleanOps tasks and prints grader scores.

Usage
-----
  export OPENAI_API_KEY="sk-..."
  python baseline.py

  # Optional overrides
  export OPENAI_MODEL="gpt-4o-mini"          # default: gpt-4o-mini
  export DATACLEANOPS_URL="http://localhost:8000"   # default

The script interacts with the running inference.py server, so start it first:
  uvicorn inference:app --host 0.0.0.0 --port 8000

Output: prints a table of per-task scores and writes baseline_results.json.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List

import requests
from openai import OpenAI

# ── configuration ──────────────────────────────────────────────────────────

API_KEY    = os.environ.get("OPENAI_API_KEY", "")
MODEL      = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
ENV_URL    = os.environ.get("DATACLEANOPS_URL", "http://localhost:8000")
MAX_TURNS  = 12   # hard cap per episode to prevent runaway costs

TASK_LEVELS = ["easy", "medium", "hard"]

# ── valid actions for the LLM to choose from ──────────────────────────────

ACTION_SPACE = [
    {"type": "fill_missing",             "params": {"strategy": "median"}},
    {"type": "fill_missing",             "params": {"strategy": "mode"}},
    {"type": "remove_duplicates",        "params": {}},
    {"type": "normalize_types",          "params": {}},
    {"type": "standardize_text",         "params": {}},
    {"type": "handle_outliers",          "params": {"method": "clip"}},
    {"type": "drop_high_missing_columns","params": {"threshold": 0.5}},
]

SYSTEM_PROMPT = """
You are an expert data analyst. You are controlling a data-cleaning environment.

At each turn you receive the current observation (data quality metrics) and must
choose ONE action from the provided action space to improve data quality.

Observation fields:
  missing_values     — total NaN cells (lower is better)
  duplicates         — duplicate rows   (lower is better)
  inconsistent_types — columns with mixed types (lower is better)
  outlier_count      — IQR outliers     (lower is better)
  quality_score      — composite 0-100  (higher is better)
  step               — steps taken so far

Respond with ONLY a JSON object: {"action_index": <integer 0-6>}
where the integer is the index into the provided action space list.
Do not add explanation or markdown.
""".strip()

# ── helpers ────────────────────────────────────────────────────────────────

def _call(method: str, path: str, **kwargs) -> Dict:
    resp = requests.request(method, f"{ENV_URL}{path}", timeout=30, **kwargs)
    resp.raise_for_status()
    return resp.json()


def _llm_choose_action(
    client: OpenAI,
    obs: Dict[str, Any],
    history: List[Dict],
) -> Dict[str, Any]:
    """Ask the LLM to pick an action index given the current observation."""
    user_msg = (
        f"Current observation:\n{json.dumps(obs, indent=2)}\n\n"
        f"Action space (choose one by index):\n"
        + "\n".join(
            f"  {i}: {json.dumps(a)}"
            for i, a in enumerate(ACTION_SPACE)
        )
    )

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history[-6:]:          # keep last 3 round-trips for context
        messages.append({"role": "user",      "content": turn["user"]})
        messages.append({"role": "assistant", "content": turn["assistant"]})
    messages.append({"role": "user", "content": user_msg})

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.0,
        max_tokens=50,
    )
    raw = response.choices[0].message.content.strip()

    try:
        parsed = json.loads(raw)
        idx    = int(parsed.get("action_index", 0))
        idx    = max(0, min(idx, len(ACTION_SPACE) - 1))
    except Exception:
        idx = 0   # fallback: fill_missing

    return ACTION_SPACE[idx], raw


def run_task(client: OpenAI, level: str) -> Dict[str, Any]:
    """Run one full episode and return the grader result."""
    print(f"\n{'─'*60}")
    print(f"  Task: {level.upper()}")
    print(f"{'─'*60}")

    # reset
    obs = _call("POST", "/reset", json={"task_level": level})
    print(f"  Initial quality_score: {obs['quality_score']:.1f}")

    history: List[Dict] = []
    done = False
    step = 0

    while not done and step < MAX_TURNS:
        action, raw_reply = _llm_choose_action(client, obs, history)
        history.append({"user": f"obs={obs}", "assistant": raw_reply})

        result = _call("POST", "/step", json=action)
        obs    = result["observation"]
        reward = result["reward"]
        done   = result["done"]
        step  += 1

        print(
            f"  step {step:2d} | {action['type']:30s} | "
            f"reward={reward:+.4f} | quality={obs['quality_score']:.1f} | done={done}"
        )

    grade = _call("GET", "/grade")
    print(f"\n  ✓ Grader score: {grade['score']:.4f}  passed={grade['passed']}")
    return {
        "task_level": level,
        "steps":      step,
        "score":      grade["score"],
        "passed":     grade["passed"],
        "criteria":   grade["criteria"],
        "final_obs":  obs,
    }


# ── main ───────────────────────────────────────────────────────────────────

def main():
    if not API_KEY:
        print("ERROR: OPENAI_API_KEY environment variable not set.")
        sys.exit(1)

    # verify server is up
    try:
        health = _call("GET", "/health")
        print(f"Server status: {health}")
    except Exception as exc:
        print(f"ERROR: Cannot reach {ENV_URL} — {exc}")
        print("Start the server with: uvicorn inference:app --port 8000")
        sys.exit(1)

    client  = OpenAI(api_key=API_KEY)
    results = []

    for level in TASK_LEVELS:
        task_result = run_task(client, level)
        results.append(task_result)

    # ── summary table ──────────────────────────────────────────────────────
    print(f"\n{'═'*60}")
    print(f"  BASELINE RESULTS  (model={MODEL})")
    print(f"{'═'*60}")
    print(f"  {'Task':<8} {'Score':>6}  {'Passed':<7}  {'Steps':>5}")
    print(f"  {'─'*45}")
    total = 0.0
    for r in results:
        mark  = "✓" if r["passed"] else "✗"
        total += r["score"]
        print(f"  {r['task_level']:<8} {r['score']:>6.4f}  {mark:<7}  {r['steps']:>5}")
    mean = total / len(results)
    print(f"  {'─'*45}")
    print(f"  {'MEAN':<8} {mean:>6.4f}")
    print(f"{'═'*60}\n")

    # ── persist results ────────────────────────────────────────────────────
    output = {
        "model":        MODEL,
        "env_url":      ENV_URL,
        "task_results": results,
        "mean_score":   round(mean, 4),
    }
    out_path = os.path.join(os.path.dirname(__file__), "baseline_results.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()