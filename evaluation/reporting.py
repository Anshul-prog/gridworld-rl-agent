"""Shared reporting utilities: baseline loading, table formatting, env-space introspection.

Factored out once a 4th script (`training/train_ppo.py`, Phase 5) needed the
same `_load_baselines`/`_format_comparison_table`/`Box`-`Discrete` narrowing
logic that `training/train.py` and `evaluation/eval.py` had each been
carrying private copies of — see DECISION.md [PHASE-4-01] "What to Watch"
and [PHASE-5-01].
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from gymnasium.spaces import Box, Discrete

from envs.gridworld import GridWorldEnv

logger = logging.getLogger(__name__)

NAME_WIDTH = 10
COL_WIDTH = 14


def load_baselines(baselines_path: Path) -> dict[str, dict[str, float]]:
    """Load Phase 2 baseline results from a `baselines.json` path, if present.

    Args:
        baselines_path: Path to a `logs/baselines.json`-shaped file, as
            written by `evaluation/run_baselines.py`.

    Returns:
        The `"results"` mapping (agent name -> metrics dict), or an empty
        dict (with a logged warning) if the file doesn't exist yet.
    """
    if not baselines_path.exists():
        logger.warning(
            "%s not found - run `python -m evaluation.run_baselines` first "
            "for a baseline comparison. Continuing without it.",
            baselines_path,
        )
        return {}

    with open(baselines_path) as f:
        payload = json.load(f)
    results: dict[str, dict[str, float]] = payload["results"]
    return results


def format_comparison_table(results: dict[str, dict[str, float]]) -> str:
    """Format an `{agent_name: metrics}` mapping as an aligned multi-line table.

    Returns a string (rather than printing) so callers can log it as a
    single record — logging each row separately would interleave
    timestamp/level prefixes into the middle of the table and break its
    alignment. Iteration order of `results` is the row order, so callers
    control ordering by how they build the dict (e.g. baselines first,
    trained agents last).

    Args:
        results: Mapping from agent name to a metrics dict with keys
            "mean_reward", "std_reward", "success_rate", "mean_steps",
            "std_steps" (the shape `evaluate_agent()` returns).
    """
    header = (
        f"{'Agent':<{NAME_WIDTH}}"
        f"{'Mean Reward':>{COL_WIDTH}}"
        f"{'Std Reward':>{COL_WIDTH}}"
        f"{'Success Rate':>{COL_WIDTH}}"
        f"{'Mean Steps':>{COL_WIDTH}}"
        f"{'Std Steps':>{COL_WIDTH}}"
    )
    lines = [header, "-" * len(header)]
    for name, metrics in results.items():
        lines.append(
            f"{name:<{NAME_WIDTH}}"
            f"{metrics['mean_reward']:>{COL_WIDTH}.3f}"
            f"{metrics['std_reward']:>{COL_WIDTH}.3f}"
            f"{metrics['success_rate']:>{COL_WIDTH}.1%}"
            f"{metrics['mean_steps']:>{COL_WIDTH}.2f}"
            f"{metrics['std_steps']:>{COL_WIDTH}.2f}"
        )
    return "\n".join(lines)


def infer_env_dims(env: GridWorldEnv) -> tuple[int, int]:
    """Return `(obs_dim, n_actions)` inferred from `env`'s Box/Discrete spaces.

    `env.observation_space`/`.action_space` are statically typed as the
    generic `gym.Space` base class; this narrows them to the concrete
    `Box`/`Discrete` subclasses `GridWorldEnv` actually constructs, so
    `.shape`/`.n` access is mypy-clean at every call site instead of each
    one repeating the same `isinstance` asserts.
    """
    obs_space = env.observation_space
    action_space = env.action_space
    assert isinstance(obs_space, Box) and obs_space.shape is not None
    assert isinstance(action_space, Discrete)
    return int(obs_space.shape[0]), int(action_space.n)
