"""Evaluate all Phase 2 baseline agents on GridWorldEnv and report results."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from envs.gridworld import GridWorldEnv
from evaluation.baselines import GreedyAgent, OracleAgent, RandomAgent
from evaluation.metrics import Agent, evaluate_agent
from training.utils import setup_logging

logger = logging.getLogger(__name__)

N_EPISODES = 200
SEED_OFFSET = 0
AGENT_SEED = 0

LOGS_DIR = Path(__file__).resolve().parent.parent / "logs"
RESULTS_PATH = LOGS_DIR / "baselines.json"

NAME_WIDTH = 10
COL_WIDTH = 14


def _build_agents() -> dict[str, Agent]:
    """Instantiate the 3 baseline agents with a fixed seed for reproducibility."""
    return {
        "Random": RandomAgent(seed=AGENT_SEED),
        "Greedy": GreedyAgent(seed=AGENT_SEED),
        "Oracle": OracleAgent(seed=AGENT_SEED),
    }


def _format_results_table(results: dict[str, dict[str, float]]) -> str:
    """Format a results table as a single multi-line string.

    Returns a string (rather than printing) so the caller can log it as one
    INFO record instead of interleaving timestamp/level prefixes into a table.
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


def main() -> None:
    """Evaluate all baselines and persist results to logs/baselines.json."""
    setup_logging()

    env = GridWorldEnv()
    agents = _build_agents()

    results: dict[str, dict[str, float]] = {}
    for name, agent in agents.items():
        results[name] = evaluate_agent(
            agent, env, n_episodes=N_EPISODES, seed_offset=SEED_OFFSET
        )

    logger.info(
        "GridWorldEnv baseline evaluation - %d episodes each\n\n%s",
        N_EPISODES,
        _format_results_table(results),
    )

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_episodes": N_EPISODES,
        "seed_offset": SEED_OFFSET,
        "agent_seed": AGENT_SEED,
        "results": results,
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2))
    logger.info("Results saved to %s", RESULTS_PATH)


if __name__ == "__main__":
    main()
