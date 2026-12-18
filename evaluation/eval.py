"""Standalone CLI to evaluate a saved DQN checkpoint against Phase 2 baselines."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from agents.dqn import DQNAgent, DQNEvalAdapter
from envs.gridworld import GridWorldEnv
from evaluation.metrics import evaluate_agent
from evaluation.reporting import format_comparison_table, infer_env_dims, load_baselines
from training.utils import setup_logging

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _build_agent(obs_dim: int, n_actions: int) -> DQNAgent:
    """Build a DQNAgent for pure greedy inference.

    epsilon is fixed at 0.0 (start, end, and decay all no-ops), so `act()`
    is always greedy. The other hyperparameters (lr, gamma, batch_size,
    buffer_capacity, target_update_freq) are never exercised by this
    script — `load()` only touches network weights — but DQNAgent's
    constructor requires them, so they're set to match
    `configs/dqn_default.yaml`'s defaults for documentation purposes.
    """
    return DQNAgent(
        obs_dim=obs_dim,
        n_actions=n_actions,
        lr=0.001,
        gamma=0.99,
        epsilon_start=0.0,
        epsilon_end=0.0,
        epsilon_decay=1.0,
        batch_size=64,
        buffer_capacity=10000,
        target_update_freq=100,
        device="cpu",
    )


def _render_episodes(agent: DQNAgent, n_episodes: int = 3) -> None:
    """Render `n_episodes` full episodes in 'ansi' mode, logged step by step.

    Episodes are seeded (0, 1, ..., n_episodes-1) for reproducible renders.
    """
    env = GridWorldEnv(render_mode="ansi")
    for episode in range(n_episodes):
        obs, info = env.reset(seed=episode)
        terminated = False
        truncated = False
        step = 0
        episode_reward = 0.0

        logger.info("=== Render episode %d (seed=%d) ===\nstep 0:\n%s", episode, episode, env.render())

        while not (terminated or truncated):
            action = agent.act(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += float(reward)
            step += 1
            logger.info(
                "step %d (action=%d, reward=%.2f):\n%s", step, action, reward, env.render()
            )

        logger.info(
            "Episode %d finished: reward=%.3f steps=%d terminated=%s",
            episode,
            episode_reward,
            step,
            terminated,
        )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the evaluation script."""
    parser = argparse.ArgumentParser(
        description="Evaluate a saved DQN checkpoint against Phase 2 baselines."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to a saved DQN checkpoint (.pt), e.g. models/dqn_best.pt",
    )
    parser.add_argument(
        "--n-episodes", type=int, default=100, help="Number of evaluation episodes"
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Render 3 episodes in ansi mode to the log after evaluating",
    )
    return parser.parse_args()


def main() -> None:
    """Load a checkpoint, evaluate it, log a baseline comparison, optionally render."""
    setup_logging()
    args = parse_args()

    env = GridWorldEnv()
    obs_dim, n_actions = infer_env_dims(env)
    agent = _build_agent(obs_dim=obs_dim, n_actions=n_actions)
    agent.load(args.model_path)
    logger.info("Loaded checkpoint from %s", args.model_path)

    adapter = DQNEvalAdapter(agent)
    results = evaluate_agent(adapter, env, n_episodes=args.n_episodes)
    baselines = load_baselines(PROJECT_ROOT / "logs" / "baselines.json")

    logger.info(
        "Evaluation over %d episodes:\n%s",
        args.n_episodes,
        format_comparison_table({**baselines, "DQN": results}),
    )

    if args.render:
        _render_episodes(agent, n_episodes=3)


if __name__ == "__main__":
    main()
