"""Evaluation metrics for measuring agent performance on GridWorldEnv."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from envs.gridworld import GridWorldEnv


class Agent(Protocol):
    """Structural interface every evaluated agent must satisfy."""

    def act(self, obs: NDArray[np.float32], info: dict[str, Any]) -> int:
        """Return a discrete action given the current observation and info dict."""
        ...


def evaluate_agent(
    agent: Agent,
    env: GridWorldEnv,
    n_episodes: int = 100,
    seed_offset: int = 0,
) -> dict[str, float]:
    """Run `agent` on `env` for `n_episodes` episodes and summarize performance.

    Each episode `i` resets the environment with `seed=seed_offset + i`, so
    calling this with the same `n_episodes` and `seed_offset` reproduces the
    exact same sequence of hazard layouts for any agent under comparison —
    this is what makes cross-agent comparisons fair.

    Args:
        agent: Any object exposing `.act(obs, info) -> int`.
        env: A GridWorldEnv instance to evaluate against.
        n_episodes: Number of episodes to run.
        seed_offset: Base seed; episode `i` resets with `seed_offset + i`.

    Returns:
        A dict with keys "mean_reward", "std_reward", "success_rate",
        "mean_steps", "std_steps". `success_rate` is the fraction of
        episodes that ended with `terminated=True` (goal reached, as
        opposed to `truncated=True`, a timeout).
    """
    episode_rewards: list[float] = []
    episode_steps: list[int] = []
    successes: list[bool] = []

    for episode_index in range(n_episodes):
        seed = seed_offset + episode_index
        obs, info = env.reset(seed=seed)
        terminated = False
        truncated = False
        total_reward = 0.0
        steps = 0

        while not (terminated or truncated):
            action = agent.act(obs, info)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            steps += 1

        episode_rewards.append(total_reward)
        episode_steps.append(steps)
        successes.append(terminated)

    return {
        "mean_reward": float(np.mean(episode_rewards)),
        "std_reward": float(np.std(episode_rewards)),
        "success_rate": float(np.mean(successes)),
        "mean_steps": float(np.mean(episode_steps)),
        "std_steps": float(np.std(episode_steps)),
    }
