"""Tests for GridWorldEnv against the real Gymnasium API contract."""

from __future__ import annotations

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from envs.gridworld import GridWorldEnv


def test_env_checker() -> None:
    """gymnasium's env_checker finds no API-contract violations in GridWorldEnv."""
    env = GridWorldEnv()
    check_env(env, warn=True, skip_render_check=True)


@pytest.mark.parametrize("seed", list(range(10)))
def test_reset_observation_shape(seed: int) -> None:
    """reset() always returns an (11,) float32 observation, across 10 seeds."""
    env = GridWorldEnv()
    obs, info = env.reset(seed=seed)
    assert obs.shape == (11,)
    assert obs.dtype == np.float32


@pytest.mark.parametrize("action", [0, 1, 2, 3])
def test_step_all_actions(action: int) -> None:
    """step() with every action returns correctly typed obs/reward/flags."""
    env = GridWorldEnv()
    env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(action)
    assert obs.shape == (11,)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)


def test_episode_terminates_within_max_steps() -> None:
    """A random-action rollout always ends within MAX_STEPS steps."""
    env = GridWorldEnv()
    env.reset(seed=123)
    terminated = False
    truncated = False
    steps = 0
    while not (terminated or truncated):
        action = env.action_space.sample()
        _, _, terminated, truncated, _ = env.step(action)
        steps += 1
    assert steps <= GridWorldEnv.MAX_STEPS
    assert terminated or truncated


def test_reward_structure() -> None:
    """Stepping into the goal from an adjacent cell yields reward >= 10.0 and terminates."""
    env = GridWorldEnv()
    env.reset(seed=0)
    env.agent_pos = np.array([8, 9], dtype=np.int64)
    env.hazard_positions = set()

    _, reward, terminated, _, _ = env.step(3)  # RIGHT: (8,9) -> (9,9)

    assert reward >= 10.0
    assert terminated is True


def test_hazard_collision_penalty() -> None:
    """Stepping into a known hazard blocks movement and applies reward <= -1.0."""
    env = GridWorldEnv()
    env.reset(seed=0)
    env.agent_pos = np.array([5, 5], dtype=np.int64)
    env.hazard_positions = {(6, 5)}

    _, reward, _, _, _ = env.step(3)  # RIGHT: (5,5) -> (6,5), a hazard

    assert reward <= -1.0
    assert tuple(int(v) for v in env.agent_pos) == (5, 5)


def test_render_ansi() -> None:
    """render() in 'ansi' mode returns a text grid containing A, G, and X."""
    env = GridWorldEnv(render_mode="ansi")
    env.reset(seed=0)
    env.agent_pos = np.array([5, 5], dtype=np.int64)
    env.hazard_positions = {(6, 5)}

    output = env.render()

    assert isinstance(output, str)
    assert "A" in output
    assert "G" in output
    assert "X" in output
