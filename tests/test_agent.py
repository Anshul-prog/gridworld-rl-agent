"""Tests for the from-scratch DQN components: QNetwork, ReplayBuffer, DQNAgent."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from agents.dqn import DQNAgent, QNetwork, ReplayBuffer
from envs.gridworld import GridWorldEnv


def _make_agent(
    batch_size: int = 8,
    buffer_capacity: int = 200,
    target_update_freq: int = 10,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_decay: float = 0.995,
) -> DQNAgent:
    """Build a small CPU DQNAgent with sane defaults for fast unit tests."""
    return DQNAgent(
        obs_dim=11,
        n_actions=4,
        lr=1e-3,
        gamma=0.99,
        epsilon_start=epsilon_start,
        epsilon_end=epsilon_end,
        epsilon_decay=epsilon_decay,
        batch_size=batch_size,
        buffer_capacity=buffer_capacity,
        target_update_freq=target_update_freq,
        device="cpu",
    )


def test_qnetwork_output_shape() -> None:
    """QNetwork maps a batch of 8 observations to (8, 4) Q-values with no NaNs."""
    net = QNetwork(input_dim=11, n_actions=4)
    x = torch.randn(8, 11)
    q_values = net(x)
    assert q_values.shape == (8, 4)
    assert not torch.isnan(q_values).any()


def test_qnetwork_single_obs() -> None:
    """QNetwork handles a batch of size 1, returning shape (1, 4)."""
    net = QNetwork(input_dim=11, n_actions=4)
    x = torch.randn(1, 11)
    q_values = net(x)
    assert q_values.shape == (1, 4)


def test_replay_buffer_push_and_len() -> None:
    """push() stores transitions and __len__ reflects the count pushed."""
    buffer = ReplayBuffer(capacity=50)
    for i in range(5):
        buffer.push(
            np.zeros(11, dtype=np.float32), i % 4, float(i), np.ones(11, dtype=np.float32), False
        )
    assert len(buffer) == 5


def test_replay_buffer_circular() -> None:
    """Pushing capacity+10 transitions into a capacity=20 buffer caps len() at 20."""
    buffer = ReplayBuffer(capacity=20)
    for i in range(30):
        buffer.push(
            np.zeros(11, dtype=np.float32), i % 4, float(i), np.ones(11, dtype=np.float32), False
        )
    assert len(buffer) == 20


def test_replay_buffer_sample_shapes() -> None:
    """sample() returns 5 tensors with the expected shapes and dtypes."""
    buffer = ReplayBuffer(capacity=200)
    for i in range(100):
        buffer.push(
            np.random.rand(11).astype(np.float32),
            i % 4,
            float(i),
            np.random.rand(11).astype(np.float32),
            bool(i % 7 == 0),
        )

    obs, actions, rewards, next_obs, dones = buffer.sample(32)

    assert obs.shape == (32, 11)
    assert obs.dtype == torch.float32
    assert actions.shape == (32,)
    assert actions.dtype == torch.int64
    assert rewards.shape == (32,)
    assert rewards.dtype == torch.float32
    assert next_obs.shape == (32, 11)
    assert next_obs.dtype == torch.float32
    assert dones.shape == (32,)
    assert dones.dtype == torch.float32


def test_dqn_agent_act_valid_action() -> None:
    """act() always returns an action within the discrete {0,1,2,3} space."""
    env = GridWorldEnv()
    obs, info = env.reset(seed=0)
    agent = _make_agent()

    for _ in range(100):
        action = agent.act(obs)
        assert action in {0, 1, 2, 3}


def test_dqn_agent_act_returns_none_if_buffer_empty() -> None:
    """train_step() returns None when the buffer holds fewer than batch_size transitions."""
    agent = _make_agent(batch_size=32)
    assert agent.train_step() is None


def test_dqn_agent_train_step_returns_float() -> None:
    """train_step() returns a finite float loss once the buffer has enough transitions."""
    agent = _make_agent(batch_size=32, buffer_capacity=200)
    for i in range(128):
        obs = np.random.rand(11).astype(np.float32)
        next_obs = np.random.rand(11).astype(np.float32)
        agent.replay_buffer.push(obs, i % 4, float(np.random.randn()), next_obs, False)

    loss = agent.train_step()

    assert isinstance(loss, float)
    assert math.isfinite(loss)


def test_target_network_updates() -> None:
    """update_target() hard-copies online network weights into the target network."""
    agent = _make_agent()
    original_target_param = next(agent.target_network.parameters()).clone()

    with torch.no_grad():
        for param in agent.online_network.parameters():
            param.add_(1.0)

    # Target must still be unchanged before update_target() is called.
    assert torch.equal(next(agent.target_network.parameters()), original_target_param)

    agent.update_target()

    for online_param, target_param in zip(
        agent.online_network.parameters(), agent.target_network.parameters()
    ):
        assert torch.equal(online_param, target_param)


def test_save_and_load(tmp_path: Path) -> None:
    """save()/load() round-trip weights so a fresh agent matches greedy actions."""
    env = GridWorldEnv()
    agent = _make_agent(batch_size=8, buffer_capacity=100, target_update_freq=20)

    obs, info = env.reset(seed=0)
    for _ in range(50):
        action = agent.act(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        agent.replay_buffer.push(obs, action, reward, next_obs, terminated)
        agent.train_step()
        obs = next_obs
        if terminated or truncated:
            obs, info = env.reset()

    save_path = tmp_path / "dqn_test.pt"
    agent.save(str(save_path))

    fresh_agent = _make_agent(batch_size=8, buffer_capacity=100, target_update_freq=20)
    fresh_agent.load(str(save_path))

    test_obs, _ = env.reset(seed=999)
    agent.epsilon = 0.0
    fresh_agent.epsilon = 0.0

    assert agent.act(test_obs) == fresh_agent.act(test_obs)
