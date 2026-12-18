"""DQN implemented from scratch: QNetwork, ReplayBuffer, and DQNAgent.

No external RL libraries are used here — only `torch` and `numpy`. This is
deliberate (see DECISION.md [PHASE-3-01]): the goal of this module is to
understand every moving part of DQN before Phase 5 reaches for
Stable-Baselines3.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from numpy.typing import NDArray

from utils.git_utils import get_git_hash

logger = logging.getLogger(__name__)


class QNetwork(nn.Module):
    """A 3-layer MLP mapping observations to per-action Q-values.

    Architecture: `input_dim -> 128 -> 128 -> n_actions`, with ReLU
    activations between layers and no activation on the output layer
    (Q-values are unbounded real numbers, not probabilities).
    """

    def __init__(self, input_dim: int, n_actions: int) -> None:
        """Build the 3 linear layers.

        Args:
            input_dim: Size of the flattened observation vector.
            n_actions: Number of discrete actions (size of the output layer).
        """
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute Q-values for a batch of observations.

        Args:
            x: Float tensor of shape `(batch_size, input_dim)`.

        Returns:
            Float tensor of shape `(batch_size, n_actions)` — one Q-value
            per action, unbounded (no output activation).
        """
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        output: torch.Tensor = self.fc3(x)
        return output


class ReplayBuffer:
    """A fixed-capacity circular buffer of `(obs, action, reward, next_obs, done)` transitions."""

    def __init__(self, capacity: int) -> None:
        """Allocate empty transition storage.

        Args:
            capacity: Maximum number of transitions retained. Once full,
                each new `push()` overwrites the oldest transition.
        """
        self.capacity = capacity
        self._obs: list[NDArray[np.float32]] = []
        self._actions: list[int] = []
        self._rewards: list[float] = []
        self._next_obs: list[NDArray[np.float32]] = []
        self._dones: list[bool] = []
        self._pos = 0

    def push(
        self,
        obs: NDArray[np.float32],
        action: int,
        reward: float,
        next_obs: NDArray[np.float32],
        done: bool,
    ) -> None:
        """Store one transition, overwriting the oldest entry once full.

        Args:
            obs: Observation before the action, shape `(obs_dim,)`.
            action: The discrete action taken.
            reward: The reward received.
            next_obs: Observation after the action, shape `(obs_dim,)`.
            done: Whether the episode ended after this transition
                (`terminated or truncated`).
        """
        obs_arr = np.asarray(obs, dtype=np.float32)
        next_obs_arr = np.asarray(next_obs, dtype=np.float32)

        if len(self._obs) < self.capacity:
            self._obs.append(obs_arr)
            self._actions.append(int(action))
            self._rewards.append(float(reward))
            self._next_obs.append(next_obs_arr)
            self._dones.append(bool(done))
        else:
            self._obs[self._pos] = obs_arr
            self._actions[self._pos] = int(action)
            self._rewards[self._pos] = float(reward)
            self._next_obs[self._pos] = next_obs_arr
            self._dones[self._pos] = bool(done)

        self._pos = (self._pos + 1) % self.capacity

    def sample(
        self, batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Uniformly sample a batch of transitions without replacement.

        Args:
            batch_size: Number of transitions to sample.

        Returns:
            A 5-tuple of CPU tensors `(obs, actions, rewards, next_obs, dones)`:
            `obs` and `next_obs` are float32 of shape `(batch_size, obs_dim)`,
            `actions` is int64 of shape `(batch_size,)`, `rewards` and `dones`
            are float32 of shape `(batch_size,)` (`dones` is 0.0/1.0).

        Raises:
            ValueError: If `batch_size` exceeds the number of stored transitions.
        """
        if batch_size > len(self):
            raise ValueError(
                f"Cannot sample {batch_size} transitions from a buffer of "
                f"size {len(self)}"
            )
        indices = np.random.choice(len(self), size=batch_size, replace=False)

        obs = torch.as_tensor(
            np.stack([self._obs[i] for i in indices]), dtype=torch.float32
        )
        actions = torch.as_tensor(
            [self._actions[i] for i in indices], dtype=torch.int64
        )
        rewards = torch.as_tensor(
            [self._rewards[i] for i in indices], dtype=torch.float32
        )
        next_obs = torch.as_tensor(
            np.stack([self._next_obs[i] for i in indices]), dtype=torch.float32
        )
        dones = torch.as_tensor([self._dones[i] for i in indices], dtype=torch.float32)

        return obs, actions, rewards, next_obs, dones

    def __len__(self) -> int:
        """Return the number of transitions currently stored (<= capacity)."""
        return len(self._obs)


class DQNAgent:
    """A from-scratch DQN agent: epsilon-greedy online network + Bellman-target training.

    Holds two `QNetwork` instances — an online network that is trained via
    gradient descent every `train_step()` call, and a target network that is
    periodically hard-copied from the online network (every
    `target_update_freq` calls to `train_step()`) and used, with gradients
    disabled, to compute stable Bellman targets.
    """

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        lr: float,
        gamma: float,
        epsilon_start: float,
        epsilon_end: float,
        epsilon_decay: float,
        batch_size: int,
        buffer_capacity: int,
        target_update_freq: int,
        device: str,
        cfg_dict: dict[str, Any] | None = None,
    ) -> None:
        """Build the online/target networks, optimizer, and replay buffer.

        Args:
            obs_dim: Size of the flattened observation vector.
            n_actions: Number of discrete actions.
            lr: Learning rate for the Adam optimizer over the online network.
            gamma: Discount factor used in the Bellman target.
            epsilon_start: Initial exploration rate.
            epsilon_end: Minimum exploration rate epsilon decays toward.
            epsilon_decay: Multiplicative decay factor applied to epsilon
                after every `act()` call (`epsilon *= epsilon_decay`, floored
                at `epsilon_end`).
            batch_size: Number of transitions sampled per `train_step()`.
            buffer_capacity: Capacity of the replay buffer.
            target_update_freq: Number of `train_step()` calls between hard
                target-network updates.
            device: Torch device string (e.g. `"cpu"` or `"cuda"`) both
                networks and sampled batches are placed on.
            cfg_dict: Optional plain-dict snapshot of the hyperparameters
                this agent was constructed with (e.g. a Hydra config
                converted via `OmegaConf.to_container()`). Stored as-is
                and written alongside the model weights and git commit
                hash by `save()`, so a checkpoint on disk carries enough
                metadata to reproduce the run that produced it — see
                DECISION.md [PHASE-6-01] and `scripts/reproduce.py`.
                Defaults to `None` for callers that only need to load an
                existing checkpoint for inference, not train and re-save.
        """
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.device = torch.device(device)
        self.cfg_dict = cfg_dict

        self.online_network = QNetwork(obs_dim, n_actions).to(self.device)
        self.target_network = QNetwork(obs_dim, n_actions).to(self.device)
        self.target_network.load_state_dict(self.online_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(self.online_network.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)

        self._train_step_count = 0

    def act(self, obs: NDArray[np.float32]) -> int:
        """Select an action using epsilon-greedy exploration.

        With probability `self.epsilon`, returns a uniformly random action.
        Otherwise, returns `argmax` over the online network's Q-values for
        `obs`. Epsilon is decayed (multiplicatively, floored at
        `epsilon_end`) after every call, whether the action taken was
        random or greedy.

        Args:
            obs: Observation, shape `(obs_dim,)`.

        Returns:
            The selected discrete action.
        """
        if np.random.rand() < self.epsilon:
            action = int(np.random.randint(0, self.n_actions))
        else:
            obs_tensor = torch.as_tensor(
                obs, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            with torch.no_grad():
                q_values = self.online_network(obs_tensor)
            action = int(torch.argmax(q_values, dim=1).item())

        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        return action

    def train_step(self) -> float | None:
        """Sample a batch and take one gradient step on the online network.

        Computes the Bellman target `r + gamma * max_a' Q_target(s', a') *
        (1 - done)` using the target network under `torch.no_grad()`,
        compares it against the online network's Q-value for the action
        actually taken via MSE loss, and backpropagates. Every
        `target_update_freq` calls, hard-updates the target network.

        Returns:
            The scalar loss value, or `None` if the replay buffer does not
            yet hold at least `batch_size` transitions.
        """
        if len(self.replay_buffer) < self.batch_size:
            return None

        obs, actions, rewards, next_obs, dones = self.replay_buffer.sample(
            self.batch_size
        )
        obs = obs.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_obs = next_obs.to(self.device)
        dones = dones.to(self.device)

        with torch.no_grad():
            next_q = self.target_network(next_obs).max(dim=1).values
            target = rewards + self.gamma * next_q * (1.0 - dones)

        current_q = self.online_network(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = F.mse_loss(current_q, target)

        self.optimizer.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]  # torch stub gap, see DECISION.md [PHASE-0-04]
        self.optimizer.step()

        self._train_step_count += 1
        if self._train_step_count % self.target_update_freq == 0:
            self.update_target()

        return float(loss.item())

    def update_target(self) -> None:
        """Hard-copy the online network's weights into the target network."""
        self.target_network.load_state_dict(self.online_network.state_dict())

    def save(self, path: str) -> None:
        """Save weights, git commit hash, and config to `path` (Phase 6 reproducibility).

        Writes `{"weights": state_dict, "commit": get_git_hash(), "config":
        self.cfg_dict}` rather than a bare state_dict, so the checkpoint
        alone carries enough metadata to know exactly what code and
        configuration produced it — see DECISION.md [PHASE-6-01].

        Note: this changes the on-disk format from earlier phases (a bare
        state_dict). Checkpoints saved before this change cannot be loaded
        by the current `load()` — see DECISION.md [PHASE-6-01] "Tradeoffs
        Accepted".
        """
        checkpoint = {
            "weights": self.online_network.state_dict(),
            "commit": get_git_hash(),
            "config": self.cfg_dict,
        }
        torch.save(checkpoint, path)

    def load(self, path: str) -> None:
        """Load a checkpoint into the online network, sync the target, and log provenance.

        Handles both checkpoint formats so older files keep working:
        the current format (a dict with `"weights"`, `"commit"`, and
        `"config"` keys, written by this version of `save()`) and the
        legacy format (a bare `state_dict`, written before Phase 6 added
        provenance metadata) — see DECISION.md [PHASE-6-01], "resolved
        via backward-compatible loader".

        Args:
            path: Path to a checkpoint written by either version of `save()`.
        """
        # weights_only=False: this checkpoint is our own format (either a
        # bare state_dict, or a dict of weights + a plain str + a plain
        # dict) — not an arbitrary/untrusted pickle. The restrictive
        # weights_only=True default is for loading files from sources you
        # don't control, which doesn't apply here.
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        if isinstance(checkpoint, dict) and "weights" in checkpoint:
            state_dict = checkpoint["weights"]
            commit = checkpoint.get("commit", "unknown")
        else:
            # Legacy format: checkpoint IS the state_dict directly.
            state_dict = checkpoint
            commit = "unknown (legacy checkpoint)"

        self.online_network.load_state_dict(state_dict)
        self.update_target()

        logger.info("Loaded checkpoint from %s (trained at commit %s)", path, commit)


class DQNEvalAdapter:
    """Adapts `DQNAgent.act(obs)` to the `Agent.act(obs, info)` Protocol.

    `evaluate_agent()` (evaluation/metrics.py) calls every agent uniformly
    as `agent.act(obs, info)`, matching the Phase 2 baseline agents
    (evaluation/baselines.py) and `PPOAgent` (agents/ppo_sb3.py, Phase 5).
    `DQNAgent.act()` intentionally takes only `obs` (see its docstring) —
    this adapter bridges the two. Previously duplicated privately in both
    `training/train.py` and `evaluation/eval.py`; consolidated here once
    `training/train_ppo.py` (Phase 5) needed it a third time — see
    DECISION.md [PHASE-4-01] "What to Watch" and [PHASE-5-01].
    """

    def __init__(self, agent: DQNAgent) -> None:
        """Wrap `agent` so it satisfies the two-argument Agent Protocol."""
        self._agent = agent

    def act(self, obs: NDArray[np.float32], info: dict[str, Any]) -> int:
        """Delegate to `DQNAgent.act(obs)`, ignoring `info`."""
        return self._agent.act(obs)
