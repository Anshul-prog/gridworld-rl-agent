"""PPO agent wrapping Stable-Baselines3, matching the project's Agent protocol.

See DECISION.md [PHASE-5-01] for why PPO (via SB3) rather than another
algorithm at this stage, now that DQN (agents/dqn.py) has established a
working baseline to compare against.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from envs.gridworld import GridWorldEnv
from evaluation.metrics import evaluate_agent
from utils.git_utils import get_git_hash

logger = logging.getLogger(__name__)

try:
    import wandb
    from wandb.integration.sb3 import WandbCallback
except ImportError:  # wandb is an optional runtime dependency for this class
    wandb = None
    WandbCallback = None


class PPOAgent:
    """A PPO agent wrapping Stable-Baselines3's `PPO` with an `MlpPolicy`.

    Exposes the project's standard `.act(obs, info) -> int` interface (see
    `evaluation/metrics.py::Agent`) directly — unlike `DQNAgent`, which
    needs a separate `DQNEvalAdapter` (`agents/dqn.py`) because SB3's
    `.predict()` already returns a plain action, so no bridging is needed
    here.
    """

    def __init__(self, env: GridWorldEnv, cfg: Mapping[str, Any]) -> None:
        """Construct the underlying SB3 `PPO` model.

        Args:
            env: The environment to train and evaluate on. Passed directly
                to SB3's `PPO`, which wraps it in a `DummyVecEnv`
                internally if it isn't already vectorized.
            cfg: A mapping with keys `"lr"`, `"n_steps"`, `"gamma"`,
                `"ent_coef"`, `"n_epochs"` — e.g. a plain dict built from
                an Optuna trial's sampled parameters, or loaded from a
                YAML config. Kept as a plain `Mapping` (not a Hydra
                `DictConfig`) so this class works identically regardless
                of which of those two sources constructed it.
        """
        self.env = env
        self.cfg_dict: dict[str, Any] = dict(cfg)
        self.model = PPO(
            "MlpPolicy",
            env,
            learning_rate=float(cfg["lr"]),
            n_steps=int(cfg["n_steps"]),
            gamma=float(cfg["gamma"]),
            ent_coef=float(cfg["ent_coef"]),
            n_epochs=int(cfg["n_epochs"]),
            verbose=0,
        )

    def _make_callback(self) -> BaseCallback | None:
        """Build a `WandbCallback` if wandb is installed AND currently initialized.

        Returns `None` (no callback) if `wandb` isn't installed, or is
        installed but `wandb.init()` was never called in this process —
        `wandb.run` is `None` until then.
        """
        if wandb is not None and wandb.run is not None:
            callback: BaseCallback = WandbCallback()
            return callback
        return None

    def train(self, total_timesteps: int) -> None:
        """Train the underlying PPO model for `total_timesteps` environment steps."""
        callback = self._make_callback()
        self.model.learn(total_timesteps=total_timesteps, callback=callback)

    def act(self, obs: NDArray[np.float32], info: dict[str, Any]) -> int:
        """Return the greedy (deterministic) action for `obs`. `info` is unused."""
        action, _ = self.model.predict(obs, deterministic=True)
        return int(action)

    def evaluate(self, env: GridWorldEnv, n_episodes: int = 100) -> dict[str, float]:
        """Evaluate this agent on `env` using the project's `evaluate_agent()`."""
        return evaluate_agent(self, env, n_episodes=n_episodes)

    def save(self, path: str) -> None:
        """Save the SB3 model to `path`, plus a `<path>.meta.json` provenance sidecar.

        SB3's own `.save()` owns the model archive format (a zip); rather
        than tamper with its internals, provenance metadata (git commit
        hash and the hyperparameters this agent was constructed with) is
        written to a separate `<path>.meta.json` file instead — the same
        two pieces of information `DQNAgent.save()` (agents/dqn.py)
        embeds directly in its checkpoint dict, just split across two
        files here since SB3 controls the `.zip` format. See DECISION.md
        [PHASE-6-01].
        """
        self.model.save(path)
        meta = {"commit": get_git_hash(), "config": self.cfg_dict}
        with open(f"{path}.meta.json", "w") as f:
            json.dump(meta, f, indent=2)

    def load(self, path: str) -> None:
        """Load a saved SB3 model from `path`, replacing the current model."""
        self.model = PPO.load(path, env=self.env)
