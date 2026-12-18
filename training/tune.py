"""Optuna hyperparameter search for PPO on GridWorldEnv.

See DECISION.md [PHASE-5-01] for why these specific search-space ranges and
why 50_000 timesteps per trial.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import optuna
import yaml

from agents.ppo_sb3 import PPOAgent
from envs.gridworld import GridWorldEnv
from training.utils import setup_logging

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BEST_CONFIG_PATH = PROJECT_ROOT / "configs" / "ppo_best.yaml"

TRIAL_TIMESTEPS = 50_000

# Written into configs/ppo_best.yaml alongside the tuned hyperparameters so
# training/train_ppo.py's set_seed(cfg.get("seed", 42)) call is reproducible
# by construction, not just by train_ppo.py's own fallback default — see
# DECISION.md [PHASE-6-01].
BEST_CONFIG_SEED = 42


def objective(trial: optuna.Trial, n_eval_episodes: int = 50) -> float:
    """Train PPO with one trial's sampled hyperparameters and return mean eval reward.

    Builds a fresh `GridWorldEnv` for training and a separate fresh one for
    evaluation (mirroring the train/eval env separation established in
    `training/train.py`, see DECISION.md [PHASE-3-02]), trains for
    `TRIAL_TIMESTEPS` environment steps, then evaluates with the project's
    standard `evaluate_agent()`.

    Args:
        trial: The Optuna trial providing the hyperparameter search space.
        n_eval_episodes: Number of episodes to evaluate the trained agent
            over after training.

    Returns:
        The trained agent's `mean_reward` over `n_eval_episodes` — the
        value Optuna's study tries to maximize.
    """
    cfg: dict[str, Any] = {
        "lr": trial.suggest_float("lr", 1e-5, 1e-3, log=True),
        "n_steps": trial.suggest_categorical("n_steps", [64, 128, 256, 512]),
        "gamma": trial.suggest_float("gamma", 0.9, 0.999),
        "ent_coef": trial.suggest_float("ent_coef", 1e-4, 0.1, log=True),
        "n_epochs": trial.suggest_categorical("n_epochs", [4, 8, 16]),
    }

    train_env = GridWorldEnv()
    agent = PPOAgent(train_env, cfg)
    agent.train(total_timesteps=TRIAL_TIMESTEPS)

    eval_env = GridWorldEnv()
    results = agent.evaluate(eval_env, n_episodes=n_eval_episodes)

    logger.info(
        "trial %d: cfg=%s -> mean_reward=%.3f success_rate=%.1f%%",
        trial.number,
        cfg,
        results["mean_reward"],
        results["success_rate"] * 100,
    )
    return results["mean_reward"]


def run_tuning(n_trials: int = 30) -> dict[str, Any]:
    """Run an Optuna study over `n_trials` trials and persist the best config.

    Args:
        n_trials: Number of trials to run.

    Returns:
        A dict of the best trial's hyperparameters (`lr`, `n_steps`,
        `gamma`, `ent_coef`, `n_epochs`) plus one extra `"best_value"` key
        holding the best trial's mean_reward, so callers (e.g. this
        module's `__main__` block) can report both without re-querying
        the `optuna.Study` object separately.
    """
    study = optuna.create_study(direction="maximize")
    study.optimize(lambda trial: objective(trial), n_trials=n_trials)

    best_params: dict[str, Any] = dict(study.best_params)

    BEST_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BEST_CONFIG_PATH, "w") as f:
        yaml.safe_dump({**best_params, "seed": BEST_CONFIG_SEED}, f, sort_keys=False)
    logger.info("Best config saved to %s", BEST_CONFIG_PATH)

    return {**best_params, "best_value": study.best_value}


if __name__ == "__main__":
    setup_logging()
    result = run_tuning(n_trials=30)
    best_value = result.pop("best_value")
    logger.info("Best params: %s", result)
    logger.info("Best value (mean_reward): %.3f", best_value)
