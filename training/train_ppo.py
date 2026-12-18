"""Train PPO on GridWorldEnv using the best Optuna-tuned config (or defaults).

Prints a final 5-row comparison table: Random / Greedy / Oracle / DQN / PPO.
The DQN row is produced by loading and re-evaluating `models/dqn_best.pt`
fresh (same 200-episode protocol as PPO), for a fair, apples-to-apples
final comparison rather than trusting a possibly-stale logged number.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

from agents.dqn import DQNAgent, DQNEvalAdapter
from agents.ppo_sb3 import PPOAgent
from envs.gridworld import GridWorldEnv
from evaluation.metrics import evaluate_agent
from evaluation.reporting import format_comparison_table, infer_env_dims, load_baselines
from training.utils import set_seed, setup_logging
from utils.git_utils import get_git_hash

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BEST_CONFIG_PATH = PROJECT_ROOT / "configs" / "ppo_best.yaml"
DQN_MODEL_PATH = PROJECT_ROOT / "models" / "dqn_best.pt"
PPO_MODEL_PATH = PROJECT_ROOT / "models" / "ppo_best.zip"
BASELINES_PATH = PROJECT_ROOT / "logs" / "baselines.json"

TOTAL_TIMESTEPS = 150_000
N_EVAL_EPISODES = 200

# Used only if configs/ppo_best.yaml (written by training/tune.py) is
# missing - reasonable, commonly-used PPO defaults, not tuned for this env.
DEFAULT_CFG: dict[str, Any] = {
    "lr": 3e-4,
    "n_steps": 256,
    "gamma": 0.99,
    "ent_coef": 0.01,
    "n_epochs": 8,
}


def _load_ppo_config() -> dict[str, Any]:
    """Load `configs/ppo_best.yaml` if present, else fall back to `DEFAULT_CFG`."""
    if not BEST_CONFIG_PATH.exists():
        logger.warning(
            "%s not found - run `python -m training.tune` first. "
            "Falling back to default PPO hyperparameters: %s",
            BEST_CONFIG_PATH,
            DEFAULT_CFG,
        )
        return dict(DEFAULT_CFG)

    with open(BEST_CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)
    logger.info("Loaded PPO config from %s: %s", BEST_CONFIG_PATH, cfg)
    return dict(cfg)


def _evaluate_dqn(env: GridWorldEnv) -> dict[str, float] | None:
    """Load `models/dqn_best.pt` and evaluate it fresh, or None if missing.

    Returns None (with a logged warning) rather than raising, so a missing
    DQN checkpoint degrades the final table to 4 rows instead of crashing
    this script.
    """
    if not DQN_MODEL_PATH.exists():
        logger.warning(
            "%s not found - run `python -m training.train` first for a "
            "DQN comparison row. Continuing without it.",
            DQN_MODEL_PATH,
        )
        return None

    obs_dim, n_actions = infer_env_dims(env)
    dqn_agent = DQNAgent(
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
    dqn_agent.load(str(DQN_MODEL_PATH))
    adapter = DQNEvalAdapter(dqn_agent)

    return evaluate_agent(adapter, env, n_episodes=N_EVAL_EPISODES)


def main() -> None:
    """Train PPO, evaluate it, and print the full 5-agent comparison table."""
    setup_logging()

    cfg = _load_ppo_config()
    # cfg must be loaded first so its "seed" key (if present) is honored;
    # this is otherwise the very first substantive call in main(), before
    # any env/agent construction consumes randomness — previously missing
    # entirely, which is why two runs of the same tuned config produced
    # different results. See DECISION.md [PHASE-6-01].
    seed = cfg.get("seed", 42)
    set_seed(seed)

    logger.info("Git commit: %s", get_git_hash())
    baselines = load_baselines(BASELINES_PATH)

    train_env = GridWorldEnv()
    # set_seed() above seeds Python's random/numpy/torch global state, but
    # GridWorldEnv.np_random (used for hazard placement) is a SEPARATE,
    # independent RNG that gymnasium lazily seeds from OS entropy unless
    # reset(seed=...) is called explicitly — set_seed() alone does not
    # reach it. Seeding it once here, then letting SB3's internal
    # (unseeded) reset() calls during .learn() continue this same stream,
    # mirrors training/train.py's identical pattern for DQN. Without this,
    # PPO trains against a different, non-reproducible sequence of hazard
    # layouts on every run even with set_seed() called correctly — this
    # was the actual remaining cause of run-to-run PPO variance, confirmed
    # by two back-to-back runs still differing (6.136 vs 2.846 mean_reward)
    # with only set_seed() in place. See DECISION.md [PHASE-6-01].
    train_env.reset(seed=seed)
    agent = PPOAgent(train_env, cfg)

    logger.info("Training PPO for %d timesteps with cfg=%s", TOTAL_TIMESTEPS, cfg)
    agent.train(total_timesteps=TOTAL_TIMESTEPS)

    eval_env = GridWorldEnv()
    ppo_results = agent.evaluate(eval_env, n_episodes=N_EVAL_EPISODES)
    logger.info(
        "PPO final eval: mean_reward=%.3f success_rate=%.1f%%",
        ppo_results["mean_reward"],
        ppo_results["success_rate"] * 100,
    )

    PPO_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    agent.save(str(PPO_MODEL_PATH))
    logger.info("Model saved to %s", PPO_MODEL_PATH)

    dqn_results = _evaluate_dqn(GridWorldEnv())

    all_results: dict[str, dict[str, float]] = dict(baselines)
    if dqn_results is not None:
        all_results["DQN"] = dqn_results
    all_results["PPO"] = ppo_results

    logger.info("\n%s", format_comparison_table(all_results))


if __name__ == "__main__":
    main()
