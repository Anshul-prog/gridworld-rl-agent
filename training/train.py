"""Main training script: DQN on GridWorldEnv, evaluated against Phase 2 baselines."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.tensorboard import SummaryWriter

from agents.dqn import DQNAgent, DQNEvalAdapter
from envs.gridworld import GridWorldEnv
from evaluation.metrics import evaluate_agent
from evaluation.reporting import format_comparison_table, infer_env_dims, load_baselines
from training.utils import set_seed, setup_logging
from utils.git_utils import get_git_hash

logger = logging.getLogger(__name__)


@hydra.main(config_path="../configs", config_name="dqn_default", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Train a DQN agent on GridWorldEnv per `cfg`, evaluating against baselines.

    Args:
        cfg: Hydra-composed config, matching `configs/dqn_default.yaml`.
    """
    setup_logging()
    logger.info("Git commit: %s", get_git_hash())
    set_seed(cfg.seed)

    # Resolved from this file's own location, not hydra.utils.get_original_cwd() —
    # that helper only works inside an active @hydra.main job-run context, which
    # breaks calling main() directly (e.g. via compose() + __wrapped__ in tests).
    # See DECISION.md [PHASE-4-01] and tests/test_training.py.
    project_root = Path(__file__).resolve().parent.parent
    log_dir = project_root / cfg.logging.log_dir
    model_dir = project_root / cfg.logging.model_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    baselines = load_baselines(project_root / "logs" / "baselines.json")

    env = GridWorldEnv()
    eval_env = GridWorldEnv()
    obs_dim, n_actions = infer_env_dims(env)

    # Converted to a plain dict (not left as a DictConfig) so it's both
    # torch.save()-safe and JSON-safe wherever it ends up — see
    # DECISION.md [PHASE-6-01].
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent = DQNAgent(
        obs_dim=obs_dim,
        n_actions=n_actions,
        lr=cfg.agent.lr,
        gamma=cfg.agent.gamma,
        epsilon_start=cfg.agent.epsilon_start,
        epsilon_end=cfg.agent.epsilon_end,
        epsilon_decay=cfg.agent.epsilon_decay,
        batch_size=cfg.agent.batch_size,
        buffer_capacity=cfg.agent.buffer_capacity,
        target_update_freq=cfg.agent.target_update_freq,
        device=device,
        cfg_dict=cfg_dict,
    )
    eval_adapter = DQNEvalAdapter(agent)

    writer: SummaryWriter | None = None
    if cfg.logging.tensorboard:
        run_name = f"dqn_{datetime.now():%Y%m%d_%H%M%S}"
        writer = SummaryWriter(log_dir=str(log_dir / run_name))

    best_eval_mean_reward = float("-inf")
    best_model_path = model_dir / "dqn_best.pt"

    obs, _ = env.reset(seed=cfg.seed)

    for episode in range(1, cfg.n_episodes + 1):
        episode_reward = 0.0
        episode_losses: list[float] = []
        episode_steps = 0
        terminated = False
        truncated = False

        while not (terminated or truncated):
            action = agent.act(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)

            # `done` for the Bellman target is `terminated` only, not
            # `terminated or truncated` — a truncated (timeout) transition
            # should still bootstrap off next_obs's value; only a true
            # terminal state (goal reached) should zero out the bootstrap
            # term. See FLOW.md Phase 1 [SEAM] on terminated vs truncated.
            agent.replay_buffer.push(obs, action, float(reward), next_obs, terminated)
            obs = next_obs

            episode_reward += float(reward)
            episode_steps += 1

            # train_step() internally no-ops (returns None) until the
            # buffer holds at least batch_size transitions, and internally
            # hard-updates the target network every target_update_freq
            # calls to itself — see agents/dqn.py and DECISION.md
            # [PHASE-3-01]. No separate agent.update_target() call is made
            # here to avoid double-triggering that same update on a second,
            # differently-phased counter.
            loss = agent.train_step()
            if loss is not None:
                episode_losses.append(loss)

        if writer is not None:
            mean_loss = (
                float(np.mean(episode_losses)) if episode_losses else float("nan")
            )
            writer.add_scalar("train/episode_reward", episode_reward, episode)
            writer.add_scalar("train/epsilon", agent.epsilon, episode)
            writer.add_scalar("train/loss", mean_loss, episode)
            writer.add_scalar("train/steps", episode_steps, episode)

        if episode % cfg.logging.eval_every == 0:
            eval_results = evaluate_agent(eval_adapter, eval_env, n_episodes=100)
            logger.info(
                "episode %d/%d eval_mean_reward=%.3f eval_success_rate=%.1f%% epsilon=%.3f",
                episode,
                cfg.n_episodes,
                eval_results["mean_reward"],
                eval_results["success_rate"] * 100,
                agent.epsilon,
            )

            if writer is not None:
                writer.add_scalar(
                    "eval/mean_reward", eval_results["mean_reward"], episode
                )
                writer.add_scalar(
                    "eval/success_rate", eval_results["success_rate"], episode
                )
                for baseline_name, baseline_metrics in baselines.items():
                    writer.add_scalar(
                        f"eval/baseline_{baseline_name}_mean_reward",
                        baseline_metrics["mean_reward"],
                        episode,
                    )
                    writer.add_scalar(
                        f"eval/baseline_{baseline_name}_success_rate",
                        baseline_metrics["success_rate"],
                        episode,
                    )

            if (
                cfg.logging.save_best
                and eval_results["mean_reward"] > best_eval_mean_reward
            ):
                best_eval_mean_reward = eval_results["mean_reward"]
                agent.save(str(best_model_path))
                logger.info(
                    "new best model saved: %s (mean_reward=%.3f)",
                    best_model_path,
                    best_eval_mean_reward,
                )

        obs, _ = env.reset()

    if writer is not None:
        writer.close()

    final_results = evaluate_agent(eval_adapter, eval_env, n_episodes=200)
    logger.info("Training complete - %d episodes", cfg.n_episodes)
    logger.info(
        "\n%s", format_comparison_table({**baselines, "DQN": final_results})
    )


if __name__ == "__main__":
    main()
