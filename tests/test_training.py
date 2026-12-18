"""Integration test: a short end-to-end run of training.train.main()."""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize

from training.train import main as train_main


@pytest.mark.slow
def test_training_short_run(tmp_path: Path) -> None:
    """A 50-episode training run completes and writes a checkpoint + TensorBoard event file."""
    model_dir = tmp_path / "models"
    log_dir = tmp_path / "logs"

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="dqn_default",
            overrides=[
                "n_episodes=50",
                "agent.buffer_capacity=500",
                "agent.batch_size=32",
                "logging.eval_every=25",
                f"logging.log_dir={log_dir.as_posix()}",
                f"logging.model_dir={model_dir.as_posix()}",
            ],
        )
        # train_main is wrapped by @hydra.main; .__wrapped__ is the raw,
        # undecorated function, callable directly with a composed cfg
        # instead of going through hydra.main's CLI/argv-driven job runner.
        train_main.__wrapped__(cfg)

    model_files = list(model_dir.glob("*.pt"))
    assert len(model_files) >= 1

    event_files = list(log_dir.rglob("events.out.tfevents*"))
    assert len(event_files) >= 1
