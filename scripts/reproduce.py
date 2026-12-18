"""CLI: print a reproduction report for a Hydra-based training run.

Given a Hydra output directory (as produced by a real `python -m
training.train` invocation, e.g. `outputs/2026-09-16/12-34-56/` — NOT the
`hydra.compose()` + `.__wrapped__()` path `tests/test_training.py` uses,
which never writes one), reads that run's composed config from
`.hydra/config.yaml` and the git commit hash embedded in its saved model
checkpoint, and prints exactly what's needed to reproduce it.

This targets `training/train.py` (the only Hydra-decorated entry point in
the project) specifically — `training/train_ppo.py` doesn't use
`@hydra.main` at all, so it has no `.hydra/` output directory to read; its
own provenance lives in `models/ppo_best.zip.meta.json` instead (see
`agents/ppo_sb3.py::PPOAgent.save()`).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import torch
import yaml

from training.utils import setup_logging
from utils.git_utils import get_git_hash

logger = logging.getLogger(__name__)


def _flatten_config(cfg: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten a nested config dict into dotted-key -> value pairs.

    E.g. `{"agent": {"lr": 0.001}}` -> `{"agent.lr": 0.001}`, matching
    Hydra's own override syntax (`python -m training.train agent.lr=0.001`).
    """
    flat: dict[str, Any] = {}
    for key, value in cfg.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(_flatten_config(value, full_key))
        else:
            flat[full_key] = value
    return flat


def _find_checkpoint(run_dir: Path) -> Path | None:
    """Find a `.pt` checkpoint under `run_dir`, if any.

    Checks `run_dir/models/*.pt` first (matching `training/train.py`'s
    `logging.model_dir` default of `"models/"`, which is only nested
    under the Hydra run directory if that config value was left relative
    while `hydra.job.chdir` was enabled), then falls back to searching
    `run_dir` recursively for any `.pt` file.
    """
    direct = sorted(run_dir.glob("models/*.pt"))
    if direct:
        return direct[0]
    nested = sorted(run_dir.rglob("*.pt"))
    return nested[0] if nested else None


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the reproduction report."""
    parser = argparse.ArgumentParser(
        description="Print a reproduction report for a Hydra training run."
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        required=True,
        help="Path to a Hydra output directory, e.g. outputs/2026-09-16/12-34-56",
    )
    return parser.parse_args()


def main() -> None:
    """Read a run's config and checkpoint metadata, and print a reproduction report."""
    setup_logging()
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()

    config_path = run_dir / ".hydra" / "config.yaml"
    if not config_path.exists():
        logger.warning(
            "%s not found - is %s a Hydra output directory? Expected a "
            ".hydra/config.yaml, written automatically by @hydra.main.",
            config_path,
            run_dir,
        )
        cfg: dict[str, Any] = {}
    else:
        with open(config_path) as f:
            cfg = yaml.safe_load(f) or {}

    checkpoint_path = _find_checkpoint(run_dir)
    trained_commit = "unknown"
    if checkpoint_path is None:
        logger.warning(
            "No .pt checkpoint found under %s - cannot report the commit "
            "hash the model was trained at.",
            run_dir,
        )
    else:
        # weights_only=False: this is our own DQNAgent.save() dict format
        # (weights + a plain str + a plain dict), a trusted, self-produced
        # file, not an arbitrary/untrusted pickle source.
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if isinstance(checkpoint, dict):
            trained_commit = checkpoint.get("commit", "unknown")

    current_commit = get_git_hash()
    flat_cfg = _flatten_config(cfg)
    overrides = " ".join(f"{key}={value}" for key, value in flat_cfg.items())

    report_lines = [f"Git commit: {trained_commit}", "Config used:"]
    report_lines.extend(f"  {key}: {value}" for key, value in flat_cfg.items())
    report_lines.append(f"To reproduce: python -m training.train {overrides}")
    logger.info("\n%s", "\n".join(report_lines))

    if (
        trained_commit != "unknown"
        and current_commit != "unknown"
        and trained_commit != current_commit
    ):
        logger.warning(
            "WARNING: current HEAD is %s, model was trained at %s",
            current_commit,
            trained_commit,
        )


if __name__ == "__main__":
    main()
