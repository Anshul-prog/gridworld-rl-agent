"""Reproducibility and logging utilities for training runs.

`get_git_hash()` used to live here but moved to `utils/git_utils.py`
(Phase 6 cleanup) — `agents/` needs it for checkpoint provenance, and
importing from `training/` inverted this project's intended dependency
direction (`training/` depends on `agents/`, never the reverse). See
DECISION.md [PHASE-6-01].
"""

from __future__ import annotations

import logging
import random

import numpy as np
import torch

logger = logging.getLogger(__name__)


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging format/level for the whole project.

    Idempotent in practice: `logging.basicConfig()` is a no-op if the root
    logger already has handlers, so calling this more than once (e.g. once
    from `train.py` and once from a test) does not duplicate log output.

    Args:
        level: Minimum log level that will be emitted (default `INFO`).
    """
    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=level,
    )


def set_seed(seed: int) -> None:
    """Seed every source of randomness used during training, for full reproducibility.

    Seeds Python's `random` module, NumPy's global RNG, and PyTorch (both
    CPU and, if available, all CUDA devices), and additionally forces
    cuDNN into deterministic mode (`torch.backends.cudnn.deterministic =
    True`, `torch.backends.cudnn.benchmark = False`) — cuDNN's autotuner
    otherwise picks convolution algorithms based on runtime benchmarking,
    which can vary run to run even with every RNG seeded identically. See
    DECISION.md [PHASE-6-01] for what each of these specifically catches.

    Args:
        seed: The seed value applied to all RNGs.
    """
    logger.info("Setting random seed: %d", seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
