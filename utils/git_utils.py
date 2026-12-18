"""Git provenance helper, shared by agents/ and training/ alike.

Lives in this standalone `utils/` package — not `training/utils.py` — so
that `agents/` (which needs it for checkpoint provenance, see
`agents/dqn.py::DQNAgent.save()` and `agents/ppo_sb3.py::PPOAgent.save()`)
doesn't have to import from `training/`, which previously inverted the
project's intended dependency direction (`training/` depends on `agents/`,
never the reverse). See DECISION.md [PHASE-6-01] "layering fix".
"""

from __future__ import annotations

import subprocess
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_git_hash() -> str:
    """Return the short git commit hash of HEAD, or `"unknown"` if unavailable.

    Runs `git rev-parse --short HEAD` in the project root. Never raises —
    falls back to `"unknown"` if git isn't installed, this isn't a git
    repository, or the command otherwise fails, so callers (e.g.
    `DQNAgent.save()`, `PPOAgent.save()`) can always log or persist this
    value without adding their own error handling around it.

    Returns:
        The short (7-character) commit hash, or `"unknown"`.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=_PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return result.stdout.strip()
    except (
        subprocess.CalledProcessError,
        FileNotFoundError,
        subprocess.TimeoutExpired,
        OSError,
    ):
        return "unknown"
