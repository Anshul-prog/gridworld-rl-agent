"""Record a side-by-side GIF of an untrained vs a trained DQN agent.

Both agents are rolled out on the *same* hazard layout (the same `reset`
seed), so the only difference between the two panels is the policy. The
untrained panel uses a freshly initialized `QNetwork` acting greedily,
which is what the agent's policy looks like before any gradient step.

Run as a module so the project packages are importable:

    python -m scripts.record_episode --out docs/media/trained_vs_untrained.gif
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Circle, Rectangle
from numpy.typing import NDArray
from PIL import Image

from agents.dqn import DQNAgent, QNetwork
from envs.gridworld import GridWorldEnv
from training.utils import setup_logging

logger = logging.getLogger(__name__)

Policy = Callable[[NDArray[np.float32]], int]

# Panel colours, kept consistent with notebooks/results_analysis.ipynb.
COLOR_EMPTY = "#f4f4f4"
COLOR_GRID = "#ffffff"
COLOR_HAZARD = "#d62728"
COLOR_GOAL = "#2ca02c"
COLOR_TRAIL = "#aec7e8"
COLOR_AGENT = "#1f77b4"
COLOR_FAIL = "#d62728"


@dataclass
class Rollout:
    """One recorded episode: geometry plus per-step progress.

    Attributes:
        hazards: The 5 hazard cells for this episode, as (x, y).
        positions: Agent position after each step, starting with the
            position at reset. Length is `total_steps + 1`.
        cumulative_rewards: Running reward total aligned with `positions`
            (the first entry is 0.0, before any step).
        reached_goal: True if the episode terminated on the goal cell.
        total_steps: Number of environment steps taken.
        total_reward: Sum of all step rewards.
    """

    hazards: list[tuple[int, int]]
    positions: list[tuple[int, int]]
    cumulative_rewards: list[float]
    reached_goal: bool
    total_steps: int
    total_reward: float


def greedy_policy(network: QNetwork) -> Policy:
    """Build a greedy (argmax-Q) policy from a Q-network.

    Args:
        network: The network to read Q-values from. Used in eval mode
            under `torch.no_grad()`.

    Returns:
        A callable mapping an observation to the highest-Q action.
    """
    network.eval()

    def act(obs: NDArray[np.float32]) -> int:
        with torch.no_grad():
            q_values = network(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return int(q_values.argmax(dim=1).item())

    return act


def roll_out(policy: Policy, seed: int, max_steps: int) -> Rollout:
    """Run one episode and record every position and reward.

    Args:
        policy: Maps an observation to an action.
        seed: Passed to `env.reset(seed=...)`, which fixes the hazard
            layout. The same seed gives both agents the same maze.
        max_steps: Stop after this many steps even if the environment has
            not terminated or truncated. Use this to keep a recording
            short; the environment's own limit is `GridWorldEnv.MAX_STEPS`.

    Returns:
        The completed `Rollout`.
    """
    env = GridWorldEnv()
    obs, info = env.reset(seed=seed)

    hazards = sorted(info["hazards"])
    positions = [info["agent_pos"]]
    cumulative_rewards = [0.0]
    total = 0.0
    reached_goal = False

    for _ in range(max_steps):
        action = policy(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total += float(reward)
        positions.append(info["agent_pos"])
        cumulative_rewards.append(total)
        if terminated or truncated:
            reached_goal = terminated
            break

    return Rollout(
        hazards=hazards,
        positions=positions,
        cumulative_rewards=cumulative_rewards,
        reached_goal=reached_goal,
        total_steps=len(positions) - 1,
        total_reward=total,
    )


def _draw_panel(ax: Axes, rollout: Rollout, frame: int, title: str) -> None:
    """Draw one agent's grid at a given frame index.

    Args:
        ax: The axes to draw into. Cleared before drawing.
        rollout: The episode being replayed.
        frame: Index into `rollout.positions`. Clamped to the last entry,
            so a finished episode holds on its final frame.
        title: Panel heading (the policy's name).
    """
    size = GridWorldEnv.GRID_SIZE
    index = min(frame, len(rollout.positions) - 1)
    position = rollout.positions[index]
    reward = rollout.cumulative_rewards[index]

    ax.clear()
    ax.set_xlim(-0.5, size - 0.5)
    ax.set_ylim(size - 0.5, -0.5)  # inverted: row y=0 on top, matching render()
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    for spine in ax.spines.values():
        spine.set_edgecolor("#cccccc")

    # Board.
    for y in range(size):
        for x in range(size):
            ax.add_patch(
                Rectangle(
                    (x - 0.5, y - 0.5),
                    1,
                    1,
                    facecolor=COLOR_EMPTY,
                    edgecolor=COLOR_GRID,
                    linewidth=1.0,
                )
            )

    # Where the agent has already been.
    for x, y in rollout.positions[: index + 1]:
        ax.add_patch(
            Rectangle(
                (x - 0.5, y - 0.5), 1, 1, facecolor=COLOR_TRAIL, edgecolor=COLOR_GRID
            )
        )

    for x, y in rollout.hazards:
        ax.add_patch(
            Rectangle(
                (x - 0.5, y - 0.5), 1, 1, facecolor=COLOR_HAZARD, edgecolor=COLOR_GRID
            )
        )

    goal_x, goal_y = GridWorldEnv.GOAL_POS
    ax.add_patch(
        Rectangle(
            (goal_x - 0.5, goal_y - 0.5),
            1,
            1,
            facecolor=COLOR_GOAL,
            edgecolor=COLOR_GRID,
        )
    )

    ax.add_patch(
        Circle(position, 0.32, facecolor=COLOR_AGENT, edgecolor="white", lw=1.5)
    )

    finished = index == len(rollout.positions) - 1
    if finished and rollout.reached_goal:
        status = f"solved in {rollout.total_steps} steps"
        status_color = COLOR_GOAL
    elif position == GridWorldEnv.START_POS and index > 0:
        status = "stuck at start"
        status_color = COLOR_FAIL
    else:
        status = "searching..."
        status_color = "#555555"

    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel(
        f"step {index:>3d}    reward {reward:>7.1f}\n{status}",
        fontsize=9,
        color=status_color,
        linespacing=1.5,
    )


def _legend_handles() -> list[Rectangle]:
    """Build the shared colour key shown beneath both panels."""
    return [
        Rectangle((0, 0), 1, 1, facecolor=COLOR_AGENT, label="agent"),
        Rectangle((0, 0), 1, 1, facecolor=COLOR_TRAIL, label="visited"),
        Rectangle((0, 0), 1, 1, facecolor=COLOR_HAZARD, label="hazard (blocks)"),
        Rectangle((0, 0), 1, 1, facecolor=COLOR_GOAL, label="goal"),
    ]


def build_frames(
    untrained: Rollout, trained: Rollout, episodes_trained: int, seed: int
) -> list[Image.Image]:
    """Render every frame of the side-by-side comparison.

    Args:
        untrained: Episode played by the randomly initialized network.
        trained: Episode played by the loaded checkpoint.
        episodes_trained: Episode count to quote in the trained panel's
            heading.
        seed: Env seed, quoted in the figure heading to make it explicit
            that both panels share one hazard layout.

    Returns:
        One PIL image per frame, longest episode setting the length.
    """
    n_frames = max(len(untrained.positions), len(trained.positions))
    frames: list[Image.Image] = []

    figure, axes = plt.subplots(1, 2, figsize=(7.4, 4.9), dpi=110)

    # Figure-level furniture is drawn once: re-adding it per frame would
    # stack duplicate legends, and re-running tight_layout per frame makes
    # the panels jitter as the caption text changes width.
    figure.suptitle(
        f"GridWorld 10x10 - identical hazard layout (seed {seed})",
        fontsize=10,
        color="#333333",
        y=0.97,
    )
    figure.legend(
        handles=_legend_handles(),
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, 0.005),
    )
    figure.subplots_adjust(left=0.04, right=0.96, top=0.86, bottom=0.17, wspace=0.12)

    # Bind an Agg canvas explicitly: it is headless (so this runs in CI with
    # no display) and it is the backend that exposes buffer_rgba().
    canvas = FigureCanvasAgg(figure)

    for frame in range(n_frames):
        _draw_panel(axes[0], untrained, frame, "Untrained (random weights)")
        _draw_panel(
            axes[1], trained, frame, f"Trained DQN ({episodes_trained:,} episodes)"
        )
        # matplotlib ships only partial stubs; these two are untyped.
        canvas.draw()  # type: ignore[no-untyped-call]
        rgba = np.asarray(canvas.buffer_rgba())  # type: ignore[no-untyped-call]
        frames.append(Image.fromarray(rgba[..., :3].copy()))
    plt.close(figure)

    return frames


def save_gif(frames: list[Image.Image], out_path: Path, fps: int) -> None:
    """Write frames to an optimized, looping GIF.

    Args:
        frames: Frames in order; the first becomes the cover image.
        out_path: Destination `.gif` path. Parent directories are created.
        fps: Playback rate, converted to a per-frame duration.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    palettized = [
        frame.convert("P", palette=Image.Palette.ADAPTIVE, colors=64)
        for frame in frames
    ]
    palettized[0].save(
        out_path,
        save_all=True,
        append_images=palettized[1:],
        duration=int(1000 / fps),
        loop=0,
        optimize=True,
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Record a trained vs untrained DQN comparison as a GIF."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/dqn_best.pt"),
        help="Trained DQN checkpoint to load.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/media/trained_vs_untrained.gif"),
        help="Output GIF path.",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Env reset seed (fixes the hazard layout)."
    )
    parser.add_argument(
        "--init-seed",
        type=int,
        default=0,
        help="Torch seed for the untrained network's random weights.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=45,
        help=(
            "Cap on recorded steps per agent, to keep the GIF short. The "
            "environment itself truncates at 200 steps."
        ),
    )
    parser.add_argument("--fps", type=int, default=6, help="GIF frame rate.")
    parser.add_argument(
        "--episodes-trained",
        type=int,
        default=3000,
        help="Episode count quoted in the trained panel's heading.",
    )
    return parser.parse_args()


def main() -> None:
    """Roll out both policies on one layout and write the comparison GIF."""
    args = parse_args()
    setup_logging()

    torch.manual_seed(args.init_seed)
    untrained_network = QNetwork(11, 4)

    agent = DQNAgent(
        obs_dim=11,
        n_actions=4,
        lr=1e-3,
        gamma=0.99,
        epsilon_start=0.0,
        epsilon_end=0.0,
        epsilon_decay=1.0,
        batch_size=64,
        buffer_capacity=1,
        target_update_freq=1,
        device="cpu",
    )
    agent.load(str(args.model_path))

    untrained = roll_out(greedy_policy(untrained_network), args.seed, args.max_steps)
    trained = roll_out(greedy_policy(agent.online_network), args.seed, args.max_steps)

    logger.info(
        "Untrained: %d steps, reward %.1f, goal=%s",
        untrained.total_steps,
        untrained.total_reward,
        untrained.reached_goal,
    )
    logger.info(
        "Trained:   %d steps, reward %.1f, goal=%s",
        trained.total_steps,
        trained.total_reward,
        trained.reached_goal,
    )

    frames = build_frames(untrained, trained, args.episodes_trained, args.seed)
    save_gif(frames, args.out, args.fps)
    size_kb = args.out.stat().st_size / 1024
    logger.info("Wrote %s (%d frames, %.0f KB)", args.out, len(frames), size_kb)


if __name__ == "__main__":
    main()
