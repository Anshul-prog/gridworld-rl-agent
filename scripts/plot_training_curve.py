"""Plot DQN reward vs episode from a TensorBoard run directory.

Reads the scalars `training/train.py` writes (`train/episode_reward`,
`train/epsilon`, the periodic `eval/*` series and the fixed baseline
reference lines) and renders them as a single PNG.

Run as a module so the project packages are importable:

    python -m scripts.plot_training_curve --out docs/media/reward_curve.png
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from training.utils import setup_logging

logger = logging.getLogger(__name__)

COLOR_RAW = "#c6dbef"
COLOR_SMOOTH = "#1f77b4"
COLOR_EVAL = "#ff7f0e"
COLOR_ORACLE = "#2ca02c"
COLOR_GREEDY = "#9467bd"
COLOR_RANDOM = "#d62728"
COLOR_EPSILON = "#7f7f7f"


def latest_run_dir(log_root: Path) -> Path:
    """Find the most recent `dqn_*` run directory under `log_root`.

    Args:
        log_root: Directory holding timestamped run subdirectories.

    Returns:
        The lexicographically last `dqn_*` directory, which is also the
        most recent because run names are timestamped `dqn_%Y%m%d_%H%M%S`.

    Raises:
        FileNotFoundError: If no `dqn_*` directory exists.
    """
    candidates = sorted(path for path in log_root.glob("dqn_*") if path.is_dir())
    if not candidates:
        raise FileNotFoundError(
            f"No dqn_* run directories under {log_root}. "
            "Train first: python -m training.train"
        )
    return candidates[-1]


def load_scalars(
    run_dir: Path,
) -> dict[str, tuple[NDArray[np.int64], NDArray[np.float64]]]:
    """Read every scalar series from a TensorBoard run directory.

    Args:
        run_dir: Directory containing one or more `events.out.tfevents.*`
            files.

    Returns:
        A mapping of tag to `(steps, values)` arrays.
    """
    accumulator = EventAccumulator(str(run_dir))
    accumulator.Reload()

    series: dict[str, tuple[NDArray[np.int64], NDArray[np.float64]]] = {}
    for tag in accumulator.Tags()["scalars"]:
        events = accumulator.Scalars(tag)
        steps = np.array([event.step for event in events], dtype=np.int64)
        values = np.array([event.value for event in events], dtype=np.float64)
        series[tag] = (steps, values)
    return series


def rolling_mean(values: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Compute a trailing moving average, shortening the window at the start.

    Args:
        values: The series to smooth.
        window: Maximum number of points to average over.

    Returns:
        An array the same length as `values`.
    """
    cumulative = np.cumsum(np.insert(values, 0, 0.0))
    out = np.empty_like(values)
    for index in range(len(values)):
        start = max(0, index + 1 - window)
        out[index] = (cumulative[index + 1] - cumulative[start]) / (index + 1 - start)
    return out


def _plot_baselines(
    ax: Axes,
    series: dict[str, tuple[NDArray[np.int64], NDArray[np.float64]]],
    x_max: int,
) -> None:
    """Draw the fixed baseline mean-reward levels as horizontal lines.

    Args:
        ax: Axes to draw into.
        series: All loaded scalar series.
        x_max: Right edge of the plot, used to place the labels.
    """
    baselines = [
        ("eval/baseline_Oracle_mean_reward", "Oracle (BFS)", COLOR_ORACLE),
        ("eval/baseline_Greedy_mean_reward", "Greedy", COLOR_GREEDY),
        ("eval/baseline_Random_mean_reward", "Random", COLOR_RANDOM),
    ]
    for tag, label, color in baselines:
        if tag not in series:
            continue
        level = float(series[tag][1][-1])
        ax.axhline(level, color=color, linestyle="--", linewidth=1.2, alpha=0.8)
        ax.annotate(
            f"{label}  {level:.1f}",
            xy=(x_max, level),
            xytext=(-4, 3),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=8,
            color=color,
        )


def _plot_zoom_inset(
    ax: Axes,
    episodes: NDArray[np.int64],
    rewards: NDArray[np.float64],
    smoothed: NDArray[np.float64],
    zoom_episodes: int,
) -> None:
    """Add an inset magnifying the episodes where learning actually happens.

    The agent reaches its plateau within a couple of hundred episodes, so
    on the full 3000-episode axis the ramp is invisible.

    Args:
        ax: The main axes to attach the inset to.
        episodes: Episode numbers.
        rewards: Raw per-episode reward.
        smoothed: Moving average aligned with `rewards`.
        zoom_episodes: How many leading episodes the inset covers.
    """
    mask = episodes <= zoom_episodes
    inset = ax.inset_axes((0.07, 0.12, 0.34, 0.40))
    inset.plot(episodes[mask], rewards[mask], color=COLOR_RAW, linewidth=0.8)
    inset.plot(episodes[mask], smoothed[mask], color=COLOR_SMOOTH, linewidth=1.8)
    inset.axhline(0, color="#999999", linewidth=0.7, linestyle="-")
    inset.set_ylim(-25, 12)
    inset.set_title(
        f"first {zoom_episodes} episodes (zoom)", fontsize=8, color="#333333", pad=3
    )
    inset.tick_params(labelsize=7)
    inset.grid(alpha=0.2, linewidth=0.5)
    inset.set_facecolor("#fbfbfb")


def build_figure(
    series: dict[str, tuple[NDArray[np.int64], NDArray[np.float64]]],
    smooth_window: int,
    run_name: str,
    zoom_episodes: int = 250,
) -> Figure:
    """Render the reward curve with eval points, baselines and epsilon.

    The reward axis is clipped just below the Random baseline: a handful
    of early episodes bottom out near -220 (the agent spending all 200
    steps blocked), and letting them set the scale flattens everything
    else into a line. The number of clipped episodes is annotated on the
    plot rather than passed over silently.

    Args:
        series: All loaded scalar series.
        smooth_window: Window for the moving average over episode reward.
        run_name: Run directory name, shown in the title.
        zoom_episodes: Episodes covered by the inset axes.

    Returns:
        The completed matplotlib figure.

    Raises:
        KeyError: If `train/episode_reward` is absent from `series`.
    """
    if "train/episode_reward" not in series:
        raise KeyError(f"No train/episode_reward scalar in run {run_name}")

    episodes, rewards = series["train/episode_reward"]
    smoothed = rolling_mean(rewards, smooth_window)
    x_max = int(episodes[-1])

    has_epsilon = "train/epsilon" in series
    figure = plt.figure(figsize=(9.5, 6.0), dpi=120)
    grid = figure.add_gridspec(
        2 if has_epsilon else 1,
        1,
        height_ratios=[4, 1] if has_epsilon else [1],
        hspace=0.08,
    )
    ax = figure.add_subplot(grid[0])

    ax.plot(
        episodes, rewards, color=COLOR_RAW, linewidth=0.8, label="Episode reward (raw)"
    )
    ax.plot(
        episodes,
        smoothed,
        color=COLOR_SMOOTH,
        linewidth=2.0,
        label=f"Moving average ({smooth_window} episodes)",
    )

    if "eval/mean_reward" in series:
        eval_steps, eval_values = series["eval/mean_reward"]
        ax.plot(
            eval_steps,
            eval_values,
            "o-",
            color=COLOR_EVAL,
            markersize=5,
            linewidth=1.5,
            label="Greedy eval (100 episodes)",
        )

    _plot_baselines(ax, series, x_max)

    y_low = -55.0
    clipped = int((rewards < y_low).sum())
    ax.set_ylim(y_low, 13.0)
    ax.set_xlim(0, x_max)
    if clipped:
        figure.text(
            0.99,
            0.005,
            f"{clipped} of {len(rewards)} episodes fall below the reward axis "
            f"(worst {rewards.min():.0f}, agent blocked for all 200 steps)",
            ha="right",
            va="bottom",
            fontsize=7.5,
            color="#777777",
        )

    ax.set_ylabel("Total reward")
    figure.suptitle(
        f"DQN on GridWorld 10x10 - reward vs episode  ({run_name})",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.0),
        ncol=3,
        fontsize=8.5,
        frameon=False,
    )

    if has_epsilon:
        ax.tick_params(labelbottom=False)
        epsilon_steps, epsilon_values = series["train/epsilon"]
        ax_eps = figure.add_subplot(grid[1], sharex=ax)
        ax_eps.plot(epsilon_steps, epsilon_values, color=COLOR_EPSILON, linewidth=1.4)
        ax_eps.fill_between(
            epsilon_steps, 0, epsilon_values, color=COLOR_EPSILON, alpha=0.15
        )
        ax_eps.set_ylabel("Epsilon", fontsize=9)
        ax_eps.set_xlabel("Episode")
        ax_eps.set_ylim(0, 1.05)
        ax_eps.grid(alpha=0.25, linewidth=0.6)
    else:
        ax.set_xlabel("Episode")

    # Explicit margins rather than tight_layout: inset axes and the
    # out-of-axes legend are not compatible with it.
    figure.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.09)
    _plot_zoom_inset(ax, episodes, rewards, smoothed, zoom_episodes)
    return figure


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Plot DQN reward vs episode from TensorBoard logs."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="TensorBoard run directory. Defaults to the newest logs/dqn_*.",
    )
    parser.add_argument(
        "--log-root",
        type=Path,
        default=Path("logs"),
        help="Where to look for run directories when --run-dir is omitted.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/media/reward_curve.png"),
        help="Output PNG path.",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=100,
        help="Episodes per point in the moving average.",
    )
    return parser.parse_args()


def main() -> None:
    """Load one run's scalars and write the reward-vs-episode plot."""
    args = parse_args()
    setup_logging()

    run_dir = (
        args.run_dir if args.run_dir is not None else latest_run_dir(args.log_root)
    )
    logger.info("Reading scalars from %s", run_dir)

    series = load_scalars(run_dir)
    logger.info("Found %d scalar tags", len(series))

    figure = build_figure(series, args.smooth_window, run_dir.name)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, bbox_inches="tight")
    plt.close(figure)

    size_kb = args.out.stat().st_size / 1024
    logger.info("Wrote %s (%.0f KB)", args.out, size_kb)


if __name__ == "__main__":
    main()
