"""Custom Gymnasium environment: a 10x10 grid world with stochastic hazards."""

from __future__ import annotations

from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

ACTION_UP = 0
ACTION_DOWN = 1
ACTION_LEFT = 2
ACTION_RIGHT = 3

_ACTION_DELTAS: dict[int, tuple[int, int]] = {
    ACTION_UP: (0, -1),
    ACTION_DOWN: (0, 1),
    ACTION_LEFT: (-1, 0),
    ACTION_RIGHT: (1, 0),
}


class GridWorldEnv(gym.Env[NDArray[np.float32], int]):
    """A 10x10 GridWorld with stochastic hazards.

    The agent starts at (0, 0) and must reach the goal at (9, 9). Each
    episode, 5 hazard cells are placed uniformly at random (excluding the
    start and goal). Hazards and grid walls block movement rather than
    ending the episode — the agent stays in place and takes a penalty.
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    GRID_SIZE = 10
    N_HAZARDS = 5
    MAX_STEPS = 200
    START_POS = (0, 0)
    GOAL_POS = (9, 9)

    def __init__(self, render_mode: str | None = None) -> None:
        """Initialize the environment's spaces and static configuration.

        Args:
            render_mode: Either None or "ansi". Only "ansi" rendering is
                supported.
        """
        super().__init__()
        if (
            render_mode is not None
            and render_mode not in self.metadata["render_modes"]
        ):
            raise ValueError(
                f"Unsupported render_mode {render_mode!r}; "
                f"expected one of {self.metadata['render_modes']}"
            )
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(4)

        low = np.array([0.0, 0.0] + [-1.0] * 9, dtype=np.float32)
        high = np.array(
            [float(self.GRID_SIZE - 1), float(self.GRID_SIZE - 1)] + [1.0] * 9,
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        self.agent_pos: NDArray[np.int64] = np.array(self.START_POS, dtype=np.int64)
        self.hazard_positions: set[tuple[int, int]] = set()
        self.step_count: int = 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        """Start a new episode.

        Places the agent at the start position, samples 5 new hazard cells
        (excluding the start and goal), and resets the step counter.

        Args:
            seed: Optional seed forwarded to `self.np_random` via the base
                class. Pass this to get reproducible hazard placement.
            options: Unused; accepted for Gymnasium API compatibility.

        Returns:
            A tuple of (observation, info). The observation is the initial
            11-float vector; info exposes the hazard positions and state.
        """
        super().reset(seed=seed)

        self.agent_pos = np.array(self.START_POS, dtype=np.int64)
        self.step_count = 0
        self.hazard_positions = self._place_hazards()

        obs = self._get_obs()
        info = self._get_info()
        return obs, info

    def step(
        self, action: int
    ) -> tuple[NDArray[np.float32], SupportsFloat, bool, bool, dict[str, Any]]:
        """Advance the environment by one step.

        Args:
            action: One of 0 (up), 1 (down), 2 (left), 3 (right).

        Returns:
            A tuple (observation, reward, terminated, truncated, info).
            Reward is `-0.1` for an ordinary move, `-1.1` for a move blocked
            by a wall or hazard (agent does not move), or `10.0` for a move
            that reaches the goal (the terminal reward does not also carry
            the `-0.1` step cost). `terminated` is True only when the agent
            reaches the goal. `truncated` is True once `MAX_STEPS` steps
            have elapsed.

        Raises:
            ValueError: If `action` is not a valid discrete action.
        """
        action_int = int(action)
        if not self.action_space.contains(action_int):
            raise ValueError(
                f"Invalid action {action_int!r}; expected one of 0, 1, 2, 3"
            )

        self.step_count += 1

        dx, dy = _ACTION_DELTAS[action_int]
        x, y = int(self.agent_pos[0]), int(self.agent_pos[1])
        new_x, new_y = x + dx, y + dy

        in_bounds = 0 <= new_x < self.GRID_SIZE and 0 <= new_y < self.GRID_SIZE
        blocked = (not in_bounds) or ((new_x, new_y) in self.hazard_positions)

        if blocked:
            reward = -0.1 - 1.0
        else:
            self.agent_pos = np.array([new_x, new_y], dtype=np.int64)
            reached_goal = (new_x, new_y) == self.GOAL_POS
            reward = 10.0 if reached_goal else -0.1

        agent_x, agent_y = int(self.agent_pos[0]), int(self.agent_pos[1])
        terminated = (agent_x, agent_y) == self.GOAL_POS
        truncated = self.step_count >= self.MAX_STEPS

        obs = self._get_obs()
        info = self._get_info()
        return obs, reward, terminated, truncated, info

    def render(self) -> str | None:
        """Render the current grid state.

        Returns:
            A text grid (str) when `render_mode == "ansi"`, one row per
            grid row from y=0 to y=9: agent as 'A', goal as 'G', hazards
            as 'X', empty cells as '.'. Returns None for any other
            `render_mode`.
        """
        if self.render_mode != "ansi":
            return None

        agent_x, agent_y = int(self.agent_pos[0]), int(self.agent_pos[1])
        rows: list[str] = []
        for y in range(self.GRID_SIZE):
            cells: list[str] = []
            for x in range(self.GRID_SIZE):
                if (x, y) == (agent_x, agent_y):
                    cells.append("A")
                elif (x, y) == self.GOAL_POS:
                    cells.append("G")
                elif (x, y) in self.hazard_positions:
                    cells.append("X")
                else:
                    cells.append(".")
            rows.append(" ".join(cells))
        return "\n".join(rows)

    def _place_hazards(self) -> set[tuple[int, int]]:
        """Sample `N_HAZARDS` unique cells using `self.np_random`.

        Excludes the start and goal cells so the episode is always
        solvable and the agent never starts inside a hazard.
        """
        forbidden = {self.START_POS, self.GOAL_POS}
        hazards: set[tuple[int, int]] = set()
        while len(hazards) < self.N_HAZARDS:
            x = int(self.np_random.integers(0, self.GRID_SIZE))
            y = int(self.np_random.integers(0, self.GRID_SIZE))
            if (x, y) not in forbidden:
                hazards.add((x, y))
        return hazards

    def _get_neighborhood(self) -> NDArray[np.float32]:
        """Build the flattened 3x3 hazard neighborhood around the agent.

        Returns:
            A 9-float array in row-major order (dy in {-1, 0, 1} outer,
            dx in {-1, 0, 1} inner). 1.0 = hazard, 0.0 = clear cell,
            -1.0 = outside the grid bounds.
        """
        x, y = int(self.agent_pos[0]), int(self.agent_pos[1])
        cells: list[float] = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nx, ny = x + dx, y + dy
                if not (0 <= nx < self.GRID_SIZE and 0 <= ny < self.GRID_SIZE):
                    cells.append(-1.0)
                elif (nx, ny) in self.hazard_positions:
                    cells.append(1.0)
                else:
                    cells.append(0.0)
        return np.array(cells, dtype=np.float32)

    def _get_obs(self) -> NDArray[np.float32]:
        """Build the 11-float observation: agent (x, y) + 3x3 neighborhood."""
        pos = self.agent_pos.astype(np.float32)
        neighborhood = self._get_neighborhood()
        obs: NDArray[np.float32] = np.concatenate([pos, neighborhood]).astype(np.float32)
        return obs

    def _get_info(self) -> dict[str, Any]:
        """Build the info dict exposing hazard positions and step count."""
        return {
            "hazards": set(self.hazard_positions),
            "step_count": self.step_count,
            "agent_pos": (int(self.agent_pos[0]), int(self.agent_pos[1])),
        }
