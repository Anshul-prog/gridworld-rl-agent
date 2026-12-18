"""Baseline agents for GridWorldEnv: Random, Greedy, and BFS Oracle."""

from __future__ import annotations

import logging
from collections import deque
from typing import Any

import numpy as np
from numpy.typing import NDArray

from envs.gridworld import GridWorldEnv

logger = logging.getLogger(__name__)

_DEFAULT_GOAL: tuple[int, int] = GridWorldEnv.GOAL_POS
_DEFAULT_GRID_SIZE: int = GridWorldEnv.GRID_SIZE

# action -> (dx, dy), matching envs.gridworld's 0=up,1=down,2=left,3=right encoding
_ACTIONS: dict[int, tuple[int, int]] = {
    0: (0, -1),
    1: (0, 1),
    2: (-1, 0),
    3: (1, 0),
}


class RandomAgent:
    """Baseline agent that selects actions uniformly at random."""

    def __init__(self, n_actions: int = 4, seed: int | None = None) -> None:
        """Store the action count and an internal RNG for reproducible sampling."""
        self.n_actions = n_actions
        self._rng = np.random.default_rng(seed)

    def act(self, obs: NDArray[np.float32], info: dict[str, Any]) -> int:
        """Return a uniformly random action in [0, n_actions), ignoring obs/info."""
        return int(self._rng.integers(0, self.n_actions))


class GreedyAgent:
    """Baseline agent that greedily reduces Manhattan distance to the goal.

    Ignores hazards entirely: it never inspects the hazard neighborhood in
    the observation, so it will walk straight into a hazard or wall if that
    is the direction that shortens the distance to the goal.
    """

    def __init__(
        self, goal: tuple[int, int] = _DEFAULT_GOAL, seed: int | None = None
    ) -> None:
        """Store the goal cell and an internal RNG used only to break ties."""
        self.goal = goal
        self._rng = np.random.default_rng(seed)

    def act(self, obs: NDArray[np.float32], info: dict[str, Any]) -> int:
        """Decode (x, y) from obs[0:2] and pick the action closest to goal.

        Computes the resulting Manhattan distance to `self.goal` for all 4
        actions and returns one of the actions achieving the minimum,
        breaking ties uniformly at random. `info` is unused.
        """
        x = int(round(float(obs[0])))
        y = int(round(float(obs[1])))

        best_actions: list[int] = []
        best_dist: int | None = None
        for action, (dx, dy) in _ACTIONS.items():
            nx, ny = x + dx, y + dy
            dist = abs(self.goal[0] - nx) + abs(self.goal[1] - ny)
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_actions = [action]
            elif dist == best_dist:
                best_actions.append(action)

        return int(self._rng.choice(best_actions))


class OracleAgent:
    """Baseline agent with full knowledge of hazard positions via `info`.

    Runs BFS on the grid, treating hazard cells as blocked, to find the
    shortest hazard-free path from the agent's current position to the
    goal, then takes the first step of that path. If no such path exists,
    it falls back to `GreedyAgent` behavior for that step.
    """

    def __init__(
        self,
        grid_size: int = _DEFAULT_GRID_SIZE,
        goal: tuple[int, int] = _DEFAULT_GOAL,
        seed: int | None = None,
    ) -> None:
        """Store grid geometry and a GreedyAgent to fall back on when unreachable."""
        self.grid_size = grid_size
        self.goal = goal
        self._greedy_fallback = GreedyAgent(goal=goal, seed=seed)

    def act(self, obs: NDArray[np.float32], info: dict[str, Any]) -> int:
        """Return the first action of a BFS-shortest hazard-free path to goal.

        Reads the exact agent position from `info["agent_pos"]` and the
        hazard set from `info["hazards"]`. Falls back to `GreedyAgent.act`
        if the goal is unreachable given the known hazards.
        """
        agent_pos: tuple[int, int] = info.get(
            "agent_pos", (int(round(float(obs[0]))), int(round(float(obs[1]))))
        )
        hazards: set[tuple[int, int]] = info.get("hazards", set())

        path = self._bfs_path(agent_pos, hazards)
        if path is None:
            logger.warning(
                "OracleAgent: no hazard-free path from %s to %s given %d "
                "hazards=%s; falling back to GreedyAgent",
                agent_pos,
                self.goal,
                len(hazards),
                hazards,
            )
            return self._greedy_fallback.act(obs, info)
        if len(path) < 2:
            # path == [agent_pos]: already at the goal, nothing to step toward.
            # Not a search failure, so no warning.
            return self._greedy_fallback.act(obs, info)

        next_pos = path[1]
        dx = next_pos[0] - agent_pos[0]
        dy = next_pos[1] - agent_pos[1]
        for action, delta in _ACTIONS.items():
            if delta == (dx, dy):
                return action

        return self._greedy_fallback.act(obs, info)  # defensive, should be unreachable

    def _bfs_path(
        self, start: tuple[int, int], hazards: set[tuple[int, int]]
    ) -> list[tuple[int, int]] | None:
        """Find the shortest hazard-free path from `start` to `self.goal`.

        Returns the path as a list of (x, y) cells from `start` to
        `self.goal` inclusive, or None if no such path exists.
        """
        if start == self.goal:
            return [start]

        visited: set[tuple[int, int]] = {start}
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        queue: deque[tuple[int, int]] = deque([start])

        while queue:
            current = queue.popleft()
            for dx, dy in _ACTIONS.values():
                nxt = (current[0] + dx, current[1] + dy)
                if not (0 <= nxt[0] < self.grid_size and 0 <= nxt[1] < self.grid_size):
                    continue
                if nxt in hazards or nxt in visited:
                    continue

                visited.add(nxt)
                came_from[nxt] = current

                if nxt == self.goal:
                    path = [nxt]
                    node = nxt
                    while node != start:
                        node = came_from[node]
                        path.append(node)
                    path.reverse()
                    return path

                queue.append(nxt)

        return None
