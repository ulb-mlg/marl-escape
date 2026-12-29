from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import combinations

import marlcoop as coop
import numpy as np
import numpy.typing as npt
from marlenv import DiscreteMARLEnv, DiscreteSpace, Observation, State, Step

from .actions import Action
from .layout import MOVES, Cell, Door


class Escape(DiscreteMARLEnv):
    """Press HOLD on a switch in the same joint step as a teammate crosses its door.
    All active holders get credit. Conflicting movements cancel together. Exits absorb agents.
    """

    def __init__(self, rows: Sequence[str], doors: Iterable[Door] = ()):
        self.rows = tuple(rows)
        if not rows or any(len(row) != len(rows[0]) for row in rows):
            raise ValueError("expected a rectangular board")
        cells = {(r, c): x for r, row in enumerate(rows) for c, x in enumerate(row)}
        if not set(cells.values()) <= set("#.X123456789"):
            raise ValueError(
                "use # for walls, . for floor, X for exits, and digits for starts"
            )
        starts = sorted((int(x), p) for p, x in cells.items() if x.isdigit())
        n = len(starts)
        self.starts = tuple(p for _, p in starts)
        self.exits = {p for p, x in cells.items() if x == "X"}
        self.floor = tuple(p for p, x in cells.items() if x not in "#X")
        if not self.exits or not n or [i for i, _ in starts] != list(range(1, n + 1)):
            raise ValueError("provide exits and consecutive agent IDs starting at 1")
        self.doors = tuple(doors)
        self.gates = {door.edge: door for door in self.doors}
        if len(self.gates) != len(self.doors):
            raise ValueError("duplicate door")
        self.buttons = set()
        for d in self.doors:
            if (
                not d.buttons
                or not set(d.buttons) <= set(self.floor)
                or not d.edge <= set(self.floor) | self.exits
                or sum(abs(a - b) for a, b in zip(d.a, d.b)) != 1
            ):
                raise ValueError(
                    "door must join adjacent cells and have accessible buttons"
                )
            self.buttons.update(d.buttons)
        self.options: dict[Cell | None, dict[Action, Cell | None]] = {
            None: {Action.STAY: None}
        }
        for r, c in self.floor:
            self.options[r, c] = {
                a: (r + dr, c + dc)
                for a, (dr, dc) in zip(Action, MOVES)
                if (r + dr, c + dc) in self.floor or (r + dr, c + dc) in self.exits
            }
            if (r, c) not in self.buttons:
                del self.options[r, c][Action.HOLD]
        shape = (2 + n + 2 * len(self.doors), len(rows), len(rows[0]))
        super().__init__(
            n_agents=n,
            action_space=DiscreteSpace(
                len(Action), labels=[a.name for a in Action]
            ).repeat(n),
            observation_shape=shape,
            state_shape=shape,
        )
        self.reset()

    def reset(self, *, seed: int | None = None):
        if seed is not None:
            self.seed(seed)
        self.positions = self.starts
        self.events = []
        self.last_actions: tuple[Action, ...] = ()
        self.last_events: tuple[coop.Help, ...] = ()
        self.t = 0
        return self.get_observation(), self.get_state()

    def available_actions(self):
        return np.array(
            [[a in self.options[p] for a in Action] for p in self.positions], dtype=bool
        )

    def get_state(self):
        layers = np.zeros(self.state_shape, dtype=np.float32)
        layers[0] = [[x == "#" for x in row] for row in self.rows]
        for p in self.exits:
            layers[1][p] = 1
        for i, p in enumerate(self.positions):
            if p is not None:
                layers[2 + i][p] = 1
        for i, d in enumerate(self.doors):
            start = 2 + self.n_agents + 2 * i
            for p in d.edge:
                layers[start][p] = 1
            for p in d.buttons:
                layers[start + 1][p] = 1
        return State(layers)

    def get_observation(self):
        # The observing agent occupies the first agent channel.
        layers = self.get_state().data
        data = np.repeat(layers[None], self.n_agents, axis=0)
        for i in range(self.n_agents):
            data[i, 2 : 2 + self.n_agents] = np.roll(
                layers[2 : 2 + self.n_agents], -i, axis=0
            )
        return Observation(data, self.available_actions())

    def door_between(self, p: Cell | None, q: Cell | None):
        if p is None or q is None:
            return None
        return self.gates.get(frozenset((p, q)))

    def _advance(self, positions, actions, t):
        if not any(p is not None for p in positions):
            raise RuntimeError("episode is over")
        if len(actions) != self.n_agents:
            raise ValueError("one action per agent required")
        if any(a not in self.options[p] for a, p in zip(actions, positions)):
            raise ValueError("unavailable action")
        moves = []
        events = set()
        for i, (p, a) in enumerate(zip(positions, actions)):
            q = self.options[p][a]
            door = self.door_between(p, q)
            if door:
                holders = [
                    j
                    for j, x in enumerate(positions)
                    if actions[j] == Action.HOLD and x in door.buttons
                ]
                if not holders:
                    q = p
                events.update(coop.Help(j, i, t) for j in holders)
            moves.append(None if q in self.exits else q)
        for i, j in combinations(range(self.n_agents), 2):
            if moves[i] is not None and (
                moves[i] == moves[j]
                or (moves[i] == positions[j] and moves[j] == positions[i])
            ):
                return positions, ()
        return tuple(moves), tuple(
            sorted(events, key=lambda e: (e.helper, e.beneficiary))
        )

    def step(self, action):
        values = np.asarray(action)
        if values.shape != (self.n_agents,):
            raise ValueError("one action per agent required")
        joint = tuple(Action(a) for a in values)
        self.positions, events = self._advance(self.positions, joint, self.t + 1)
        self.last_actions = joint
        self.last_events = events
        self.events.extend(events)
        self.t += 1
        done = all(p is None for p in self.positions)
        return Step(
            values,
            self.get_observation(),
            self.get_state(),
            float(done),
            done,
            info={"events": events},
        )

    def get_image(self) -> npt.NDArray[np.uint8]:
        """Return a fresh BGR frame for reset or the last completed joint step."""
        from .rendering import render_frame

        return render_frame(
            self.rows,
            self.doors,
            self.positions,
            self.t,
            self.last_actions,
            self.last_events,
        )

    def analyse(self, trajectory):
        positions = self.starts
        events = []
        for t, actions in enumerate(getattr(trajectory, "actions", trajectory), 1):
            positions, step = self._advance(positions, actions, t)
            events.extend(step)
        return coop.TCG(self.n_agents, events)

    def encode_bounded(self, model: coop.Model, horizon: int):
        from .encoding import encode

        return encode(self, model, horizon)


def two_rooms():
    """Both agents start on the left. One must cross to hold the far button for the other."""
    return Escape(["#1#.#", ".2..X"], [Door((1, 1), (1, 2), ((0, 1), (0, 3)))])


@dataclass(frozen=True)
class EscapeSampler:
    """Random two-room puzzles with a single passage and one button on either side."""

    n_agents: int = 2
    height: int = 3
    width: int = 6

    def __call__(self, rng):
        if self.height < 2 or self.width < 5 or not 1 <= self.n_agents <= 9:
            raise ValueError("use at least 2 rows, 5 columns and 1 to 9 agents")
        mid = self.width // 2
        row = rng.randrange(self.height)
        board = [["."] * self.width for _ in range(self.height)]
        for r in range(self.height):
            if r != row:
                board[r][mid] = "#"
        left = [(r, c) for r in range(self.height) for c in range(mid)]
        right = [(r, c) for r in range(self.height) for c in range(mid + 1, self.width)]
        exit_cell = rng.choice(right)
        right.remove(exit_cell)
        board[exit_cell[0]][exit_cell[1]] = "X"
        if len(left) < self.n_agents:
            raise ValueError("too few starting cells")
        for i, (r, c) in enumerate(rng.sample(left, self.n_agents), 1):
            board[r][c] = str(i)
        buttons = (rng.choice(left), rng.choice(right))
        return Escape(
            ["".join(line) for line in board],
            [Door((row, mid - 1), (row, mid), buttons)],
        )
