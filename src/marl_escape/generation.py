"""Three-room Escape proposals for bounded cooperation studies."""

from __future__ import annotations

from itertools import permutations
from random import Random

from .game import Escape
from .layout import Cell, Door

Link = tuple[int, int]


def _links(rng: Random) -> tuple[list[Link], list[Link]]:
    """Wire mandatory passages and optional shortcuts between rooms. @ai-generated"""
    # Two distinct directed links can share a source, share a destination,
    # form a chain, or point in opposite directions.
    paths = list(permutations(range(3), 2))
    required = rng.sample(paths, 1 if rng.random() < 0.2 else 2)
    shortcuts: list[Link] = []
    sources = {i for i, _ in required} - {j for _, j in required}
    if len(required) == 2:
        # A beneficiary may return the favour. Without these alternatives,
        # every chain and fork would automatically require asymmetry.
        for source in sorted(sources):
            recipient = rng.choice([j for i, j in required if i == source])
            shortcuts.append((recipient, source))
    while len(required) + len(shortcuts) < 4:
        targets = [j for _, j in required + shortcuts]
        candidates = [
            (i, j)
            for i, j in paths
            if targets.count(j) < 2 and (len(required) == 2 or j not in sources)
        ]
        shortcuts.append(rng.choice(candidates))
    return required, shortcuts


class MultiRoomSampler:
    """Propose three-agent boards with four remotely operated doors.

    Each agent has its own room and exit. A button can open a bottleneck
    or a shortcut in a different room. Geometry, agent identities, wiring
    and door order are randomized. Use marlcoop to decide solvability and
    requirements at the desired horizon.
    """

    def __call__(self, rng: Random) -> Escape:
        """Sample an 8 by 5 board from the supplied random stream. @ai-generated"""
        required, shortcuts = _links(rng)
        links = required + shortcuts
        board = [["#"] * 5 for _ in range(8)]
        labels = rng.sample("123", 3)
        lanes = [3 * i + rng.randrange(2) for i in range(3)]
        reverse = [rng.choice([True, False]) for _ in range(3)]

        def cell(i: int, x: int, side: bool = False) -> Cell:
            """Map distance along a room's main lane to board coordinates. @ai-generated"""
            row = lanes[i]
            if side:
                row += 1 if row == 3 * i else -1
            return (row, 4 - x if reverse[i] else x)

        gate = [0] * len(links)
        for room in range(3):
            incoming = [k for k, (_, j) in enumerate(links) if j == room]
            if len(incoming) == 2:
                offsets = [rng.randrange(2), rng.randrange(2, 4)]
            else:
                offsets = [rng.randrange(4)]
            # A shortcut needs a two-cell detour on the parallel lane.
            # Door offsets come from disjoint pairs, so a detour cannot
            # open a path around a bottleneck in the same room.
            side = [rng.random() < 0.5 for _ in range(5)]
            for k, x in zip(incoming, offsets):
                gate[k] = x
                if k < len(required):
                    side[x + rng.randrange(2)] = False
                else:
                    side[x] = side[x + 1] = True
            for x in range(5):
                r, c = cell(room, x)
                board[r][c] = "."
                if side[x]:
                    r, c = cell(room, x, True)
                    board[r][c] = "."

            for x, tile in [(0, labels[room]), (4, "X")]:
                r, c = cell(room, x, side[x] and rng.choice([True, False]))
                board[r][c] = tile

        doors = []
        for k, (i, j) in enumerate(links):
            lo, hi = 0, 3
            if k < len(required):
                # Switches behind a door create temporal dependencies.
                # For a reciprocal pair let the first holder act immediately.
                for h, (_, target) in enumerate(links):
                    if target != i:
                        continue
                    reciprocal = required[k][::-1] == links[h]
                    if h >= len(required) or (reciprocal and k < h):
                        hi = gate[h]
                    else:
                        # Column four may be an exit, so the latest
                        # guaranteed floor cell is column three.
                        lo = min(3, gate[h] + 1)
                    break
            button = cell(i, rng.randint(lo, hi))
            doors.append(Door(cell(j, gate[k]), cell(j, gate[k] + 1), (button,)))
        rng.shuffle(doors)
        return Escape(["".join(row) for row in board], doors)
