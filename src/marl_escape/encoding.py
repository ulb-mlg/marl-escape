"""B and H for Escape. After the last exit only event-free STAYs are possible."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Protocol

import marlcoop as coop

from .actions import Action
from .layout import Cell, Door


class Board(Protocol):
    n_agents: int
    floor: tuple[Cell, ...]
    starts: tuple[Cell, ...]
    exits: set[Cell]
    doors: tuple[Door, ...]
    options: dict[Cell | None, dict[Action, Cell | None]]

    def door_between(self, p: Cell | None, q: Cell | None) -> Door | None: ...


def encode(task: Board, m: coop.Model, horizon: int):
    agents = range(task.n_agents)
    cells = (*task.floor, None)
    pos = [
        {p: m.true if p == start else m.false for p in cells} for start in task.starts
    ]
    history = []
    for t in range(1, horizon + 1):
        actions = [{a: m.var() for a in Action} for _ in agents]
        history.append((pos, actions))
        holders = {
            d: [
                m.all([actions[i][Action.HOLD], m.any(pos[i][p] for p in d.buttons)])
                for i in agents
            ]
            for d in task.doors
        }
        opened = {d: m.any(flags) for d, flags in holders.items()}
        crossings = []
        proposed = []
        for i in agents:
            m.require(m.exactly_one(actions[i].values()))
            dest = defaultdict(list)
            for p in cells:
                if pos[i][p] == m.false:
                    continue
                for a, flag in actions[i].items():
                    if a not in task.options[p]:
                        m.add_clause([-pos[i][p], -flag])
                        continue
                    q = task.options[p][a]
                    move = m.all([pos[i][p], flag])
                    door = task.door_between(p, q)
                    if door:
                        dest[p].append(m.all([move, -opened[door]]))
                        move = m.all([move, opened[door]])
                        crossings.append((i, door, move))
                    dest[None if q in task.exits else q].append(move)
            proposed.append({q: m.any(dest[q]) for q in cells})
        conflicts = []
        for i, j in combinations(agents, 2):
            conflicts.extend(
                m.all([proposed[i][p], proposed[j][p]]) for p in task.floor
            )

            def follows(a, b, proposed=proposed, pos=pos):
                return m.any(m.all([proposed[a][p], pos[b][p]]) for p in task.floor)

            conflicts.append(m.all([follows(i, j), follows(j, i)]))
        cancel = m.any(conflicts)
        for i, door, move in crossings:
            for j in agents:
                if i != j:
                    m.help(j, i, t, m.all([holders[door][j], move, -cancel]))
        pos = [
            {p: m.choose(cancel, pos[i][p], proposed[i][p]) for p in cells}
            for i in agents
        ]
    for agent in pos:
        m.require(agent[None])

    def decode(assignment: coop.Assignment):
        plan = []
        for before, actions in history:
            if all(assignment[row[None]] for row in before):
                break
            plan.append(
                tuple(
                    next(a for a, v in row.items() if assignment[v]) for row in actions
                )
            )
        return plan

    return decode
