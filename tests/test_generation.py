from random import Random

import marlcoop as coop
import pytest

from marl_escape import Escape, MultiRoomSampler


def test_reproducible_boards():
    """Each seed controls the layout and the ordering of observation channels. @ai-generated"""
    sampler = MultiRoomSampler()
    boards = set()
    for seed in range(64):
        task = sampler(Random(seed))
        other = sampler(Random(seed))
        assert (task.rows, task.doors) == (other.rows, other.doors)
        assert task.n_agents == len(task.exits) == 3
        assert task.observation_shape == task.state_shape == (13, 8, 5)
        assert len(task.doors) == 4
        for door in task.doors:
            (button,) = door.buttons
            assert button[0] // 3 != door.a[0] // 3
        boards.add(task.rows)
    assert len(boards) > 1


@pytest.mark.parametrize(
    ("seed", "target"),
    [
        (1, coop.asym()),
        (16, coop.div(2)),
        (3, coop.inter(2)),
        (7, coop.conv(2)),
        (0, coop.seq(2)),
    ],
)
def test_canonical_boards(seed, target):
    """Check exact requirements and replay a witness on a fresh board. @ai-generated"""
    task = MultiRoomSampler()(Random(seed))
    solver = coop.Solver(task, horizon=12)
    assert coop.canonical(target).holds(solver)
    plan = solver.solve()
    assert plan
    env = Escape(task.rows, task.doors)
    for joint in plan:
        step = env.step(joint)
    assert step.done and step.reward[0] == 1
    graph = task.analyse(plan)
    assert graph.satisfies(target)
    assert graph.edges == coop.TCG(3, env.events).edges
