import marlcoop as coop
import numpy as np
import pytest

from marl_escape import Action, Door, Escape, two_rooms


def test_door():
    task = two_rooms()
    obs, _ = task.reset()
    assert obs.data.shape == (2, *task.observation_shape)
    # First agent holds the left button while the second crosses.
    assert task.step([Action.HOLD, Action.RIGHT]).info["events"] == (
        coop.Help(0, 1, 1),
    )
    assert not task.step([Action.STAY, Action.LEFT]).info["events"]
    assert task.positions[1] == (1, 2)
    assert not task.step([Action.HOLD, Action.STAY]).info["events"]


def test_certification():
    task = two_rooms()
    cert = coop.certify(task, coop.inter(2), 9)
    assert cert.requires and task.analyse(cert.witness).satisfies(coop.seq(2))
    assert not coop.Solver(task, 2).certify(coop.coop()).solvable
    task.reset()
    for action in cert.witness:
        result = task.step(action)
    assert result.done and result.reward[0] == 1
    with pytest.raises(RuntimeError):
        task.step([0, 0])


def test_more_agents():
    env = Escape(["12.3X"], [Door((0, 2), (0, 3), ((0, 0), (0, 1)))])
    env.step([5, 5, 3])
    assert len(env.events) == 2
    assert env.analyse([[5, 5, 3]]).satisfies(coop.conv(2))
    assert np.all(env.available_actions()[:, 0])


def test_shared_exit_and_collision():
    env = Escape(["1X2"])
    assert env.step([4, 3]).done
    assert coop.Solver(env, 1).certify(coop.coop()).admits is False
    env = Escape(["12X"])
    env.step([4, 3])
    assert env.positions == env.starts


def test_certified_pool():
    from marl_escape import EscapeSampler

    def layout(task):
        return task.rows, task.doors

    def pool():
        return coop.generate(
            EscapeSampler(height=2, width=5),
            coop.canonical(coop.inter(2)),
            horizon=11,
            size=2,
            seed=12,
            key=layout,
            max_attempts=10,
        )

    games = pool()
    assert len(set(map(layout, games))) == 2
    assert list(map(layout, games)) == list(map(layout, pool()))


def test_exhaustive_comparison():
    from itertools import product

    task = Escape(["12X", "..."], [Door((0, 1), (0, 2), ((0, 0),))])
    frontier = {(task.starts, ())}
    wins = []
    for t in range(1, 5):
        nxt = set()
        for positions, events in frontier:
            for joint in product(*(task.options[p] for p in positions)):
                dest, step = task._advance(positions, joint, t)
                if dest == (None, None):
                    wins.append(coop.TCG(2, events + step))
                else:
                    nxt.add((dest, events + step))
        frontier = nxt
        solver = coop.Solver(task, t)
        for profile in (coop.coop(), coop.asym(), coop.inter(2), ~coop.seq(2)):
            cert = solver.certify(profile)
            assert cert.admits == any(g.satisfies(profile) for g in wins)
            assert cert.requires == (
                bool(wins) and all(g.satisfies(profile) for g in wins)
            )
