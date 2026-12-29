import cv2 as cv
import marlcoop as coop
import numpy as np
import pytest
from marlenv import MARLEnv

from marl_escape import Action, Door, Escape, two_rooms
from marl_escape.rendering import TILE, TOP, _help_caption


def test_replay_matches_live_images():
    env = two_rooms()
    assert isinstance(env, MARLEnv)
    plan = coop.Solver(env, 7).solve()
    assert plan is not None
    env.reset()
    live = [env.get_image()]
    for joint in plan:
        step = env.step(joint)
        live.append(env.get_image())
    assert step.done
    episode = env.replay(plan)
    frames = episode.get_images(env)
    assert len(frames) == len(live) == 8
    for actual, expected in zip(frames, live):
        assert actual.dtype == np.uint8 and actual.flags.c_contiguous
        assert actual.shape == frames[0].shape and actual.shape[2] == 3
        np.testing.assert_array_equal(actual, expected)
    assert not np.array_equal(frames[0], frames[-1])
    env.reset()
    np.testing.assert_array_equal(env.get_image(), frames[0])


def test_hold_without_crossing_and_release():
    env = two_rooms()
    start = env.get_image()
    step = env.step([Action.HOLD, Action.STAY])
    assert not step.info["events"]
    held = env.get_image()
    # The agents never move. Check the door itself, independently of the caption.
    x = (start.shape[1] - TILE) // 2
    y = TOP + TILE + TILE // 2
    assert not np.array_equal(start[y, x], held[y, x])
    env.step([Action.STAY, Action.STAY])
    np.testing.assert_array_equal(
        start[TOP : TOP + 2 * TILE], env.get_image()[TOP : TOP + 2 * TILE]
    )


def test_two_orientations_and_shared_button():
    env = Escape(
        ["12.", "...", "..X"],
        [Door((0, 1), (1, 1), ((0, 0),)), Door((1, 1), (1, 2), ((0, 0),))],
    )
    closed = env.get_image()
    env.step([Action.HOLD, Action.DOWN])
    opened = env.get_image()
    x = closed.shape[1] // 2
    y = TOP + TILE
    for row, col in ((y, x), (y + TILE // 2, x + TILE // 2)):
        assert not np.array_equal(closed[row, col], opened[row, col])
    assert env.last_events == (coop.Help(0, 1, 1),)


def test_multiple_holders_and_no_stale_credit():
    env = Escape(["12.3X"], [Door((0, 2), (0, 3), ((0, 0), (0, 1)))])
    env.step([5, 5, 3])
    assert _help_caption(env.last_events) == "A, B help C"
    frame = env.get_image()
    env.step([0, 0, 0])
    assert not env.last_events
    assert not np.array_equal(frame, env.get_image())


def test_render_does_not_change_environment_or_share_mutable_images():
    env = two_rooms()
    action = np.array([Action.HOLD, Action.RIGHT])
    step = env.step(action)
    frame = env.get_image()
    action[:] = 0
    env.get_image().fill(0)
    with pytest.raises(ValueError):
        env.step([0, 5])
    np.testing.assert_array_equal(env.get_image(), frame)
    np.testing.assert_array_equal(env.get_state().data, step.state.data)
    assert env.t == 1 and env.events == [coop.Help(0, 1, 1)]


def test_inherited_render(monkeypatch):
    env = Escape(["1X"])
    shown = []
    monkeypatch.setattr(cv, "namedWindow", lambda *_: None)
    monkeypatch.setattr(cv, "imshow", lambda name, img: shown.append(img))
    monkeypatch.setattr(cv, "waitKey", lambda *_: None)
    monkeypatch.setattr(cv, "destroyWindow", lambda *_: None)
    env.render()
    env.step([Action.RIGHT])
    env.render()
    assert len(shown) == 2 and not np.array_equal(*shown)
    np.testing.assert_array_equal(shown[1], env.get_image())
    del env
