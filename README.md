# marl-escape

A discrete MARLEnv for one to nine agents. A door stays open only while someone holds a button. Every agent must reach the exit.

![Seven-step Escape replay. A holds the first button for B, then B holds the far button for A. Both agents exit.](https://raw.githubusercontent.com/ulb-mlg/marl-escape/v0.1.1/assets/two-rooms.gif)

In this two-room puzzle, A helps B cross on step 1. B returns the favour on step 4, and both agents escape by step 7.

## Getting started

Install with `pip install marl-escape` or run `uv sync` from this checkout. Both install [marlcoop](https://pypi.org/project/marlcoop/) automatically.

```python
import marlcoop as coop
from marl_escape import two_rooms

env = two_rooms()
cert = coop.certify(env, coop.inter(2), horizon=7)
assert cert.requires
graph = env.analyse(cert.witness)
assert graph.satisfies(coop.seq(2))
env.reset()
for actions in cert.witness:
    step = env.step(actions)
assert step.done
```

## Step-by-step rendering

Run `uv run python examples/replay.py escape.html` and open the resulting file to play, pause or step through the two-room solution. The example uses the frames from the environment, with one frame at reset and one after each joint action. It runs without a display.

```python
from marl_escape import Action, two_rooms

env = two_rooms()
env.reset()
initial = env.get_image()
env.step([Action.HOLD, Action.RIGHT])
crossing = env.get_image()
```

Each call returns an independent BGR `uint8` array of shape `(height, width, 3)` suitable for OpenCV. Frames show the actions that produced the current positions. A highlighted button and an open gate indicate a HOLD on that step. The caption credits only successful crossings. The next step needs a new HOLD to keep the door open.

For a MARLEnv episode, use `episode = env.replay(plan)` and `frames = episode.get_images(env)`. On a desktop, call `env.render()` after each step or `episode.render(env, fps=1)` for timed playback. Episode playback resets the supplied environment and leaves it at the last replayed state.

## Building a puzzle

```python
from marl_escape import Door, Escape

env = Escape(
    ["#1#.#",
     ".2..X"],
    [Door((1, 1), (1, 2), ((0, 1), (0, 3)))],
)
```

Coordinates are zero-based (row, column). The digits 1 through 9 give consecutive starts. Use `#` for a wall, `.` for a floor and `X` for a shared exit. A door blocks one undirected edge between adjacent cells. Every door has a set of buttons. A button can control several doors.

Each step, choose STAY, UP, DOWN, LEFT, RIGHT or HOLD in that order. HOLD is available on buttons. The door opens only during a joint step with an active holder. A blocked crossing leaves the agent in place. A collision or swap cancels all translations. Each active holder receives credit only when another agent successfully crosses. The first joint step has timestamp 1.

Exiting removes an agent, so several agents can exit together. Exited agents take STAY. The team receives 1 when everyone exits and 0 otherwise. Observations contain walls, exits, all agent positions with self first, then door endpoint and button layers per door. The state keeps agent IDs in order.

Use `EscapeSampler` with `coop.generate` to vary starts, door position, buttons and exit. It proposes two-room boards. Certification decides which proposals to keep. Run `timeout 60 uv run pytest -q` for replay and exhaustive conformance tests.

[Multi-Agent Reinforcement Learning at the ULB Machine Learning Group](https://github.com/ULB-MLG/marl)
