"""Write a self-contained, scrubbable MARLEnv episode to an HTML file."""

import argparse
import base64
import json
from pathlib import Path

import cv2 as cv
import marlcoop as coop
from marlenv import DiscreteMARLEnv, Episode

from marl_escape import two_rooms


def write_replay(env: DiscreteMARLEnv, episode: Episode, path: Path):
    images = []
    for frame in episode.get_images(env):
        ok, data = cv.imencode(".png", frame)
        if not ok:
            raise RuntimeError("Could not encode the frame")
        images.append("data:image/png;base64," + base64.b64encode(data).decode("ascii"))
    path.write_text(PLAYER.replace("FRAMES", json.dumps(images)), encoding="utf-8")


PLAYER = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Escape replay</title>
<style>
body { margin:0; font:14px var(--font-sans,system-ui); color:var(--foreground,#19273a) }
main { max-width:860px; margin:auto }
img { display:block; width:100%; border-radius:var(--radius,10px) }
nav { display:flex; gap:6px; align-items:center; margin-top:10px }
button { font:inherit; color:inherit; background:var(--secondary,#edf1f7);
         border:1px solid var(--border,#ccd4df); border-radius:8px;
         height:34px; min-width:34px; cursor:pointer }
button:disabled { opacity:.4; cursor:default }
#play { width:68px }
input { flex:1; min-width:42px; accent-color:var(--primary,#2668db) }
</style></head>
<body><main>
<img id="frame" alt="Initial state">
<nav aria-label="Replay controls">
<button id="play">Play</button>
<button id="prev" aria-label="Previous step">&#9664;</button>
<button id="next" aria-label="Next step">&#9654;</button>
<input id="step" type="range" min="0" value="0" aria-label="Go to step">
<output id="count"></output>
<button id="restart">Restart</button>
</nav></main>
<script>
const frames = FRAMES, last = frames.length - 1;
const el = id => document.getElementById(id);
let index = 0, timer;
function pause() {
    clearInterval(timer);
    timer = null;
    el("play").textContent = index === last ? "Replay" : "Play";
}
function show(i) {
    index = i;
    el("frame").src = frames[i];
    el("frame").alt = "Escape at step " + i;
    el("count").textContent = i + " / " + last;
    el("step").value = i;
    el("prev").disabled = i === 0;
    el("next").disabled = i === last;
    if (i === last) pause();
}
function seek(i) {
    show(i);
    pause();
}
el("step").max = last;
el("step").oninput = e => seek(Number(e.target.value));
el("prev").onclick = () => seek(index - 1);
el("next").onclick = () => seek(index + 1);
el("restart").onclick = () => seek(0);
el("play").disabled = last === 0;
el("play").onclick = () => {
    if (timer) return pause();
    if (index === last) show(0);
    el("play").textContent = "Pause";
    timer = setInterval(() => show(index + 1), 1200);
};
show(0);
</script></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=Path("escape.html"))
    args = parser.parse_args()
    env = two_rooms()
    plan = coop.Solver(env, horizon=7).solve()
    if plan is None:
        raise RuntimeError("No solution found")
    write_replay(env, env.replay(plan), args.output)
    print(args.output.resolve())
