"""Draw the joint step with OpenCV's native BGR colour order."""

from __future__ import annotations

from string import ascii_uppercase

import cv2 as cv
import numpy as np
import numpy.typing as npt
from marlcoop import Help

from .actions import Action
from .layout import Cell, Door

TILE = 128
TOP = 68
INK = (58, 39, 25)
WHITE = (255, 255, 255)
MINT = (186, 227, 104)
GOLD = (82, 204, 255)
AGENTS = (
    (91, 64, 222),
    (219, 104, 38),
    (180, 77, 134),
    (124, 134, 0),
    (26, 103, 207),
    (109, 52, 162),
    (64, 122, 64),
    (164, 113, 12),
    (91, 84, 105),
)


def _label(img, text, x, y, colour=WHITE, size=0.65, weight=2):
    font = cv.FONT_HERSHEY_DUPLEX
    (width, height), _ = cv.getTextSize(text, font, size, weight)
    if width > img.shape[1] - 24:
        size *= (img.shape[1] - 24) / width
        (width, height), _ = cv.getTextSize(text, font, size, weight)
    cv.putText(
        img,
        text,
        (x - width // 2, y + height // 2),
        font,
        size,
        colour,
        weight,
        cv.LINE_AA,
    )


def _box(img, x, y, w, h, colour, radius=0):
    """Centred rectangle with optional rounded corners."""
    u, v = w // 2, h // 2
    a, b = u - radius, v - radius
    cv.rectangle(img, (x - a, y - v), (x + a, y + v), colour, -1)
    cv.rectangle(img, (x - u, y - b), (x + u, y + b), colour, -1)
    for i in (-a, a):
        for j in (-b, b):
            cv.circle(img, (x + i, y + j), radius, colour, -1, cv.LINE_AA)


def _tile(img, x, y, token, light):
    if token == "#":
        _box(img, x, y, 126, 126, (97, 72, 52), 6)
        _box(img, x, y - 5, 122, 114, (128, 103, 82), 6)
        for dx in (-48, 48):
            for dy in (-48, 38):
                cv.circle(img, (x + dx, y + dy), 4, INK, -1, cv.LINE_AA)
                cv.circle(img, (x + dx, y + dy - 1), 2, (180, 157, 133), -1, cv.LINE_AA)
        return
    _box(img, x, y, 126, 126, (247, 243, 237) if light else (243, 237, 228), 4)
    if token == "X":
        _box(img, x, y, 116, 116, (104, 124, 22), 10)
        _box(img, x, y - 3, 116, 110, (119, 148, 24), 10)
        cv.arrowedLine(
            img,
            (x - 26, y - 11),
            (x + 26, y - 11),
            WHITE,
            8,
            cv.LINE_AA,
            tipLength=0.48,
        )
        _label(img, "EXIT", x, y + 31)


def _button(img, x, y, held):
    _box(img, x, y + 2, 98, 98, (37, 82, 120), 18)
    _box(img, x, y - 1, 96, 96, (39, 132, 205) if held else (75, 145, 187), 18)
    _box(img, x, y - 1, 90, 90, GOLD if held else (193, 241, 255), 16)
    cv.circle(img, (x, y), 39, (24, 121, 185), -1, cv.LINE_AA)
    cv.circle(img, (x, y - 3), 37, GOLD, -1, cv.LINE_AA)
    if held:
        for i in (-1, 1):
            for j in (-1, 1):
                cv.line(
                    img,
                    (x + i * 41, y + j * 41),
                    (x + i * 53, y + j * 53),
                    (12, 147, 229),
                    5,
                    cv.LINE_AA,
                )


def _gate(img, x, y, vertical, opened):
    # Local coordinates run across the doorway, from one jamb to the other.
    def bar(offset, w, h, colour):
        if vertical:
            _box(img, x, y + offset, w, h, colour, 3)
        else:
            _box(img, x + offset, y, h, w, colour, 3)

    if not opened:
        bar(0, 18, 114, INK)
        bar(0, 12, 110, (189, 170, 151))
        for k in range(-42, 43, 14):
            bar(k, 10, 6, (130, 103, 83))
    for k in (-56, 56):
        bar(k, 32, 14, INK)
        bar(k, 20, 6, MINT if opened else (114, 127, 255))


def _agent(img, x, y, index, held):
    r = 30 if held else 34
    cv.circle(img, (x, y + 3), r, INK, -1, cv.LINE_AA)
    cv.circle(img, (x, y - 1), r, WHITE, -1, cv.LINE_AA)
    cv.circle(img, (x, y - 1), r - 4, AGENTS[index], -1, cv.LINE_AA)
    _label(img, ascii_uppercase[index], x, y - 2, size=1.1, weight=3)


def _help_caption(events: tuple[Help, ...]) -> str:
    helpers: dict[int, list[str]] = {}
    for e in events:
        helpers.setdefault(e.beneficiary, []).append(ascii_uppercase[e.helper])
    parts = []
    for beneficiary, names in helpers.items():
        verb = "helps" if len(names) == 1 else "help"
        parts.append(f"{', '.join(names)} {verb} {ascii_uppercase[beneficiary]}")
    return "    ".join(parts)


def render_frame(
    board: tuple[str, ...],
    doors: tuple[Door, ...],
    positions: tuple[Cell | None, ...],
    t: int,
    actions: tuple[Action, ...],
    events: tuple[Help, ...],
) -> npt.NDArray[np.uint8]:
    """Draw the current positions and the actions that produced them."""
    n_agents = len(positions)
    rows, cols = len(board), len(board[0])
    width = max(436, cols * TILE + 64, n_agents * 110 + 24)
    bottom = TOP + rows * TILE
    left = (width - cols * TILE) // 2
    img = np.full((bottom + 100, width, 3), INK, dtype=np.uint8)

    def centre(cell: Cell):
        r, c = cell
        return left + c * TILE + TILE // 2, TOP + r * TILE + TILE // 2

    # A HOLD never moves the holder. An open door need not have been crossed.
    held = {positions[i] for i, a in enumerate(actions) if a == Action.HOLD}
    opened = [any(b in held for b in door.buttons) for door in doors]
    _box(
        img,
        width // 2,
        (TOP + bottom) // 2,
        cols * TILE + 20,
        rows * TILE + 20,
        (129, 105, 86),
        16,
    )
    _box(
        img,
        width // 2,
        (TOP + bottom) // 2,
        cols * TILE + 6,
        rows * TILE + 6,
        (196, 180, 163),
        8,
    )
    for r, row in enumerate(board):
        for c, token in enumerate(row):
            _tile(img, *centre((r, c)), token, (r + c) % 2 == 0)
    for cell in {p for door in doors for p in door.buttons}:
        _button(img, *centre(cell), cell in held)
    for door, active in zip(doors, opened):
        x1, y1 = centre(door.a)
        x2, y2 = centre(door.b)
        _gate(img, (x1 + x2) // 2, (y1 + y2) // 2, y1 == y2, active)
    for i, pos in enumerate(positions):
        if pos is not None:
            _agent(img, *centre(pos), i, pos in held)

    escaped = positions.count(None)
    _label(img, f"STEP {t}" if t else "START", 82, 29)
    if len(opened) == 1:
        status = "DOOR OPEN" if opened[0] else "DOOR CLOSED"
    elif opened:
        status = f"OPEN {sum(opened)}/{len(opened)}"
    else:
        status = f"OUT {escaped}/{n_agents}"
    _label(img, status, width - 111, 29, MINT if any(opened) else WHITE)
    if not t:
        _label(img, "Get everyone to an exit.", width // 2, bottom + 53)
    elif escaped == n_agents:
        _label(img, "Team escaped!   Reward +1", width // 2, bottom + 53, MINT)
    else:
        for i, action in enumerate(actions):
            x = width // 2 + (2 * i + 1 - n_agents) * 55
            cv.circle(img, (x - 32, bottom + 40), 14, AGENTS[i], -1, cv.LINE_AA)
            _label(img, ascii_uppercase[i], x - 32, bottom + 40, size=0.5, weight=1)
            label = "OUT" if positions[i] is None else action.name
            _label(
                img,
                label,
                x + 16,
                bottom + 40,
                GOLD if action == Action.HOLD else WHITE,
                0.52,
                1,
            )
        if events:
            caption = _help_caption(events)
        else:
            caption = f"Escaped   {escaped} / {n_agents}"
        _label(
            img,
            caption,
            width // 2,
            bottom + 76,
            MINT if events else (213, 194, 174),
            0.58,
            1,
        )
    return img
