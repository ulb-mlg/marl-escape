"""Synchronous cooperative escape puzzles. Coordinates are (row, column)."""

from .actions import Action
from .game import Escape, EscapeSampler, two_rooms
from .generation import MultiRoomSampler
from .layout import Door

__all__ = ["Action", "Door", "Escape", "EscapeSampler", "MultiRoomSampler", "two_rooms"]
